"""รายงานวินิจฉัย 5 ชุดของกฎ noise บน INDEX ช่วง DEV ตามที่ล็อกใน RULES_DIAGNOSTIC.md อ่านไฟล์อย่างเดียว
    python -m scripts.diagnostic"""
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from bot import indicators
from bot.risk import RiskLimits, RiskManager
from bot.strategies.session import NY
from scripts import group_report as g
from scripts import hold_compare as hc
from scripts.adx_compare import days_of
from scripts.noise_extra import FLOOR, HOLDOUT_START

CAPITAL, OUT = 100000.0, Path("forward/diagnostic")
SIDES = {"buy": "LONG", "sell": "SHORT"}
REASONS = {"rule": "Signal", "close": "EOD", "stop": "Stop"}
BUCKETS = ["Pre-Open", "Cash Open", "Midday", "Late"]


def ledger(trades: list[dict], specs: dict, capital: float, spreads: dict) -> pd.DataFrame:
    """ไม้ที่พอร์ตเปิดจริง กติกาเดียวกับ hold_compare.portfolio (ปิดทุกวัน จึงไม่มีไม้ค้าง)"""
    rm = RiskManager(RiskLimits())
    equity = peak = day_start = week_start = capital
    day = week = None
    open_, rows = [], []

    def close_until(t):
        nonlocal equity, peak
        for p in sorted([p for p in open_ if p["exit_time"] <= t], key=lambda p: p["exit_time"]):
            equity += p["net"]
            peak = max(peak, equity)
            open_.remove(p)

    for t in sorted((t for t in trades if t["exit_time"] is not None), key=lambda t: (t["entry_time"], t["cost"])):
        close_until(t["entry_time"])
        d, w = t["entry_time"].date(), t["entry_time"].isocalendar()[:2]
        if d != day:
            day, day_start = d, equity
        if w != week:
            week, week_start = w, equity
        ok, _ = rm.can_open(equity=equity, peak_equity=peak, day_start_equity=day_start, week_start_equity=week_start,
                            open_positions=len(open_))
        contract = specs[t["symbol"]].contract_size
        lots = rm.position_size(equity, t["dist"], specs[t["symbol"]], price=t["entry"],
                                open_notional=sum(o["notional"] for o in open_))
        if not ok or lots <= 0 or any(o["symbol"] == t["symbol"] for o in open_):
            continue
        size, net = lots * contract, t["pnl_unit"] * lots * contract
        free = rm.position_size(equity, t["dist"], specs[t["symbol"]])
        row = {**t, "lots": lots, "net": net, "gross": net + spreads[t["symbol"]] * size, "equity": equity,
               "notional": t["entry"] * size, "risk": t["dist"] * size, "capped": lots < free,
               "net_bps": t["pnl_unit"] / t["entry"] * 1e4,
               "gross_bps": (t["pnl_unit"] + spreads[t["symbol"]]) / t["entry"] * 1e4}
        open_.append(row)
        rows.append(row)
    return pd.DataFrame(rows)


def day_key(times: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(times).tz_convert(NY).tz_localize(None).normalize()


def equity_curve(led: pd.DataFrame, capital: float, days: list[str]) -> pd.Series:
    pnl = led.groupby(day_key(led["exit_time"]))["net"].sum().reindex(pd.DatetimeIndex(days), fill_value=0.0)
    first = pd.Series([capital], index=[pnl.index[0] - pd.Timedelta(days=1)])
    return pd.concat([first, capital + pnl.cumsum()])


def daily_returns(part: pd.DataFrame, curve: pd.Series, col: str = "net") -> pd.Series:
    """กำไรรายวันของส่วนย่อย / ทุนรวมต้นวัน"""
    pnl = part.groupby(day_key(part["exit_time"]))[col].sum().reindex(curve.index[1:], fill_value=0.0)
    return pnl / curve.shift().iloc[1:]


def risk_stats(r: pd.Series) -> dict:
    eq = np.concatenate([[1.0], (1 + r).cumprod()])
    peak = np.maximum.accumulate(eq)
    return {"sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0.0, "maxdd_pct": ((peak - eq) / peak).max() * 100}


def tstat(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(len(x)) if len(x) > 1 and x.std() > 0 else np.nan


def trade_stats(p: pd.DataFrame) -> dict:
    win, loss = p.loc[p["net"] > 0, "net"], p.loc[p["net"] <= 0, "net"]
    return {"n": len(p), "win_pct": len(win) / len(p) * 100,
            "avg_win_loss": win.mean() / -loss.mean() if len(win) and loss.sum() < 0 else np.nan,
            "gross_bps": p["gross_bps"].mean(), "net_bps": p["net_bps"].mean(), "t_gross": tstat(p["gross_bps"]),
            "t_net": tstat(p["net_bps"]), "expectancy_usd": p["net"].mean(),
            "profit_factor": win.sum() / -loss.sum() if loss.sum() < 0 else np.nan, "net_usd": p["net"].sum()}


def bucket(minute: int) -> str:
    return BUCKETS[int(np.searchsorted([570, 690, 840], minute, side="right"))]


def excursion(bars: pd.DataFrame, t: dict) -> tuple[float, float]:
    """(MFE, MAE) หน่วยราคาจากราคาเข้า ไม่ติดลบ"""
    e, x = bars.index.get_loc(t["entry_time"]), bars.index.get_loc(t["exit_time"])
    held = bars.iloc[e:x + 1 if t["reason"] == "close" else x]
    prices = [*held["high"], *held["low"], *([bars["open"].iloc[x]] if t["reason"] == "rule" else [])]
    sgn = 1 if t["side"] == "buy" else -1
    moves = [sgn * (p - t["entry"]) for p in prices] + [0.0]
    worst = max(-min(moves), t["dist"]) if t["reason"] == "stop" else -min(moves)
    return float(max(moves)), float(worst)


def daily_atr(bars: pd.DataFrame) -> pd.DataFrame:
    """ATR 14 วันและ ATR/ราคา ณ สิ้นวันทำการก่อนหน้า index = วันที่ New York"""
    inside, _, days = hc.in_hours(bars.index, 15)
    daily = bars[inside].groupby(days[inside]).agg({"high": "max", "low": "min", "close": "last"})
    atr = indicators.atr(daily)
    out = pd.DataFrame({"atr": atr, "atr_pct": atr / daily["close"] * 100}).shift()
    out.index = pd.DatetimeIndex(out.index)
    return out


def sets(data: dict, days: list[str]) -> dict:
    """{วิธีแบ่งทุน: (ledger, equity curve)}"""
    specs, spreads = {s: v[0] for s, v in data.items()}, {s: v[3] for s, v in data.items()}
    trades = {}
    for s, (_, bars, sg, spread, swap, cost) in data.items():
        trades[s] = hc.simulate(bars, *sg["plain"], spread, swap, "daily")
        for t in trades[s]:
            t.update(symbol=s, cost=cost)
    pooled = ledger([t for part in trades.values() for t in part], specs, CAPITAL, spreads)
    split = pd.concat([ledger(part, specs, CAPITAL / len(trades), spreads) for part in trades.values()], ignore_index=True)
    return {"Current": (pooled, equity_curve(pooled, CAPITAL, days)),
            "Equal-Weight": (split, equity_curve(split, CAPITAL, days))}


def years(index: pd.DatetimeIndex) -> dict:
    return {**{str(y): index.year == y for y in sorted(set(index.year))}, "Total": np.ones(len(index), bool)}


def report1(base: dict, wide: dict) -> pd.DataFrame:
    rows = []
    for sizing, (led, curve) in base.items():
        led15, curve15 = wide[sizing]
        for sym in [*FLOOR_ORDER, "ALL"]:
            pick = lambda x: x if sym == "ALL" else x[x["symbol"] == sym]
            p, p15 = pick(led), pick(led15)
            r, r15 = daily_returns(p, curve), daily_returns(p15, curve15)
            for year, mask in years(r.index).items():
                part = p if year == "Total" else p[day_key(p["exit_time"]).year == int(year)]
                part15 = p15 if year == "Total" else p15[day_key(p15["exit_time"]).year == int(year)]
                whole = led if year == "Total" else led[day_key(led["exit_time"]).year == int(year)]
                a, b = risk_stats(r[mask]), risk_stats(r15[mask])
                rows.append({"sizing": sizing, "symbol": sym, "year": year, "n": len(part), "gross_usd": part["gross"].sum(),
                             "net_usd_x1.0": part["net"].sum(), "net_usd_x1.5": part15["net"].sum(),
                             "sharpe_x1.0": a["sharpe"], "sharpe_x1.5": b["sharpe"], "maxdd_pct": a["maxdd_pct"],
                             "pnl_share_pct": part["net"].sum() / whole["net"].sum() * 100,
                             "avg_risk_usd": part["risk"].mean(), "avg_risk_pct": (part["risk"] / part["equity"]).mean() * 100,
                             "avg_notional_usd": part["notional"].mean(), "leverage_capped_pct": part["capped"].mean() * 100,
                             "net_bps": part["net_bps"].mean(), "t_net": tstat(part["net_bps"])})
    return pd.DataFrame(rows)


def report2(led: pd.DataFrame, curve: pd.Series) -> pd.DataFrame:
    rows = []
    for sym in [*FLOOR_ORDER, "ALL"]:
        for side, label in SIDES.items():
            p = led[(led["side"] == side) & ((led["symbol"] == sym) | (sym == "ALL"))]
            r = daily_returns(p, curve)
            for year, mask in years(r.index).items():
                part = p if year == "Total" else p[day_key(p["exit_time"]).year == int(year)]
                rows.append({"symbol": sym, "side": label, "year": year, **trade_stats(part), **risk_stats(r[mask])})
    return pd.DataFrame(rows)


def grouped(led: pd.DataFrame, col: str, order: list) -> pd.DataFrame:
    rows = []
    for sym in [*FLOOR_ORDER, "ALL"]:
        p = led if sym == "ALL" else led[led["symbol"] == sym]
        for value in order:
            part = p[p[col] == value]
            if part.empty:
                rows.append({"symbol": sym, col: value, "n": 0})
                continue
            hold = (part["exit_time"] - part["entry_time"]).dt.total_seconds() / 60
            rows.append({"symbol": sym, col: value, **trade_stats(part), "trades_pct": len(part) / len(p) * 100,
                         "spread_atr_pct": (part["spread"] / part["atr"]).mean() * 100, "avg_hold_min": hold.mean(),
                         "median_mfe_atr": (part["mfe"] / part["atr"]).median(),
                         "median_mae_atr": (part["mae"] / part["atr"]).median(),
                         "capture": part["gross"].sum() / (part["mfe"] * part["size"]).sum()})
    return pd.DataFrame(rows)


def report5(led: pd.DataFrame, curve: pd.Series, regime: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    r, day = daily_returns(led, curve), day_key(led["exit_time"])
    monthly = pd.DataFrame([{"month": str(m), "n": int((day.to_period("M") == m).sum()),
                             "net_usd": led.loc[day.to_period("M") == m, "net"].sum(),
                             "return_pct": ((1 + part).prod() - 1) * 100, **risk_stats(part)}
                            for m, part in r.groupby(r.index.to_period("M"))])
    rows, label = [], regime.reindex(r.index)
    for year, mask in years(r.index).items():
        for name in ("Low", "Mid", "High"):
            on = mask & (label == name).to_numpy()
            part = led[day.isin(r.index[on])]
            rows.append({"year": year, "regime": name, "days": int(on.sum()), "n": len(part), "net_usd": part["net"].sum(),
                         "net_bps": part["net_bps"].mean(), "t_net": tstat(part["net_bps"]), **risk_stats(r[on])})
    return monthly, pd.DataFrame(rows)


FLOOR_ORDER = g.INDEX


def main() -> None:
    root, symbols = g.members()["INDEX"]
    data = {m: g.load("INDEX", root, symbols, {}, m) for m in (1.0, 1.5)}
    days = days_of(data[1.0])
    assert pd.Timestamp(days[-1], tz="UTC") < HOLDOUT_START
    base, wide = sets(data[1.0], days), sets(data[1.5], days)
    led, curve = base["Current"]
    # ATR ใช้แท่งก่อนปี 2023 เป็นช่วงอุ่นเครื่อง
    atr = {}
    for s in symbols:
        bars = g.load_bars(s, "M15", root)
        atr[s] = daily_atr(g.trim_sparse(bars[bars.index < HOLDOUT_START]))
    local = pd.DatetimeIndex(led["entry_time"]).tz_convert(NY)
    led["spread"] = led["symbol"].map(FLOOR)
    led["size"] = led["notional"] / led["entry"]
    led["atr"] = [atr[s]["atr"].get(d, np.nan) for s, d in zip(led["symbol"], day_key(led["entry_time"]))]
    led["hour"] = local.hour
    led["bucket"] = [bucket(m) for m in local.hour * 60 + local.minute]
    led["exit"] = led["reason"].map(REASONS)
    moves = [excursion(data[1.0][t["symbol"]][1], t) for t in led.to_dict("records")]
    led["mfe"], led["mae"] = zip(*moves)
    us = atr["US500"]["atr_pct"].reindex(curve.index[1:])
    regime = pd.qcut(us, 3, labels=["Low", "Mid", "High"]).astype(object)

    monthly, by_regime = report5(led, curve, regime)
    tables = {"1_symbol_year": report1(base, wide), "2_side_year": report2(led, curve),
              "3a_entry_hour": grouped(led, "hour", list(range(9, 16))), "3b_session": grouped(led, "bucket", BUCKETS),
              "4_exit_reason": grouped(led, "exit", list(REASONS.values())), "5a_monthly": monthly, "5b_atr_regime": by_regime,
              "trades": led.drop(columns=["pnl_unit"])}
    commit = subprocess.run(["git", "rev-parse", "claude/capital-live-plan"], capture_output=True, text=True).stdout.strip()
    digest = {f: hashlib.sha256(Path(f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]
              for f in ("RULES.md", "RULES_DIAGNOSTIC.md", "scripts/diagnostic.py")}
    stamp = f"commit {commit[:12]} · " + " · ".join(f"{k} sha256 {v}" for k, v in digest.items())
    OUT.mkdir(parents=True, exist_ok=True)
    text = [f"DEV {days[0]} ถึง {days[-1]} · {stamp}"]
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
        if name != "trades":
            text.append(f"\n## {name}\n{table.round(2).to_string(index=False)}")
    (OUT / "manifest.txt").write_text(stamp, encoding="utf-8")
    print("\n".join(text))
    print("ATR/ราคา US500 เส้นแบ่ง:", us.quantile([1 / 3, 2 / 3]).round(2).tolist())


if __name__ == "__main__":
    main()
