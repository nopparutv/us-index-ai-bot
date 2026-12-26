"""เทียบทุน 370 ถึง 5,000 USD แยกกลุ่ม ช่วง DEV ตามที่ล็อกใน RULES_CAPITAL.md อ่านไฟล์อย่างเดียว ไม่ต่อ MT5
    python -m scripts.capital_report"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from bot.risk import RiskLimits, RiskManager, SymbolSpec
from scripts import group_report as g
from scripts import hold_compare as hc
from scripts.noise_extra import HOLDOUT_START
from scripts.run_backtest import GATE, sharpe

CAPITALS = [370.0, 500.0, 1000.0, 2000.0, 5000.0]
RULES = ["plain", "filtered", "exits", "mtf"]
BEST_DAYS, MIN_OPENABLE = 10, 0.5
WORKERS = 4


def without_best_days(curve: pd.Series, n: int = BEST_DAYS) -> float:
    """ผลตอบแทนรวม (%) หลังตัด n วันที่ดีที่สุดออก"""
    daily = curve.pct_change().dropna()
    return float(((1 + daily.drop(daily.nlargest(n).index)).prod() - 1) * 100)


def openable(trades: list[dict], specs: dict[str, SymbolSpec], capital: float) -> dict[str, float]:
    """สัดส่วนสัญญาณที่ lot ขั้นต่ำเปิดได้ด้วยทุนเริ่มต้นขณะไม่มีไม้อื่น ราย symbol และรวม"""
    rm = RiskManager(RiskLimits())
    ok = pd.Series([rm.position_size(capital, t["dist"], specs[t["symbol"]], price=t["entry"]) > 0 for t in trades],
                   index=[t["symbol"] for t in trades], dtype=float)
    return {**ok.groupby(level=0).mean().to_dict(), "all": float(ok.mean()) if len(ok) else 0.0}


def symbol_trades(job: tuple) -> dict | None:
    group, root, sym, mult = job
    data = g.load(group, root, [sym], {}, mult)  # ตัด HOLDOUT ก่อนคำนวณ · ปิดทุกวันจึงไม่มี swap
    if not data:
        return None
    spec, bars, sets, spread, swap, cost = data[sym]
    trades = {v: hc.simulate(bars, *sets[v], spread, swap, "daily") for v in RULES}
    for t in (t for part in trades.values() for t in part):
        t.update(symbol=sym, cost=cost)
    return {"sym": sym, "spec": spec, "close": bars["close"], "trades": trades,
            "days": set(hc.in_hours(bars.index, 15)[2])}


def run_group(group: str, root: Path, symbols: list[str], mult: float, map_=map) -> tuple[list[dict], list[dict]]:
    found = [r for r in map_(symbol_trades, [(group, root, s, mult) for s in symbols]) if r]
    specs, closes = {r["sym"]: r["spec"] for r in found}, {r["sym"]: r["close"] for r in found}
    days = sorted(d for d in set().union(*(r["days"] for r in found))
                  if pd.Timestamp(d).day_of_week < 5 and pd.Timestamp(d, tz="UTC") < HOLDOUT_START)
    rows, detail = [], []
    for variant in RULES:
        trades = [t for r in found for t in r["trades"][variant]]
        for capital in CAPITALS:
            daily, taken, skipped = hc.portfolio(trades, specs, closes, capital, days)
            curve = pd.Series(daily["equity"].to_numpy(), index=pd.DatetimeIndex(daily["date"]).tz_localize("UTC"))
            curve = pd.concat([pd.Series([capital], index=[curve.index[0] - pd.Timedelta(days=1)]), curve])
            peak = curve.cummax()
            key = {"group": group, "variant": variant, "capital": int(capital), "spread_x": mult}
            share = openable(trades, specs, capital)
            by_symbol = " ".join(f"{s}:{share[s]:.0%}" for s in specs if s in share) if len(specs) <= 5 else ""
            # ไม่ปัด Sharpe และ DD ก่อนเทียบเกณฑ์
            rows.append({**key, "symbols": len(found), "signals": len(trades), "trades": taken, "skipped": skipped,
                         "return_pct": float(curve.iloc[-1] / capital - 1) * 100,
                         "dd_pct": float(((peak - curve) / peak).max() * 100), "sharpe": sharpe(curve),
                         "no_top10_pct": without_best_days(curve), "openable": share["all"],
                         "lot_too_big": share["all"] < MIN_OPENABLE, "openable_by_symbol": by_symbol})
            detail += [{**key, "date": d, "equity": e} for d, e in zip(daily["date"], daily["equity"])]
    return rows, detail


def verdict(table: pd.DataFrame) -> pd.DataFrame:
    """ผ่านเมื่อครบเกณฑ์ทั้ง spread x1.0 และ x1.5"""
    out = []
    for key, part in table.groupby(["group", "variant", "capital"], sort=False):
        ok = ((part["sharpe"] > GATE["sharpe"]) & (part["dd_pct"] < GATE["max_dd_pct"])
              & (part["trades"] >= GATE["min_trades"]))
        out.append(dict(zip(["group", "variant", "capital"], key),
                        **{"pass": bool(ok.all() and set(part["spread_x"]) == {1.0, 1.5})}))
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="forward/capital")
    out = Path(ap.parse_args().out)
    rows, detail = [], []
    with ProcessPoolExecutor(WORKERS) as pool:
        for mult in (1.0, 1.5):
            for group, (root, symbols) in g.members().items():
                r, d = run_group(group, root, symbols, mult, pool.map)
                rows, detail = rows + r, detail + d
                print(f"เสร็จ {group} x{mult}", flush=True)
    table = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "capital_report.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "capital_daily.csv", index=False)
    print(table.round(2).to_string(index=False))
    print("\nผ่านเกณฑ์:")
    print(verdict(table).query("`pass`").to_string(index=False))


if __name__ == "__main__":
    main()
