"""วิเคราะห์ช่วง DEV เพื่อใช้ออกแบบกลยุทธ์ (ไม่เปิด HOLDOUT, ไม่เปลี่ยนกฎที่ล็อกไว้)
ผลแยกตามสภาวะตลาดเป็นการดูย้อนหลังในตัวอย่าง ใช้ตั้งสมมติฐานเท่านั้น
    python -m scripts.analyze --symbols US500 US30 NAS100"""
import argparse

import numpy as np
import pandas as pd

from bot.data import load_bars, load_spec, trim_sparse
from bot.indicators import atr
from bot.risk import RiskLimits
from scripts.run_backtest import run_style, sharpe

NO_KILL = RiskLimits(max_drawdown_pct=100.0)  # ดูกลยุทธ์ตลอดช่วง ไม่ให้ kill switch ตัดกลางทาง


def dev_d1(sym: str) -> pd.DataFrame:
    h4 = load_bars(sym, "H4")
    d1 = trim_sparse(load_bars(sym, "D1"))
    return d1[d1.index + pd.Timedelta(days=1) <= h4.index[int(len(h4) * 0.7)]]


def swap_pct(extra: dict) -> float:
    """ต้นทุน swap ฝั่ง long เป็น % ต่อปี"""
    if "swap_long_pct" in extra:
        return extra["swap_long_pct"]
    return -extra["swap_long_raw"] if extra.get("swap_mode") in (5, 6) else 0.0


def buy_hold(d1: pd.DataFrame, pct: float) -> dict:
    nights = d1.index.to_series().diff().dt.days.fillna(0)
    ret = d1["close"].pct_change().fillna(0)
    out = {"from": d1.index[0].date(), "to": d1.index[-1].date()}
    years = nights.sum() / 365.25
    for name, r in (("cash", ret), ("cfd", ret - nights * pct / 36000)):
        eq = (1 + r).cumprod()
        out[f"{name}_cagr%"] = round((eq.iloc[-1] ** (1 / years) - 1) * 100, 1)
        out[f"{name}_dd%"] = round(((eq.cummax() - eq) / eq.cummax()).max() * 100, 1)
        out[f"{name}_sharpe"] = round(float(r.mean() / r.std() * np.sqrt(252)), 2)
    return out


def regimes(d1: pd.DataFrame) -> pd.DataFrame:
    """สภาวะจากแท่ง D1 ที่ปิดแล้ว index = เวลาปิด"""
    sma = d1["close"].rolling(200).mean()
    vol = d1["close"].pct_change().rolling(20).std() * np.sqrt(252) * 100
    out = pd.DataFrame({
        "trend": np.where(d1["close"] > sma, "above200", "below200"),
        "slope": np.where(sma > sma.shift(20), "sma_up", "sma_down"),
        "vol": pd.cut(vol, [0, 12, 20, np.inf], labels=["vol<12", "vol12-20", "vol>20"]).astype(str),
    }, index=d1.index + pd.Timedelta(days=1))
    return out[(sma.shift(20).notna()).to_numpy()]


def trade_rows(style: str, sym: str) -> tuple[pd.DataFrame, float]:
    spec, extra = load_spec(sym)
    trades, curve = run_style(style, sym, False, 100000.0 / 3, 1.0, [], limits=NO_KILL)
    spread = extra.get("spread_points_now", 0) * extra.get("point", 0)
    reg = regimes(trim_sparse(load_bars(sym, "D1")))
    rows = []
    for t in trades:
        sgn = 1 if t.side == "buy" else -1
        units = t.lots * spec.contract_size
        gross_mid = (sgn * (t.exit - t.entry) + spread) * units
        cost_spread = spread * units
        before = reg[reg.index <= t.entry_time]
        r = before.iloc[-1].to_dict() if len(before) else {"trend": "na", "slope": "na", "vol": "na"}
        rows.append({"sym": sym, "side": t.side, "year": t.entry_time.year, "why": t.reason,
                     "R": t.pnl / (abs(t.entry - t.stop) * units), "net": t.pnl, "gross": gross_mid,
                     "spread": cost_spread, "swap": gross_mid - cost_spread - t.pnl,
                     "days": (t.exit_time - t.entry_time).total_seconds() / 86400, **r})
    days = curve.resample("1D").last().dropna()
    span = (days.index[-1] - days.index[0]).days
    return pd.DataFrame(rows), span


def group(df: pd.DataFrame, by) -> str:
    g = df.groupby(by).agg(n=("R", "size"), avgR=("R", "mean"), net=("net", "sum"))
    return g.round({"avgR": 3, "net": 0}).to_string()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    syms = ap.parse_args().symbols

    print("== 1) ถือเฉยๆ 1 เท่า ช่วง DEV (cash = ไม่มี swap, cfd = หัก swap) ==")
    print(pd.DataFrame({s: buy_hold(dev_d1(s), swap_pct(load_spec(s)[1])) for s in syms}).T.to_string())

    for style in ("swing", "intraday"):
        parts, spans = zip(*(trade_rows(style, s) for s in syms))
        df = pd.concat(parts)
        exposure = {s: round(p["days"].sum() / span * 100, 1) for s, p, span in zip(syms, parts, spans) if len(p)}
        print(f"\n== 2) {style}: ต้นทุน (ทุน 100,000, ไม่มี kill switch) ==")
        print(df[["gross", "spread", "swap", "net"]].sum().round(0).to_string())
        print(f"ไม้ {len(df)} · ถือเฉลี่ย {df['days'].mean():.2f} วัน · เวลาอยู่ในตลาด % {exposure}")
        for by in ("why", "side", "year", "trend", "slope", "vol", ["sym", "trend"]):
            print(f"\n-- {style} by {by} --\n{group(df, by)}")

    print("\n== 3) ทุนขั้นต่ำที่ lot ขั้นต่ำ (ราคาและ ATR ล่าสุด) ==")
    rows = []
    for s in syms:
        spec, _ = load_spec(s)
        for tf, mult, label in (("D1", 2.0, "daily 2ATR"), ("H4", 2.0, "swing 2ATR"), ("M15", 2.0, "M15 2ATR")):
            b = load_bars(s, tf)
            price, stop = b["close"].iloc[-1], mult * atr(b, 14).iloc[-1]
            units = spec.volume_min * spec.contract_size
            rows.append({"sym": s, "stop": label, "price": round(price, 1), "stop_pts": round(stop, 1),
                         "risk_usd": round(stop * units, 2), "risk%_of_100": round(stop * units, 1),
                         "risk%_of_1000": round(stop * units / 10, 2), "equity_for_1%": round(stop * units * 100),
                         "lev_at_100": round(price * units / 100, 1)})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
