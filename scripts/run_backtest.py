"""รัน backtest (swing, intraday, breakout, meanrev, noise, lasthalf, dipday, turnmonth) บนข้อมูลใน data/ แล้วพิมพ์ตารางเทียบกับเกณฑ์ด่าน 1
ค่าเริ่มต้นใช้เฉพาะช่วง DEV (70% แรกของข้อมูล) ช่วง HOLDOUT (30% หลัง) เปิดดูครั้งเดียวด้วย --holdout
    python -m scripts.run_backtest --symbols US500 US30 USTEC --equity 1000"""
import argparse

import numpy as np
import pandas as pd

from bot import backtest
from bot.data import load_bars, load_spec, trim_sparse
from bot.risk import RiskLimits, RiskManager
from bot.strategies import daily, intraday, lowcost, session, swing

GATE = {"sharpe": 1.0, "max_dd_pct": 15.0, "min_trades": 100}


def split(df: pd.DataFrame, cut: pd.Timestamp, holdout: bool) -> pd.DataFrame:
    return df[df.index >= cut] if holdout else df[df.index < cut]


def sharpe(curve: pd.Series) -> float:
    daily = curve.resample("1D").last().dropna().pct_change().dropna()
    return float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0


def evening_spread(h1: pd.DataFrame, cut: pd.Timestamp, extra: dict) -> float:
    """spread (หน่วยราคา) สำหรับไม้ที่เปิดช่วงค่ำ: ค่ากลางที่บันทึกไว้ 18:00-19:59 NY ในช่วง DEV ไม่ต่ำกว่า spread ปัจจุบัน"""
    dev = h1[h1.index < cut]
    hour = dev.index.tz_convert("America/New_York").hour
    recorded = dev["spread"][(hour == 18) | (hour == 19)].median()
    return max(float(recorded), extra.get("spread_points_now", 0)) * extra.get("point", 0)


def run_style(style: str, sym: str, holdout: bool, equity: float, spread_mult: float, skipped: list,
              limits: RiskLimits | None = None):
    spec, extra = load_spec(sym)
    spread = extra.get("spread_points_now", 0) * extra.get("point", 0) * spread_mult
    rm = RiskManager(limits or RiskLimits())
    costs = {"swap_long": extra.get("swap_long_price", 0.0), "swap_short": extra.get("swap_short_price", 0.0),
             "swap_long_pct": extra.get("swap_long_pct", 0.0), "swap_short_pct": extra.get("swap_short_pct", 0.0),
             "skipped": skipped}
    if "swap_long_pct" not in extra and extra.get("swap_mode") in (5, 6):
        # spec ที่ export ก่อนรองรับ swap แบบ % ต่อปี
        costs["swap_long_pct"], costs["swap_short_pct"] = -extra["swap_long_raw"], -extra["swap_short_raw"]
    if style == "swing":
        h4, d1 = load_bars(sym, "H4"), load_bars(sym, "D1")
        cut = h4.index[int(len(h4) * 0.7)]
        h4, d1 = split(trim_sparse(h4), cut, holdout), trim_sparse(d1)  # d1 ใช้แค่ค่าที่ปิดก่อนแท่ง H4 จึงไม่รั่ว
        sigs = swing.generate(sym, h4, d1)
        return backtest.run(h4, sigs, spec, rm, equity, spread, swing.exit_mask(h4, d1), **costs)
    if style in ("breakout", "meanrev"):
        h4, d1 = load_bars(sym, "H4"), load_bars(sym, "D1")
        cut = h4.index[int(len(h4) * 0.7)]  # เส้นแบ่ง HOLDOUT เดียวกับ swing
        d1 = trim_sparse(d1)
        sigs, exit_mask = getattr(daily, style)(sym, d1)  # คำนวณทั้งชุดเพื่อให้ indicator มีช่วง warmup
        closed = d1.index + pd.Timedelta(days=1)
        window = d1.index >= cut if holdout else closed <= cut
        d1, exit_mask = d1[window], exit_mask[window]
        sigs = [s for s in sigs if s.time in d1.index]
        return backtest.run(d1, sigs, spec, rm, equity, spread, exit_mask, **costs)
    if style in ("noise", "lasthalf"):
        m15 = load_bars(sym, "M15")
        cut = m15.index[int(len(m15) * 0.7)]  # เส้นแบ่ง HOLDOUT เดียวกับ intraday
        m15 = trim_sparse(m15)
        sigs, exits = getattr(session, style)(sym, m15)  # ใช้เฉพาะข้อมูลอดีต จึงคำนวณทั้งชุดได้
        window = m15.index >= cut if holdout else m15.index < cut
        m15, exits = m15[window], exits[window]
        sigs = [s for s in sigs if s.time in m15.index]
        return backtest.run(m15, sigs, spec, rm, equity, spread, exits, **costs)
    if style in ("dipday", "turnmonth"):
        h4, h1, d1 = load_bars(sym, "H4"), trim_sparse(load_bars(sym, "H1")), trim_sparse(load_bars(sym, "D1"))
        cut = h4.index[int(len(h4) * 0.7)]  # เส้นแบ่ง HOLDOUT เดียวกับ swing และรอบ 2
        wide = evening_spread(h1, cut, extra) * spread_mult
        if style == "dipday":
            bars, (sigs, exits) = h1, lowcost.dipday(sym, h1, d1)
            closed = h1.index + pd.Timedelta(hours=1)
        else:
            bars, (sigs, exits) = d1, lowcost.turnmonth(sym, d1)
            closed = d1.index + pd.Timedelta(days=1)
        window = bars.index >= cut if holdout else closed <= cut
        bars, exits = bars[window], exits[window]
        sigs = [s for s in sigs if s.time in bars.index]
        return backtest.run(bars, sigs, spec, rm, equity, wide, exits, server_nights=True, **costs)
    m15, h1 = load_bars(sym, "M15"), load_bars(sym, "H1")
    cut = m15.index[int(len(m15) * 0.7)]
    m15, h1 = split(trim_sparse(m15), cut, holdout), trim_sparse(h1)
    sigs = intraday.generate(sym, m15, h1)
    return backtest.run(m15, sigs, spec, rm, equity, spread, intraday.exit_mask(m15), **costs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--equity", type=float, default=1000.0)
    ap.add_argument("--styles", nargs="+", default=["swing", "intraday"],
                    choices=["swing", "intraday", "breakout", "meanrev", "noise", "lasthalf", "dipday", "turnmonth"])
    ap.add_argument("--holdout", action="store_true", help="ดูช่วง HOLDOUT (ทำครั้งเดียวหลังล็อกกฎแล้ว)")
    a = ap.parse_args()
    rows = []
    for style in a.styles:
        for mult in (1.0, 1.5):
            all_trades, curves, skipped = [], [], []
            for sym in a.symbols:
                try:
                    tr, cv = run_style(style, sym, a.holdout, a.equity / len(a.symbols), mult, skipped)
                except FileNotFoundError as e:
                    print(f"ข้าม {style} {sym}: ไม่พบไฟล์ {e.filename}")
                    continue
                all_trades += tr
                curves.append(cv.resample("1D").last().ffill())
            if not curves:
                continue
            curve = pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)
            s = backtest.summary(all_trades, curve)
            s.update(style=style, spread_x=mult, skipped=len(skipped), sharpe=round(sharpe(curve), 2))
            s["gate1"] = (s["sharpe"] > GATE["sharpe"] and s["max_dd_pct"] < GATE["max_dd_pct"]
                          and s["trades"] >= GATE["min_trades"])
            rows.append(s)
    print(f"ช่วงข้อมูล: {'HOLDOUT' if a.holdout else 'DEV'} · ทุนเริ่ม {a.equity}")
    print(pd.DataFrame(rows)[["style", "spread_x", "trades", "skipped", "net", "win_rate", "profit_factor",
                              "max_dd_pct", "sharpe", "final_equity", "gate1"]].to_string(index=False))


if __name__ == "__main__":
    main()
