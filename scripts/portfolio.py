"""เทียบการแบ่งทุน 3 ก้อน กับทุนก้อนเดียวที่ซื้อเฉพาะตัวที่มีสัญญาณ (ช่วง DEV เท่านั้น, --style เลือกกฎระหว่างวัน)
วิเคราะห์เพิ่มตามคำถาม ไม่ใช่การตัดสินด่าน 1 ไม่เปิด HOLDOUT ไม่ส่งคำสั่ง
ทุนก้อนเดียวเป็นค่าประมาณ: เลือกจากรายการไม้ของแต่ละ symbol ถ้าถือเต็มจำนวนแล้วจะข้ามไม้นั้น
สัญญาณพร้อมกันเลือกตามลำดับ --symbols
    python -m scripts.portfolio --symbols US500 US30 NAS100"""
import argparse

import pandas as pd

from bot import backtest
from bot.data import load_spec
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from scripts.run_backtest import run_style, sharpe


def pool(trades: list, specs: dict[str, SymbolSpec], equity: float, max_open: int) -> dict:
    """trades = ไม้จาก backtest ราย symbol (เรียงตามลำดับความสำคัญของ symbol)"""
    rm = RiskManager(RiskLimits(max_open_positions=max_open))
    peak = day_start = week_start = equity
    day = week = None
    open_, done, skipped, points = [], [], 0, []

    def close_until(t):
        nonlocal equity, peak
        for p in sorted([p for p in open_ if p[0].exit_time < t], key=lambda p: p[0].exit_time):
            trade, lots, pnl = p
            equity += pnl
            peak = max(peak, equity)
            done.append((trade, pnl))
            points.append((trade.exit_time, equity))
            open_.remove(p)

    for t in sorted(trades, key=lambda x: x.entry_time):
        close_until(t.entry_time)
        d, w = t.entry_time.date(), t.entry_time.isocalendar()[:2]
        if d != day:
            day, day_start = d, equity
        if w != week:
            week, week_start = w, equity
        spec = specs[t.symbol]
        ok, _ = rm.can_open(equity=equity, peak_equity=peak, day_start_equity=day_start,
                            week_start_equity=week_start, open_positions=len(open_))
        notional = sum(o.entry * lots * specs[o.symbol].contract_size for o, lots, _ in open_)
        lots = rm.position_size(equity, abs(t.entry - t.stop), spec, price=t.entry, open_notional=notional)
        if not ok or lots <= 0 or any(o.symbol == t.symbol for o, _, _ in open_):
            skipped += 1
            continue
        per_lot = t.pnl / t.lots  # รวม spread และ swap แล้ว
        open_.append((t, lots, per_lot * lots))
    close_until(pd.Timestamp.max.tz_localize("UTC"))

    start = min(t.entry_time for t in trades).normalize() - pd.Timedelta(days=1)
    curve = pd.Series([p[1] for p in points], index=pd.DatetimeIndex([p[0] for p in points]), dtype=float)
    first = equity - sum(pnl for _, pnl in done)
    curve = pd.concat([pd.Series([first], index=pd.DatetimeIndex([start])), curve])
    curve = curve.resample("1D").last().ffill()
    pnl = pd.Series([x for _, x in done], dtype=float)
    dd = ((curve.cummax() - curve) / curve.cummax()).max() * 100
    by_sym = pd.Series(dtype=float)
    if done:
        by_sym = pd.Series([x for _, x in done], index=[t.symbol for t, _ in done]).groupby(level=0).agg(["size", "sum"])
    return {"trades": len(done), "skipped": skipped, "net": round(float(pnl.sum()), 2),
            "max_dd_pct": round(float(dd), 2), "sharpe": round(sharpe(curve), 2), "by_symbol": by_sym}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--style", choices=["noise", "lasthalf", "intraday"], default="noise")
    a = ap.parse_args()
    syms = a.symbols
    no_kill = RiskLimits(max_drawdown_pct=100.0)
    specs = {s: load_spec(s)[0] for s in syms}
    for mult in (1.0, 1.5):
        split_trades, trades, curves = [], [], []
        for s in syms:  # ทุนมากพอให้ทุกสัญญาณเปิดได้ แล้วค่อยจัดขนาดใหม่
            tr, cv = run_style(a.style, s, False, 100000.0 / len(syms), mult, [])
            # รายการไม้ครบทุกสัญญาณ: kill switch จะคิดที่พอร์ตรวมใน pool()
            tr_all, _ = run_style(a.style, s, False, 100000.0 / len(syms), mult, [], limits=no_kill)
            for t in tr + tr_all:
                t.symbol = s
            split_trades += tr
            trades += tr_all
            curves.append(cv.resample("1D").last().ffill())
        curve = pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)
        base = backtest.summary(split_trades, curve)
        print(f"\n=== spread x{mult} ===")
        print(f"แบ่ง 3 ก้อน (อ้างอิง, ทุน 100,000): ไม้ {base['trades']} · net {base['net']} · "
              f"DD {base['max_dd_pct']} · Sharpe {sharpe(curve):.2f}")
        for equity in (100000.0, 370.0):
            for max_open in (1, 3):
                r = pool(trades, specs, equity, max_open)
                by = r.pop("by_symbol")
                print(f"ก้อนเดียว ทุน {equity:,.0f} ถือพร้อมกันไม่เกิน {max_open}: {r}")
                print(by.round(2).to_string())


if __name__ == "__main__":
    main()
