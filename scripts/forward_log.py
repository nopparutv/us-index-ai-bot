"""บันทึกสัญญาณของกฎ noise จากข้อมูลใหม่หลังวันล็อก (ดู RULES.md) อ่านราคาอย่างเดียว ไม่มีการส่งคำสั่ง
คำนวณใหม่จากประวัติของ MT5 ทุกครั้ง จึงไม่ต้องเปิดเครื่องทิ้งไว้ รันเมื่อไหร่ก็ได้
    python -m scripts.forward_log --server-time ny7"""
import argparse
from pathlib import Path

import pandas as pd

from bot import backtest
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.strategies import session
from scripts.run_backtest import GATE, sharpe

START = pd.Timestamp("2026-12-24", tz="UTC")  # ล็อกแล้ว ห้ามเลื่อน
JUDGE = pd.Timestamp("2027-12-24", tz="UTC")
SPREAD_POINTS = {"US500": 4, "US30": 20, "NAS100": 10}  # เท่าที่ใช้ตอน backtest
EQUITY = 100000.0


def forward(sym: str, m15: pd.DataFrame, spec: SymbolSpec, spread: float, equity: float, swap: dict):
    """เทรดสมมติเฉพาะสัญญาณตั้งแต่ START ข้อมูลก่อนหน้าใช้คำนวณกรอบเท่านั้น"""
    signals, exits = session.noise(sym, m15)
    new = m15.index >= START
    bars = m15[new]
    signals = [s for s in signals if s.time >= START]
    if bars.empty:
        return signals, [], pd.Series(dtype=float)
    trades, curve = backtest.run(bars, signals, spec, RiskManager(RiskLimits()), equity, spread,
                                 exits[new], **swap)
    return signals, trades, curve


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-time", choices=["utc", "ny7"], required=True)
    ap.add_argument("--out", default="forward")
    a = ap.parse_args()

    from bot.mt5_broker import MT5Broker
    br = MT5Broker(a.server_time, demo_only=True)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    signal_rows, trade_rows = [], []
    results = {m: ([], []) for m in (1.0, 1.5)}  # spread_x -> (trades, curves)
    for sym, points in SPREAD_POINTS.items():
        spec, info = br.spec(sym), br.mt5.symbol_info(sym)
        m15 = br.bars(sym, "M15", 99990)
        swap = ({"swap_long_pct": -info.swap_long, "swap_short_pct": -info.swap_short}
                if info.swap_mode in (5, 6) else {})
        for mult, (all_trades, curves) in results.items():
            signals, trades, curve = forward(sym, m15, spec, points * info.point * mult,
                                             EQUITY / len(SPREAD_POINTS), swap)
            all_trades += trades
            if len(curve):
                curves.append(curve.resample("1D").last().ffill())
            if mult == 1.0:
                base = signals, trades
        signals, trades = base
        live = m15[m15.index >= START]
        print(f"{sym}: แท่งใหม่ {len(live)} · สัญญาณ {len(signals)} · ไม้ปิดแล้ว {len(trades)}"
              + (f" · spread กลางจริง {live['spread'].median():.0f} จุด (ใช้คิด {points})" if len(live) else ""))
        signal_rows += [{"time_utc": s.time, "symbol": sym, "side": s.side,
                         "stop_distance": round(s.stop_distance, 2)} for s in signals]
        trade_rows += [{"symbol": sym, "side": t.side, "entry_utc": t.entry_time, "entry": t.entry,
                        "exit_utc": t.exit_time, "exit": t.exit, "lots": t.lots, "pnl": round(t.pnl, 2),
                        "reason": t.reason} for t in trades]
    br.mt5.shutdown()

    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d-%H%M%S")
    for name, rows in (("signals", signal_rows), ("trades", trade_rows)):
        # เก็บสำเนาตามเวลาที่รัน เผื่อโบรกเกอร์แก้ราคาย้อนหลังจะได้เทียบได้
        for path in (out / f"{name}.csv", out / f"{name}_{stamp}.csv"):
            pd.DataFrame(rows).to_csv(path, index=False)
    print(f"บันทึกที่ {out.resolve()}")
    if not results[1.0][0]:
        print(f"ยังไม่มีไม้ตั้งแต่ {START.date()}")
        return
    for mult, (all_trades, curves) in results.items():
        curve = pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)
        s = backtest.summary(all_trades, curve)
        s["sharpe"] = round(sharpe(curve), 2)  # ค่าที่ใช้ตัดสิน วิธีเดียวกับ backtest
        s["sharpe_weekdays"] = round(sharpe(curve[curve.index.dayofweek < 5]), 2)  # ดูประกอบเท่านั้น
        print(f"\n--- spread x{mult} ---\n{pd.Series(s).to_string()}")
    print(f"เกณฑ์ตัดสินวันที่ {JUDGE.date()}: Sharpe > {GATE['sharpe']}, Max DD < {GATE['max_dd_pct']}%, "
          f"อย่างน้อย {GATE['min_trades']} ไม้ ทั้ง spread x1.0 และ x1.5 (ก่อนถึงวันนั้นเป็นรายงานระหว่างทาง)")


if __name__ == "__main__":
    main()
