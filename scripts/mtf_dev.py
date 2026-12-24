"""ทดสอบกฎ mtf ขั้น M15 ช่วง DEV เกณฑ์ล็อกใน RULES.md ก่อนดูผล ไม่เปิด HOLDOUT ไม่ส่งคำสั่ง
    python -m scripts.mtf_dev"""
import pandas as pd

from bot import backtest
from bot.data import load_bars, load_spec, trim_sparse
from bot.risk import RiskLimits, RiskManager
from bot.strategies.mtf import mtf
from scripts.noise_extra import FLOOR, HOLDOUT_START, INDICES
from scripts.run_backtest import GATE, sharpe

OTHERS = ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY"]


def run_one(sym: str, equity: float, mult: float, limits: RiskLimits):
    spec, extra = load_spec(sym)
    bars = trim_sparse(load_bars(sym, "M15"))
    bars = bars[bars.index < HOLDOUT_START]  # ตัดก่อนคำนวณ
    spread = FLOOR[sym]
    if sym in OTHERS and "spread" in bars:
        spread = max(spread, float(bars["spread"].median()) * extra.get("point", 0))
    signals, exits = mtf(sym, bars, bars, 2 * spread * mult)
    trades, curve = backtest.run(bars, signals, spec, RiskManager(limits), equity, spread * mult, exits)
    return trades, curve, bars


def portfolio(name: str, symbols: list[str]) -> None:
    print(f"\n=== {name} (ทุน 100,000 แบ่งเท่ากัน) ===")
    no_kill = RiskLimits(max_drawdown_pct=100.0, max_daily_loss_pct=100.0, max_weekly_loss_pct=100.0)
    for mult in (1.0, 1.5):
        trades, curves, rows = [], [], []
        for s in symbols:
            try:
                tr, cv, bars = run_one(s, 100000.0 / len(symbols), mult, RiskLimits())
                every, _, _ = run_one(s, 1e7, mult, no_kill)
            except FileNotFoundError:
                print(f"ไม่มีข้อมูล: {s}")
                continue
            trades += tr
            curves.append(cv.resample("1D").last().ffill())
            bps = [t.pnl / (t.lots * load_spec(s)[0].contract_size) / t.entry * 1e4 for t in every]
            rows.append({"sym": s, "from": bars.index[0].date(), "to": bars.index[-1].date(), "trades": len(tr),
                         "net": round(sum(t.pnl for t in tr), 2), "sharpe": round(sharpe(cv), 2),
                         "every_signal": len(every), "bps_per_trade": round(sum(bps) / len(bps), 2) if bps else None})
        if not curves:
            return
        curve = pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)
        r = backtest.summary(trades, curve)
        sh = round(sharpe(curve), 2)
        ok = sh > GATE["sharpe"] and r["max_dd_pct"] < GATE["max_dd_pct"] and r["trades"] >= GATE["min_trades"]
        print(f"\n-- spread x{mult}: ไม้ {r['trades']} · net {r['net']} · PF {r['profit_factor']} · "
              f"DD {r['max_dd_pct']} · Sharpe {sh} · ผ่านด่าน 1: {ok}")
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    portfolio("ดัชนี 3 ตัว (ตัวตัดสิน)", INDICES)
    portfolio("ค่าเงินและทอง (ดูประกอบ)", OTHERS)


if __name__ == "__main__":
    main()
