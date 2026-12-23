"""ทดสอบกฎ noise เดิมกับข้อมูลที่กฎยังไม่เคยเห็น เกณฑ์ล็อกใน RULES.md ก่อนดูผล ไม่เปิด HOLDOUT ไม่ส่งคำสั่ง
    python -m scripts.noise_extra"""
import pandas as pd

from bot import backtest
from bot.data import load_bars, load_spec, trim_sparse
from bot.risk import RiskLimits, RiskManager
from bot.strategies import session
from scripts.run_backtest import GATE, sharpe

HOLDOUT_START = pd.Timestamp("2025-09-16", tz="UTC")  # ไม่มีผลใดใช้ข้อมูลตั้งแต่วันนี้
OLD_END = pd.Timestamp("2022-10-01", tz="UTC")        # ก่อนช่วง M15 ที่เคยทดสอบ
INDICES = ["US500", "US30", "NAS100"]
NEW = ["XAUUSD", "GER40", "EURUSD", "GBPUSD", "USDJPY"]
DAX = {"tz": "Europe/Berlin", "open_": 9 * 60, "close": 17 * 60 + 30}
# spread ขั้นต่ำเป็นหน่วยราคา (เผื่อค่าคอมมิชชันของบัญชีแบบ raw)
FLOOR = {"XAUUSD": 0.20, "GER40": 1.0, "EURUSD": 0.0001, "GBPUSD": 0.0001, "USDJPY": 0.01,
         "US500": 0.4, "US30": 2.0, "NAS100": 1.0}


def run_one(sym: str, tf: str, start, end, equity: float, mult: float):
    spec, extra = load_spec(sym)
    bars = trim_sparse(load_bars(sym, tf))
    bars = bars[bars.index < end]  # ตัดก่อนคำนวณ จึงไม่มีข้อมูลหลังช่วงเข้าไปเกี่ยวข้อง
    spread = FLOOR[sym]
    if sym in NEW and "spread" in bars:
        spread = max(spread, float(bars["spread"].median()) * extra.get("point", 0))
    signals, exits = session.noise(sym, bars, **(DAX if sym == "GER40" else {}))
    if start is not None:
        keep = bars.index >= start
        bars, exits = bars[keep], exits[keep]
        signals = [s for s in signals if s.time >= start]
    swap = {k: extra[k] for k in ("swap_long_pct", "swap_short_pct") if k in extra}
    swap.update({k.replace("_price", ""): extra[k] for k in ("swap_long_price", "swap_short_price") if k in extra})
    trades, curve = backtest.run(bars, signals, spec, RiskManager(RiskLimits()), equity, spread * mult, exits, **swap)
    return trades, curve, bars, spread


def portfolio(name: str, symbols: list[str], tf: str, end) -> None:
    print(f"\n=== {name} (แท่ง {tf}, ทุน 100,000 แบ่งเท่ากัน) ===")
    missing = []
    for s in list(symbols):
        try:
            load_spec(s), load_bars(s, tf)
        except FileNotFoundError:
            missing.append(s)
    symbols = [s for s in symbols if s not in missing]
    if missing:
        print(f"ไม่มีข้อมูล: {missing}")
    for mult in (1.0, 1.5):
        trades, curves, rows = [], [], []
        for s in symbols:
            tr, cv, bars, spread = run_one(s, tf, None, end, 100000.0 / len(symbols), mult)
            trades += tr
            curves.append(cv.resample("1D").last().ffill())
            rows.append({"sym": s, "from": bars.index[0].date(), "to": bars.index[-1].date(), "trades": len(tr),
                         "net": round(sum(t.pnl for t in tr), 2), "sharpe": round(sharpe(cv), 2),
                         "spread": round(spread * mult, 5),
                         "last_trade": tr[-1].entry_time.date() if tr else None})
        curve = pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)
        r = backtest.summary(trades, curve)
        sh = round(sharpe(curve), 2)
        ok = sh > GATE["sharpe"] and r["max_dd_pct"] < GATE["max_dd_pct"] and r["trades"] >= GATE["min_trades"]
        print(f"\n-- spread x{mult}: ไม้ {r['trades']} · net {r['net']} · PF {r['profit_factor']} · "
              f"DD {r['max_dd_pct']} · Sharpe {sh} (เฉพาะวันธรรมดา {sharpe(curve[curve.index.dayofweek < 5]):.2f}) · "
              f"ผ่านด่าน 1: {ok}")
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    portfolio("ก) ตลาดใหม่ 5 ตัว (ตัวตัดสินข้อ 1)", NEW, "M15", HOLDOUT_START)
    portfolio("ข) รวม 8 ตัว (ดูผลของการกระจาย)", INDICES + NEW, "M15", HOLDOUT_START)
    portfolio("ค) ดัชนี 3 ตัว ช่วงก่อน ต.ค. 2022 (ตัวตัดสินข้อ 2)", INDICES, "M30", OLD_END)


if __name__ == "__main__":
    main()
