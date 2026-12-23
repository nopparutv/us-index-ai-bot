"""Backtest แบบง่ายและเข้มงวด
- ตัดสินใจตอนแท่งปิด, เข้าที่ราคาเปิดแท่งถัดไป บวก/ลบ spread ครึ่งหนึ่ง
- stop / take profit ตรวจจาก high/low ของแท่ง ถ้าโดนทั้งคู่ในแท่งเดียวกัน ถือว่าโดน stop ก่อน
- ถ้าราคาเปิดกระโดดข้าม stop จะ fill ที่ราคาเปิด (แย่กว่า stop)
- คิด swap ต่อคืนที่ถือข้ามวัน (นับตามวันปฏิทิน จึงรวมสุดสัปดาห์)
- equity curve คิดกำไรขาดทุนที่ยังไม่ปิดด้วย (mark-to-market)
- ถือได้ทีละ 1 สถานะต่อ symbol
- exit_mask เป็น Series หรือ DataFrame คอลัมน์ buy/sell (เงื่อนไขออกแยกตามฝั่ง)"""
from dataclasses import dataclass

import pandas as pd

from bot.nyse import server_day
from bot.risk import RiskManager, SymbolSpec
from bot.signals import Signal


@dataclass
class Trade:
    symbol: str
    side: str
    entry_time: object
    entry: float
    stop: float
    tp: float | None
    lots: float
    exit_time: object = None
    exit: float | None = None
    pnl: float = 0.0
    reason: str = ""
    swap: float = 0.0


def run(bars: pd.DataFrame, signals: list[Signal], spec: SymbolSpec, risk: RiskManager,
        initial_equity: float, spread: float, exit_mask: pd.Series | None = None,
        swap_long: float = 0.0, swap_short: float = 0.0,
        skipped: list | None = None,
        swap_long_pct: float = 0.0, swap_short_pct: float = 0.0,
        server_nights: bool = False) -> tuple[list[Trade], pd.Series]:
    """swap_long / swap_short = ต้นทุนต่อคืนเป็นหน่วยราคา (บวก = เสียเงิน)
    swap_*_pct = ต้นทุนเป็น % ต่อปีของราคาเข้า (MT5 swap mode 5/6, ปีละ 360 วัน)
    server_nights = นับคืนตามวันของเซิร์ฟเวอร์ (เปลี่ยนวันที่ 17:00 New York) แทนวัน UTC"""
    sig_at = {s.time: s for s in signals}
    equity, peak = initial_equity, initial_equity
    day_start = week_start = initial_equity
    cur_day = cur_week = None
    pos: Trade | None = None
    pending: Signal | None = None
    trades, curve = [], []
    idx = bars.index
    for i, t in enumerate(idx):
        row = bars.iloc[i]
        d = pd.Timestamp(t).date()
        if d != cur_day:
            cur_day, day_start = d, equity
        wk = pd.Timestamp(t).isocalendar()[:2]
        if wk != cur_week:
            cur_week, week_start = wk, equity
        # 1) เปิดสถานะจากสัญญาณของแท่งก่อนหน้า
        if pending is not None and pos is None:
            ok, _ = risk.can_open(equity=equity, peak_equity=peak, day_start_equity=day_start,
                                  week_start_equity=week_start, open_positions=0)
            lots = risk.position_size(equity, pending.stop_distance, spec, pending.meta.get("ai_scale", 1.0),
                                      price=float(row["open"]))
            if lots <= 0 and skipped is not None:
                skipped.append(pending)
            if ok and lots > 0:
                sgn = 1 if pending.side == "buy" else -1
                entry = row["open"] + sgn * spread / 2
                tp = entry + sgn * pending.take_profit_distance if pending.take_profit_distance else None
                pos = Trade(pending.symbol, pending.side, t, entry, entry - sgn * pending.stop_distance, tp, lots)
        pending = None
        # 2) ตรวจ stop / tp ในแท่งนี้
        if pos is not None:
            sgn = 1 if pos.side == "buy" else -1
            hit_stop = row["low"] <= pos.stop if sgn > 0 else row["high"] >= pos.stop
            hit_tp = pos.tp is not None and (row["high"] >= pos.tp if sgn > 0 else row["low"] <= pos.tp)
            px, why = None, ""
            if hit_stop:
                px, why = (min(pos.stop, row["open"]) if sgn > 0 else max(pos.stop, row["open"])), "stop"
            elif hit_tp:
                px, why = pos.tp, "tp"
            elif exit_mask is not None and i + 1 < len(idx) and bool(
                    exit_mask[pos.side].iloc[i] if isinstance(exit_mask, pd.DataFrame) else exit_mask.iloc[i]):
                px, why = bars["open"].iloc[i + 1], "rule"
            if px is not None:
                exit_px = px - sgn * spread / 2
                pos.exit_time, pos.exit, pos.reason = t, exit_px, why
                exit_t = idx[i + 1] if why == "rule" else t
                if server_nights:
                    d0, d1 = server_day(pd.DatetimeIndex([pos.entry_time, exit_t]))
                    nights = (d1 - d0).days
                else:
                    nights = (pd.Timestamp(exit_t).date() - pd.Timestamp(pos.entry_time).date()).days
                per_night = (swap_long + pos.entry * swap_long_pct / 36000) if sgn > 0 else (
                    swap_short + pos.entry * swap_short_pct / 36000)
                swap = nights * per_night
                pos.swap = swap * pos.lots * spec.contract_size
                pos.pnl = (sgn * (exit_px - pos.entry) - swap) * pos.lots * spec.contract_size
                equity += pos.pnl
                trades.append(pos)
                pos = None
        marked = equity
        if pos is not None:
            sgn = 1 if pos.side == "buy" else -1
            marked += sgn * (row["close"] - pos.entry) * pos.lots * spec.contract_size
        peak = max(peak, marked)
        curve.append(marked)
        # 3) สัญญาณที่แท่งนี้ปิด -> เข้าแท่งถัดไป
        if t in sig_at and pos is None:
            pending = sig_at[t]
    return trades, pd.Series(curve, index=idx, name="equity")


def summary(trades: list[Trade], curve: pd.Series) -> dict:
    pnl = pd.Series([t.pnl for t in trades], dtype=float)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    dd = ((curve.cummax() - curve) / curve.cummax()).max() * 100 if len(curve) else 0.0
    return {
        "trades": len(trades),
        "net": round(float(pnl.sum()), 2),
        "win_rate": round(float((pnl > 0).mean() * 100), 1) if len(pnl) else 0.0,
        "profit_factor": round(float(wins / losses), 3) if losses > 0 else None,
        "max_dd_pct": round(float(dd), 2),
        "final_equity": round(float(curve.iloc[-1]), 2) if len(curve) else None,
    }
