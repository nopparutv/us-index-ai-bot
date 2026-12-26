"""ตรรกะบอท demo: กฎ noise เดิมบน US500 ทุนสมมติ 500 USD (ดู DEMO_BOT.md) ไม่รู้จัก MT5 โดยตรง
สถานะทั้งหมดอ่านจากโบรกเกอร์ทุกครั้ง (ไม้ที่เปิด, ประวัติไม้) จึงปิดเปิดบอทใหม่ได้โดยไม่จำผิด"""
from dataclasses import dataclass, replace

import pandas as pd

from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.strategies import session

SYMBOL, MAGIC = "US500", 500128
CAPITAL, MAX_LOTS = 500.0, 0.1
START = pd.Timestamp("2026-12-28", tz=session.NY).tz_convert("UTC")  # เจ้าของโปรเจกต์: รอทดสอบ 28
MAX_SPREAD = 0.6          # 1.5 เท่าของ 0.4 จุดที่ใช้ทดสอบ
MAX_LATE = pd.Timedelta(seconds=60)  # สัญญาณเก่ากว่านี้ไม่เข้า
FLAT_BEFORE = 1           # ปิดทุกไม้กี่นาทีก่อนตลาดปิด
BAR = pd.Timedelta(minutes=15)
# ปฏิทิน NYSE (nyse.com/trade/hours-calendars) เกินปีสุดท้ายแล้วบอทไม่เปิดไม้จนกว่าจะเพิ่มปีใหม่
CALENDAR_END = "2027-12-31"
HOLIDAYS = {"2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
            "2027-09-06", "2027-11-25", "2027-12-24"}
EARLY_CLOSE = {"2026-12-24": 13 * 60, "2027-11-26": 13 * 60}


@dataclass
class Position:
    side: str
    lots: float
    price: float
    stop: float
    time: pd.Timestamp


@dataclass
class Deal:
    time: pd.Timestamp
    profit: float
    reason: str
    entry_time: pd.Timestamp | None = None


def close_minute(day: str) -> int | None:
    """นาทีที่ตลาดปิด (New York) หรือ None ถ้าวันนั้นไม่เทรด"""
    if day > CALENDAR_END or day in HOLIDAYS or pd.Timestamp(day).day_of_week >= 5:
        return None
    return EARLY_CLOSE.get(day, session.CLOSE)


def account_state(deals: list[Deal], now: pd.Timestamp, capital: float, start: pd.Timestamp) -> dict:
    """ทุนสมมติจากไม้ของบอทเท่านั้น ไม่ใช้ยอดเงินในบัญชี demo · ขอบวัน/สัปดาห์เป็น UTC เหมือน backtest"""
    day = now.normalize()
    week = day - pd.Timedelta(days=day.day_of_week)
    equity = peak = day_start = week_start = capital
    for d in sorted((d for d in deals if d.time >= start), key=lambda d: d.time):
        equity += d.profit
        peak = max(peak, equity)
        if d.time < day:
            day_start = equity
        if d.time < week:
            week_start = equity
    return {"equity": equity, "peak_equity": peak, "day_start_equity": day_start, "week_start_equity": week_start}


class PaperBroker:
    """ไม้สมมติในหน่วยความจำ ใช้กับโหมดไม่ส่งคำสั่งและการทดสอบ"""

    def __init__(self, bars_fn, tick_fn, contract_size: float):
        self.bars, self.tick_fn, self.contract_size = bars_fn, tick_fn, contract_size
        self.spec = SymbolSpec(contract_size, 0.1, 0.1, 500.0)
        self._pos, self._deals, self.foreign = None, [], False

    def tick(self):
        return self.tick_fn()

    def position(self):
        return self._pos

    def has_foreign_position(self):
        return self.foreign

    def deals(self):
        return self._deals

    def entered_since(self, t) -> bool:
        times = [d.entry_time for d in self._deals if d.entry_time is not None]
        return any(x >= t for x in times + ([self._pos.time] if self._pos else []))

    def open(self, side, lots, stop, now):
        bid, ask = self.tick()
        self._pos = Position(side, lots, ask if side == "buy" else bid, stop, now)
        return self._pos.price

    def close(self, reason, now, price=None):
        p, (bid, ask) = self._pos, self.tick()
        price = price if price is not None else (bid if p.side == "buy" else ask)
        pnl = (price - p.price) * (1 if p.side == "buy" else -1) * p.lots * self.contract_size
        self._deals.append(Deal(now, pnl, reason, p.time))
        self._pos = None
        return price

    def poll(self, now):
        """stop ของไม้สมมติ (บน MT5 จริง เซิร์ฟเวอร์เป็นคนทำ)"""
        p = self._pos
        if p and p.stop > 0:
            bid, ask = self.tick()
            if (bid <= p.stop) if p.side == "buy" else (ask >= p.stop):
                self.close("stop", now)


class Engine:
    def __init__(self, broker, rule=None, log=print, start=START, capital=CAPITAL, close_minute=close_minute):
        self.b, self.log, self.start, self.capital = broker, log, start, capital
        self.rule = rule or (lambda bars: session.noise(SYMBOL, bars))
        self.close_minute = close_minute
        self.rm = RiskManager(RiskLimits())
        self.done_bar = self.stale_bar = None

    def step(self, now: pd.Timestamp) -> None:
        now = now.tz_convert("UTC")
        self.b.poll(now)
        ny = now.tz_convert(session.NY)
        day, minute = ny.strftime("%Y-%m-%d"), ny.hour * 60 + ny.minute
        end = self.close_minute(day)
        in_hours = end is not None and session.OPEN <= minute < end - FLAT_BEFORE
        pos = self.b.position()
        if pos and pos.stop <= 0:
            pos = self._close("no_stop", now)
        if pos and (not in_hours or pos.time.tz_convert(session.NY).date() != ny.date()):
            pos = self._close("eod", now)
        if not in_hours:
            return

        bar = now.floor("15min")  # แท่งที่เพิ่งปิดคือ bar - 15 นาที
        if bar == self.done_bar:
            return
        bars = self.b.bars()
        if bars.empty or bars.index[-1] != bar - BAR:
            if now - bar > MAX_LATE and self.stale_bar != bar:
                self.stale_bar = bar
                self.log("stale", expected=bar - BAR, last=None if bars.empty else bars.index[-1], holding=bool(pos))
            return
        signals, exits = self.rule(bars)
        if pos:
            since = exits[pos.side][exits.index >= pos.time.floor("15min")]
            if since.any():
                pos = self._close("rule", now)  # ถ้าปิดไม่สำเร็จจะ raise แล้วลองใหม่รอบหน้า
        self.done_bar = bar  # ตั้งก่อนส่งคำสั่งเข้า: ลองแท่งละครั้งเดียว
        signal = next((s for s in signals if s.time == bars.index[-1]), None)
        if signal and not pos:
            self._enter(signal, bar, now)

    def _close(self, reason, now):
        price = self.b.close(reason, now)
        self.log("close", why=reason, price=price)

    def _enter(self, s, bar, now) -> None:
        skip = lambda why, **k: self.log("skip", why=why, side=s.side, stop_distance=round(s.stop_distance, 2), **k)
        if now < self.start:
            return skip("before_start")
        if now - bar > MAX_LATE:
            return skip("late")
        if self.b.has_foreign_position():
            return skip("other_position")
        if self.b.entered_since(bar):
            return skip("already_traded")
        bid, ask = self.b.tick()
        if ask - bid > MAX_SPREAD + 1e-6:
            return skip("spread", spread=round(ask - bid, 2))
        state = account_state(self.b.deals(), now, self.capital, self.start)
        ok, why = self.rm.can_open(**state, open_positions=0)
        if not ok:
            return skip(why, equity=round(state["equity"], 2))
        price, sgn = (ask, 1) if s.side == "buy" else (bid, -1)
        spec = replace(self.b.spec, volume_max=min(self.b.spec.volume_max, MAX_LOTS))
        lots = self.rm.position_size(state["equity"], s.stop_distance, spec, price=price)
        if lots <= 0:
            return skip("lot_too_small", equity=round(state["equity"], 2))
        try:
            fill = self.b.open(s.side, lots, price - sgn * s.stop_distance, now)
        except Exception as e:  # ไม่รู้ผลคำสั่ง: ไม่ส่งซ้ำ รอบหน้าจะเห็นเองว่ามีไม้หรือไม่
            return self.log("error", at="open", error=repr(e))
        self.log("open", side=s.side, lots=lots, quote=price, fill=fill, slippage=round(sgn * (fill - price), 2),
                 stop=round(price - sgn * s.stop_distance, 1), spread=round(ask - bid, 2),
                 equity=round(state["equity"], 2))
