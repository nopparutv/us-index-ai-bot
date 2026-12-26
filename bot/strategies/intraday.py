"""Intraday: Opening range breakout ของตลาด New York
- Opening range = แท่ง M15 สองแท่งแรกหลัง 09:30 เวลา New York
- เข้าเมื่อแท่ง M15 ปิดเหนือ (ต่ำกว่า) กรอบ และตรงกับทิศ H1 (close > EMA50 H1 = ขาขึ้น)
- stop อีกฝั่งของกรอบ, เป้า 2R, ปิดทุกสถานะก่อน 15:45 New York
ข้อมูลต้องมี index เป็นเวลา UTC แบบ tz-aware"""
import pandas as pd

from bot.indicators import ema
from bot.signals import Signal

NY = "America/New_York"


def generate(symbol: str, m15: pd.DataFrame, h1: pd.DataFrame, rr: float = 2.0) -> list[Signal]:
    trend = h1["close"] > ema(h1["close"], 50)
    trend.index = h1.index + pd.Timedelta(hours=1)  # ติดป้ายด้วยเวลาปิด เพื่อใช้เฉพาะแท่งที่ปิดแล้ว
    local = m15.tz_convert(NY)
    out = []
    for day, g in local.groupby(local.index.date):
        session = g.between_time("09:30", "15:00")
        if len(session) < 3:
            continue
        rng = session.iloc[:2]
        hi, lo = rng["high"].max(), rng["low"].min()
        width = hi - lo
        if width <= 0:
            continue
        for t, row in session.iloc[2:].iterrows():
            up = trend.asof(t.tz_convert("UTC") + pd.Timedelta(minutes=15))  # ณ เวลาที่แท่ง M15 ปิด
            if pd.isna(up):
                break
            if up and row["close"] > hi:
                out.append(Signal(t.tz_convert("UTC"), symbol, "buy", row["close"] - lo, "orb_up", rr * (row["close"] - lo)))
                break
            if (not up) and row["close"] < lo:
                out.append(Signal(t.tz_convert("UTC"), symbol, "sell", hi - row["close"], "orb_down", rr * (hi - row["close"])))
                break
    return out


def exit_mask(m15: pd.DataFrame) -> pd.Series:
    """True เมื่อแท่งนั้นปิดตั้งแต่ 15:45 New York เป็นต้นไป หรืออยู่นอกเวลาทำการ
    (index = เวลาเปิดแท่ง ดังนั้นแท่ง 15:30 ปิดตอน 15:45 และ fill ที่ราคาเปิด 15:45)"""
    local = m15.index.tz_convert(NY)
    mins = local.hour * 60 + local.minute
    return pd.Series((mins >= 15 * 60 + 30) | (mins < 9 * 60 + 30), index=m15.index)
