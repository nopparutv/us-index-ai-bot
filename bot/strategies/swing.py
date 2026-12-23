"""Swing: D1 regime (close > EMA200) + H4 entry (EMA20 ตัดขึ้น EMA50 หรือ RSI(2) < 10)
Long only ในเวอร์ชันแรก ออกเมื่อ H4 ปิดต่ำกว่า EMA50 หรือ regime OFF"""
import pandas as pd

from bot.indicators import atr, ema, rsi
from bot.signals import Signal


def regime_on(d1: pd.DataFrame) -> pd.Series:
    return d1["close"] > ema(d1["close"], 200)


def _closed_regime(d1: pd.DataFrame, idx: pd.DatetimeIndex):
    """regime ของแท่ง D1 ที่ปิดแล้ว ณ เวลาเปิดของแต่ละแท่ง (ไม่มองอนาคต) เป็น numpy bool
    ใช้ได้ทั้ง D1 ที่เริ่ม 00:00 UTC และ D1 ของโบรกเกอร์ที่เริ่ม 21:00/22:00 UTC"""
    reg = regime_on(d1).astype(float)
    reg.index = d1.index + pd.Timedelta(days=1)  # เวลาที่แท่งนั้นปิด
    return reg.reindex(idx, method="ffill").fillna(0.0).astype(bool).to_numpy()


def generate(symbol: str, h4: pd.DataFrame, d1: pd.DataFrame, atr_mult: float = 2.0) -> list[Signal]:
    reg_h4 = _closed_regime(d1, h4.index)
    e20, e50 = ema(h4["close"], 20), ema(h4["close"], 50)
    r2, a = rsi(h4["close"], 2), atr(h4, 14)
    cross = (e20 > e50) & (e20.shift() <= e50.shift())
    pullback = (r2 < 10) & (h4["close"] > e50)
    out = []
    for i, t in enumerate(h4.index):
        if not reg_h4[i] or pd.isna(a.iloc[i]):
            continue
        if cross.iloc[i] or pullback.iloc[i]:
            out.append(Signal(t, symbol, "buy", atr_mult * float(a.iloc[i]),
                              "ema_cross" if cross.iloc[i] else "rsi2_pullback"))
    return out


def exit_mask(h4: pd.DataFrame, d1: pd.DataFrame) -> pd.Series:
    reg = pd.Series(_closed_regime(d1, h4.index), index=h4.index)
    return (h4["close"] < ema(h4["close"], 50)) | ~reg
