"""Swing: D1 regime (close > EMA200) + H4 entry (EMA20 ตัดขึ้น EMA50 หรือ RSI(2) < 10)
Long only ในเวอร์ชันแรก ออกเมื่อ H4 ปิดต่ำกว่า EMA50 หรือ regime OFF"""
import pandas as pd

from bot.indicators import atr, ema, rsi
from bot.signals import Signal


def regime_on(d1: pd.DataFrame) -> pd.Series:
    return d1["close"] > ema(d1["close"], 200)


def _closed_regime(d1: pd.DataFrame, idx: pd.DatetimeIndex):
    """regime ของวันที่ปิดแล้วก่อนหน้า (ไม่มองอนาคต) เป็น numpy bool"""
    reg = regime_on(d1).shift(1).astype("boolean").fillna(False).astype(bool)
    return reg.reindex(idx.normalize()).fillna(False).astype(bool).to_numpy()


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
