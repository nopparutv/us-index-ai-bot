"""กฎรายวัน (D1) 2 แบบ ล็อกเมื่อ 23 ธ.ค. 2026 ก่อนรันกับข้อมูลใด ๆ ดู RULES.md
Long only ค่าพารามิเตอร์เป็นค่ามาตรฐานที่เผยแพร่ ไม่ได้ปรับจากข้อมูลชุดนี้"""
import pandas as pd

from bot.indicators import atr, rsi
from bot.signals import Signal


def _signals(symbol, d1, entry: pd.Series, stop: pd.Series, reason: str) -> list[Signal]:
    return [Signal(t, symbol, "buy", float(stop.loc[t]), reason)
            for t in d1.index[entry.to_numpy()] if not pd.isna(stop.loc[t])]


def breakout(symbol: str, d1: pd.DataFrame) -> tuple[list[Signal], pd.Series]:
    """เข้า: ปิดสูงกว่า high สูงสุด 20 วันก่อนหน้า / ออก: ปิดต่ำกว่า low ต่ำสุด 10 วันก่อนหน้า / stop 2×ATR(20)"""
    entry = d1["close"] > d1["high"].rolling(20).max().shift()
    exit_ = d1["close"] < d1["low"].rolling(10).min().shift()
    return _signals(symbol, d1, entry, 2.0 * atr(d1, 20), "breakout20"), exit_


def meanrev(symbol: str, d1: pd.DataFrame) -> tuple[list[Signal], pd.Series]:
    """เข้า: ปิดเหนือ SMA200 และ RSI(2) < 10 / ออก: ปิดเหนือ SMA5 / stop 3×ATR(14)"""
    close = d1["close"]
    entry = (close > close.rolling(200).mean()) & (rsi(close, 2) < 10)
    exit_ = close > close.rolling(5).mean()
    return _signals(symbol, d1, entry, 3.0 * atr(d1, 14), "rsi2_meanrev"), exit_
