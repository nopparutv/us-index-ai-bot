"""กฎหลายกรอบเวลา (M15/H1/H4/D1) ตัดสินใจทุกแท่งของ base รายละเอียดล็อกใน RULES.md
แท่งใหญ่ที่ยังไม่ปิด: ต่อค่าจากแท่งที่ปิดแล้วด้วยราคาปิดของแท่ง base ปัจจุบัน จึงไม่เห็นอนาคต"""
import numpy as np
import pandas as pd

from bot.signals import Signal
from bot.strategies import session

FAST, SLOW, LONG, RSI_N, RSI_HIGH, RSI_LOW = 9, 21, 200, 14, 70, 30
MACD_FAST, MACD_SLOW, MACD_SIGNAL, PIVOT, SWING_FALLBACK = 12, 26, 9, 2, 20
TRENDS = ["1h", "4h", "1D"]


def _server(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """เวลา server แบบ ny7 (ไม่มี timezone) ใช้แบ่งแท่งเหมือนใน MT5"""
    return index.tz_convert(session.NY).tz_localize(None) + pd.Timedelta(hours=7)


def _bars(src: pd.DataFrame, freq: str) -> pd.DataFrame:
    key = _server(src.index).floor(freq)
    return src.groupby(key).agg({"high": "max", "low": "min", "close": "last"})


def _closed(keys: pd.DatetimeIndex, at: pd.DatetimeIndex) -> np.ndarray:
    """ตำแหน่งของแท่งใหญ่ที่ปิดล่าสุดก่อนแท่งที่กำลังก่อตัว (-1 = ยังไม่มี)"""
    return keys.searchsorted(at, side="left") - 1


def _take(s: pd.Series, pos: np.ndarray, warmup: int = 1) -> np.ndarray:
    v = s.to_numpy(dtype=float)[np.clip(pos, 0, None)]
    return np.where(pos >= warmup - 1, v, np.nan)


def _ema_now(closes: pd.Series, n: int, pos: np.ndarray, price: np.ndarray) -> np.ndarray:
    a = 2 / (n + 1)
    return a * price + (1 - a) * _take(closes.ewm(span=n, adjust=False).mean(), pos, n)


def mtf(symbol: str, base: pd.DataFrame, src: pd.DataFrame, min_dist: float,
        open_: int = session.OPEN, close: int = session.CLOSE) -> tuple[list[Signal], pd.DataFrame]:
    """base = แท่งที่ใช้ตัดสินใจ (M1 หรือ M15), src = แท่ง M15 ย้อนยาวสำหรับสร้างกรอบใหญ่"""
    now = _server(base.index)
    price = base["close"].to_numpy(dtype=float)

    up, down = np.ones(len(base), bool), np.ones(len(base), bool)
    for freq in TRENDS:
        big = _bars(src, freq)
        pos = _closed(big.index, now.floor(freq))
        fast, slow = _ema_now(big["close"], FAST, pos, price), _ema_now(big["close"], SLOW, pos, price)
        up &= fast > slow
        down &= fast < slow

    m = _bars(src, "15min")
    bucket = now.floor("15min")
    pos = _closed(m.index, bucket)
    c = m["close"]
    fast, slow = _ema_now(c, FAST, pos, price), _ema_now(c, SLOW, pos, price)
    trend = _ema_now(c, LONG, pos, price)

    a = 1 / RSI_N
    diff = c.diff()
    avg_up = diff.clip(lower=0).ewm(alpha=a, adjust=False).mean()
    avg_dn = (-diff.clip(upper=0)).ewm(alpha=a, adjust=False).mean()
    step = price - _take(c, pos)
    u = a * np.clip(step, 0, None) + (1 - a) * _take(avg_up, pos, RSI_N)
    d = a * np.clip(-step, 0, None) + (1 - a) * _take(avg_dn, pos, RSI_N)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = np.where(d > 0, 100 - 100 / (1 + u / d), 100.0)

    line_closed = c.ewm(span=MACD_FAST, adjust=False).mean() - c.ewm(span=MACD_SLOW, adjust=False).mean()
    line = _ema_now(c, MACD_FAST, pos, price) - _ema_now(c, MACD_SLOW, pos, price)
    a9 = 2 / (MACD_SIGNAL + 1)
    hist = line - (a9 * line + (1 - a9) * _take(line_closed.ewm(span=MACD_SIGNAL, adjust=False).mean(), pos,
                                                 MACD_SLOW + MACD_SIGNAL))
    before = np.concatenate([[np.nan], hist[:-1]])

    is_low, is_high = pd.Series(True, index=m.index), pd.Series(True, index=m.index)
    for k in range(1, PIVOT + 1):
        is_low &= (m["low"] < m["low"].shift(k)) & (m["low"] <= m["low"].shift(-k))
        is_high &= (m["high"] > m["high"].shift(k)) & (m["high"] >= m["high"].shift(-k))
    swing_low = _take(m["low"].where(is_low).shift(PIVOT).ffill(), pos)
    swing_high = _take(m["high"].where(is_high).shift(PIVOT).ffill(), pos)
    recent_low = _take(m["low"].rolling(SWING_FALLBACK).min(), pos)
    recent_high = _take(m["high"].rolling(SWING_FALLBACK).max(), pos)

    local = base.index.tz_convert(session.NY)
    mins = np.asarray(local.hour * 60 + local.minute)
    open_hours = (mins >= open_) & (mins < close) & np.asarray(local.dayofweek < 5)
    buy = open_hours & up & (hist > 0) & (before <= 0) & (fast > slow) & (rsi < RSI_HIGH) & (price > trend)
    sell = open_hours & down & (hist < 0) & (before >= 0) & (fast < slow) & (rsi > RSI_LOW) & (price < trend)

    signals, used = [], set()
    for i in np.flatnonzero(buy | sell):
        side = "buy" if buy[i] else "sell"
        if (bucket[i], side) in used:
            continue
        used.add((bucket[i], side))
        if side == "buy":
            ref = swing_low[i] if swing_low[i] < price[i] else recent_low[i]
            dist = price[i] - ref
        else:
            ref = swing_high[i] if swing_high[i] > price[i] else recent_high[i]
            dist = ref - price[i]
        if np.isnan(dist):
            continue
        signals.append(Signal(base.index[i], symbol, side, float(max(dist, min_dist)), "mtf"))

    out = session._outside(base, open_=open_, close=close).to_numpy()
    exits = pd.DataFrame({"buy": out | (hist < 0) | (price < trend), "sell": out | (hist > 0) | (price > trend)},
                         index=base.index)
    return signals, exits
