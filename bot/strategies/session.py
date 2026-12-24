"""กฎระหว่างวัน 2 แบบจากงานวิจัยที่เผยแพร่ ล็อกใน RULES.md รอบ 3 ก่อนรันกับข้อมูลใด ๆ
ใช้แท่ง M15 (index = เวลาเปิดแท่ง, UTC) เวลาในกฎเป็นเวลา New York ของตอนแท่งปิด"""
import pandas as pd

from bot.indicators import atr
from bot.signals import Signal

NY = "America/New_York"
OPEN, CLOSE = 9 * 60 + 30, 16 * 60


def _bar_minutes(bars: pd.DataFrame) -> int:
    return int(bars.index.to_series().diff().mode()[0].total_seconds() // 60)


def _session(bars: pd.DataFrame, tz: str = NY, open_: int = OPEN, close: int = CLOSE) -> pd.DataFrame:
    """เฉพาะแท่งในเวลาทำการ พร้อมวัน (day) นาทีตอนเปิด (start) และปิดแท่ง (end) ตามเวลาของตลาด"""
    local = bars.index.tz_convert(tz)
    mins = local.hour * 60 + local.minute
    s = bars.assign(day=local.date, start=mins, end=mins + _bar_minutes(bars))
    return s[(mins >= open_) & (mins < close) & (local.dayofweek < 5)]


def _day_levels(s: pd.DataFrame, open_: int = OPEN, close: int = CLOSE) -> tuple[pd.Series, pd.Series]:
    """ราคาเปิดตลาดของแต่ละวัน และราคาปิดตลาดของวันก่อนหน้า"""
    opens = s[s["start"] == open_].groupby("day")["open"].first()
    closes = s[s["end"] == close].groupby("day")["close"].last()
    days = pd.Index(sorted(s["day"].unique()))
    return opens.reindex(days), closes.reindex(days).ffill().shift()


def _outside(bars: pd.DataFrame, tz: str = NY, open_: int = OPEN, close: int = CLOSE) -> pd.Series:
    """True เมื่อแท่งปิดตั้งแต่เวลาปิดตลาด หรืออยู่นอกเวลาทำการ (fill ที่ราคาเปิดแท่งถัดไป)"""
    local = bars.index.tz_convert(tz)
    mins = local.hour * 60 + local.minute
    return pd.Series((mins < open_) | (mins + _bar_minutes(bars) >= close), index=bars.index)


def noise(symbol: str, m15: pd.DataFrame, lookback: int = 14, tz: str = NY, open_: int = OPEN,
          close: int = CLOSE, step: int = 30) -> tuple[list[Signal], pd.DataFrame]:
    """Noise-area momentum (Zarattini, Aziz, Barbon 2024)
    sigma = ค่าเฉลี่ย |close/open วัน - 1| ณ เวลาเดียวกันของ 14 วันก่อนหน้า
    เข้าเมื่อปิดนอกกรอบ ออกเมื่อปิดกลับเข้าใน max(กรอบบน, VWAP) / min(กรอบล่าง, VWAP)
    ตรวจเฉพาะนาที :00 และ :30, stop แข็งที่กรอบฝั่งตรงข้ามตอนเข้า"""
    s = _session(m15, tz, open_, close)
    opens, prev = _day_levels(s, open_, close)
    day_open, prev_close = s["day"].map(opens), s["day"].map(prev)
    move = (s["close"] / day_open - 1).abs()
    table = pd.DataFrame({"day": s["day"], "end": s["end"], "move": move}).pivot_table(
        index="day", columns="end", values="move")
    # นับ 14 วันก่อนหน้าที่มีแท่งเวลานั้นจริง (วันตลาดปิดเร็วไม่มีแท่งบ่าย)
    sigma_t = table.apply(lambda c: c.dropna().rolling(lookback).mean().shift().reindex(c.index))
    sigma = pd.Series([sigma_t.at[d, e] if e in sigma_t.columns and d in sigma_t.index else float("nan")
                       for d, e in zip(s["day"], s["end"])], index=s.index)
    ub = pd.concat([day_open, prev_close], axis=1).max(axis=1, skipna=False) * (1 + sigma)
    lb = pd.concat([day_open, prev_close], axis=1).min(axis=1, skipna=False) * (1 - sigma)
    vol = s["tick_volume"].clip(lower=1)
    typical = (s["high"] + s["low"] + s["close"]) / 3
    vwap = (typical * vol).groupby(s["day"]).cumsum() / vol.groupby(s["day"]).cumsum()

    check = s["end"].isin(range(open_ + 30, close, step)) & ub.notna()
    long_in = check & (s["close"] > ub)
    short_in = check & (s["close"] < lb)
    signals = []
    for t in s.index[(long_in | short_in).to_numpy()]:
        side = "buy" if long_in[t] else "sell"
        dist = s["close"][t] - lb[t] if side == "buy" else ub[t] - s["close"][t]
        signals.append(Signal(t, symbol, side, float(dist), "noise_break"))

    out = _outside(m15, tz, open_, close)
    exits = pd.DataFrame({"buy": out, "sell": out})
    stop_long = pd.concat([ub, vwap], axis=1).max(axis=1)
    stop_short = pd.concat([lb, vwap], axis=1).min(axis=1)
    exits.loc[s.index, "buy"] |= check & (s["close"] < stop_long)
    exits.loc[s.index, "sell"] |= check & (s["close"] > stop_short)
    return signals, exits


def lasthalf(symbol: str, m15: pd.DataFrame) -> tuple[list[Signal], pd.Series]:
    """Intraday momentum (Gao, Han, Li, Zhou 2018): ผลตอบแทนจากปิดเมื่อวานถึง 10:00
    บอกทิศของ 15:30-16:00 เข้า 15:30 ออก 16:00 stop 2×ATR(14) ของ M15"""
    s = _session(m15)
    _, prev = _day_levels(s)
    first = s[s["end"] == 10 * 60].groupby("day")["close"].last()
    ret = first / prev.reindex(first.index) - 1
    a = atr(m15, 14)
    signals = []
    for t, row in s[s["end"] == 15 * 60 + 30].iterrows():
        r = ret.get(row["day"])
        if r is None or pd.isna(r) or r == 0 or pd.isna(a[t]):
            continue
        signals.append(Signal(t, symbol, "buy" if r > 0 else "sell", 2.0 * float(a[t]), "first_half_hour"))
    return signals, _outside(m15)
