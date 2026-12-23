"""กฎ 2 แบบที่ออกแบบให้เสียต้นทุนน้อย ล็อกใน RULES.md รอบ 4 ก่อนรันกับข้อมูลใด ๆ Long only"""
import pandas as pd

from bot.indicators import atr
from bot.nyse import early_closes, server_day, trading_days
from bot.signals import Signal

NY = "America/New_York"


def dipday(symbol: str, h1: pd.DataFrame, d1: pd.DataFrame) -> tuple[list[Signal], pd.Series]:
    """หลังวันทำการที่ดัชนีปิดลบ (16:00 ถึง 16:00) ซื้อ 19:00 NY ขาย 16:00 NY วันทำการถัดไป
    เปิดหลัง 17:00 และปิดก่อน 17:00 จึงไม่เสีย swap / stop 2×ATR(14) ของ D1 ที่ปิดแล้ว"""
    local = h1.index.tz_convert(NY)
    date = pd.DatetimeIndex(local.tz_localize(None).normalize())
    days = trading_days(date[0], date[-1] + pd.Timedelta(days=7))
    half = set(early_closes(days))
    rth = (local.hour >= 9) & (local.hour < 16) & date.isin(days)
    close = h1["close"][rth].groupby(date[rth]).last().reindex(days)
    ret = close / close.shift() - 1
    a = atr(d1, 14)
    a.index = server_day(d1.index)  # แท่งของวัน D ปิดเวลา 17:00 NY ของวัน D
    signals = []
    for t, day in zip(h1.index[local.hour == 18], date[local.hour == 18]):
        nxt = day + pd.Timedelta(days=1)
        k = days.searchsorted(nxt)
        if k == 0 or k >= len(days) or days[k] != nxt or nxt in half:
            continue  # พรุ่งนี้ตลาดหยุดหรือปิดเร็ว
        r = ret.iloc[k - 1]
        known = a[a.index <= day]  # แท่ง D1 ที่ปิดแล้วเท่านั้น
        if pd.isna(r) or r >= 0 or known.empty or pd.isna(known.iloc[-1]):
            continue
        signals.append(Signal(t, symbol, "buy", 2.0 * float(known.iloc[-1]), "dipday"))
    return signals, pd.Series((local.hour >= 15) & (local.hour < 18), index=h1.index)


def turnmonth(symbol: str, d1: pd.DataFrame) -> tuple[list[Signal], pd.Series]:
    """ถือวันทำการสุดท้ายของเดือนถึงวันทำการที่ 3 ของเดือนถัดไป (McConnell, Xu 2008)
    เข้าที่ราคาเปิดของวันทำการสุดท้าย ออกหลังวันทำการที่ 3 ปิด / stop 2×ATR(14)"""
    day = server_day(d1.index)
    days = trading_days(day[0] - pd.Timedelta(days=40), day[-1] + pd.Timedelta(days=40))
    month = pd.Series(days, index=days.to_period("M"))
    a = atr(d1, 14)
    entry = pd.Series(False, index=d1.index)
    exit_ = pd.Series(True, index=d1.index)
    for m in month.index.unique()[:-1]:
        last, prev = month[m].iloc[-1], month[m].iloc[-2]
        nxt = month[m + 1]
        if len(nxt) < 3:
            continue
        entry |= day == prev
        exit_ &= ~((day >= last) & (day < nxt.iloc[2]))
    return [Signal(t, symbol, "buy", 2.0 * float(a[t]), "turnmonth")
            for t in d1.index[entry.to_numpy()] if not pd.isna(a[t])], exit_


def monthly_trend(d1: pd.DataFrame, cost: float = 0.0005) -> pd.DataFrame:
    """เส้นเทียบ ETF (ไม่ใช่ CFD): สิ้นเดือนปิดเหนือค่าเฉลี่ย 10 เดือน ให้ถือเดือนถัดไป ไม่เช่นนั้นถือเงินสด 0%
    คืนผลตอบแทนรายวันของ trend และ hold ไม่รวมปันผล หักต้นทุน cost ทุกครั้งที่สลับ"""
    close = d1["close"].copy()
    close.index = server_day(d1.index)
    month = close.index.to_period("M")
    ends = close.groupby(month).last()
    sma = ends.rolling(10).mean()
    pos = (ends > sma).astype(float).where(sma.notna()).shift()
    held = pd.Series(pos.reindex(month).to_numpy(), index=close.index)
    ret = close.pct_change()
    out = pd.DataFrame({"hold": ret, "trend": held * ret, "pos": held}).dropna()
    out["trend"] -= out["pos"].diff().abs().fillna(out["pos"]) * cost
    return out
