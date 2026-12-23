"""MT5 ส่งเวลาแท่งเป็นเวลาเซิร์ฟเวอร์ของโบรกเกอร์ (ไม่ใช่ UTC) ต้องแปลงก่อนใช้
- "utc": เซิร์ฟเวอร์ใช้ UTC
- "ny7": เวลา New York + 7 ชม. (GMT+2 ฤดูหนาว / GMT+3 ฤดูร้อนตาม DST สหรัฐฯ)"""
import pandas as pd


def to_utc(epoch_seconds: pd.Series, server_time: str) -> pd.DatetimeIndex:
    naive = pd.DatetimeIndex(pd.to_datetime(epoch_seconds, unit="s"))
    if server_time == "utc":
        return naive.tz_localize("UTC")
    if server_time == "ny7":
        ny = (naive - pd.Timedelta(hours=7)).tz_localize("America/New_York", ambiguous=True,
                                                         nonexistent="shift_forward")
        return ny.tz_convert("UTC")
    raise ValueError(f"ไม่รู้จัก server_time: {server_time}")
