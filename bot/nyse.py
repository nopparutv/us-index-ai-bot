"""ปฏิทินตลาด NYSE (วันหยุดประกาศล่วงหน้า จึงใช้หาวันสิ้นเดือนได้โดยไม่รู้อนาคต) และวันของเซิร์ฟเวอร์ MT5"""
import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)


class _NYSE(AbstractHolidayCalendar):
    rules = [
        Holiday("NewYear", month=1, day=1, observance=sunday_to_monday),  # 1 ม.ค. ตรงกับเสาร์ ไม่หยุดชดเชย
        USMartinLutherKingJr, USPresidentsDay, GoodFriday, USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
        Holiday("July4", month=7, day=4, observance=nearest_workday),
        USLaborDay, USThanksgivingDay,
        Holiday("Christmas", month=12, day=25, observance=nearest_workday),
    ]


SPECIAL = pd.DatetimeIndex(["2012-10-29", "2012-10-30", "2018-12-05", "2025-01-09"])  # ปิดพิเศษ


def trading_days(start, end) -> pd.DatetimeIndex:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return pd.bdate_range(start, end).difference(_NYSE().holidays(start, end)).difference(SPECIAL)


def early_closes(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """วันปิด 13:00 ตามปกติ: 3 ก.ค., วันหลัง Thanksgiving, 24 ธ.ค."""
    thanks = (days.month == 11) & (days.dayofweek == 4) & (days.day >= 23) & (days.day <= 29)
    return days[((days.month == 7) & (days.day == 3)) | thanks | ((days.month == 12) & (days.day == 24))]


def server_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """วันของเซิร์ฟเวอร์ (New York + 7 ชม.) วันเปลี่ยนที่ 17:00 New York ซึ่งเป็นเวลาคิด swap"""
    ny = index.tz_convert("America/New_York").tz_localize(None)
    return (ny + pd.Timedelta(hours=7)).normalize()
