import numpy as np
import pandas as pd
import pytest

from bot import backtest
from bot.nyse import early_closes, server_day, trading_days
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.strategies.lowcost import dipday, monthly_trend, turnmonth

NY = "America/New_York"


def _h1(start, end, seed=0):
    idx = pd.date_range(start, end, freq="1h", tz=NY)
    idx = idx[(idx.hour != 17) & ~((idx.dayofweek == 5) | ((idx.dayofweek == 4) & (idx.hour > 17))
                                   | ((idx.dayofweek == 6) & (idx.hour < 18)))]
    c = 5000 + np.cumsum(np.random.default_rng(seed).normal(0, 5, len(idx)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c},
                        index=idx.tz_convert("UTC"))


def _d1(h1):
    g = h1.groupby(server_day(h1.index))
    d = g.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    d.index = (d.index - pd.Timedelta(hours=7)).tz_localize(NY).tz_convert("UTC")
    return d


def test_calendar():
    d = trading_days("2021-01-01", "2024-12-31")
    for closed in ("2021-05-31", "2022-06-20", "2023-04-07", "2021-12-24", "2023-01-02"):
        assert pd.Timestamp(closed) not in d
    for is_open in ("2021-06-18", "2021-12-31", "2024-03-28"):
        assert pd.Timestamp(is_open) in d
    assert [len(d[d.year == y]) for y in (2021, 2022, 2023, 2024)] == [252, 251, 250, 252]
    assert pd.Timestamp("2023-11-24") in early_closes(d)


def test_dipday_only_after_down_days_and_pays_no_swap():
    h1 = _h1("2023-01-02 18:00", "2023-12-29 16:00")
    sigs, exits = dipday("X", h1, _d1(h1))
    assert 60 < len(sigs) < 160
    close = h1["close"].copy()
    close.index = close.index.tz_convert(NY)
    at16 = close[(close.index.hour == 15)]
    at16.index = at16.index.tz_localize(None).normalize()
    days = trading_days("2023-01-01", "2024-01-10")
    for s in sigs:
        t = s.time.tz_convert(NY)
        assert t.hour == 18
        k = days.searchsorted(t.tz_localize(None).normalize() + pd.Timedelta(days=1))
        assert at16[days[k - 1]] < at16[days[k - 2]]
    trades, _ = backtest.run(h1, sigs, SymbolSpec(1, 0.1, 0.1, 100), RiskManager(RiskLimits(max_drawdown_pct=100)),
                             1e5, 0.5, exits, swap_long_pct=6.53, server_nights=True)
    assert len(trades) > 50 and all(t.swap == 0 for t in trades)
    assert all(t.exit_time.tz_convert(NY).hour == 15 for t in trades if t.reason == "rule")  # fill 16:00


def test_dipday_has_no_lookahead():
    h1 = _h1("2023-01-02 18:00", "2023-06-30 16:00")
    d1 = _d1(h1)
    full, _ = dipday("X", h1, d1)
    t = full[len(full) // 2].time
    changed, chd = h1.copy(), d1.copy()
    changed.loc[changed.index > t] *= 1.3
    chd.loc[chd.index >= d1.index[d1.index <= t][-1]] *= 1.3  # แท่ง D1 ที่ยังไม่ปิด
    part, _ = dipday("X", changed, chd)
    a = [(s.time, s.stop_distance) for s in full if s.time <= t]
    b = [(s.time, s.stop_distance) for s in part if s.time <= t]
    assert a == b


def test_turnmonth_window():
    h1 = _h1("2023-01-02 18:00", "2023-12-29 16:00")
    d1 = _d1(h1)
    sigs, exits = turnmonth("X", d1)
    trades, _ = backtest.run(d1, sigs, SymbolSpec(1, 0.1, 0.1, 100), RiskManager(RiskLimits(max_drawdown_pct=100)),
                             1e5, 0.5, exits, swap_long_pct=6.53, server_nights=True)
    may = [t for t in trades if server_day(pd.DatetimeIndex([t.entry_time]))[0] == pd.Timestamp("2023-05-31")]
    assert len(may) == 1  # เข้าเปิดของวันทำการสุดท้ายของ พ.ค.
    if may[0].reason == "rule":
        assert server_day(pd.DatetimeIndex([may[0].exit_time]))[0] == pd.Timestamp("2023-06-05")  # วันทำการที่ 3
        nights = 6  # 31 พ.ค. ถึงเปิดของ 6 มิ.ย. รวมสุดสัปดาห์
        assert may[0].swap == pytest.approx(nights * may[0].entry * 6.53 / 36000 * may[0].lots)


def test_monthly_trend_uses_previous_month_end():
    h1 = _h1("2021-01-03 18:00", "2023-12-29 16:00")
    d1 = _d1(h1)
    r = monthly_trend(d1)
    cut = pd.Timestamp("2023-06-30")
    changed = d1.copy()
    changed.loc[server_day(d1.index) > cut, "close"] *= 0.5
    r2 = monthly_trend(changed)
    pd.testing.assert_series_equal(r["pos"][: "2023-07-31"], r2["pos"][: "2023-07-31"])
