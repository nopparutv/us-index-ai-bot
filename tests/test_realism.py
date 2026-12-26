import pandas as pd
import pytest

from bot import backtest
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.servertime import to_utc
from bot.signals import Signal
from bot.strategies import intraday

SPEC = SymbolSpec(contract_size=1.0, volume_min=0.01, volume_step=0.01, volume_max=50)


def _b(rows, freq="1D"):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_gap_through_stop_fills_at_open_and_swap_is_charged():
    b = _b([(100, 101, 99, 100), (100, 101, 99, 100), (90, 91, 89, 90)])
    sig = Signal(b.index[0], "X", "buy", 5.0, "t")
    trades, _ = backtest.run(b, [sig], SPEC, RiskManager(RiskLimits()), 1000, 0.0, swap_long=1.0)
    t = trades[0]
    assert t.exit == 90 and t.pnl == (90 - 100 - 1.0) * t.lots


def test_open_loss_counts_in_drawdown():
    b = _b([(100, 101, 99, 100), (100, 101, 97, 97), (97, 101, 97, 100)])
    sig = Signal(b.index[0], "X", "buy", 5.0, "t")
    trades, curve = backtest.run(b, [sig], SPEC, RiskManager(RiskLimits()), 1000, 0.0)
    assert not trades and curve.iloc[1] < 1000


def test_leverage_cap():
    rm = RiskManager(RiskLimits(max_leverage=2.0))
    assert rm.position_size(100, 10, SPEC, price=45000) == 0.0   # 0.01 lot = 450 USD > 200
    assert rm.position_size(1000, 10, SPEC, price=5000) == 0.4   # 2000 / 5000


def test_server_time_new_york_plus_7():
    t = lambda s: pd.Series([int(pd.Timestamp(s).timestamp())])
    assert to_utc(t("2024-01-15 16:30"), "ny7")[0] == pd.Timestamp("2024-01-15 14:30", tz="UTC")
    assert to_utc(t("2024-07-15 16:30"), "ny7")[0] == pd.Timestamp("2024-07-15 13:30", tz="UTC")


def test_intraday_exit_fills_at_1545_new_york():
    idx = pd.date_range("2024-01-02 15:15", periods=3, freq="15min", tz="America/New_York").tz_convert("UTC")
    m = intraday.exit_mask(pd.DataFrame(index=idx))
    assert list(m) == [False, True, True]


def test_intraday_signals_reproducible_from_closed_bars_only():
    import numpy as np
    rng = np.random.default_rng(5)
    idx = pd.date_range("2024-01-02", periods=96 * 20, freq="15min", tz="UTC")
    c = 5000 + np.cumsum(rng.normal(0, 4, len(idx)))
    o = np.r_[c[0], c[:-1]]
    m15 = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 2, "low": np.minimum(o, c) - 2, "close": c}, index=idx)
    h1 = m15.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    sigs = intraday.generate("X", m15, h1)
    assert sigs
    for s in sigs:
        now = s.time + pd.Timedelta(minutes=15)
        again = intraday.generate("X", m15[m15.index <= s.time], h1[h1.index + pd.Timedelta(hours=1) <= now])
        assert any(x.time == s.time and x.side == s.side for x in again)


def test_percent_swap_and_sparse_history():
    from bot.data import trim_sparse
    b = _b([(100, 101, 99, 100), (100, 101, 99, 100), (90, 91, 89, 90)])
    sig = Signal(b.index[0], "X", "buy", 5.0, "t")
    t = backtest.run(b, [sig], SPEC, RiskManager(RiskLimits()), 1000, 0.0, swap_long_pct=36.0)[0][0]
    assert abs(t.pnl - (90 - 100 - 100 * 36 / 36000) * t.lots) < 1e-9
    idx = pd.DatetimeIndex(["2015-01-05", "2015-06-05"], tz="UTC").append(
        pd.date_range("2016-01-01", "2016-12-31", freq="1D", tz="UTC"))
    out = trim_sparse(pd.DataFrame({"close": 1.0}, index=idx))
    assert out.index[0] == pd.Timestamp("2016-01-01", tz="UTC")


def test_trim_sparse_when_most_history_is_sparse():
    from bot.data import trim_sparse
    idx = pd.date_range("2000-01-01", "2015-12-31", freq="1D", tz="UTC").append(
        pd.date_range("2016-01-01", "2018-12-31", freq="4h", tz="UTC"))
    out = trim_sparse(pd.DataFrame({"close": 1.0}, index=idx))
    assert out.index[0] == pd.Timestamp("2016-01-01", tz="UTC")


def test_daily_rules_do_not_look_ahead():
    import numpy as np

    from bot.strategies import daily
    idx = pd.date_range("2020-01-01", periods=600, freq="1D", tz="UTC")
    c = 100 + np.cumsum(np.random.default_rng(1).normal(0.1, 1, 600))
    d1 = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c}, index=idx)
    for rule in (daily.breakout, daily.meanrev):
        full, full_exit = rule("X", d1)
        part, part_exit = rule("X", d1.iloc[:400])
        assert part and [s.time for s in part] == [s.time for s in full if s.time <= idx[399]]
        assert part_exit.equals(full_exit.iloc[:400])


def _m15(days=60, seed=3):
    import numpy as np
    idx = pd.date_range("2024-01-02", periods=days * 96, freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    c = 5000 + np.cumsum(np.random.default_rng(seed).normal(0, 4, len(idx)))
    return pd.DataFrame({"open": c, "high": c + 3, "low": c - 3, "close": c, "tick_volume": 100}, index=idx)


def test_session_rules_do_not_look_ahead_and_stay_intraday():
    from bot.strategies import session
    m15 = _m15()
    cut = int(len(m15) * 0.6)
    for rule in (session.noise, session.lasthalf):
        full, full_exit = rule("X", m15)
        part, part_exit = rule("X", m15.iloc[:cut])
        assert part and [(s.time, s.side, s.stop_distance) for s in part] == [
            (s.time, s.side, s.stop_distance) for s in full if s.time <= m15.index[cut - 1]]
        assert part_exit.equals(full_exit.iloc[:cut])
        assert all(s.stop_distance > 0 for s in full)
        trades, _ = backtest.run(m15, full, SPEC, RiskManager(RiskLimits()), 100000, 0.4, full_exit)
        ny = "America/New_York"
        assert trades and all(t.entry_time.tz_convert(ny).date() == t.exit_time.tz_convert(ny).date() for t in trades)


def test_side_specific_exit_mask():
    b = _b([(100, 101, 99, 100)] * 4)
    mask = pd.DataFrame({"buy": [False, False, False, False], "sell": [False, True, False, False]}, index=b.index)
    sig = Signal(b.index[0], "X", "buy", 5.0, "t")
    trades, _ = backtest.run(b, [sig], SPEC, RiskManager(RiskLimits()), 1000, 0.0, mask)
    assert not trades


def test_noise_bounds_survive_an_early_close_day():
    from bot.strategies import session
    m15 = _m15()
    local = m15.index.tz_convert("America/New_York")
    day = sorted(set(local.date))[25]
    cut = m15[~((local.date == day) & (local.hour >= 13))]
    after = lambda bars: [s.time for s in session.noise("X", bars)[0]
                          if s.time.date() > day and s.time.tz_convert("America/New_York").hour >= 14]
    assert after(m15) and after(cut)
    assert after(cut)[0] == after(m15)[0]


def test_forward_log_counts_only_trades_after_the_lock_date():
    from scripts import forward_log
    m15 = _m15()
    m15.index = m15.index + (pd.Timestamp("2026-11-24", tz="UTC") - pd.Timestamp("2024-01-02", tz="UTC"))
    signals, trades, _ = forward_log.forward("X", m15, SPEC, 0.4, 100000, {})
    assert trades and all(s.time >= forward_log.START for s in signals)
    assert all(t.entry_time >= forward_log.START for t in trades)
    assert forward_log.forward("X", m15[m15.index < forward_log.START], SPEC, 0.4, 100000, {})[1] == []


def test_pooled_capital_skips_overlapping_signals():
    from scripts import portfolio
    t = lambda h: pd.Timestamp(f"2024-01-02 {h}:00", tz="UTC")
    tr = lambda sym, a, b, pnl: backtest.Trade(sym, "buy", t(a), 100.0, 95.0, None, 1.0, t(b), 101.0, pnl)
    trades = [tr("A", 15, 17, 1.0), tr("B", 16, 18, -1.0), tr("B", 19, 20, 1.0)]
    specs = {"A": SPEC, "B": SPEC}
    one = portfolio.pool(trades, specs, 1000, 1)
    assert (one["trades"], one["skipped"], one["net"]) == (2, 1, 4.0)  # 2 lot ต่อไม้ ตามเพดาน 1% เสี่ยง stop 5
    assert portfolio.pool(trades, specs, 1000, 3)["trades"] == 3


def test_noise_works_on_m30_and_other_sessions():
    from bot.strategies import session
    m15 = _m15()
    m30 = m15.resample("30min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                     "tick_volume": "sum"}).dropna()
    signals, _ = session.noise("X", m30)
    assert signals and all((s.time + pd.Timedelta(minutes=30)).minute in (0, 30) for s in signals)
    dax, exits = session.noise("X", m15, tz="Europe/Berlin", open_=9 * 60, close=17 * 60 + 30)
    local = [(s.time + pd.Timedelta(minutes=15)).tz_convert("Europe/Berlin") for s in dax]
    assert local and all(9 * 60 + 30 <= t.hour * 60 + t.minute < 17 * 60 + 30 for t in local)


def test_stock_runner_ignores_holdout_bars(tmp_path, monkeypatch, capsys):
    from bot.data import save_bars, save_spec
    from scripts import stocks
    m15 = _m15(120)
    m15.index = m15.index + (stocks.HOLDOUT_START - m15.index[len(m15) // 2]).floor("7D")
    m15["spread"] = 2
    for sym in ("A", "B"):
        save_bars(m15, sym, "M15", tmp_path)
        save_spec(SPEC, sym, {"point": 0.01}, tmp_path)
    monkeypatch.setattr(stocks, "ROOT", tmp_path)
    monkeypatch.setattr(stocks, "universe", lambda: ["A", "B", "MISSING"])
    _, trades, _, _ = stocks.symbol_trades("A", 1.0)
    assert trades and all(t.exit_time < stocks.HOLDOUT_START for t in trades)
    stocks.run()
    assert "ใช้ 2 จาก 3 ตัว" in capsys.readouterr().out


def test_stock_trades_close_the_same_day_without_after_hours_bars():
    from bot.strategies import session
    from scripts import stocks
    m15 = _m15(120)
    local = m15.index.tz_convert("America/New_York")
    mins = local.hour * 60 + local.minute
    rth = m15[(mins >= 570) & (mins < 960)]
    signals, exits = session.noise("X", rth)
    bars, signals, exits = stocks.close_same_day(rth, signals, exits)
    trades, _ = backtest.run(bars, signals, SPEC, RiskManager(RiskLimits()), 1e6, 0.0, exits)
    ny = "America/New_York"
    assert trades and all(t.entry_time.tz_convert(ny).date() == t.exit_time.tz_convert(ny).date() for t in trades)


def test_commodity_session_window_and_run(tmp_path, monkeypatch, capsys):
    from bot.data import save_bars, save_spec
    from scripts import commodities, stocks
    m15 = _m15(120)
    m15.index = m15.index + (stocks.HOLDOUT_START - m15.index[len(m15) // 2]).floor("7D")
    m15["spread"] = 2
    local = m15.index.tz_convert("America/New_York")
    mins = local.hour * 60 + local.minute
    softs = m15[(mins >= 225) & (mins < 795)]  # 03:45-13:15
    assert commodities.session_window(softs.index) == (570, 780)
    assert commodities.session_window(m15[(mins >= 225) & (mins < 600)].index) is None
    save_bars(softs, "SUGAR", "M15", tmp_path)
    save_spec(SPEC, "SUGAR", {"point": 0.01}, tmp_path)
    pd.DataFrame([{"sym": "SUGAR", "included": True, "session": "09:30-13:00"}]).to_csv(tmp_path / "coverage.csv", index=False)
    monkeypatch.setattr(commodities, "ROOT", tmp_path)
    monkeypatch.setattr(stocks, "universe", lambda: [])
    _, trades, _, _ = stocks.symbol_trades("SUGAR", 1.0, tmp_path, 0.0, 570, 780)
    ny = "America/New_York"
    assert trades and all(t.entry_time.tz_convert(ny).date() == t.exit_time.tz_convert(ny).date() for t in trades)
    commodities.run()
    assert "ใช้ 1 จาก 1 ตัว" in capsys.readouterr().out


def test_commodity_groups(tmp_path, monkeypatch):
    from scripts import commodities
    pd.DataFrame([{"sym": "XAUUSD", "group": "Commodities\\Gold", "included": True},
                  {"sym": "XAGUSD", "group": "Commodities\\Silver", "included": True},
                  {"sym": "XAUEUR", "group": "Commodities\\Gold", "included": False}]).to_csv(tmp_path / "coverage.csv", index=False)
    monkeypatch.setattr(commodities, "ROOT", tmp_path)
    assert commodities.groups() == {"Gold": ["XAUUSD"], "Silver": ["XAGUSD"]}


def test_minute_window_only_trades_inside_the_window():
    import numpy as np

    from scripts import minute_test
    idx = pd.date_range("2026-12-01", "2026-12-28 23:59", freq="1min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    drift = np.where(idx >= pd.Timestamp("2026-12-23", tz="UTC"), 0.2, 0.0)  # ให้มีการทะลุกรอบในวันที่ทดสอบ
    c = 5000 + np.cumsum(np.random.default_rng(5).normal(0, 1, len(idx)) + drift)
    bars = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "tick_volume": 10, "spread": 4}, index=idx)
    for day, (start, end, *_) in minute_test.WINDOWS.items():
        n, trades, _ = minute_test.day_trades("X", bars, SPEC, 0.1, day, 0.0)
        assert n > 0 and trades
        for t in trades:
            for when in (t.entry_time, t.exit_time):
                local = when.tz_convert("America/New_York")
                assert str(local.date()) == day and start <= local.hour * 60 + local.minute <= end
    part = bars[bars.index <= pd.Timestamp("2026-12-24 16:00", tz="UTC")]
    full = minute_test.day_trades("X", bars, SPEC, 0.1, "2026-12-24", 0.0)[1]
    early = minute_test.day_trades("X", part, SPEC, 0.1, "2026-12-24", 0.0)[1]
    assert [t.entry_time for t in early] == [t.entry_time for t in full][:len(early)]


def test_minute_filter_keeps_only_agreeing_signals():
    import numpy as np

    from scripts import minute_test
    idx = pd.date_range("2026-12-24 14:00", periods=200, freq="1min", tz="UTC")
    c = 100 + np.cumsum(np.tile([0.3, -0.2], 100))  # ขาขึ้นสม่ำเสมอ RSI ต่ำกว่า 70
    bars = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "tick_volume": 1, "spread": 1}, index=idx)
    sigs = [Signal(t, "X", side, 1.0, "noise_break") for t in idx[100:] for side in ("buy", "sell")]
    kept = minute_test.filter_signals(sigs, bars)
    assert kept and {s.side for s in kept} == {"buy"}
    assert len(kept) < 100 and all(s in sigs for s in kept)


def test_minute_patch_edges_only_fills_missing_open_and_close():
    from scripts import minute_test
    idx = pd.date_range("2026-12-21 09:31", "2026-12-21 15:58", freq="1min", tz="America/New_York").tz_convert("UTC")
    bars = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "tick_volume": 3, "spread": 1}, index=idx)
    out = minute_test.patch_edges(bars, 570, 960)
    local = out.index.tz_convert("America/New_York")
    assert len(out) == len(bars) + 2
    assert (local[0].hour, local[0].minute, out["close"].iloc[0]) == (9, 30, 100.0)
    assert (local[-1].hour, local[-1].minute, out["open"].iloc[-1]) == (15, 59, 100.5)
    assert len(minute_test.patch_edges(out, 570, 960)) == len(out)


def test_minute_user_exits_skip_wrong_side_of_ema200_and_set_swing_stop():
    import numpy as np

    from scripts import minute_test
    idx = pd.date_range("2026-12-24 14:00", periods=600, freq="1min", tz="UTC")
    c = 100 + np.arange(600) * 0.05 + np.tile([0.0, 0.2, 0.4, 0.1, -0.2, 0.1], 100)
    bars = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "tick_volume": 1, "spread": 1}, index=idx)
    sigs = [Signal(t, "X", side, 99.0, "noise_break") for t in idx[300:] for side in ("buy", "sell")]
    kept, exits = minute_test.user_exits(sigs, bars, 0, 1440, 0.01)
    assert {s.side for s in kept} == {"buy"} and len(kept) == 300
    assert all(0 < s.stop_distance < 5 for s in kept)
    assert exits.loc[idx[300:], "buy"].any() and not exits.loc[idx[300:], "buy"].all()
    # ค่าของ stop ที่เวลา t ต้องไม่ขึ้นกับแท่งหลัง t
    cut, _ = minute_test.user_exits([s for s in sigs if s.time <= idx[400]], bars.iloc[:401], 0, 1440, 0.01)
    assert [s.stop_distance for s in cut] == [s.stop_distance for s in kept[:len(cut)]]


def _mtf_bars(freq, periods, start="2026-10-01"):
    import numpy as np
    idx = pd.date_range(start, periods=periods, freq=freq, tz="UTC")
    idx = idx[idx.dayofweek < 5]
    c = 100 + np.cumsum(np.random.default_rng(7).normal(0.02, 0.3, len(idx)))
    return pd.DataFrame({"open": c, "high": c + 0.2, "low": c - 0.2, "close": c, "tick_volume": 1, "spread": 1}, index=idx)


def test_mtf_has_no_lookahead_and_matches_closed_bars():
    import numpy as np

    from bot import indicators
    from bot.strategies import mtf as m
    bars = _mtf_bars("15min", 8000)
    sigs, exits = m.mtf("X", bars, bars, 0.01)
    assert sigs
    cut = bars.iloc[:5000]
    sigs2, exits2 = m.mtf("X", cut, cut, 0.01)
    # แท่งสุดท้ายของข้อมูลที่ตัดอาจต่างที่ pivot ที่ยังไม่ครบเท่านั้น จึงเทียบก่อนหน้านั้น
    edge = cut.index[-5]
    assert [(s.time, s.side, s.stop_distance) for s in sigs if s.time < edge] == \
        [(s.time, s.side, s.stop_distance) for s in sigs2 if s.time < edge]
    assert exits.loc[cut.index[:-5]].equals(exits2.loc[cut.index[:-5]])
    # ที่ขั้น M15 ค่า "ชั่วคราว" ต้องเท่ากับ EMA ของแท่งปิดจริง
    now = m._server(bars.index)
    big = m._bars(bars, "15min")
    got = m._ema_now(big["close"], 9, m._closed(big.index, now.floor("15min")), bars["close"].to_numpy())
    want = indicators.ema(bars["close"], 9).to_numpy()
    assert np.allclose(got[20:], want[20:])


def test_minute_mtf_variant_runs_on_one_minute_bars():
    from scripts import minute_test
    m1 = _mtf_bars("1min", 45000, "2026-11-27")
    m15 = _mtf_bars("15min", 9000)
    n, trades, _ = minute_test.day_trades("X", m1, SPEC, 0.01, "2026-12-24", 0.0, m15=m15)
    assert n == len(trades) or n >= 0
    for t in trades:
        assert str(t.entry_time.tz_convert("America/New_York").date()) == "2026-12-24"


def test_sharpe_ignores_weekends():
    import numpy as np

    from scripts.run_backtest import sharpe
    days = pd.date_range("2026-01-05", periods=60, freq="B", tz="UTC")
    curve = pd.Series(1000 * np.cumprod(1 + np.tile([0.01, -0.005, 0.002], 20)), index=days)
    want = curve.pct_change().dropna()
    want = want.mean() / want.std() * np.sqrt(252)
    assert np.isclose(sharpe(curve), want) and np.isclose(sharpe(curve.resample("1D").last().ffill()), want)


def test_noise_check_runs_on_synthetic_data(tmp_path, monkeypatch):
    import numpy as np

    from bot.data import save_bars, save_spec
    from scripts import noise_check
    monkeypatch.chdir(tmp_path)
    idx = pd.date_range("2024-01-02", "2024-06-28", freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    for i, s in enumerate(noise_check.INDICES):
        c = 5000 + np.cumsum(np.random.default_rng(i).normal(0, 4, len(idx)))
        save_bars(pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c, "tick_volume": 10, "spread": 4},
                               index=idx), s, "M15")
        save_spec(SPEC, s, {"point": 0.1})
    noise_check.main()


def test_hold_compare_engine_matches_backtest_and_holds_overnight():
    import numpy as np

    from bot import backtest
    from bot.risk import RiskLimits, RiskManager
    from bot.strategies import session as ses
    from scripts import hold_compare as h
    idx = pd.date_range("2026-11-02", "2026-12-18 23:45", freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    c = 5000 + np.cumsum(np.random.default_rng(3).normal(0, 4, len(idx)))
    bars = pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c, "tick_volume": 10, "spread": 4}, index=idx)
    signals, exits = ses.noise("X", bars)
    mine = h.simulate(bars, signals, exits, 0.4, {}, "hold")
    daily = h.simulate(bars, signals, exits, 0.4, {}, "daily")
    assert mine and daily
    for t in daily:
        a, b = (x.tz_convert("America/New_York") for x in (t["entry_time"], t["exit_time"]))
        assert a.date() == b.date() and b.hour * 60 + b.minute < 16 * 60
    assert any(t["exit_time"] is None or t["exit_time"].date() != t["entry_time"].date() for t in mine)
    # เมื่อเงื่อนไขออกและสัญญาณเป็นชุดเดียวกัน ผลต้องตรงกับ backtest.run
    inside, last, _ = h.in_hours(idx, 15)
    keep = [s for s in signals if inside[idx.get_loc(s.time)] and not last[idx.get_loc(s.time)]]
    ex = exits.copy()
    ex.loc[~(inside & ~last)] = False
    limits = RiskLimits(max_drawdown_pct=100.0, max_daily_loss_pct=100.0, max_weekly_loss_pct=100.0)
    ref, _ = backtest.run(bars, keep, SPEC, RiskManager(limits), 1e9, 0.4, ex)
    got = [t for t in mine if t["exit_time"] is not None]
    assert [(t.entry_time, round(t.pnl / t.lots / SPEC.contract_size, 6)) for t in ref] == \
        [(t["entry_time"], round(t["pnl_unit"], 6)) for t in got]
    # พอร์ตเล็กต้องไม่เปิดเกินเพดาน และสรุปรายวันรวมกำไรที่ยังไม่ปิด
    for t in mine:
        t.update(symbol="X", cost=0.0001)
    days = sorted({d for d in h.in_hours(idx, 15)[2] if pd.Timestamp(d).dayofweek < 5})
    table, taken, skipped = h.portfolio(mine, {"X": SPEC}, {"X": bars["close"]}, 5000.0, days)
    assert taken + skipped > 0 and len(table) == len(days)
    last_row = table.iloc[-1]
    assert np.isclose(last_row["equity"], 5000 + table["realized"].sum() + last_row["unrealized"], atol=0.1)


def test_hold_compare_dev_runs_on_synthetic_data(tmp_path, monkeypatch, capsys):
    import numpy as np

    from bot.data import save_bars, save_spec
    from scripts import hold_compare as h
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(h, "DEV_SYMBOLS", ["US500", "US30"])
    idx = pd.date_range("2024-01-02", "2024-04-30", freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    for i, s in enumerate(h.DEV_SYMBOLS):
        c = 5000 + np.cumsum(np.random.default_rng(i).normal(0, 4, len(idx)))
        save_bars(pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c, "tick_volume": 10, "spread": 4},
                               index=idx), s, "M15")
        save_spec(SPEC, s, {"point": 0.1, "swap_long_pct": 6.5, "swap_short_pct": -1.5})
    h.dev()
    out = capsys.readouterr().out
    assert "ถือต่อ" in out and "DEV spread x1.5" in out


def test_hold_compare_reads_old_percent_swap():
    from scripts import hold_compare as h
    assert h.swap_of({"swap_mode": 5, "swap_long_raw": -6.53, "swap_short_raw": 1.53}) == \
        {"swap_long_pct": 6.53, "swap_short_pct": -1.53}


def test_group_report_keeps_each_group_separate(tmp_path, monkeypatch):
    import numpy as np

    from bot.data import save_bars, save_spec
    from scripts import group_report as g
    monkeypatch.chdir(tmp_path)
    idx = pd.date_range("2023-01-02", "2023-04-28", freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    for i, s in enumerate(["US500", "EURUSD"]):
        c = 5000 + np.cumsum(np.random.default_rng(i).normal(0, 4, len(idx)))
        save_bars(pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c, "tick_volume": 10, "spread": 4},
                               index=idx), s, "M15")
        save_spec(SPEC, s, {"point": 0.1})
    monkeypatch.setattr(g, "members", lambda: {"INDEX": (g.Path("data"), ["US500"]),
                                               "FOREX": (g.Path("data"), ["EURUSD"])})
    monkeypatch.setitem(g.FLOOR, "EURUSD", 0.4)
    rows = g.capital_sets({})
    t = pd.DataFrame(rows)
    assert set(t["group"]) == {"INDEX", "FOREX"} and len(t) == 2 * 2 * 5 * 2 * 3
    assert (t["symbols"] == 1).all()


def test_hold_compare_forward_runs_with_a_fake_broker(tmp_path, monkeypatch, capsys):
    import sys
    import types

    import numpy as np

    from scripts import hold_compare as h
    from scripts import minute_test
    idx = pd.date_range("2026-12-01", "2026-12-29 23:59", freq="1min", tz="UTC")
    idx = idx[idx.dayofweek < 5]

    class Broker:
        def __init__(self, *a, **k):
            info = types.SimpleNamespace(point=0.1, swap_mode=5, swap_long=-6.5, swap_short=1.5)
            self.mt5 = types.SimpleNamespace(symbol_select=lambda *a: True, symbol_info=lambda s: info,
                                             shutdown=lambda: None, SYMBOL_SWAP_MODE_POINTS=1)

        def spec(self, sym):
            return SPEC

        def bars(self, sym, tf, count):
            c = 5000 + np.cumsum(np.random.default_rng(len(sym)).normal(0.01, 1, len(idx)))
            out = pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "tick_volume": 10,
                                "spread": 4}, index=idx)
            if tf == "M15":
                out = out.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                                 "tick_volume": "sum", "spread": "median"}).dropna()
            return out

    monkeypatch.setitem(sys.modules, "bot.mt5_broker", types.SimpleNamespace(MT5Broker=Broker))
    monkeypatch.setattr(minute_test, "universe", lambda: {"US500": "ดัชนี", "EURUSD": "ค่าเงิน"})

    class Clock(pd.Timestamp):
        @classmethod
        def now(cls, tz=None):
            return pd.Timestamp("2026-12-30 09:00", tz="UTC")

    monkeypatch.setattr(h.pd, "Timestamp", Clock)
    h.forward("ny7", None, str(tmp_path))
    monkeypatch.undo()
    out = capsys.readouterr().out
    assert "ADX" not in out and "=== INDEX ===" in out and "=== FOREX ===" in out and "สรุปถึง 2026-12-29" in out


def test_gross_minus_net_equals_the_cost():
    from scripts import gross_net as gn
    idx = pd.date_range("2023-01-03 14:30", periods=8, freq="15min", tz="UTC")
    c = [100.0, 100, 101, 102, 103, 103, 103, 103]
    bars = pd.DataFrame({"open": c, "high": [x + 0.1 for x in c], "low": [x - 0.1 for x in c], "close": c}, index=idx)
    exits = pd.DataFrame({"buy": False, "sell": False}, index=idx)
    exits.loc[idx[3], "buy"] = True
    signals = [Signal(idx[0], "X", "buy", 5.0, "t")]
    rows = gn.dev_rows("INDEX", {"X": (None, bars, {"plain": (signals, exits)}, 0.2, {}, 0.0)})
    entry = 100.0 + 0.1
    assert len(rows) == 1
    assert rows[0]["gross"] == pytest.approx((103 - 100) / entry * 1e4)
    assert rows[0]["gross"] - rows[0]["net"] == pytest.approx(0.2 / entry * 1e4)
    assert gn.case(1.0, -1.0) == "A" and gn.case(-1.0, -2.0) == "B" and gn.case(3.0, 1.0) == "net บวก"


def test_adx_filter_uses_only_the_previous_day():
    import numpy as np

    from scripts import hold_compare as h
    idx = pd.date_range("2023-01-02", "2023-04-28", freq="15min", tz="America/New_York").tz_convert("UTC")
    local = idx.tz_convert("America/New_York")
    idx = idx[local.dayofweek < 5]
    day = idx.tz_convert("America/New_York").normalize()
    trend = 100 + np.asarray((day - day[0]).days, float)  # ขึ้นทุกวัน -> ADX สูง
    up = pd.DataFrame({"high": trend + 1, "low": trend - 1, "close": trend}, index=idx)
    flat = up.assign(high=101.0, low=99.0, close=100.0)
    at = lambda d: Signal(pd.Timestamp(f"{d} 10:00", tz="America/New_York").tz_convert("UTC"), "X", "buy", 1.0, "t")
    signals = [at("2023-01-03"), at("2023-04-03")]
    assert h.adx_filter(signals, up) == signals[1:]  # ต้นช่วงข้อมูลยังไม่พอ
    assert h.adx_filter(signals, flat) == []
    changed = up.copy()
    changed.loc[changed.index >= signals[1].time.normalize(), ["high", "low", "close"]] = 1.0
    assert h.adx_filter(signals, changed) == signals[1:]  # ข้อมูลของวันเดียวกันและหลังจากนั้นไม่มีผล


def test_adx_compare_has_group_and_combined_rows(tmp_path, monkeypatch):
    import numpy as np

    from scripts import adx_compare as a
    idx = pd.date_range("2023-01-02 14:30", periods=200, freq="15min", tz="UTC")
    c = 100 + np.arange(200) * 0.01
    bars = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c}, index=idx)
    exits = pd.DataFrame({"buy": False, "sell": False}, index=idx)
    signals = [Signal(idx[1], "X", "buy", 1.0, "t")]
    one = lambda s: {s: (SPEC, bars, {"plain": (signals, exits), "adx": ([], exits)}, 0.02, {}, 0.0)}
    t = pd.DataFrame(a.compare({"INDEX": one("A"), "FOREX": one("B")}, 1.0))
    assert list(t["group"].unique()) == ["INDEX", "FOREX", "รวม"] and len(t) == 3 * 2 * 2 * 4
    assert set(a.verdict(t)["gate"]) == {"ไม่ผ่าน"}
