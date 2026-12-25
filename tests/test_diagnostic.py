import numpy as np
import pandas as pd
import pytest

from bot.risk import SymbolSpec
from scripts import hold_compare as hc

SPEC = SymbolSpec(1.0, 0.1, 0.1, 100.0)


def sample(seed=1):
    from bot.strategies import session
    idx = pd.date_range("2025-01-02", "2025-04-30 23:45", freq="15min", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    c = 5000 + np.cumsum(np.random.default_rng(seed).normal(0, 4, len(idx)))
    bars = pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c + 1, "tick_volume": 10}, index=idx)
    trades = hc.simulate(bars, *session.noise("X", bars), 0.4, {}, "daily")
    return bars, trades


def test_ledger_matches_the_portfolio_engine():
    from scripts import diagnostic as d
    data, trades = {}, []
    for i, s in enumerate(["A", "B"]):
        bars, tr = sample(i)
        data[s] = bars
        for t in tr:
            t.update(symbol=s, cost=0.0001 * (i + 1))
        trades += tr
    days = sorted({x for b in data.values() for x in hc.in_hours(b.index, 15)[2]})
    specs = {s: SPEC for s in data}
    for capital in (3000.0, 100000.0):
        table, taken, _ = hc.portfolio(trades, specs, {s: b["close"] for s, b in data.items()}, capital, days)
        led = d.ledger(trades, specs, capital, {"A": 0.4, "B": 0.4})
        assert len(led) == taken > 0
        assert led["net"].sum() == pytest.approx(table["equity"].iloc[-1] - capital, abs=0.01)
        assert d.equity_curve(led, capital, days).iloc[1:].to_numpy() == pytest.approx(table["equity"].to_numpy(), abs=0.01)


def test_gross_adds_back_one_spread_per_trade():
    from scripts import diagnostic as d
    _, trades = sample()
    for t in trades:
        t.update(symbol="A", cost=0.0001)
    led = d.ledger(trades, {"A": SPEC}, 1e5, {"A": 0.4})
    assert (led["gross"] - led["net"]).to_numpy() == pytest.approx((0.4 * led["lots"]).to_numpy())


def test_excursion_for_each_exit_reason():
    from scripts import diagnostic as d
    idx = pd.date_range("2025-01-02 15:00", periods=4, freq="15min", tz="UTC")
    bars = pd.DataFrame({"open": [100, 101, 103, 99.0], "high": [102, 106, 104, 120.0],
                         "low": [99, 100, 98, 90.0], "close": [101, 103, 99, 95.0]}, index=idx)
    t = {"side": "buy", "entry_time": idx[0], "exit_time": idx[3], "entry": 100.0, "dist": 8.0}
    assert d.excursion(bars, dict(t, reason="rule")) == (6.0, 2.0)    # แท่งที่ออกตอนเปิดไม่นับ high/low
    assert d.excursion(bars, dict(t, reason="stop")) == (6.0, 8.0)    # ราคา stop เป็น MAE
    assert d.excursion(bars, dict(t, reason="close")) == (20.0, 10.0)
    assert d.excursion(bars, dict(t, side="sell", reason="rule")) == (2.0, 6.0)


def test_session_bucket_edges():
    from scripts import diagnostic as d
    assert [d.bucket(m) for m in (569, 570, 689, 690, 839, 840)] == \
        ["Pre-Open", "Cash Open", "Cash Open", "Midday", "Midday", "Late"]


def test_slices_add_up_to_the_whole():
    from scripts import diagnostic as d
    bars, trades = sample()
    for t in trades:
        t.update(symbol="A", cost=0.0001)
    led = d.ledger(trades, {"A": SPEC}, 1e5, {"A": 0.4})
    days = sorted(set(hc.in_hours(bars.index, 15)[2]))
    curve = d.equity_curve(led, 1e5, days)
    whole = d.daily_returns(led, curve)
    parts = sum(d.daily_returns(led[led["side"] == s], curve) for s in ("buy", "sell"))
    assert whole.to_numpy() == pytest.approx(parts.to_numpy())
    assert whole.to_numpy() == pytest.approx(curve.pct_change().dropna().to_numpy())
