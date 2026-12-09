import numpy as np
import pandas as pd

from bot import ai_filter, backtest
from bot.indicators import ema, rsi
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.signals import Signal
from bot.strategies import intraday, swing

SPEC = SymbolSpec(contract_size=1.0, volume_min=0.01, volume_step=0.01, volume_max=50)


def bars(n=600, freq="4h", drift=0.5, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    close = 5000 + np.cumsum(drift + rng.normal(0, 5, n))
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": op, "high": np.maximum(op, close) + 3, "low": np.minimum(op, close) - 3,
                         "close": close}, index=idx)


def test_position_size_rounds_down_and_respects_min():
    rm = RiskManager(RiskLimits(risk_per_trade_pct=1.0))
    assert rm.position_size(100, 50, SPEC) == 0.02          # 1 USD / 50 จุด = 0.02 lot
    assert rm.position_size(100, 200, SPEC) == 0.0           # 0.005 < lot ขั้นต่ำ -> ไม่เทรด
    assert rm.position_size(100, 50, SPEC, ai_scale=5) == 0.02  # AI เพิ่มขนาดไม่ได้


def test_loss_limits_block_new_trades():
    rm = RiskManager(RiskLimits())
    ok, why = rm.can_open(equity=96, peak_equity=100, day_start_equity=100, week_start_equity=100, open_positions=0)
    assert not ok and why == "daily_loss"
    ok, why = rm.can_open(equity=84, peak_equity=100, day_start_equity=84, week_start_equity=84, open_positions=0)
    assert not ok and why == "max_drawdown"


def test_ai_parse_is_fail_closed():
    assert ai_filter.parse("not json", 0.6).action == "reject"
    assert ai_filter.parse('{"action":"approve","confidence":0.4}', 0.6).action == "reject"
    d = ai_filter.parse('ok {"action":"reduce","confidence":0.8,"size_scale":3,"reason":"cpi"}', 0.6)
    assert d.action == "reduce" and d.size_scale == 1.0 and d.tradable


def test_swing_signals_use_only_closed_daily_bars():
    h4 = bars()
    d1 = h4.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    sigs = swing.generate("US500", h4, d1)
    first_regime_day = swing.regime_on(d1)[swing.regime_on(d1)].index.min()
    assert all(s.time.normalize() > first_regime_day for s in sigs)


def test_intraday_orb_one_trade_per_day():
    m15 = bars(n=96 * 10, freq="15min", drift=0.2)
    h1 = m15.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    sigs = intraday.generate("US500", m15, h1)
    days = [s.time.tz_convert("America/New_York").date() for s in sigs]
    assert len(days) == len(set(days))


def test_backtest_fills_next_open_and_stops_first():
    b = bars(n=10, drift=0)
    t0 = b.index[2]
    sig = Signal(t0, "US500", "buy", stop_distance=1.0, reason="test")
    trades, curve = backtest.run(b, [sig], SPEC, RiskManager(RiskLimits()), 100.0, spread=0.0)
    assert trades[0].entry_time == b.index[3] and trades[0].entry == b["open"].iloc[3]
    assert trades[0].reason == "stop" and trades[0].pnl < 0
    assert backtest.summary(trades, curve)["trades"] == 1


def test_indicators_shapes():
    c = bars()["close"]
    assert ema(c, 20).notna().sum() == len(c) - 19
    assert rsi(c, 2).dropna().between(0, 100).all()


def test_swing_exit_mask_is_boolean_not_always_true():
    h4 = bars(n=2400)
    d1 = h4.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    m = swing.exit_mask(h4, d1)
    assert m.dtype == bool and not m.all()
