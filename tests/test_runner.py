import numpy as np
import pandas as pd

from bot.data import save_bars, save_spec
from bot.risk import SymbolSpec
from scripts import run_backtest


def _bars(n, freq, seed):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=n, freq=freq, tz="UTC")
    c = 5000 + np.cumsum(0.3 + rng.normal(0, 4, n))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 2, "low": np.minimum(o, c) - 2, "close": c}, index=idx)


def test_runner_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    m15 = _bars(96 * 400, "15min", 3)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    for tf, rule in (("M15", None), ("H1", "1h"), ("H4", "4h"), ("D1", "1D")):
        save_bars(m15 if rule is None else m15.resample(rule).agg(agg).dropna(), "US500", tf)
    save_spec(SymbolSpec(1.0, 0.01, 0.01, 50), "US500", {"point": 0.1, "spread_points_now": 5})
    monkeypatch.setattr("sys.argv", ["x", "--symbols", "US500", "--equity", "1000"])
    run_backtest.main()
    out = capsys.readouterr().out
    assert "swing" in out and "intraday" in out and "DEV" in out
