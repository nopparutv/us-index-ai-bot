import numpy as np
import pandas as pd
import pytest

from bot.risk import SymbolSpec

INDEX_SPEC = SymbolSpec(1.0, 0.1, 0.1, 100.0)


def test_top_days_removal_compounds_the_remaining_days():
    from scripts import capital_report as c
    curve = pd.Series([100.0, 110.0, 99.0, 108.9])  # +10%, -10%, +10%
    assert c.without_best_days(curve, 2) == pytest.approx(-10.0)


def test_openable_share_respects_min_lot_and_leverage():
    from scripts import capital_report as c
    trades = [{"symbol": "X", "entry": 5000.0, "dist": 30.0},   # 0.1 lot เสี่ยง 3 มูลค่า 500
              {"symbol": "X", "entry": 5000.0, "dist": 60.0},   # เสี่ยง 6 เกิน 1% ของ 370
              {"symbol": "Y", "entry": 20000.0, "dist": 10.0}]  # มูลค่า 2,000 เกิน 2 เท่าของ 370
    share = c.openable(trades, {"X": INDEX_SPEC, "Y": INDEX_SPEC}, 370.0)
    assert share == {"X": 0.5, "Y": 0.0, "all": pytest.approx(1 / 3)}


def test_verdict_needs_both_spreads():
    from scripts import capital_report as c
    base = {"group": "INDEX", "variant": "plain", "capital": 1000, "dd_pct": 5.0, "trades": 200}
    rows = [dict(base, spread_x=1.0, sharpe=1.2), dict(base, spread_x=1.5, sharpe=0.9),
            dict(base, capital=2000, spread_x=1.0, sharpe=1.2), dict(base, capital=2000, spread_x=1.5, sharpe=1.1),
            dict(base, capital=5000, spread_x=1.0, sharpe=1.2)]
    got = c.verdict(pd.DataFrame(rows)).set_index("capital")["pass"].to_dict()
    assert got == {1000: False, 2000: True, 5000: False}


def test_run_group_covers_every_capital_and_never_reads_past_dev(tmp_path, monkeypatch):
    from bot.data import save_bars, save_spec
    from scripts import capital_report as c
    from scripts.noise_extra import HOLDOUT_START
    monkeypatch.chdir(tmp_path)
    idx = pd.date_range("2025-06-02", "2025-10-31", freq="15min", tz="UTC")
    idx = idx[idx.day_of_week < 5]
    p = 5000 + np.cumsum(np.random.default_rng(1).normal(0, 4, len(idx)))
    bars = pd.DataFrame({"open": p, "high": p + 2, "low": p - 2, "close": p, "tick_volume": 10, "spread": 4}, index=idx)
    save_spec(INDEX_SPEC, "US500", {"point": 0.1})
    save_bars(bars, "US500", "M15")
    first, daily = c.run_group("INDEX", c.Path("data"), ["US500"], 1.0)
    assert {r["capital"] for r in first} == {370, 500, 1000, 2000, 5000}
    assert {r["variant"] for r in first} == {"plain", "filtered", "exits", "mtf"} and len(first) == 20
    assert max(r["date"] for r in daily) < str(HOLDOUT_START.date())
    late = bars.index >= HOLDOUT_START
    bars.loc[late, ["open", "high", "low", "close"]] *= 3  # เปลี่ยนข้อมูล HOLDOUT ผลต้องไม่ขยับ
    save_bars(bars, "US500", "M15")
    assert c.run_group("INDEX", c.Path("data"), ["US500"], 1.0)[0] == first
