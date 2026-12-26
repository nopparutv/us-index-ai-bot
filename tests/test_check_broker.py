import json

import numpy as np
import pandas as pd

from scripts import check_broker as cb


def test_session_spread_keeps_only_new_york_hours():
    # ny7: เซิร์ฟเวอร์ 17:00 = New York 10:00, 12:00 = 05:00
    t = pd.to_datetime(["2026-12-23 12:00", "2026-12-23 17:00", "2026-12-26 17:00"])
    ticks = pd.DataFrame({"time": [int(x.timestamp()) for x in t], "bid": 100.0, "ask": [101.0, 100.4, 105.0]})
    out = cb.session_spread(ticks, "ny7")
    assert out["spread"].round(6).tolist() == [0.4]


def test_symbol_patterns():
    import re
    hit = lambda k, n: bool(re.search(cb.PATTERNS[k], n, re.I))
    assert hit("US500", "US500") and hit("US500", "SPX500") and hit("US30", "US30") and hit("US30", "WS30")
    assert hit("NAS100", "NAS100") and hit("NAS100", "USTEC") and not hit("US500", "AUS200") and not hit("US30", "US2000")


def test_dev_cuts_holdout_and_smaller_lot_opens_more(tmp_path):
    idx = pd.date_range("2025-03-03", "2025-11-28", freq="15min", tz="UTC")
    idx = idx[idx.dayofweek < 5]
    rng = np.random.default_rng(0)
    for k, sym in enumerate(cb.INDEX):
        close = 6000 * np.exp(np.cumsum(rng.normal(0, 0.0012, len(idx))))
        open_ = np.r_[6000, close[:-1]]
        df = pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 1, "low": np.minimum(open_, close) - 1,
                           "close": close, "tick_volume": 1, "spread": 4}, index=idx)
        df.to_csv(tmp_path / f"{sym}_M15.csv", index_label="time")
        (tmp_path / f"{sym}_spec.json").write_text(json.dumps(
            {"contract_size": 1.0, "volume_min": 0.1, "volume_step": 0.1, "volume_max": 500.0}))
    full = cb.dev([0.1, 0.01], {}, tmp_path)
    small = full[(full.capital == 500) & (full.spread_x == 1.0)].set_index("lot")
    assert small.loc[0.01, "trades"] > small.loc[0.1, "trades"]
    for sym in cb.INDEX:  # เปลี่ยนราคาใน HOLDOUT แล้วผลต้องเท่าเดิม
        p = tmp_path / f"{sym}_M15.csv"
        df = pd.read_csv(p)
        df.loc[df["time"] >= "2025-09-16", ["open", "high", "low", "close"]] *= 2
        df.to_csv(p, index=False)
    pd.testing.assert_frame_equal(full, cb.dev([0.1, 0.01], {}, tmp_path))
