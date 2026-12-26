"""บอท demo US500 ทุน 500 USD: ตรรกะทั้งหมดทดสอบกับโบรกเกอร์จำลอง ไม่ต่อ MT5"""
from types import SimpleNamespace

import pandas as pd
import pytest

from bot import demo_engine as de
from bot.demo_broker import DemoBroker
from bot.signals import Signal

NY = "America/New_York"


def ts(text):
    return pd.Timestamp(text, tz=NY).tz_convert("UTC")


def frame(last_open, n=40, price=6000.0):
    idx = pd.date_range(end=ts(last_open), periods=n, freq="15min")
    return pd.DataFrame({"open": price, "high": price + 1, "low": price - 1, "close": price,
                         "tick_volume": 10, "spread": 4}, index=idx)


def make(last_open="2026-12-29 09:45", side="buy", dist=40.0, exit_=False, bid=5999.8, ask=6000.2, **kw):
    """กฎปลอม: สัญญาณที่แท่งล่าสุด"""
    bars = frame(last_open)
    broker = de.PaperBroker(bars_fn=lambda: bars, tick_fn=lambda: (bid, ask), contract_size=1.0)

    def rule(b):
        sig = [Signal(b.index[-1], "US500", side, dist, "t")] if side else []
        return sig, pd.DataFrame({"buy": exit_, "sell": exit_}, index=b.index)
    events = []
    eng = de.Engine(broker, rule=rule, log=lambda kind, **k: events.append((kind, k)), **kw)
    return eng, broker, events


def kinds(events):
    return [k for k, _ in events]


def test_enters_min_lot_with_stop_on_the_order():
    eng, br, ev = make()
    eng.step(ts("2026-12-29 10:00:03"))
    p = br.position()
    assert (p.side, p.lots, p.price) == ("buy", 0.1, 6000.2)
    assert p.stop == pytest.approx(6000.2 - 40)


def test_sell_stop_is_above_the_bid():
    eng, br, _ = make(side="sell")
    eng.step(ts("2026-12-29 10:00:03"))
    assert br.position().stop == pytest.approx(5999.8 + 40)


def test_skips_when_stop_is_wider_than_five_dollars_of_risk():
    eng, br, ev = make(dist=51.0)
    eng.step(ts("2026-12-29 10:00:03"))
    assert br.position() is None and ("skip", "lot_too_small") in [(k, d.get("why")) for k, d in ev]


def test_never_more_than_one_tenth_lot():
    eng, br, _ = make(dist=5.0, bid=2999.8, ask=3000.2)
    eng.step(ts("2026-12-29 10:00:03"))
    assert br.position().lots == 0.1


def test_nothing_before_the_agreed_start_date():
    eng, br, ev = make(last_open="2026-12-24 09:45")
    eng.step(ts("2026-12-24 10:00:03"))
    assert br.position() is None and "skip" in kinds(ev)


@pytest.mark.parametrize("day", ["2027-01-01", "2027-01-18", "2027-01-02", "2028-01-03"])
def test_no_trading_on_holidays_weekends_or_beyond_the_calendar(day):
    eng, br, _ = make(last_open=f"{day} 09:45")
    eng.step(ts(f"{day} 10:00:03"))
    assert br.position() is None


def test_late_signal_is_skipped_but_only_logged_once():
    eng, br, ev = make()
    eng.step(ts("2026-12-29 10:02:30"))
    eng.step(ts("2026-12-29 10:02:35"))
    assert br.position() is None and kinds(ev).count("skip") == 1


def test_stale_bars_never_open_a_trade():
    eng, br, ev = make(last_open="2026-12-29 09:30")
    eng.step(ts("2026-12-29 10:00:03"))
    eng.step(ts("2026-12-29 10:03:00"))
    assert br.position() is None and "stale" in kinds(ev)


def test_wide_spread_is_skipped():
    eng, br, ev = make(bid=5999.6, ask=6000.3)
    eng.step(ts("2026-12-29 10:00:03"))
    assert br.position() is None and ev[-1][1]["why"] == "spread"


def test_one_order_attempt_per_bar_even_if_it_fails():
    eng, br, ev = make()
    calls = []

    def boom(*a):
        calls.append(a)
        raise RuntimeError("no reply")
    br.open = boom
    for s in ("03", "05", "07"):
        eng.step(ts(f"2026-12-29 10:00:{s}"))
    assert len(calls) == 1 and "error" in kinds(ev)


def test_restart_does_not_reenter_a_bar_already_traded():
    eng, br, _ = make()
    now = ts("2026-12-29 10:00:03")
    eng.step(now)
    br.close("test", now)
    again = de.Engine(br, rule=eng.rule, log=lambda *a, **k: None)
    again.step(ts("2026-12-29 10:00:20"))
    assert br.position() is None


def test_rule_exit_is_caught_up_after_downtime():
    eng, br, _ = make(last_open="2026-12-29 10:45", side=None, exit_=True)
    br.open("buy", 0.1, 5950.0, ts("2026-12-29 10:00:03"))
    eng.step(ts("2026-12-29 11:07:00"))
    assert br.position() is None and br.deals()[-1].reason == "rule"


def test_exit_bars_before_entry_are_ignored():
    eng, br, _ = make(last_open="2026-12-29 10:15", side=None)
    eng.rule = lambda b: ([], pd.DataFrame({"buy": b.index < ts("2026-12-29 10:00"), "sell": False}, index=b.index))
    br.open("buy", 0.1, 5950.0, ts("2026-12-29 10:00:03"))
    eng.step(ts("2026-12-29 10:30:03"))
    assert br.position() is not None


@pytest.mark.parametrize("now", ["2026-12-29 15:59:01", "2026-12-29 17:30", "2026-12-30 08:00", "2027-11-26 12:59:01"])
def test_flat_before_the_close_and_any_time_outside_hours(now):
    eng, br, _ = make(side=None)
    br.open("buy", 0.1, 5950.0, ts("2026-12-29 15:00:03"))
    eng.step(ts(now))
    assert br.position() is None and br.deals()[-1].reason == "eod"


def test_position_without_a_stop_is_closed():
    eng, br, _ = make(side=None)
    br.open("buy", 0.1, 0.0, ts("2026-12-29 10:00:03"))
    eng.step(ts("2026-12-29 10:01"))
    assert br.position() is None and br.deals()[-1].reason == "no_stop"


def test_foreign_position_on_the_symbol_blocks_entry():
    eng, br, ev = make()
    br.foreign = True
    eng.step(ts("2026-12-29 10:00:03"))
    assert br.position() is None and ev[-1][1]["why"] == "other_position"


@pytest.mark.parametrize("deals,why", [
    ([("2026-12-29 09:35", -15.0)], "daily_loss"),
    ([("2026-12-28 10:00", -14.0), ("2026-12-28 12:00", -16.0)], "weekly_loss"),
    ([("2026-12-28 10:00", 100.0), ("2026-12-28 11:00", -90.0)], "max_drawdown"),
])
def test_kill_switches_use_the_virtual_500(deals, why):
    eng, br, ev = make()
    br._deals = [de.Deal(ts(t), p, "x") for t, p in deals]
    eng.step(ts("2026-12-29 10:00:03"))
    assert br.position() is None and ev[-1][1]["why"] == why


def test_account_state_starts_at_500_and_ignores_older_deals():
    s = de.account_state([de.Deal(ts("2026-12-24 10:30"), 999.0, "x"), de.Deal(ts("2026-12-28 10:30"), 5.0, "x")],
                         ts("2026-12-29 10:00"), 500.0, de.START)
    assert s == {"equity": 505.0, "peak_equity": 505.0, "day_start_equity": 505.0, "week_start_equity": 500.0}


def test_paper_stop_fills_at_the_worse_price():
    eng, br, _ = make(side=None)
    br.open("buy", 0.1, 5990.0, ts("2026-12-29 10:00:03"))
    br.tick_fn = lambda: (5980.0, 5980.4)
    eng.step(ts("2026-12-29 10:05"))
    assert br.position() is None and br.deals()[-1].profit == pytest.approx((5980.0 - 6000.2) * 0.1)


# ---- ตัวเชื่อม MT5: ใช้โมดูลปลอม ----
class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO, TRADE_ACTION_DEAL, ORDER_TYPE_BUY, ORDER_TYPE_SELL = 0, 1, 0, 1
    ORDER_TIME_GTC, ORDER_FILLING_IOC, TRADE_RETCODE_DONE = 0, 1, 10009
    POSITION_TYPE_BUY, DEAL_ENTRY_IN = 0, 0

    def __init__(self, mode=0, positions=()):
        self.mode, self.positions, self.sent = mode, positions, []

    def account_info(self):
        return SimpleNamespace(trade_mode=self.mode)

    def symbol_info_tick(self, s):
        return SimpleNamespace(bid=6000.0, ask=6000.4, time=1)

    def symbol_info(self, s):
        return SimpleNamespace(digits=1)

    def positions_get(self, symbol):
        return self.positions

    def order_send(self, req):
        self.sent.append(req)
        return SimpleNamespace(retcode=10009, price=6000.4, order=1)


def mt5_broker(fake):
    br = DemoBroker.__new__(DemoBroker)
    br.mt5, br.server_time, br.symbol = fake, "ny7", "US500"
    return br


def test_mt5_order_carries_stop_and_own_magic():
    f = FakeMT5()
    mt5_broker(f).open("buy", 0.1, 5960.44, None)
    assert f.sent[0]["sl"] == 5960.4 and f.sent[0]["magic"] == de.MAGIC and f.sent[0]["volume"] == 0.1


def test_mt5_refuses_to_send_when_the_account_is_not_demo():
    f = FakeMT5(mode=2)
    with pytest.raises(RuntimeError):
        mt5_broker(f).open("buy", 0.1, 5960.0, None)
    assert f.sent == []


def test_mt5_close_targets_only_our_position():
    ours = SimpleNamespace(magic=de.MAGIC, ticket=7, type=0, volume=0.1, price_open=6000.0, sl=5960.0, time=1798556400)
    other = SimpleNamespace(magic=0, ticket=8, type=0, volume=1.0, price_open=1.0, sl=0.0, time=1798556400)
    f = FakeMT5(positions=(other, ours))
    br = mt5_broker(f)
    assert br.has_foreign_position()
    br.close("rule", None)
    assert f.sent[0]["position"] == 7 and f.sent[0]["type"] == f.ORDER_TYPE_SELL


def test_mt5_unknown_positions_raise_instead_of_looking_flat():
    with pytest.raises(RuntimeError):
        mt5_broker(FakeMT5(positions=None)).position()


# ---- ตัวรัน ----
def test_runner_defaults_to_paper_and_needs_an_explicit_flag(monkeypatch):
    from scripts import demo_bot
    assert demo_bot.parse([]).send_demo_orders is False
    assert demo_bot.parse(["--send-demo-orders"]).send_demo_orders is True


def test_stop_file_closes_everything_and_ends_the_loop(tmp_path):
    from scripts import demo_bot
    eng, br, ev = make(side=None)
    br.open("buy", 0.1, 5950.0, ts("2026-12-29 10:00:03"))
    (tmp_path / "STOP").touch()
    demo_bot.loop(eng, tmp_path, clock=lambda: ts("2026-12-29 10:05"), sleep=lambda s: None)
    assert br.position() is None and br.deals()[-1].reason == "stop_file"


def test_loop_survives_errors_and_retries(tmp_path):
    from scripts import demo_bot
    eng, br, ev = make(side=None)
    seen = []

    def step(now):
        seen.append(now)
        if len(seen) == 3:
            (tmp_path / "STOP").touch()
        raise RuntimeError("mt5 down")
    eng.step = step
    demo_bot.loop(eng, tmp_path, clock=lambda: ts("2026-12-29 10:05"), sleep=lambda s: None)
    assert len(seen) == 3 and kinds(ev).count("error") == 1


def test_stop_file_keeps_trying_until_the_close_succeeds(tmp_path):
    from scripts import demo_bot
    eng, br, _ = make(side=None)
    br.open("buy", 0.1, 5950.0, ts("2026-12-29 10:00:03"))
    (tmp_path / "STOP").touch()
    real, tries = br.close, []

    def flaky(*a):
        tries.append(1)
        if len(tries) < 3:
            raise RuntimeError("requote")
        return real(*a)
    br.close = flaky
    demo_bot.loop(eng, tmp_path, clock=lambda: ts("2026-12-29 10:05"), sleep=lambda s: None)
    assert br.position() is None and len(tries) == 3


def test_second_copy_cannot_start(tmp_path):
    from scripts import demo_bot
    with demo_bot.single_instance(tmp_path):
        with pytest.raises(SystemExit):
            with demo_bot.single_instance(tmp_path):
                pass


def test_christmas_2026_is_closed():
    assert de.close_minute("2026-12-25") is None


def test_order_check_builds_the_real_request_without_sending():
    f = FakeMT5()
    f.checked = []
    f.order_check = lambda r: f.checked.append(r) or SimpleNamespace(retcode=0, comment="Done")
    assert mt5_broker(f).try_order() == (0, "Done")
    assert f.checked[0]["sl"] < 6000 and f.checked[0]["volume"] == 0.1 and f.sent == []
