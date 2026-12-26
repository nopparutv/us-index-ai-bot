"""กฎ noise กับหุ้น CFD 24 ชม. ของ Pepperstone ทุนก้อนเดียว ซื้อเฉพาะตัวที่มีสัญญาณ (ล็อกใน RULES.md)
    python -m scripts.stocks export --server-time ny7   # บนเครื่องที่มี MT5: ดึง M15 และ spec ไม่พิมพ์ราคา
    python -m scripts.stocks run                        # backtest ช่วง DEV"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bot import backtest
from bot.data import load_bars, load_spec, save_bars, save_spec, trim_sparse
from bot.risk import RiskLimits, RiskManager
from bot.strategies import session
from scripts.noise_extra import HOLDOUT_START
from scripts.portfolio import pool
from scripts.run_backtest import GATE, sharpe

ROOT = Path("data/us24")
UNIVERSE = Path(__file__).resolve().parent.parent / "config" / "us24_universe.txt"
COMMISSION_ROUND_TRIP = 0.04  # USD ต่อหุ้น (0.02 ต่อฝั่ง)
MIN_T = 2.7


def universe() -> list[str]:
    return UNIVERSE.read_text().split()


def export(server_time: str) -> None:
    from bot.mt5_broker import MT5Broker
    br = MT5Broker(server_time, demo_only=True)
    mt5 = br.mt5
    rows = []
    for sym in universe():
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        try:
            bars = br.bars(sym, "M15", 99990)
            spec = br.spec(sym)
        except (RuntimeError, ZeroDivisionError, AttributeError, KeyError) as e:
            rows.append({"sym": sym, "error": str(e)})
            continue
        dev = bars[bars.index < HOLDOUT_START]
        row = {"sym": sym, "first": bars.index[0].date(), "dev_bars": len(dev),
               "contract": spec.contract_size, "vol_min": spec.volume_min}
        if len(dev):
            spread = float(dev["spread"].median()) * info.point
            row["dev_spread"] = round(spread, 4)
            row["dev_spread_bps"] = round(spread / float(dev["close"].median()) * 1e4, 1)
        save_bars(bars, sym, "M15", ROOT)
        save_spec(spec, sym, {"point": info.point}, ROOT)
        rows.append(row)
    mt5.shutdown()
    table = pd.DataFrame(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "coverage.csv", index=False)
    print(table.to_string(index=False))


def close_same_day(bars: pd.DataFrame, signals: list, exits: pd.DataFrame,
                   open_: int = session.OPEN, close: int = session.CLOSE):
    """ช่วงก่อนมีเทรด 24 ชม. (และวันปิดเร็ว) ไม่มีแท่งหลังตลาดปิด ออกที่ราคาปิดแท่งสุดท้ายของวันแทนราคาเปิดวันถัดไป
    โดยแทรกแท่งราคาคงที่ต่อท้าย ซึ่ง backtest ใช้เป็นราคา fill"""
    local = bars.index.tz_convert(session.NY)
    mins = pd.Series(local.hour * 60 + local.minute, index=bars.index)
    inside = mins[(mins >= open_) & (mins < close)]
    last = pd.DatetimeIndex(inside.index.to_series().groupby(inside.index.tz_convert(session.NY).date).max())
    pos = bars.index.get_indexer(last)
    days = pd.Series(local.date, index=bars.index)
    lonely = last[[p + 1 >= len(bars) or days.iloc[p + 1] != days.iloc[p] for p in pos]]
    flat = bars.loc[lonely].copy()
    for col in ("open", "high", "low"):
        flat[col] = flat["close"]
    flat.index = lonely + pd.Timedelta(minutes=15)
    flat_exits = pd.DataFrame({"buy": True, "sell": True}, index=flat.index)
    exits = exits.copy()
    exits.loc[lonely] = True
    signals = [s for s in signals if s.time not in set(lonely)]
    return pd.concat([bars, flat]).sort_index(), signals, pd.concat([exits, flat_exits]).sort_index()


def symbol_trades(sym: str, mult: float, root: Path | None = None, commission: float = COMMISSION_ROUND_TRIP,
                  open_: int = session.OPEN, close: int = session.CLOSE, floor: float = 0.0):
    """ไม้ทั้งหมดของ symbol บนช่วง DEV (ทุนสมมติใหญ่ ไม่มี kill switch แล้วค่อยจัดขนาดใน pool)"""
    root = root or ROOT
    spec, extra = load_spec(sym, root)
    bars = load_bars(sym, "M15", root)
    bars = bars[bars.index < HOLDOUT_START]
    if len(bars) < 1000:
        return None
    bars = trim_sparse(bars)
    spread = max(float(bars["spread"].median()), 1.0 if commission == 0 else 0.0) * extra["point"] + commission
    spread = max(spread, floor)
    signals, exits = session.noise(sym, bars, open_=open_, close=close)
    price = float(bars["close"].median())
    bars, signals, exits = close_same_day(bars, signals, exits, open_, close)
    limits = RiskLimits(max_drawdown_pct=100.0, max_daily_loss_pct=100.0, max_weekly_loss_pct=100.0)
    trades, _ = backtest.run(bars, signals, spec, RiskManager(limits), 1e7, spread * mult, exits)
    return spec, trades, spread / price, bars.index[0]


def run() -> None:
    syms = [s for s in universe() if (ROOT / f"{s}_M15.csv").exists()]
    for mult in (1.0, 1.5):
        found = {s: r for s in syms if (r := symbol_trades(s, mult)) is not None and r[1]}
        order = sorted(found, key=lambda s: found[s][2])  # ต้นทุนต่อราคาต่ำสุดได้สิทธิ์ก่อน
        specs = {s: found[s][0] for s in order}
        trades = [t for s in order for t in found[s][1]]
        start = min(found[s][3] for s in order)
        years = (HOLDOUT_START - start).days / 365.25
        print(f"\n=== spread x{mult}: ใช้ {len(order)} จาก {len(universe())} ตัว · {start.date()} ถึง {HOLDOUT_START.date()} "
              f"({years:.2f} ปี) ===")
        net_bps = pd.Series([(t.pnl / (t.lots * specs[t.symbol].contract_size)) / t.entry * 1e4 for t in trades])
        cost_bps = pd.Series([found[t.symbol][2] * mult * 1e4 for t in trades])
        overnight = sum(t.entry_time.date() != t.exit_time.date() for t in trades)
        print(f"ทุกสัญญาณ {len(trades)} ไม้: เฉลี่ยสุทธิ {net_bps.mean():.1f} bps · ก่อนต้นทุน "
              f"{(net_bps + cost_bps).mean():.1f} bps · ต้นทุน {cost_bps.mean():.1f} bps · ข้ามคืน {overnight} ไม้")
        for equity in (100000.0, 370.0):
            r = pool(trades, specs, equity, 3)
            by = r.pop("by_symbol")
            t_stat = r["sharpe"] * np.sqrt(years)
            ok = (r["sharpe"] > GATE["sharpe"] and r["max_dd_pct"] < GATE["max_dd_pct"]
                  and r["trades"] >= GATE["min_trades"])
            halves = []
            for half in (sorted(order)[0::2], sorted(order)[1::2]):
                sub = [t for t in trades if t.symbol in half]
                halves.append(pool(sub, specs, equity, 3)["net"] if sub else 0.0)
            print(f"ทุน {equity:,.0f}: {r} · t={t_stat:.2f} · กำไรครึ่งรายชื่อ {halves}")
            if equity == 100000.0:
                print(f"ผ่านด่าน 1: {ok} · ผ่านเงื่อนไขกันโชค (t>={MIN_T} และสองครึ่งกำไร): "
                      f"{bool(t_stat >= MIN_T and min(halves) > 0)}")
                if len(by):
                    print(f"symbol ที่ได้เทรด {len(by)} · กำไร {int((by['sum'] > 0).sum())} ขาดทุน "
                          f"{int((by['sum'] <= 0).sum())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "run"])
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    a = ap.parse_args()
    export(a.server_time) if a.cmd == "export" else run()


if __name__ == "__main__":
    main()
