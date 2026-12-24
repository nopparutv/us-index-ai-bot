"""กฎ noise กับสินค้าโภคภัณฑ์ของ Pepperstone ทุนก้อนเดียว ซื้อเฉพาะตัวที่มีสัญญาณ (ล็อกใน RULES.md)
    python -m scripts.commodities export --server-time ny7   # ดึงรายชื่อ M15 spread เวลาซื้อขาย ไม่พิมพ์ราคา
    python -m scripts.commodities run                        # backtest ช่วง DEV"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bot.data import save_bars, save_spec
from bot.strategies import session
from scripts import stocks
from scripts.noise_extra import HOLDOUT_START
from scripts.portfolio import pool
from scripts.run_backtest import GATE

ROOT = Path("data/commodities")
MIN_SESSION = 120  # นาที
FLOOR = {"XAUUSD": 0.20}  # spread ขั้นต่ำเป็นราคา เท่าที่ใช้ตอนทดสอบทองรอบก่อน


def session_window(index: pd.DatetimeIndex) -> tuple[int, int] | None:
    """ช่วงของ 09:30-16:00 New York ที่สินค้ามีแท่งจริงอย่างน้อย 80% ของวันทำการ ปัดเข้าหา :00/:30"""
    local = index.tz_convert(session.NY)
    local = local[local.dayofweek < 5]
    if not len(local):
        return None
    mins = pd.Series(local.hour * 60 + local.minute)
    share = mins.value_counts() / len(set(local.date))
    live = sorted(m for m in share[share >= 0.8].index if session.OPEN <= m < session.CLOSE)
    if not live:
        return None
    open_, close = -(-live[0] // 30) * 30, (live[-1] + 15) // 30 * 30
    return (open_, close) if close - open_ >= MIN_SESSION else None


def hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def export(server_time: str) -> None:
    from bot.mt5_broker import MT5Broker
    br = MT5Broker(server_time, demo_only=True)
    mt5 = br.mt5
    rows = []
    for info in sorted(mt5.symbols_get(), key=lambda s: s.path):
        if "commodit" not in info.path.lower():
            continue
        sym = info.name
        row = {"sym": sym, "group": info.path.rsplit("\\", 1)[0], "ccy": info.currency_profit, "included": False}
        rows.append(row)
        if info.currency_profit != "USD":  # ตัวเดียวกันที่อ้างอิงสกุลอื่น ไม่นับซ้ำ
            continue
        mt5.symbol_select(sym, True)
        info = mt5.symbol_info(sym)
        try:
            bars = br.bars(sym, "M15", 99990)
            spec = br.spec(sym)
        except (RuntimeError, ZeroDivisionError, AttributeError, KeyError) as e:
            row["error"] = str(e)
            continue
        dev = bars[bars.index < HOLDOUT_START]
        row.update(first=bars.index[0].date(), dev_bars=len(dev), contract=spec.contract_size, vol_min=spec.volume_min)
        if len(dev) < 1000:
            continue
        spread = max(float(dev["spread"].median()), 1.0) * info.point
        window = session_window(dev.index)
        row.update(dev_spread_bps=round(spread / float(dev["close"].median()) * 1e4, 1),
                   session=f"{hhmm(window[0])}-{hhmm(window[1])}" if window else "", included=window is not None)
        save_bars(bars, sym, "M15", ROOT)
        save_spec(spec, sym, {"point": info.point}, ROOT)
    mt5.shutdown()
    table = pd.DataFrame(rows)
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "coverage.csv", index=False)
    print(table.to_string(index=False))


def included() -> dict[str, tuple[int, int]]:
    t = pd.read_csv(ROOT / "coverage.csv")
    t = t[t["included"] & ~t["sym"].str.endswith("-F")]  # -F = สินค้าเดียวกับตัวปกติ
    to_min = lambda x: int(x[:2]) * 60 + int(x[3:])
    return {r.sym: tuple(to_min(x) for x in r.session.split("-")) for r in t.itertuples()}


def groups() -> dict[str, list[str]]:
    """symbol ที่ผ่านคัด แยกตามหมวดของ MT5"""
    t = pd.read_csv(ROOT / "coverage.csv")
    t = t[t["included"] & ~t["sym"].str.endswith("-F")]
    if "group" not in t:
        return {}
    # ใช้ชื่อหมวดเต็ม (ตัดคำนำหน้าที่ซ้ำ) หมวด Forwards จึงไม่ทับหมวดปกติ
    return {str(g).split("Commodities\\")[-1]: list(x["sym"]) for g, x in t.groupby("group")}


def report(name: str, found: dict, syms_total: int, judged: bool) -> None:
    order = sorted(found, key=lambda s: found[s][2])
    specs = {s: found[s][0] for s in order}
    trades = [t for s in order for t in found[s][1]]
    start = min(found[s][3] for s in order)
    years = (HOLDOUT_START - start).days / 365.25
    net = pd.Series([t.pnl / (t.lots * specs[t.symbol].contract_size) / t.entry * 1e4 for t in trades])
    print(f"\n-- {name}: ใช้ {len(order)} จาก {syms_total} ตัว · {start.date()} ถึง {HOLDOUT_START.date()} · "
          f"ทุกสัญญาณ {len(trades)} ไม้ สุทธิเฉลี่ย {net.mean():.1f} bps")
    for equity in (100000.0, 370.0):
        r = pool(trades, specs, equity, 3)
        by = r.pop("by_symbol")
        t_stat = r["sharpe"] * np.sqrt(years)
        halves = []
        for half in [h for h in (sorted(order)[0::2], sorted(order)[1::2]) if h]:
            sub = [t for t in trades if t.symbol in half]
            halves.append(pool(sub, specs, equity, 3)["net"] if sub else 0.0)
        print(f"ทุน {equity:,.0f}: {r} · t={t_stat:.2f} · กำไรครึ่งรายชื่อ {halves}")
        if equity == 100000.0 and judged:
            ok = (r["sharpe"] > GATE["sharpe"] and r["max_dd_pct"] < GATE["max_dd_pct"]
                  and r["trades"] >= GATE["min_trades"])
            print(f"ผ่านด่าน 1: {ok} · ผ่านเงื่อนไขกันโชค: {bool(t_stat >= stocks.MIN_T and min(halves) > 0)}")
            if len(by):
                print(by.round(2).to_string())


def run() -> None:
    windows = included()
    for mult in (1.0, 1.5):
        found = {}
        for s, (open_, close) in windows.items():
            r = stocks.symbol_trades(s, mult, ROOT, 0.0, open_, close, FLOOR.get(s, 0.0))
            if r is not None and r[1]:
                found[s] = (r[0], r[1], r[2] * mult, r[3])
        print(f"\n=== spread x{mult} ===")
        print("สุทธิเฉลี่ยต่อสัญญาณรายตัว (bps):")
        for s, (spec, trades, cost, _) in found.items():
            bps = pd.Series([t.pnl / (t.lots * spec.contract_size) / t.entry * 1e4 for t in trades])
            print(f"  {s}: ไม้ {len(trades)} · สุทธิ {bps.mean():.1f} · ต้นทุน {cost * 1e4:.1f}")
        if not found:
            print("ไม่มีไม้")
            continue
        for name, syms in groups().items():
            inside = {s: found[s] for s in syms if s in found}
            if inside:
                report(f"หมวด {name} (ตัดสินแยกหมวด)", inside, len(syms), True)
        report("สินค้าโภคภัณฑ์รวม (ตัวตัดสิน)", found, len(windows), True)
        stock = {s: r for s in stocks.universe() if (stocks.ROOT / f"{s}_M15.csv").exists()
                 and (r := stocks.symbol_trades(s, mult)) is not None and r[1]}
        if stock:
            report("รวมกับหุ้นสหรัฐฯ (ดูประกอบ)", {**found, **stock}, len(windows) + len(stocks.universe()), False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "run"])
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    a = ap.parse_args()
    export(a.server_time) if a.cmd == "export" else run()


if __name__ == "__main__":
    main()
