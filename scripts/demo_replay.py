"""ตรวจว่าบอท demo ตัดสินใจตรงกับผลจำลองเดิม (US500 ทุน 500 ช่วง DEV) ไม่ต่อ MT5 ไม่ใช่การทดสอบกฎใหม่
    python -m scripts.demo_replay"""
from pathlib import Path

import numpy as np
import pandas as pd

from bot import demo_engine as de
from bot.data import load_bars
from bot.strategies import session
from scripts import group_report as g
from scripts import hold_compare as hc


def expected(data) -> pd.DataFrame:
    """ไม้ที่ผลจำลองเดิมเปิดที่ทุน 500 (portfolio เดิมไม่คืนรายไม้ จึงรันเงื่อนไขเดียวกันทีละไม้)"""
    spec, bars, sets, spread, swap, cost = data
    trades = hc.simulate(bars, *sets["plain"], spread, swap, "daily")
    rm, deals, rows = de.RiskManager(de.RiskLimits()), [], []
    for t in trades:
        s = de.account_state(deals, t["entry_time"], de.CAPITAL, g.FROM)
        ok, _ = rm.can_open(**s, open_positions=0)
        lots = rm.position_size(s["equity"], t["dist"], spec, price=t["entry"])
        if ok and lots > 0:
            pnl = t["pnl_unit"] * lots * spec.contract_size
            deals.append(de.Deal(t["exit_time"], pnl, t["reason"]))
            rows.append({"entry": t["entry_time"], "side": t["side"], "lots": lots, "pnl": pnl, "reason": t["reason"]})
    return pd.DataFrame(rows)


def replay(data) -> tuple[pd.DataFrame, list]:
    spec, bars, sets, spread, _, _ = data
    signals, exits = sets["plain"]
    sig = {s.time: s for s in signals}
    inside, last, days = hc.in_hours(bars.index, 15)
    local = bars.index.tz_convert(session.NY)
    ends = {days[i]: local[i].hour * 60 + local[i].minute + 15 for i in np.flatnonzero(last)}
    now_i, quote = 0, 0.0
    br = de.PaperBroker(lambda: bars.iloc[max(0, now_i - 60):now_i + 1],
                        lambda: (quote - spread / 2, quote + spread / 2), spec.contract_size)
    events = []
    eng = de.Engine(br, rule=lambda b: ([sig[b.index[-1]]] if b.index[-1] in sig else [], exits.loc[b.index]),
                    log=lambda k, **d: events.append((k, d)), start=g.FROM, close_minute=ends.get)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    for i in np.flatnonzero(inside):
        p = br.position()
        if p and p.stop > 0 and (l[i] <= p.stop if p.side == "buy" else h[i] >= p.stop):
            raw = min(p.stop, o[i]) if p.side == "buy" else max(p.stop, o[i])
            br.close("stop", bars.index[i], raw - (1 if p.side == "buy" else -1) * spread / 2)
        now_i, quote = i, c[i] if last[i] else (o[i + 1] if i + 1 < len(o) else c[i])
        eng.step(bars.index[i] + de.BAR)
    return pd.DataFrame([{"entry": d.entry_time, "pnl": d.profit, "reason": d.reason} for d in br.deals()]), events


def window_matches(bars: pd.DataFrame, n: int = 3000, samples: int = 40) -> int:
    """กฎที่คำนวณจาก n แท่งล่าสุด (แบบที่บอทใช้) ต้องให้คำตอบเดียวกับคำนวณจากข้อมูลทั้งหมด"""
    signals, exits = session.noise(de.SYMBOL, bars)
    by_time = {s.time: (s.side, round(s.stop_distance, 6)) for s in signals}
    rng = np.random.default_rng(0)
    picks = list(rng.choice([bars.index.get_loc(t) for t in by_time if bars.index.get_loc(t) >= n], samples // 2, False))
    picks += list(rng.integers(n, len(bars), samples // 2))
    bad = 0
    for i in picks:
        part = bars.iloc[i - n + 1:i + 1]
        sg, ex = session.noise(de.SYMBOL, part)
        got = {s.time: (s.side, round(s.stop_distance, 6)) for s in sg}.get(part.index[-1])
        bad += got != by_time.get(part.index[-1]) or not ex.iloc[-20:].equals(exits.loc[part.index[-20:]])
    return bad


def main() -> None:
    data = g.load("INDEX", Path("data"), [de.SYMBOL], {}, 1.0)[de.SYMBOL]
    want = expected(data)
    cap = de.MAX_LOTS
    for name, limit in (("ไม่จำกัด lot (ต้องตรงทุกไม้)", 500.0), (f"จำกัด {cap} lot (แบบที่ใช้จริง)", cap)):
        de.MAX_LOTS = limit
        got, events = replay(data)
        both = want.merge(got, on="entry", how="outer", suffixes=("_sim", "_bot"), indicator=True)
        off = (both["_merge"] != "both") | ((both["pnl_sim"] - both["pnl_bot"]).abs() > 0.01)
        print(f"\n{name}: จำลอง {len(want)} ไม้ {want['pnl'].sum():.2f} USD · บอท {len(got)} ไม้ "
              f"{got['pnl'].sum():.2f} USD · ต่างกัน {off.sum()} ไม้")
        if limit != cap and off.any():
            print(both[off].to_string())
    print("lot ที่จำลองใช้:", want["lots"].value_counts().to_dict())
    print(pd.Series([d.get("why", k) for k, d in events]).value_counts().to_string())
    full = load_bars(de.SYMBOL, "M15", Path("data"))
    print("หน้าต่าง 3,000 แท่งไม่ตรงกับข้อมูลเต็ม:", window_matches(full[full.index < g.HOLDOUT_START]), "จาก 40 จุด")


if __name__ == "__main__":
    main()
