"""เทียบทุน 500/1,000/5,000 USD และ ปิดทุกวัน กับ ถือต่อรอสัญญาณ ตามที่ล็อกใน RULES.md อ่านราคาอย่างเดียว
    python -m scripts.hold_compare dev
    python -m scripts.hold_compare forward --server-time ny7 [--upto 2026-12-28]"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bot import indicators
from bot.data import load_bars, load_spec, trim_sparse
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.strategies import session
from bot.strategies.mtf import mtf
from scripts import minute_test, stocks
from scripts.noise_extra import FLOOR, HOLDOUT_START
from scripts.run_backtest import sharpe

CAPITALS = [500.0, 1000.0, 5000.0]
MODES = {"daily": "ปิดทุกวัน", "hold": "ถือต่อ"}
VARIANTS = {"plain": "noise", "filtered": "noise+กรอง", "exits": "กรอง+ขาออกใหม่", "mtf": "หลายกรอบเวลา", "adx": "noise+ADX"}
ADX_N, ADX_MIN = 14, 25
DEV_SYMBOLS = ["US500", "US30", "NAS100", "EURUSD", "GBPUSD", "USDJPY"]
GROUP_NAMES = {"ดัชนี": "INDEX", "ค่าเงิน": "FOREX", "หุ้นสหรัฐฯ": "STOCKS", "สินค้าโภคภัณฑ์": "COMMODITIES"}
START, ROUND1, ROUND2 = "2026-12-28", "2026-12-31", "2027-01-27"
HOLIDAYS = {"2027-01-01", "2027-01-18"}
M1_BARS, M15_BARS = 99000, 40000


def in_hours(index: pd.DatetimeIndex, minutes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(อยู่ในเวลาทำการ, เป็นแท่งสุดท้ายของวันทำการ, วันที่ New York)"""
    local = index.tz_convert(session.NY)
    mins = np.asarray(local.hour * 60 + local.minute)
    inside = (mins >= session.OPEN) & (mins < session.CLOSE) & np.asarray(local.dayofweek < 5)
    days = np.asarray(local.strftime("%Y-%m-%d"))
    last = np.zeros(len(index), bool)
    pos = np.flatnonzero(inside)
    if len(pos):
        ends = pos[np.concatenate([days[pos][1:] != days[pos][:-1], [True]])]
        last[ends] = True
        # แท่งท้ายข้อมูลของวันที่ยังไม่จบไม่ใช่แท่งปิดตลาด
        if mins[pos[-1]] + minutes < session.CLOSE - 30:
            last[pos[-1]] = False
    return inside, last, days


def simulate(bars: pd.DataFrame, signals: list, exits: pd.DataFrame, spread: float, swap: dict, mode: str) -> list[dict]:
    """ไม้สมมติของ symbol เดียว กติกาเดียวกับ backtest.run (เข้าเปิดแท่งถัดไป stop ก่อน ออกตามกฎที่เปิดแท่งถัดไป)
    ต่อหน่วยราคา ไม้ที่ยังไม่ปิดมี exit_time = None"""
    o, h, l, c = (bars[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    idx = bars.index
    inside, last, days = in_hours(idx, session._bar_minutes(bars))
    out = {side: exits[side].reindex(idx).fillna(False).to_numpy(dtype=bool) & inside & ~last for side in ("buy", "sell")}
    sig = {}
    for s in signals:
        i = idx.get_loc(s.time)
        if inside[i] and not last[i] and i + 1 < len(idx) and inside[i + 1] and days[i + 1] == days[i] \
                and days[i] not in HOLIDAYS:
            sig[i] = s
    order = sorted(sig)
    trades, free_from = [], 0
    for i in order:
        if i < free_from:
            continue
        s, e = sig[i], i + 1
        sgn = 1 if s.side == "buy" else -1
        entry = o[e] + sgn * spread / 2
        stop = entry - sgn * s.stop_distance
        x, price, why = None, None, ""
        for j in range(e, len(idx)):
            if (l[j] <= stop) if sgn > 0 else (h[j] >= stop):
                x, price, why = j, (min(stop, o[j]) if sgn > 0 else max(stop, o[j])), "stop"
            elif mode == "daily" and last[j]:
                x, price, why = j, c[j], "close"
            elif out[s.side][j] and j + 1 < len(idx):
                x, price, why = j + 1, o[j + 1], "rule"
            if x is not None:
                break
        t = {"side": s.side, "entry_time": idx[e], "entry": entry, "dist": s.stop_distance, "exit_time": None,
             "pnl_unit": None, "reason": ""}
        if x is not None:
            nights = (idx[x].date() - idx[e].date()).days
            per = (swap.get("swap_long", 0.0) + entry * swap.get("swap_long_pct", 0.0) / 36000) if sgn > 0 else (
                swap.get("swap_short", 0.0) + entry * swap.get("swap_short_pct", 0.0) / 36000)
            t.update(exit_time=idx[x], reason=why, pnl_unit=sgn * (price - sgn * spread / 2 - entry) - nights * per)
        trades.append(t)
        if x is None:
            break
        free_from = x - 1 if why == "rule" else x  # สัญญาณของแท่งที่สั่งออกกลับทิศได้ เหมือน backtest.run
    return trades


def portfolio(trades: list[dict], specs: dict[str, SymbolSpec], closes: dict[str, pd.Series], capital: float,
              days: list[str]) -> tuple[pd.DataFrame, int, int]:
    """trades เรียงตามสิทธิ์แล้ว (เวลาเข้า, ต้นทุน) -> ตารางสรุปรายวัน, จำนวนไม้ที่เปิด, ที่ข้าม"""
    rm = RiskManager(RiskLimits())
    equity = peak = day_start = week_start = capital
    day = week = None
    open_, done, taken, skipped, rows = [], [], 0, 0, []
    ends = [pd.Timestamp(f"{d} 16:00", tz=session.NY).tz_convert("UTC") for d in days]
    queue = sorted(trades, key=lambda t: (t["entry_time"], t["cost"]))
    k = 0

    def close_until(t):
        nonlocal equity, peak
        for p in sorted([p for p in open_ if p[0]["exit_time"] is not None and p[0]["exit_time"] <= t],
                        key=lambda p: p[0]["exit_time"]):
            tr, lots = p
            pnl = tr["pnl_unit"] * lots * specs[tr["symbol"]].contract_size
            equity += pnl
            peak = max(peak, equity)
            done.append((tr, pnl))
            open_.remove(p)

    for d, end in zip(days, ends):
        before, opened = len(done), 0
        while k < len(queue) and queue[k]["entry_time"] <= end:
            t = queue[k]
            k += 1
            close_until(t["entry_time"])
            d0, w0 = t["entry_time"].date(), t["entry_time"].isocalendar()[:2]
            if d0 != day:
                day, day_start = d0, equity
            if w0 != week:
                week, week_start = w0, equity
            ok, _ = rm.can_open(equity=equity, peak_equity=peak, day_start_equity=day_start,
                                week_start_equity=week_start, open_positions=len(open_))
            spec = specs[t["symbol"]]
            notional = sum(o["entry"] * lots * specs[o["symbol"]].contract_size for o, lots in open_)
            lots = rm.position_size(equity, t["dist"], spec, price=t["entry"], open_notional=notional)
            if not ok or lots <= 0 or any(o["symbol"] == t["symbol"] for o, _ in open_):
                skipped += 1
                continue
            open_.append((t, lots))
            opened += 1
        close_until(end)
        unreal = 0.0
        for tr, lots in open_:
            seen = closes[tr["symbol"]][:end]
            sgn = 1 if tr["side"] == "buy" else -1
            unreal += sgn * (float(seen.iloc[-1]) - tr["entry"]) * lots * specs[tr["symbol"]].contract_size
        closed = done[before:]
        taken += opened
        rows.append({"date": d, "opened": opened, "closed": len(closed),
                     "wins": sum(p > 0 for _, p in closed), "realized": round(sum(p for _, p in closed), 2),
                     "open_now": len(open_), "unrealized": round(unreal, 2), "equity": round(equity + unreal, 2)})
    return pd.DataFrame(rows), taken, skipped


def adx_filter(signals: list, m15: pd.DataFrame) -> list:
    """เหลือเฉพาะสัญญาณของวันที่ ADX รายวัน ณ สิ้นวันทำการก่อนหน้า >= ADX_MIN"""
    inside, _, days = in_hours(m15.index, 15)
    daily = m15[inside].groupby(days[inside]).agg({"high": "max", "low": "min", "close": "last"})
    strength = indicators.adx(daily, ADX_N).shift(1)
    day = lambda s: s.time.tz_convert(session.NY).strftime("%Y-%m-%d")
    return [s for s in signals if strength.get(day(s), np.nan) >= ADX_MIN]


def build(sym: str, base: pd.DataFrame, m15: pd.DataFrame, spread: float, minute: bool) -> dict:
    """สัญญาณและเงื่อนไขออกของทุกแบบ (แท่งวันของ ADX สร้างจาก m15)"""
    history = minute_test.patch_edges(base, session.OPEN, session.CLOSE) if minute else base
    signals, exits = session.noise(sym, history, step=1 if minute else 30)
    signals = [s for s in signals if s.time in base.index]
    kept = minute_test.filter_signals(signals, base)
    own = minute_test.user_exits(kept, base, session.OPEN, session.CLOSE, minute_test.MIN_STOP_SPREADS * spread)
    multi = mtf(sym, base, m15, minute_test.MIN_STOP_SPREADS * spread)
    return {"plain": (signals, exits), "filtered": (kept, exits), "exits": own, "mtf": multi,
            "adx": (adx_filter(signals, m15), exits)}


def results(data: dict, days: list[str], groups: dict[str, str] | None = None, variants=VARIANTS) -> dict:
    """data[sym] = (spec, bars, {variant: (signals, exits)}, spread, swap, cost)
    -> {(กลุ่ม, variant, mode, capital): ...} แต่ละกลุ่มเป็นพอร์ตแยกด้วยทุนเต็มของตัวเอง "รวม" = พอร์ตเดียวทุกตัว"""
    specs = {s: v[0] for s, v in data.items()}
    closes = {s: v[1]["close"] for s, v in data.items()}
    names = {"รวม": set(data)}
    for sym, group in (groups or {}).items():
        if sym in data:
            names.setdefault(group, set()).add(sym)
    out = {}
    for variant in variants:
        for mode in MODES:
            trades = []
            for sym, (spec, bars, sets, spread, swap, cost) in data.items():
                signals, exits = sets[variant]
                for t in simulate(bars, signals, exits, spread, swap, mode):
                    t.update(symbol=sym, cost=cost)
                    trades.append(t)
            for name, members in names.items():
                sub = [t for t in trades if t["symbol"] in members]
                for capital in CAPITALS:
                    out[name, variant, mode, capital] = portfolio(sub, specs, closes, capital, days)
    return out


def swap_of(extra: dict) -> dict:
    out = {k: extra[k] for k in ("swap_long_pct", "swap_short_pct") if k in extra}
    out.update({k.replace("_price", ""): extra[k] for k in ("swap_long_price", "swap_short_price") if k in extra})
    if "swap_long_pct" not in extra and extra.get("swap_mode") in (5, 6):
        # spec ที่ export ก่อนรองรับ swap แบบ % ต่อปี (เหมือน run_backtest)
        out["swap_long_pct"], out["swap_short_pct"] = -extra["swap_long_raw"], -extra["swap_short_raw"]
    return out


def dev() -> None:
    raw = {}
    for sym in DEV_SYMBOLS:
        spec, extra = load_spec(sym)
        bars = trim_sparse(load_bars(sym, "M15"))
        bars = bars[bars.index < HOLDOUT_START]  # ตัดก่อนคำนวณ
        spread = FLOOR[sym]
        if sym not in ("US500", "US30", "NAS100") and "spread" in bars:
            spread = max(spread, float(bars["spread"].median()) * extra.get("point", 0))
        swap = swap_of(extra)
        if not swap:
            print(f"คำเตือน: {sym} ไม่มีค่า swap ในไฟล์ spec ผลแบบถือต่อจะดีเกินจริง")
        raw[sym] = (spec, bars, spread, swap)
    start = max(b.index[0] for _, b, _, _ in raw.values())
    days = sorted({d for _, b, _, _ in raw.values() for d in in_hours(b.index[b.index >= start], 15)[2]
                   if pd.Timestamp(d).dayofweek < 5 and pd.Timestamp(d, tz="UTC") < HOLDOUT_START})
    print(f"ช่วง DEV {days[0]} ถึง {days[-1]} ({len(days)} วัน) · {' '.join(raw)}")
    for mult in (1.0, 1.5):
        data = {}
        for sym, (spec, bars, spread, swap) in raw.items():
            sets = build(sym, bars, bars, spread * mult, False)
            sets = {v: ([s for s in sg if s.time >= start], ex) for v, (sg, ex) in sets.items()}
            data[sym] = (spec, bars, sets, spread * mult, swap, spread * mult / float(bars["close"].median()))
        rows = []
        for (_, variant, mode, capital), (daily, taken, skipped) in results(data, days).items():
            curve = pd.Series(daily["equity"].to_numpy(), index=pd.DatetimeIndex(daily["date"]).tz_localize("UTC"))
            curve = pd.concat([pd.Series([capital], index=[curve.index[0] - pd.Timedelta(days=1)]), curve])
            peak = curve.cummax()
            rows.append({"แบบ": VARIANTS[variant], "วิธี": MODES[mode], "ทุน": int(capital), "ไม้": taken,
                         "ข้าม": skipped, "กำไร": round(float(curve.iloc[-1] - capital), 2),
                         "%": round(float(curve.iloc[-1] / capital - 1) * 100, 1),
                         "DD%": round(float(((peak - curve) / peak).max() * 100), 1),
                         "Sharpe": round(sharpe(curve), 2)})
        print(f"\n=== DEV spread x{mult} ===\n{pd.DataFrame(rows).to_string(index=False)}")


def fetch(br, sym: str, group: str, since: pd.Timestamp, until: pd.Timestamp):
    info, spec = br.mt5.symbol_info(sym), br.spec(sym)
    bars = br.bars(sym, "M1", M1_BARS)
    bars = bars[bars.index < until]
    window = bars[bars.index >= since]
    window = window[in_hours(window.index, 1)[0]]
    if window.empty:
        raise RuntimeError("ไม่มีแท่ง M1 ในช่วงรอบ")
    commission = stocks.COMMISSION_ROUND_TRIP if group == "หุ้นสหรัฐฯ" else 0.0
    spread = max(float(window["spread"].median()), 1.0) * info.point + commission
    if info.swap_mode == br.mt5.SYMBOL_SWAP_MODE_POINTS:
        swap = {"swap_long": -info.swap_long * info.point, "swap_short": -info.swap_short * info.point}
    elif info.swap_mode in (5, 6):
        swap = {"swap_long_pct": -info.swap_long, "swap_short_pct": -info.swap_short}
    else:
        swap = {} if info.swap_mode == 0 else None
    sets = build(sym, bars, br.bars(sym, "M15", M15_BARS), spread, True)
    sets = {v: ([s for s in sg if s.time >= since], ex) for v, (sg, ex) in sets.items()}
    part = bars[bars.index >= since]
    return (spec, part, sets, spread, swap, spread / float(window["close"].median()))


def forward(server_time: str, upto: str | None, out_dir: str) -> None:
    now = pd.Timestamp.now(tz="UTC")
    all_days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(START, ROUND2)]
    ended = [d for d in all_days if d not in HOLIDAYS and pd.Timestamp(f"{d} 16:00", tz=session.NY) <= now]
    days = [d for d in ended if upto is None or d <= upto]
    if not days:
        raise SystemExit(f"ยังไม่มีวันที่จบ (วันแรก {START} จบ 04:00 น. ของวันถัดไปตามเวลาไทย)")
    since = pd.Timestamp(f"{START} 00:00", tz=session.NY).tz_convert("UTC")
    until = pd.Timestamp(f"{days[-1]} 16:00", tz=session.NY).tz_convert("UTC")

    from bot.mt5_broker import MT5Broker
    br = MT5Broker(server_time, demo_only=True)
    pending, data, reasons = dict(minute_test.universe()), {}, {}
    for attempt in range(minute_test.RETRIES + 1):
        if attempt:
            time.sleep(minute_test.RETRY_WAIT)
        for sym, group in list(pending.items()):
            br.mt5.symbol_select(sym, True)
            try:
                data[sym] = fetch(br, sym, group, since, until)
                del pending[sym]
            except (RuntimeError, ZeroDivisionError, AttributeError, KeyError) as e:
                reasons[sym] = f"{type(e).__name__}: {e}"
        if not pending:
            break
    br.mt5.shutdown()
    unknown = [s for s, v in data.items() if v[4] is None]
    data = {s: (v if v[4] is not None else (*v[:4], {}, v[5])) for s, v in data.items()}
    print(f"สรุปถึง {days[-1]} · มีข้อมูล {len(data)} ตัว · ไม่มี {len(pending)} ตัว")
    if pending:
        print("ไม่มีข้อมูล: " + " · ".join(f"{s} ({reasons[s]})" for s in pending))
    if unknown:
        print(f"swap แปลงไม่ได้ (คิดเป็น 0): {' '.join(unknown)}")

    universe = minute_test.universe()
    res = results(data, days, {s: GROUP_NAMES[g] for s, g in universe.items()},
                  [v for v in VARIANTS if v != "adx"])  # เจ้าของโปรเจกต์หยุด ADX เมื่อ 25 ธ.ค.
    rows, detail = [], []
    for (group, variant, mode, capital), (daily, taken, skipped) in res.items():
        for r in daily.to_dict("records"):
            detail.append({"group": group, "variant": variant, "mode": mode, "capital": int(capital), **r})
        last = daily.iloc[-1]
        rows.append({"กลุ่ม": group, "แบบ": VARIANTS[variant], "วิธี": MODES[mode], "ทุน": int(capital),
                     "วันนี้ปิด": int(last["closed"]), "วันนี้กำไรจริง": last["realized"],
                     "ถือค้าง": int(last["open_now"]), "ยังไม่ปิด": last["unrealized"],
                     "ไม้รวม": taken, "ข้ามรวม": skipped, "ทุนตอนนี้": last["equity"],
                     "%": round((last["equity"] / capital - 1) * 100, 2)})
    table = pd.DataFrame(rows)
    for group, part in table.groupby("กลุ่ม", sort=False):
        print(f"\n=== {group} ===\n{part.drop(columns='กลุ่ม').to_string(index=False)}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(detail).to_csv(out / f"daily_{days[-1]}.csv", index=False)
    print(f"\nรอบ 1 จบ {ROUND1} · รอบ 2 จบ {ROUND2} · ตารางรายวันที่ {(out / f'daily_{days[-1]}.csv').resolve()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dev", "forward"])
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--upto")
    ap.add_argument("--out", default="forward/hold")
    a = ap.parse_args()
    dev() if a.cmd == "dev" else forward(a.server_time, a.upto, a.out)


if __name__ == "__main__":
    main()
