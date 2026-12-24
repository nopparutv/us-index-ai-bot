"""ทดสอบสัญญาณรายนาทีของกฎ noise บนข้อมูลใหม่ ตามรอบที่ล็อกใน RULES.md อ่านราคาอย่างเดียว ไม่ส่งคำสั่ง
คำนวณหลังจบรอบจากแท่ง M1 ของ MT5 จึงไม่ต้องเปิดเครื่องระหว่างรอบ
    python -m scripts.minute_test --date 2026-12-24 --server-time ny7"""
import argparse
import dataclasses
import time
from pathlib import Path

import pandas as pd

from bot import backtest, indicators
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.strategies import session
from bot.strategies.mtf import mtf
from scripts import commodities, stocks
from scripts.portfolio import pool

# รอบที่ล็อก (เวลา New York): วันที่ -> (เริ่ม, จบ, เปิดรอบของกฎ, ปิดรอบของกฎ) เป็นนาที
DAY = (session.OPEN, session.CLOSE)
WINDOWS = {"2026-12-23": (20 * 60, 24 * 60, 20 * 60, 24 * 60),  # กลางคืน = 08:00-12:00 เวลาไทย 24 ธ.ค.
           "2026-12-24": (9 * 60 + 30, 13 * 60, *DAY), "2026-12-28": (9 * 60 + 30, session.CLOSE, *DAY)}
EARLY_CLOSE = {"2026-12-24": 13 * 60}
INDICES, FX = ["US500", "US30", "NAS100"], ["EURUSD", "GBPUSD", "USDJPY"]
BARS = 40000  # M1 ราว 27 วัน พอสำหรับ sigma 14 วัน
# ตัวกรองที่ล็อก: ใช้ทุกรอบ (ล็อกก่อนสัญญาณแรกของรอบกลางคืน 08:30 น. เวลาไทย)
FILTER_DATES = ["2026-12-23", "2026-12-24", "2026-12-28"]
EMA_FAST, EMA_SLOW, RSI_N, RSI_HIGH, RSI_LOW = 9, 21, 14, 70, 30
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
# ขาออกตามที่เจ้าของโปรเจกต์กำหนด (แบบที่ 3): ใช้คู่กับตัวกรองขาเข้า รอบ 23 ธ.ค. คำนวณย้อนหลังรู้ผลแบบอื่นแล้ว
EXIT_DATES = ["2026-12-23", "2026-12-24", "2026-12-28"]
EMA_STOP, PIVOT, SWING_FALLBACK, MIN_STOP_SPREADS = 200, 2, 20, 2
VARIANTS = {"plain": ("ไม่กรอง", ""), "filtered": ("กรองด้วย EMA+RSI+MACD", "_filtered"),
            "exits": ("กรอง + ขาออกใหม่ (MACD, swing low, EMA200)", "_exits"),
            "mtf": ("หลายกรอบเวลา M15/H1/H4/D1", "_mtf")}
MTF_DATES = ["2026-12-23", "2026-12-24", "2026-12-28"]  # 23 ธ.ค. คำนวณย้อนหลังรู้ผลแบบอื่นแล้ว
# รอบตลาดเปิด: สินค้าที่ไม่มีแท่งนาทีเปิด/ปิดพอดี ใช้แท่งแรก/ล่าสุดภายใน 5 นาทีแทน (รอบกลางคืนคำนวณแบบเดิม)
EDGE_PATCH_DATES = ["2026-12-24", "2026-12-28"]
EDGE_MINUTES = 5
RETRIES, RETRY_WAIT = 2, 30  # MT5 อาจยังโหลดแท่ง M1 ไม่ครบในครั้งแรก


def universe() -> dict[str, str]:
    """symbol -> กลุ่ม (ล็อก: ทุกตัวที่เคยทดสอบ ยกเว้น GER40 ที่กฎใช้เวลาตลาด Frankfurt)"""
    out = {s: "ดัชนี" for s in INDICES} | {s: "ค่าเงิน" for s in FX}
    out |= {s: "สินค้าโภคภัณฑ์" for s in commodities.included()}
    out |= {s: "หุ้นสหรัฐฯ" for s in stocks.universe()}
    return out


def patch_early_closes(bars: pd.DataFrame) -> pd.DataFrame:
    """วันปิดเร็ว: ใส่แท่ง 15:59 ราคาคงที่ เพื่อให้ "ราคาปิดวันก่อน" เป็นราคาปิดจริงของวันนั้น"""
    local = bars.index.tz_convert(session.NY)
    mins = local.hour * 60 + local.minute
    for day, end in EARLY_CLOSE.items():
        today = bars[(local.date == pd.Timestamp(day).date()) & (mins >= session.OPEN) & (mins < end)]
        at = pd.Timestamp(f"{day} 15:59", tz=session.NY).tz_convert("UTC")
        if len(today) and at not in bars.index:
            flat = today.iloc[[-1]].copy()
            flat.index = pd.DatetimeIndex([at])
            flat[["open", "high", "low"]] = flat["close"].iloc[0]
            bars = pd.concat([bars, flat]).sort_index()
    return bars


def patch_edges(bars: pd.DataFrame, open_: int, close: int) -> pd.DataFrame:
    """เติมแท่งราคาคงที่ที่นาทีเปิดและนาทีสุดท้ายของรอบในวันที่ไม่มี ใช้คำนวณกรอบเท่านั้น ไม่ใช้ fill ไม้"""
    local = bars.index.tz_convert(session.NY)
    mins = local.hour * 60 + local.minute
    added = []
    for first, target, price in ((True, open_, "open"), (False, close - 1, "close")):
        near = (mins >= open_) & (mins < open_ + EDGE_MINUTES) if first else (mins >= close - EDGE_MINUTES) & (mins < close)
        for day, group in bars[near].groupby(local[near].date):
            at = (pd.Timestamp(day, tz=session.NY) + pd.Timedelta(minutes=target)).tz_convert("UTC")
            if at in bars.index:
                continue
            flat = group.iloc[[0 if first else -1]].copy()
            flat[["open", "high", "low", "close"]] = flat[price].iloc[0]
            flat["tick_volume"] = 0
            flat.index = pd.DatetimeIndex([at])
            added.append(flat)
    return pd.concat([bars, *added]).sort_index() if added else bars


def filter_signals(signals: list, bars: pd.DataFrame) -> list:
    """EMA + RSI + MACD ที่ราคาปิดแท่ง M1 เดียวกับสัญญาณ (เข้าที่เปิดแท่งถัดไป) กรองเฉพาะขาเข้า"""
    c = bars["close"]
    fast, slow = indicators.ema(c, EMA_FAST), indicators.ema(c, EMA_SLOW)
    r = indicators.rsi(c, RSI_N)
    line = indicators.ema(c, MACD_FAST) - indicators.ema(c, MACD_SLOW)
    hist = line - indicators.ema(line, MACD_SIGNAL)
    buy = (fast > slow) & (r < RSI_HIGH) & (hist > 0)
    sell = (fast < slow) & (r > RSI_LOW) & (hist < 0)
    return [s for s in signals if bool((buy if s.side == "buy" else sell)[s.time])]


def user_exits(signals: list, bars: pd.DataFrame, open_: int, close: int, min_dist: float):
    """ทำกำไร: MACD ตัดเส้น signal สวนทาง · ตัดขาดทุน: swing low/high ล่าสุด หรือปิดข้าม EMA200
    ไม่เข้าไม้ที่อยู่ผิดฝั่ง EMA200 อยู่แล้ว"""
    c, low, high = bars["close"], bars["low"], bars["high"]
    trend = indicators.ema(c, EMA_STOP)
    line = indicators.ema(c, MACD_FAST) - indicators.ema(c, MACD_SLOW)
    hist = line - indicators.ema(line, MACD_SIGNAL)
    is_low, is_high = pd.Series(True, index=bars.index), pd.Series(True, index=bars.index)
    for k in range(1, PIVOT + 1):
        is_low &= (low < low.shift(k)) & (low <= low.shift(-k))
        is_high &= (high > high.shift(k)) & (high >= high.shift(-k))
    # จุดกลับตัวรู้ได้เมื่อมีแท่งตามหลังครบ PIVOT แท่ง
    swing_low = low.where(is_low).shift(PIVOT).ffill()
    swing_high = high.where(is_high).shift(PIVOT).ffill()
    recent_low, recent_high = low.rolling(SWING_FALLBACK).min(), high.rolling(SWING_FALLBACK).max()
    kept = []
    for s in signals:
        t, price = s.time, c[s.time]
        if s.side == "buy":
            if not price > trend[t]:
                continue
            ref = swing_low[t] if swing_low[t] < price else recent_low[t]
            dist = price - ref
        else:
            if not price < trend[t]:
                continue
            ref = swing_high[t] if swing_high[t] > price else recent_high[t]
            dist = ref - price
        kept.append(dataclasses.replace(s, stop_distance=float(max(dist, min_dist))))
    out = session._outside(bars, open_=open_, close=close)
    exits = pd.DataFrame({"buy": out | (hist < 0) | (c < trend), "sell": out | (hist > 0) | (c > trend)})
    return kept, exits


def day_trades(sym: str, bars: pd.DataFrame, spec: SymbolSpec, point: float, day: str, commission: float,
               filtered: bool = False, new_exits: bool = False, m15: pd.DataFrame | None = None):
    """สัญญาณและไม้สมมติเฉพาะในรอบของวันนั้น ข้อมูลก่อนหน้าใช้คำนวณกรอบเท่านั้น"""
    start, end, open_, close = WINDOWS[day]
    history = patch_early_closes(bars)
    if day in EDGE_PATCH_DATES:
        history = patch_edges(history, open_, close)
    if m15 is None:
        signals, exits = session.noise(sym, history, open_=open_, close=close, step=1)
    local = bars.index.tz_convert(session.NY)
    mins = local.hour * 60 + local.minute
    window = bars[(local.date == pd.Timestamp(day).date()) & (mins >= start) & (mins < end)]
    if window.empty:
        return None
    spread = max(float(window["spread"].median()), 1.0) * point + commission
    signals = [] if m15 is not None else [s for s in signals if s.time in window.index]
    if filtered:
        signals = filter_signals(signals, bars)
    if new_exits:
        signals, exits = user_exits(signals, bars, open_, close, MIN_STOP_SPREADS * spread)
    if m15 is not None:  # กฎ mtf ต้องรู้ spread ก่อนสร้างระยะ stop
        signals, exits = mtf(sym, bars, m15, MIN_STOP_SPREADS * spread, open_, close)
        signals = [s for s in signals if s.time in window.index]
    exits = exits.reindex(window.index)
    n = len(signals)
    b, signals, exits = stocks.close_same_day(window, signals, exits, start, end)
    limits = RiskLimits(max_drawdown_pct=100.0, max_daily_loss_pct=100.0, max_weekly_loss_pct=100.0)
    trades, _ = backtest.run(b, signals, spec, RiskManager(limits), 1e7, spread, exits)
    return n, trades, spread / float(window["close"].median())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", choices=sorted(WINDOWS), required=True)
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--out", default="forward")
    a = ap.parse_args()
    end = pd.Timestamp(a.date, tz=session.NY) + pd.Timedelta(minutes=WINDOWS[a.date][1])
    if pd.Timestamp.now(tz="UTC") < end:
        raise SystemExit(f"รอบนี้ยังไม่จบ (จบ {end.tz_convert('Asia/Bangkok'):%d/%m %H:%M} เวลาไทย)")

    from bot.mt5_broker import MT5Broker
    br = MT5Broker(a.server_time, demo_only=True)
    variants = ["plain"] + (["filtered"] if a.date in FILTER_DATES else []) + (["exits"] if a.date in EXIT_DATES else [])
    variants += ["mtf"] if a.date in MTF_DATES else []
    specs, groups, missing = {}, universe(), []
    trades, rows = {v: [] for v in variants}, {v: [] for v in variants}
    def fetch(sym: str, group: str):
        """คืน (spec, ผลต่อแบบ, None) หรือ (None, None, เหตุผล)"""
        br.mt5.symbol_select(sym, True)
        try:
            info, spec = br.mt5.symbol_info(sym), br.spec(sym)
            bars = br.bars(sym, "M1", BARS)
            commission = stocks.COMMISSION_ROUND_TRIP if group == "หุ้นสหรัฐฯ" else 0.0
            m15 = br.bars(sym, "M15", BARS) if "mtf" in variants else None
            got = {v: day_trades(sym, bars, spec, info.point, a.date, commission, v in ("filtered", "exits"),
                                 v == "exits", m15 if v == "mtf" else None)
                   for v in variants}
        except (RuntimeError, ZeroDivisionError, AttributeError, KeyError) as e:
            return None, None, f"{type(e).__name__}: {e}"
        if got["plain"] is None:
            return None, None, "ไม่มีแท่ง M1 ในช่วงรอบ"
        return spec, got, None

    pending, found, reasons = dict(groups), {}, {}
    for attempt in range(RETRIES + 1):
        if attempt:
            time.sleep(RETRY_WAIT)
        for sym, group in list(pending.items()):
            spec, got, reason = fetch(sym, group)
            if reason:
                reasons[sym] = reason
                continue
            found[sym] = (spec, got)
            del pending[sym]
        if not pending:
            break
    for sym, group in groups.items():
        if sym not in found:
            missing.append(sym)
            continue
        spec, got = found[sym]
        specs[sym] = spec
        for v, (n, tr, cost) in got.items():
            trades[v] += [(cost, t) for t in tr]
            rows[v].append({"sym": sym, "group": group, "signals": n, "trades": len(tr)})
    br.mt5.shutdown()

    if missing:
        print("ไม่มีข้อมูล: " + " · ".join(f"{s} ({reasons[s]})" for s in missing))
    for v in variants:
        report(a, v, specs, groups, trades[v], rows[v], missing)
    print("\nรอบเดียวใช้ตัดสินด่าน 1 ไม่ได้ (ต้องมีอย่างน้อย 100 ไม้และหลายวันเพื่อคิด Sharpe)")


def report(a, variant: str, specs: dict, groups: dict, trades: list, rows: list, missing: list) -> None:

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    ordered = [t for _, t in sorted(trades, key=lambda x: x[0])]  # ต้นทุนต่ำได้สิทธิ์ก่อน
    detail = pd.DataFrame([{"symbol": t.symbol, "group": groups[t.symbol], "side": t.side,
                            "entry_utc": t.entry_time, "entry": t.entry, "exit_utc": t.exit_time, "exit": t.exit,
                            "reason": t.reason,
                            "net_bps": round(t.pnl / (t.lots * specs[t.symbol].contract_size) / t.entry * 1e4, 1)}
                           for t in ordered])
    label, suffix = VARIANTS[variant]
    name_csv = f"minute_{a.date}{suffix}.csv"
    detail.to_csv(out / name_csv, index=False)
    print(f"\n=== รอบ {a.date} {label}: มีข้อมูล {len(rows)} ตัว · ไม่มีข้อมูลในรอบ {len(missing)} ตัว · สัญญาณ "
          f"{sum(r['signals'] for r in rows)} · ไม้สมมติ {len(ordered)}")
    if not ordered:
        return
    print("\nทุกสัญญาณ แยกกลุ่ม (bps หลัง spread):")
    print(detail.groupby("group")["net_bps"].agg(["size", "mean", "sum"]).round(1).to_string())
    for equity in (100000.0, 370.0):
        for name in ["ทั้งหมด"] + sorted(detail["group"].unique()):
            sub = [t for t in ordered if name == "ทั้งหมด" or groups[t.symbol] == name]
            r = pool(sub, specs, equity, 3)
            r.pop("by_symbol")
            r.pop("sharpe")  # วันเดียวคิด Sharpe ไม่ได้
            print(f"พอร์ต {name} ทุน {equity:,.0f}: {r}")
    print(f"บันทึกรายไม้ที่ {(out / name_csv).resolve()}")


if __name__ == "__main__":
    main()
