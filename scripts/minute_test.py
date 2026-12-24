"""ทดสอบสัญญาณรายนาทีของกฎ noise บนข้อมูลใหม่ ตามรอบที่ล็อกใน RULES.md อ่านราคาอย่างเดียว ไม่ส่งคำสั่ง
คำนวณหลังจบรอบจากแท่ง M1 ของ MT5 จึงไม่ต้องเปิดเครื่องระหว่างรอบ
    python -m scripts.minute_test --date 2026-12-24 --server-time ny7"""
import argparse
from pathlib import Path

import pandas as pd

from bot import backtest, indicators
from bot.risk import RiskLimits, RiskManager, SymbolSpec
from bot.strategies import session
from scripts import commodities, stocks
from scripts.portfolio import pool

# รอบที่ล็อก (เวลา New York): วันที่ -> (เริ่ม, จบ, เปิดรอบของกฎ, ปิดรอบของกฎ) เป็นนาที
DAY = (session.OPEN, session.CLOSE)
WINDOWS = {"2026-12-23": (20 * 60, 24 * 60, 20 * 60, 24 * 60),  # กลางคืน = 08:00-12:00 เวลาไทย 24 ธ.ค.
           "2026-12-24": (9 * 60 + 30, 13 * 60, *DAY), "2026-12-28": (9 * 60 + 30, 13 * 60 + 30, *DAY)}
EARLY_CLOSE = {"2026-12-24": 13 * 60}
INDICES, FX = ["US500", "US30", "NAS100"], ["EURUSD", "GBPUSD", "USDJPY"]
BARS = 40000  # M1 ราว 27 วัน พอสำหรับ sigma 14 วัน
# ตัวกรองที่ล็อก: ใช้ทุกรอบ (ล็อกก่อนสัญญาณแรกของรอบกลางคืน 08:30 น. เวลาไทย)
FILTER_DATES = ["2026-12-23", "2026-12-24", "2026-12-28"]
EMA_FAST, EMA_SLOW, RSI_N, RSI_HIGH, RSI_LOW = 9, 21, 14, 70, 30
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9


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


def day_trades(sym: str, bars: pd.DataFrame, spec: SymbolSpec, point: float, day: str, commission: float,
               filtered: bool = False):
    """สัญญาณและไม้สมมติเฉพาะในรอบของวันนั้น ข้อมูลก่อนหน้าใช้คำนวณกรอบเท่านั้น"""
    start, end, open_, close = WINDOWS[day]
    signals, exits = session.noise(sym, patch_early_closes(bars), open_=open_, close=close, step=1)
    local = bars.index.tz_convert(session.NY)
    mins = local.hour * 60 + local.minute
    window = bars[(local.date == pd.Timestamp(day).date()) & (mins >= start) & (mins < end)]
    if window.empty:
        return None
    spread = max(float(window["spread"].median()), 1.0) * point + commission
    exits = exits.reindex(window.index)
    signals = [s for s in signals if s.time in window.index]
    if filtered:
        signals = filter_signals(signals, bars)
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
    variants = [False, True] if a.date in FILTER_DATES else [False]
    specs, groups, missing = {}, universe(), []
    trades, rows = {v: [] for v in variants}, {v: [] for v in variants}
    for sym, group in groups.items():
        br.mt5.symbol_select(sym, True)
        try:
            info, spec = br.mt5.symbol_info(sym), br.spec(sym)
            bars = br.bars(sym, "M1", BARS)
            commission = stocks.COMMISSION_ROUND_TRIP if group == "หุ้นสหรัฐฯ" else 0.0
            got = {v: day_trades(sym, bars, spec, info.point, a.date, commission, v) for v in variants}
        except (RuntimeError, ZeroDivisionError, AttributeError, KeyError):
            got = None
        if got is None or got[False] is None:
            missing.append(sym)
            continue
        specs[sym] = spec
        for v, (n, tr, cost) in got.items():
            trades[v] += [(cost, t) for t in tr]
            rows[v].append({"sym": sym, "group": group, "signals": n, "trades": len(tr)})
    br.mt5.shutdown()

    for v in variants:
        report(a, v, specs, groups, trades[v], rows[v], missing)
    print("\nรอบเดียวใช้ตัดสินด่าน 1 ไม่ได้ (ต้องมีอย่างน้อย 100 ไม้และหลายวันเพื่อคิด Sharpe)")


def report(a, filtered: bool, specs: dict, groups: dict, trades: list, rows: list, missing: list) -> None:

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    ordered = [t for _, t in sorted(trades, key=lambda x: x[0])]  # ต้นทุนต่ำได้สิทธิ์ก่อน
    detail = pd.DataFrame([{"symbol": t.symbol, "group": groups[t.symbol], "side": t.side,
                            "entry_utc": t.entry_time, "entry": t.entry, "exit_utc": t.exit_time, "exit": t.exit,
                            "reason": t.reason,
                            "net_bps": round(t.pnl / (t.lots * specs[t.symbol].contract_size) / t.entry * 1e4, 1)}
                           for t in ordered])
    name_csv = f"minute_{a.date}{'_filtered' if filtered else ''}.csv"
    detail.to_csv(out / name_csv, index=False)
    print(f"\n=== รอบ {a.date} {'กรองด้วย EMA+RSI+MACD' if filtered else 'ไม่กรอง'}: มีข้อมูล {len(rows)} ตัว · ไม่มีข้อมูลในรอบ {len(missing)} ตัว · สัญญาณ "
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
