"""เช็กสเปกโบรกเกอร์ใหม่ และคิดผล DEV เดิมใหม่ด้วยไม้ขั้นต่ำที่เล็กลง อ่านอย่างเดียว ไม่มีคำสั่งซื้อขาย
    python -m scripts.check_broker spec --path "C:\\...\\terminal64.exe" --server OANDA --server-time ny7
    python -m scripts.check_broker dev --lot 0.01 [--spread US500=0.5 US30=2.5 NAS100=1.2]
spec ไม่พิมพ์เลขบัญชีและไม่บันทึกราคา · dev ใช้ไฟล์ data/ เดิม ตัด HOLDOUT ก่อนคำนวณ กฎ noise เดิมทุกข้อ"""
import argparse
import re
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from bot.data import load_bars, load_spec, trim_sparse
from bot.servertime import to_utc
from bot.strategies import session
from scripts import hold_compare as hc
from scripts.capital_report import without_best_days
from scripts.group_report import FROM, INDEX
from scripts.noise_extra import FLOOR, HOLDOUT_START
from scripts.run_backtest import sharpe

CAPITALS = [500.0, 1000.0, 2000.0, 5000.0]
PATTERNS = {"US500": r"^(US|SPX?|US_?SPX)_?500", "US30": r"^(US|WS|DJ)_?30|WALL", "NAS100": r"^(US)?(NAS|TEC|NDX)|^US100"}


def session_spread(ticks: pd.DataFrame, server_time: str) -> pd.DataFrame:
    """spread (จุดราคา) ราย tick เฉพาะ 09:30-16:00 New York วันทำการ"""
    ticks = ticks[(ticks["bid"] > 0) & (ticks["ask"] > 0)]
    index = to_utc(ticks["time"], server_time)
    out = pd.DataFrame({"spread": (ticks["ask"] - ticks["bid"]).to_numpy()}, index=index)
    return out[hc.in_hours(out.index, 0)[0]] if len(out) else out


def spec(path: str | None, server: str, server_time: str, days: int) -> None:
    import MetaTrader5 as mt5
    if not (mt5.initialize(path) if path else mt5.initialize()):
        raise SystemExit(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        info, term = mt5.account_info(), mt5.terminal_info()
        if info is None or info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise SystemExit("ไม่ใช่บัญชี demo หรือยังไม่ล็อกอิน: หยุด")
        if server.lower() not in info.server.lower():
            raise SystemExit(f"ต่อกับ {info.server} ไม่ใช่ {server}: ระบุ --path ของ terminal ที่ถูกต้อง")
        print(f"server {info.server} · demo · สกุลเงิน {info.currency} · leverage 1:{info.leverage}"
              f" · hedge {info.margin_mode == mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING} · Algo Trading {term.trade_allowed}"
              f" · เชื่อมต่อ {term.connected} · max bars {term.maxbars}")
        names = [s.name for s in mt5.symbols_get()]
        for key, pattern in PATTERNS.items():
            found = [n for n in names if re.search(pattern, n, re.I)]
            print(f"\n{key}: symbol ที่เข้าข่าย {found}")
            for name in found:
                one(mt5, name, server_time, days)
    finally:
        mt5.shutdown()


def one(mt5, name: str, server_time: str, days: int) -> None:
    was_visible = mt5.symbol_info(name).visible
    if not mt5.symbol_select(name, True):
        print(f"  {name}: เลือกไม่ได้ {mt5.last_error()}")
        return
    s = mt5.symbol_info(name)
    value = s.trade_tick_value / s.trade_tick_size if s.trade_tick_size else float("nan")
    print(f"  {name} ({s.description}) lot ต่ำสุด {s.volume_min} step {s.volume_step} สูงสุด {s.volume_max}"
          f" · contract {s.trade_contract_size} · 1 จุดต่อ 1 lot = {value:.4f} · point {s.point} digits {s.digits}"
          f" · trade_mode {s.trade_mode} · swap mode {s.swap_mode} long {s.swap_long} short {s.swap_short}")
    tick = mt5.symbol_info_tick(name)
    if tick and tick.time:
        print(f"    tick ล่าสุด {to_utc(pd.Series([tick.time]), server_time)[0]} (คิดด้วย {server_time})"
              f" spread {tick.ask - tick.bid:.2f}")
    m15 = mt5.copy_rates_from_pos(name, mt5.TIMEFRAME_M15, 1, 99990)
    if m15 is not None and len(m15):
        t = to_utc(pd.DataFrame(m15)["time"], server_time)
        print(f"    M15 {len(t)} แท่ง {t[0]} -> {t[-1]}")
    now = datetime.now(timezone.utc) + timedelta(days=1)
    raw = mt5.copy_ticks_range(name, now - timedelta(days=days + 1), now, mt5.COPY_TICKS_INFO)
    if raw is None or not len(raw):
        print(f"    ไม่มี tick ย้อนหลัง {mt5.last_error()}")
    else:
        sp = session_spread(pd.DataFrame(raw), server_time)
        for day, part in sp.groupby(sp.index.tz_convert(session.NY).strftime("%Y-%m-%d"))["spread"]:
            q = part.quantile([.5, .9, .99])
            print(f"    {day} 09:30-16:00 NY: {len(part)} tick · spread ต่ำสุด {part.min():.2f} กลาง {q[.5]:.2f}"
                  f" เฉลี่ย {part.mean():.2f} p90 {q[.9]:.2f} p99 {q[.99]:.2f}")
        for hour, part in sp.groupby(sp.index.tz_convert(session.NY).hour)["spread"]:
            print(f"      {hour:02d}:xx NY กลาง {part.median():.2f} p90 {part.quantile(.9):.2f}")
    if not was_visible:
        mt5.symbol_select(name, False)


def dev(lots: list[float], spreads: dict[str, float], root: Path) -> pd.DataFrame:
    rows = []
    for mult in (1.0, 1.5):
        trades, specs, closes, days = [], {}, {}, set()
        for sym in INDEX:
            specs[sym], _ = load_spec(sym, root)
            bars = load_bars(sym, "M15", root)
            bars = trim_sparse(bars[bars.index < HOLDOUT_START])  # ตัดก่อนคำนวณ
            spread = spreads.get(sym, FLOOR[sym]) * mult
            signals, exits = session.noise(sym, bars)
            part = bars[bars.index >= FROM]
            signals = [s for s in signals if s.time >= FROM]
            cost = spread / float(part["close"].median())
            found = hc.simulate(part, signals, exits.loc[part.index], spread, {}, "daily")
            trades += [{**t, "symbol": sym, "cost": cost} for t in found]
            closes[sym] = part["close"]
            days |= {d for d in hc.in_hours(part.index, 15)[2] if pd.Timestamp(d).dayofweek < 5}
        for lot in lots:
            sized = {s: replace(v, volume_min=lot, volume_step=lot) for s, v in specs.items()}
            for capital in CAPITALS:
                daily, taken, skipped = hc.portfolio(trades, sized, closes, capital, sorted(days))
                curve = pd.Series(daily["equity"].to_numpy(), index=pd.DatetimeIndex(daily["date"]).tz_localize("UTC"))
                curve = pd.concat([pd.Series([capital], index=[curve.index[0] - pd.Timedelta(days=1)]), curve])
                peak = curve.cummax()
                rows.append({"spread_x": mult, "lot": lot, "capital": int(capital), "trades": taken, "skipped": skipped,
                             "return_pct": float(curve.iloc[-1] / capital - 1) * 100,
                             "dd_pct": float(((peak - curve) / peak).max() * 100), "sharpe": sharpe(curve),
                             "no_top10_pct": without_best_days(curve)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["spec", "dev"])
    ap.add_argument("--path")
    ap.add_argument("--server", default="OANDA")
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--lot", type=float, nargs="+", default=[0.1, 0.01])
    ap.add_argument("--spread", nargs="*", default=[], help="จุดราคาไป-กลับ เช่น US500=0.5 (ไม่ใส่ = ค่าเดิมที่ใช้ทดสอบ)")
    ap.add_argument("--data", type=Path, default=Path("data"))
    a = ap.parse_args()
    if a.cmd == "spec":
        spec(a.path, a.server, a.server_time, a.days)
    else:
        spreads = {k: float(v) for k, v in (x.split("=") for x in a.spread)}
        print(f"spread ที่ใช้ {({s: spreads.get(s, FLOOR[s]) for s in INDEX})}")
        print(dev(a.lot, spreads, a.data).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
