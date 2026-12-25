"""ผลย้อนหลังช่วง DEV แยกกลุ่ม INDEX / FOREX / STOCKS / COMMODITIES ตามที่ล็อกใน RULES.md อ่านอย่างเดียว ไม่ส่งคำสั่ง
    python -m scripts.group_report --server-time ny7   (MT5 ใช้อ่านค่า swap ของหุ้นและโภคภัณฑ์เท่านั้น)"""
import argparse
from pathlib import Path

import pandas as pd

from bot.data import load_bars, load_spec, trim_sparse
from scripts import commodities, hold_compare as hc, noise_extra, stocks
from scripts.noise_extra import FLOOR, HOLDOUT_START
from scripts.run_backtest import sharpe

FROM = pd.Timestamp("2023-01-02", tz="UTC")
INDEX, FOREX = ["US500", "US30", "NAS100"], ["EURUSD", "GBPUSD", "USDJPY"]


def members() -> dict[str, tuple[Path, list[str]]]:
    have = lambda root, syms: (root, [s for s in syms if (root / f"{s}_M15.csv").exists()])
    return {"INDEX": have(Path("data"), INDEX), "FOREX": have(Path("data"), FOREX),
            "COMMODITIES": have(commodities.ROOT, list(commodities.included())),
            "STOCKS": have(stocks.ROOT, stocks.universe())}


def live_swap(br, sym: str) -> dict | None:
    br.mt5.symbol_select(sym, True)
    info = br.mt5.symbol_info(sym)
    if info is None:
        return None
    if info.swap_mode == br.mt5.SYMBOL_SWAP_MODE_POINTS:
        return {"swap_long": -info.swap_long * info.point, "swap_short": -info.swap_short * info.point}
    if info.swap_mode in (5, 6):
        return {"swap_long_pct": -info.swap_long, "swap_short_pct": -info.swap_short}
    return {} if info.swap_mode == 0 else None


def load(group: str, root: Path, symbols: list[str], swaps: dict, mult: float) -> dict:
    data = {}
    for sym in symbols:
        spec, extra = load_spec(sym, root)
        bars = load_bars(sym, "M15", root)
        bars = bars[bars.index < HOLDOUT_START]  # ตัดก่อนคำนวณ
        if len(bars) < 1000:
            continue
        bars = trim_sparse(bars)
        point = extra.get("point", 0)
        median = float(bars["spread"].median()) if "spread" in bars else 0.0
        if group == "INDEX":
            spread = FLOOR[sym]
        elif group == "FOREX":
            spread = max(FLOOR[sym], median * point)
        elif group == "STOCKS":
            spread = median * point + stocks.COMMISSION_ROUND_TRIP
        else:
            spread = max(median, 1.0) * point
        spread *= mult
        sets = hc.build(sym, bars, bars, spread, False)
        sets = {v: ([s for s in sg if s.time >= FROM], ex) for v, (sg, ex) in sets.items()}
        part = bars[bars.index >= FROM]
        if part.empty:
            continue
        data[sym] = (spec, part, {v: (sg, ex.loc[part.index]) for v, (sg, ex) in sets.items()}, spread,
                     swaps.get(sym, {}), spread / float(part["close"].median()))
    return data


def noise_by_group() -> None:
    print("\n######## กฎ noise หลายปี (ทุน 100,000 สูตร Sharpe ใหม่) ########")
    noise_extra.portfolio("INDEX", INDEX, "M15", HOLDOUT_START)
    noise_extra.portfolio("FOREX", FOREX, "M15", HOLDOUT_START)


def capital_sets(swaps: dict) -> list[dict]:
    rows = []
    for mult in (1.0, 1.5):
        for group, (root, symbols) in members().items():
            data = load(group, root, symbols, swaps, mult)
            if not data:
                print(f"{group}: ไม่มีข้อมูล")
                continue
            days = sorted({d for v in data.values() for d in hc.in_hours(v[1].index, 15)[2]
                           if pd.Timestamp(d).dayofweek < 5 and pd.Timestamp(d, tz="UTC") < HOLDOUT_START})
            for (_, variant, mode, capital), (daily, taken, skipped) in hc.results(data, days).items():
                curve = pd.Series(daily["equity"].to_numpy(), index=pd.DatetimeIndex(daily["date"]).tz_localize("UTC"))
                curve = pd.concat([pd.Series([capital], index=[curve.index[0] - pd.Timedelta(days=1)]), curve])
                peak = curve.cummax()
                rows.append({"group": group, "spread_x": mult, "variant": variant, "mode": mode,
                             "capital": int(capital), "symbols": len(data), "trades": taken, "skipped": skipped,
                             "return_pct": round(float(curve.iloc[-1] / capital - 1) * 100, 1),
                             "dd_pct": round(float(((peak - curve) / peak).max() * 100), 1),
                             "sharpe": round(sharpe(curve), 2)})
            print(f"เสร็จ {group} spread x{mult}: {len(data)} ตัว", flush=True)
    return rows


def show(rows: list[dict]) -> None:
    t = pd.DataFrame(rows)
    for group, part in t.groupby("group", sort=False):
        for mult, sub in part.groupby("spread_x"):
            print(f"\n=== {group} spread x{mult} ({sub['symbols'].iloc[0]} ตัว) ===")
            out = sub.assign(แบบ=sub["variant"].map(hc.VARIANTS), วิธี=sub["mode"].map(hc.MODES))
            print(out[["แบบ", "วิธี", "capital", "trades", "return_pct", "dd_pct", "sharpe"]].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--out", default="forward/groups")
    a = ap.parse_args()
    swaps = {}
    for sym in INDEX + FOREX:
        swaps[sym] = hc.swap_of(load_spec(sym)[1])
    from bot.mt5_broker import MT5Broker
    br = MT5Broker(a.server_time, demo_only=True)
    missing = []
    for group in ("COMMODITIES", "STOCKS"):
        for sym in members()[group][1]:
            got = live_swap(br, sym)
            if got is None:
                missing.append(sym)
            swaps[sym] = got or {}
    br.mt5.shutdown()
    missing += [s for s, v in swaps.items() if not v and s in INDEX + FOREX]
    if missing:
        print(f"ไม่มีค่า swap (คิดเป็น 0 ผลแบบถือต่อจะดีเกินจริง): {' '.join(missing)}")
    rows = capital_sets(swaps)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "dev_by_group.csv", index=False)
    show(rows)
    noise_by_group()


if __name__ == "__main__":
    main()
