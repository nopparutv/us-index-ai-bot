"""Step 0: กำไรเฉลี่ยต่อไม้ก่อนและหลังต้นทุน แยกกลุ่ม ตามที่ล็อกใน RULES.md อ่านราคาอย่างเดียว ไม่ส่งคำสั่ง
    python -m scripts.gross_net dev                          # M15 ช่วง DEV จากไฟล์ใน data/
    python -m scripts.gross_net minute --server-time ny7     # รอบรายนาที 23-24 ธ.ค. ดึง M1 จาก MT5"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import group_report as g
from scripts import hold_compare as hc
from scripts import minute_test, stocks

ROUNDS = ["2026-12-23", "2026-12-24"]


def case(gross: float, net: float) -> str:
    return "net บวก" if net > 0 else "A" if gross > 0 else "B"


def stats(rows: list[dict], keys: list[str]) -> pd.DataFrame:
    out = []
    for key, part in pd.DataFrame(rows).groupby(keys, sort=False):
        gross, net = part["gross"], part["net"]
        sd = gross.std()
        out.append(dict(zip(keys, key), trades=len(part), gross_bps=round(gross.mean(), 2),
                        cost_bps=round((gross - net).mean(), 2), net_bps=round(net.mean(), 2),
                        t_gross=round(float(gross.mean() / sd * np.sqrt(len(part))), 1) if sd > 0 else 0.0,
                        case=case(gross.mean(), net.mean())))
    return pd.DataFrame(out)


def dev_rows(group: str, data: dict) -> list[dict]:
    rows = []
    for sym, (_, bars, sets, spread, swap, _) in data.items():
        for variant, (signals, exits) in sets.items():
            for t in hc.simulate(bars, signals, exits, spread, swap, "daily"):
                if t["pnl_unit"] is None:
                    continue
                net = t["pnl_unit"] / t["entry"] * 1e4
                rows.append({"group": group, "variant": variant, "sym": sym, "net": net,
                             "gross": net + spread / t["entry"] * 1e4})
    return rows


def dev() -> pd.DataFrame:
    rows = []
    for group, (root, symbols) in g.members().items():
        rows += dev_rows(group, g.load(group, root, symbols, {}, 1.0))
        print(f"เสร็จ {group}", flush=True)
    return stats(rows, ["group", "variant"])


def minute(server_time: str) -> pd.DataFrame:
    from bot.mt5_broker import MT5Broker
    br = MT5Broker(server_time, demo_only=True)
    rows, missing = [], []
    for sym, name in minute_test.universe().items():
        br.mt5.symbol_select(sym, True)
        try:
            info, spec = br.mt5.symbol_info(sym), br.spec(sym)
            bars = br.bars(sym, "M1", minute_test.BARS)
            m15 = br.bars(sym, "M15", minute_test.BARS)
            commission = stocks.COMMISSION_ROUND_TRIP if name == "หุ้นสหรัฐฯ" else 0.0
            for date in ROUNDS:
                for v in minute_test.VARIANTS:
                    got = minute_test.day_trades(sym, bars, spec, info.point, date, commission,
                                                 v in ("filtered", "exits"), v == "exits", m15 if v == "mtf" else None)
                    if got is None:
                        continue
                    _, trades, cost = got
                    for t in trades:
                        net = t.pnl / (t.lots * spec.contract_size) / t.entry * 1e4
                        rows.append({"round": date, "group": hc.GROUP_NAMES[name], "variant": v, "sym": sym,
                                     "net": net, "gross": net + cost * 1e4})
        except (RuntimeError, ZeroDivisionError, AttributeError, KeyError) as e:
            missing.append(f"{sym} ({type(e).__name__})")
    br.mt5.shutdown()
    if missing:
        print("ไม่มีข้อมูล: " + " ".join(missing))
    return stats(rows, ["round", "group", "variant"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["dev", "minute"])
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--out", default="forward/groups")
    a = ap.parse_args()
    table = dev() if a.part == "dev" else minute(a.server_time)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"gross_net_{a.part}.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
