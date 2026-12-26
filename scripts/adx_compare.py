"""เทียบกฎ noise เดิมกับกฎ noise กรองด้วย ADX ช่วง DEV ตามที่ล็อกใน RULES.md อ่านอย่างเดียว ไม่ส่งคำสั่ง
    python -m scripts.adx_compare --server-time ny7   (MT5 ใช้อ่านค่า swap ของหุ้นเท่านั้น)"""
import argparse
from pathlib import Path

import pandas as pd

from bot.data import load_spec
from scripts import group_report as g
from scripts import gross_net as gn
from scripts import hold_compare as hc
from scripts.noise_extra import HOLDOUT_START
from scripts.run_backtest import GATE, sharpe

RULES = {"plain": "กฎเดิม", "adx": "กรอง ADX"}
JUDGED = 100000.0
CAPITALS = [JUDGED, *hc.CAPITALS]
ALL = "รวม"


def days_of(data: dict) -> list[str]:
    return sorted({d for v in data.values() for d in hc.in_hours(v[1].index, 15)[2]
                   if pd.Timestamp(d).dayofweek < 5 and pd.Timestamp(d, tz="UTC") < HOLDOUT_START})


def compare(groups: dict[str, dict], mult: float) -> list[dict]:
    """groups[ชื่อกลุ่ม] = ผลจาก group_report.load -> หนึ่งแถวต่อ (กลุ่ม, กฎ, วิธี, ทุน)"""
    groups = dict(groups, **{ALL: {s: v for data in groups.values() for s, v in data.items()}})
    rows = []
    for name, data in groups.items():
        specs = {s: v[0] for s, v in data.items()}
        closes = {s: v[1]["close"] for s, v in data.items()}
        days = days_of(data)
        for rule in RULES:
            for mode in hc.MODES:
                trades = []
                for sym, (_, bars, sets, spread, swap, cost) in data.items():
                    for t in hc.simulate(bars, *sets[rule], spread, swap, mode):
                        t.update(symbol=sym, cost=cost)
                        trades.append(t)
                for capital in CAPITALS:
                    daily, taken, _ = hc.portfolio(trades, specs, closes, capital, days)
                    curve = pd.Series(daily["equity"].to_numpy(),
                                      index=pd.DatetimeIndex(daily["date"]).tz_localize("UTC"))
                    curve = pd.concat([pd.Series([capital], index=[curve.index[0] - pd.Timedelta(days=1)]), curve])
                    peak = curve.cummax()
                    rows.append({"group": name, "rule": rule, "mode": mode, "capital": int(capital),
                                 "spread_x": mult, "trades": taken,
                                 "return_pct": round(float(curve.iloc[-1] / capital - 1) * 100, 1),
                                 "dd_pct": round(float(((peak - curve) / peak).max() * 100), 1),
                                 "sharpe": round(sharpe(curve), 2)})
        print(f"เสร็จ {name} spread x{mult}", flush=True)
    return rows


def verdict(table: pd.DataFrame) -> pd.DataFrame:
    """ช่องตัดสินที่ล็อก: ทุน 100,000 ปิดทุกวัน ต้องผ่านทั้งสอง spread"""
    judged = table[(table["capital"] == int(JUDGED)) & (table["mode"] == "daily")]
    out = []
    for (group, rule), part in judged.groupby(["group", "rule"], sort=False):
        ok = ((part["sharpe"] > GATE["sharpe"]) & (part["dd_pct"] < GATE["max_dd_pct"])
              & (part["trades"] >= GATE["min_trades"]))
        out.append({"group": group, "rule": rule, "gate": "ผ่าน" if len(part) == 2 and ok.all() else "ไม่ผ่าน"})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--out", default="forward/adx")
    a = ap.parse_args()
    swaps = {sym: hc.swap_of(load_spec(sym)[1]) for sym in g.INDEX + g.FOREX}
    from bot.mt5_broker import MT5Broker
    br = MT5Broker(a.server_time, demo_only=True)
    for sym in g.members()["STOCKS"][1]:
        swaps[sym] = g.live_swap(br, sym) or {}
    br.mt5.shutdown()
    missing = [s for s, v in swaps.items() if not v]
    if missing:
        print(f"ไม่มีค่า swap (แบบถือต่อจะดีเกินจริง): {' '.join(missing)}")
    rows, per_trade = [], []
    for mult in (1.0, 1.5):
        groups = {name: g.load(name, root, symbols, swaps, mult) for name, (root, symbols) in g.members().items()}
        groups = {k: v for k, v in groups.items() if v}
        rows += compare(groups, mult)
        if mult == 1.0:
            for name, data in groups.items():
                per_trade += [r for r in gn.dev_rows(name, data) if r["variant"] in RULES]
    table = pd.DataFrame(rows)
    costs = gn.stats(per_trade, ["group", "variant"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "adx_compare.csv", index=False)
    costs.to_csv(out / "adx_gross_net.csv", index=False)
    print(table.to_string(index=False))
    print("\nช่องตัดสิน (ทุน 100,000 ปิดทุกวัน ทั้ง x1.0 และ x1.5):")
    print(verdict(table).to_string(index=False))
    print("\nต่อไม้ (bps) ก่อน/หลังต้นทุน:")
    print(costs.to_string(index=False))


if __name__ == "__main__":
    main()
