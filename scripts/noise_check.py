"""ตรวจกฎ noise บนช่วง DEV ตามที่ล็อกใน RULES.md ไม่เปิด HOLDOUT ไม่ส่งคำสั่ง
    python -m scripts.noise_check"""
from statistics import NormalDist

import numpy as np
import pandas as pd

from bot import backtest
from bot.data import load_bars, load_spec, trim_sparse
from bot.risk import RiskLimits, RiskManager
from bot.strategies import session
from scripts import stocks
from scripts.noise_extra import FLOOR, HOLDOUT_START, INDICES
from scripts.run_backtest import GATE, sharpe

TRIALS = [7, 12, 30]
VOL_TARGET, VOL_DAYS = 0.02, 14
NO_KILL = RiskLimits(max_drawdown_pct=100.0, max_daily_loss_pct=100.0, max_weekly_loss_pct=100.0)


def dev_bars(sym: str) -> pd.DataFrame:
    bars = trim_sparse(load_bars(sym, "M15"))
    return bars[bars.index < HOLDOUT_START]  # ตัดก่อนคำนวณ


def daily_vol(bars: pd.DataFrame) -> pd.Series:
    """σ ของผลตอบแทนปิดตลาดรายวัน 14 วันก่อนหน้า (ไม่รวมวันนั้น) index = วันที่ New York"""
    s = session._session(bars)
    close = s.groupby("day")["close"].last()
    return close.pct_change().rolling(VOL_DAYS).std().shift()


def trades_of(sym: str, bars: pd.DataFrame, mult: float, hard_stop: bool) -> list:
    spec, _ = load_spec(sym)
    signals, exits = session.noise(sym, bars)
    if not hard_stop:
        for s in signals:
            s.stop_distance = float(bars["close"][s.time]) * 0.5  # ไกลจนไม่โดน
        bars, signals, exits = stocks.close_same_day(bars, signals, exits)
    # ทุนใหญ่และเสี่ยงเล็ก เพื่อให้ทุกสัญญาณเปิดได้ ใช้เฉพาะผลตอบแทนต่อไม้
    trades, _ = backtest.run(bars, signals, spec, RiskManager(NO_KILL), 1e9, FLOOR[sym] * mult, exits)
    return trades


def ret(t, contract: float) -> float:
    return t.pnl / (t.lots * contract) / t.entry


def deflated(daily: pd.Series) -> None:
    t = len(daily)
    sr = daily.mean() / daily.std()
    g3, g4 = daily.skew(), daily.kurt() + 3
    z = NormalDist()
    print(f"Sharpe รายปี {sr * np.sqrt(252):.2f} · {t} วัน · skew {g3:.2f} · kurtosis {g4:.1f}")
    for n in TRIALS:
        emc = 0.5772156649
        sr0 = np.sqrt(1 / (t - 1)) * ((1 - emc) * z.inv_cdf(1 - 1 / n) + emc * z.inv_cdf(1 - 1 / (n * np.e)))
        p = z.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr))
        print(f"  ลอง {n} แบบ: Sharpe ที่โชคอย่างเดียวทำได้ {sr0 * np.sqrt(252):.2f} · โอกาสที่เกินโชค {p:.0%}")


def weekday_returns(curve: pd.Series) -> pd.Series:
    d = curve.resample("1D").last().dropna()
    return d[d.index.dayofweek < 5].pct_change().dropna()


def stats(r: pd.Series) -> str:
    if len(r) < 2 or r.std() == 0:
        return "ไม่พอ"
    return f"{len(r)} วัน · เฉลี่ย {r.mean() * 1e4:.2f} bps/วัน · Sharpe {r.mean() / r.std() * np.sqrt(252):.2f}"


def baseline(bars: dict) -> None:
    """กฎตามที่ทดสอบเดิม (stop ฝั่งตรงข้าม เสี่ยง 1% เลเวอเรจไม่เกิน 2) ดัชนีละ 1/3"""
    for mult in (1.0, 1.5):
        curves, trades = [], []
        for s in INDICES:
            spec, extra = load_spec(s)
            signals, exits = session.noise(s, bars[s])
            swap = {k: extra[k] for k in ("swap_long_pct", "swap_short_pct") if k in extra}
            tr, cv = backtest.run(bars[s], signals, spec, RiskManager(RiskLimits()), 100000.0 / 3,
                                  FLOOR[s] * mult, exits, **swap)
            trades += tr
            curves.append(cv.resample("1D").last().ffill())
        curve = pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)
        r = backtest.summary(trades, curve)
        nights = sum(t.entry_time.tz_convert(session.NY).date() != t.exit_time.tz_convert(session.NY).date()
                     for t in trades)
        print(f"\n=== กฎเดิม spread x{mult}: ไม้ {r['trades']} · net {r['net']} · DD {r['max_dd_pct']} · "
              f"Sharpe {sharpe(curve):.2f} · ไม้ข้ามวัน {nights}")
        d = weekday_returns(curve)
        deflated(d)
        print("แยกตามปี:")
        for year, part in d.groupby(d.index.year):
            print(f"  {year}: {stats(part)}")
        vol = daily_vol(bars["US500"])
        vol.index = pd.DatetimeIndex(vol.index).tz_localize("UTC")
        v = vol.reindex(d.index)
        mid = v.median()
        print(f"  ผันผวนสูง: {stats(d[v > mid])}\n  ผันผวนต่ำ: {stats(d[v <= mid])}")
        print(f"  ผลตอบแทนรวม {(1 + d).prod() - 1:.1%} · ถ้าตัด 10 วันที่ดีที่สุด {(1 + d.drop(d.nlargest(10).index)).prod() - 1:.1%}")


def expectancy(bars: dict) -> None:
    print("\n=== กำไรต่อไม้เทียบต้นทุน (ทุกสัญญาณ, spread x1.0) ===")
    for s in INDICES:
        contract = load_spec(s)[0].contract_size
        trades = trades_of(s, bars[s], 1.0, True)
        net = pd.Series([ret(t, contract) * 1e4 for t in trades])
        cost = pd.Series([FLOOR[s] / t.entry * 1e4 for t in trades])
        t_stat = net.mean() / net.std() * np.sqrt(len(net))
        print(f"{s}: ไม้ {len(net)} · ก่อนต้นทุน {(net + cost).mean():.2f} bps · ต้นทุน {cost.mean():.2f} · "
              f"สุทธิ {net.mean():.2f} · ก่อนต้นทุน/ต้นทุน {(net + cost).mean() / cost.mean():.1f} เท่า · "
              f"t ของกำไรสุทธิ {t_stat:.2f}")


def sized(bars: dict) -> None:
    print("\n=== ปรับขนาดตามความผันผวน (ไม่มี stop แข็ง ทบต้นรายวัน) ===")
    for mult in (1.0, 1.5):
        raw = {s: trades_of(s, bars[s], mult, False) for s in INDICES}
        for name, syms in (("ดัชนี 3 ตัว", INDICES), ("US500 ตัวเดียว", ["US500"])):
            for label, cap in (("คงที่ 1 เท่า", None), ("ตามความผันผวน เพดาน 2", 2.0), ("ตามความผันผวน เพดาน 4", 4.0)):
                parts, n = [], 0
                for s in syms:
                    contract, vol = load_spec(s)[0].contract_size, daily_vol(bars[s])
                    days = pd.Series(0.0, index=pd.DatetimeIndex(vol.index).tz_localize("UTC"))
                    for t in raw[s]:
                        day = t.entry_time.tz_convert(session.NY).date()
                        sigma = vol.get(day, np.nan)
                        if pd.isna(sigma) or sigma == 0:
                            continue  # ยังไม่ครบ 14 วัน
                        weight = 1.0 if cap is None else min(cap, VOL_TARGET / sigma)
                        days[pd.Timestamp(day, tz="UTC")] += weight * ret(t, contract) / len(syms)
                        n += 1
                    parts.append(days)
                r = pd.concat(parts, axis=1).fillna(0.0).sum(axis=1).sort_index()
                r = r[r.index.dayofweek < 5]
                equity = (1 + r).cumprod()
                peak = np.maximum(equity.cummax(), 1.0)
                dd = float(((peak - equity) / peak).max() * 100)
                sh = float(r.mean() / r.std() * np.sqrt(252))
                years = len(r) / 252
                ok = sh > GATE["sharpe"] and dd < GATE["max_dd_pct"] and n >= GATE["min_trades"]
                print(f"spread x{mult} · {name} · {label}: ไม้ {n} · รวม {equity.iloc[-1] - 1:.1%} · "
                      f"ต่อปี {equity.iloc[-1] ** (1 / years) - 1:.1%} · DD {dd:.1f}% · Sharpe {sh:.2f} · ผ่าน: {ok}")


def main() -> None:
    bars = {s: dev_bars(s) for s in INDICES}
    print("ช่วงข้อมูล: " + " · ".join(f"{s} {b.index[0].date()} ถึง {b.index[-1].date()}" for s, b in bars.items()))
    baseline(bars)
    expectancy(bars)
    sized(bars)


if __name__ == "__main__":
    main()
