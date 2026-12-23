"""รายงานรอบ 4 (DEV เท่านั้น): ต้นทุนเทียบกำไรก่อนหัก, แยก symbol, ความน่าจะเป็นโชค, ทุน 370 และเส้นเทียบ ETF
    python -m scripts.round4_report"""
import numpy as np
import pandas as pd

from bot import backtest
from bot.data import load_bars, load_spec, trim_sparse
from bot.strategies import lowcost
from scripts.run_backtest import evening_spread, run_style, sharpe

SYMS = ["US500", "US30", "NAS100"]
RULES_TRIED = 8  # จำนวนกฎที่ทดสอบทั้งหมดรวมรอบนี้


def cut_of(sym: str) -> pd.Timestamp:
    h4 = load_bars(sym, "H4")
    return h4.index[int(len(h4) * 0.7)]


def costs(style: str) -> tuple[pd.DataFrame, pd.Series]:
    rows, curves = [], []
    for sym in SYMS:
        spec, extra = load_spec(sym)
        spread = evening_spread(trim_sparse(load_bars(sym, "H1")), cut_of(sym), extra)
        trades, curve = run_style(style, sym, False, 100000 / 3, 1.0, [])
        units = np.array([t.lots * spec.contract_size for t in trades])
        net, swap = np.array([t.pnl for t in trades]), np.array([t.swap for t in trades])
        rows.append({"sym": sym, "from": curve.index[0].date(), "to": curve.index[-1].date(), "trades": len(trades),
                     "gross": (net + swap + units * spread).sum(), "spread": (units * spread).sum(),
                     "swap": swap.sum(), "net": net.sum(), "sharpe": sharpe(curve),
                     "stops": sum(t.reason == "stop" for t in trades)})
        curves.append(curve.resample("1D").last().ffill())
    df = pd.DataFrame(rows).set_index("sym")
    df.loc["ALL"] = [df["from"].min(), df["to"].max(), *df[["trades", "gross", "spread", "swap", "net"]].sum(), np.nan,
                     df["stops"].sum()]
    return df, pd.concat(curves, axis=1).ffill().bfill().sum(axis=1)


def luck(curve: pd.Series) -> dict:
    """t-stat ของผลตอบแทนรายวัน เทียบกับค่าที่กฎไร้ฝีมือดีที่สุดใน RULES_TRIED แบบน่าจะได้ (Bonferroni 5% ทางเดียว)"""
    from statistics import NormalDist
    r = curve.dropna().pct_change().dropna()
    t = float(r.mean() / r.std() * np.sqrt(len(r)))
    # เส้นทุนรวมเป็นรายวันปฏิทิน ปรับเป็นรายปีด้วย 365 จึงถูกหน่วย (สูตรด่าน 1 ใช้ 252 จึงได้ค่าต่ำกว่าจริง)
    return {"sharpe_gate": round(sharpe(curve), 2), "sharpe_365": round(float(r.mean() / r.std() * np.sqrt(365)), 2),
            "t": round(t, 2), "t_needed": round(NormalDist().inv_cdf(1 - 0.05 / RULES_TRIED), 2)}


def etf(sym: str) -> dict:
    d1 = trim_sparse(load_bars(sym, "D1"))
    d1 = d1[d1.index + pd.Timedelta(days=1) <= cut_of(sym)]
    r = lowcost.monthly_trend(d1)
    out = {"from": r.index[0].date(), "to": r.index[-1].date(), "in_market%": round(r["pos"].mean() * 100),
           "switches": int(r["pos"].diff().abs().sum())}
    years = (r.index[-1] - r.index[0]).days / 365.25
    for name in ("hold", "trend"):
        eq = (1 + r[name]).cumprod()
        out[f"{name}_cagr%"] = round((eq.iloc[-1] ** (1 / years) - 1) * 100, 1)
        out[f"{name}_dd%"] = round(((eq.cummax() - eq) / eq.cummax()).max() * 100, 1)
        out[f"{name}_sharpe"] = round(float(r[name].mean() / r[name].std() * np.sqrt(252)), 2)
    return out


def main() -> None:
    for style in ("dipday", "turnmonth"):
        df, curve = costs(style)
        print(f"\n== {style}: DEV ทุน 100,000 spread x1.0 ==\n{df.round(2).to_string()}")
        g = df.loc["ALL", "gross"]
        if g > 0:
            print(f"spread {df.loc['ALL', 'spread'] / g:.1%} ของ gross · swap {df.loc['ALL', 'swap'] / g:.1%} ของ gross")
        else:
            print("gross ไม่เป็นบวก จึงไม่มีสัดส่วนต้นทุน")
        print(f"เช็กโชค: {luck(curve)}")
        skipped = []
        tr, cv = run_style(style, "US500", False, 370.0, 1.0, skipped)
        print(f"US500 ทุน 370: {backtest.summary(tr, cv)} ข้าม {len(skipped)}")
    print("\n== เส้นเทียบ ETF (ทางเลือกแยก ไม่ใช้เกณฑ์ด่าน 1) ==")
    print(pd.DataFrame({s: etf(s) for s in SYMS}).T.to_string())


if __name__ == "__main__":
    main()
