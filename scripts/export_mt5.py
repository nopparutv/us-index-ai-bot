"""ดึงราคาย้อนหลังและ contract spec จาก MT5 ที่ล็อกอินบัญชี demo อยู่ แล้วบันทึกลง data/
ใช้บน Windows:  python -m scripts.export_mt5 --symbols US500 US30 USTEC"""
import argparse

from bot.data import save_bars, save_spec
from bot.mt5_broker import MT5Broker

TFS = {"D1": 5000, "H4": 20000, "H1": 50000, "M15": 100000}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    a = ap.parse_args()
    br = MT5Broker(demo_only=True)
    for sym in a.symbols:
        spec = br.spec(sym)
        info = br.mt5.symbol_info(sym)
        save_spec(spec, sym, {"point": info.point, "digits": info.digits, "spread_points_now": info.spread,
                              "currency_profit": info.currency_profit})
        for tf, n in TFS.items():
            try:
                df = br.bars(sym, tf, n)
            except RuntimeError as e:
                print(f"{sym} {tf}: {e}")
                continue
            p = save_bars(df, sym, tf)
            print(f"{sym} {tf}: {len(df)} แท่ง {df.index[0]} -> {df.index[-1]}  ({p})")
    br.mt5.shutdown()


if __name__ == "__main__":
    main()
