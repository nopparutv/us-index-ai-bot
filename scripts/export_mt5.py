"""ดึงราคาย้อนหลังและ contract spec จาก MT5 ที่ล็อกอินบัญชี demo อยู่ แล้วบันทึกลง data/
ใช้บน Windows:  python -m scripts.export_mt5 --symbols US500 US30 USTEC"""
import argparse

from bot.data import save_bars, save_spec
from bot.mt5_broker import MT5Broker

TFS = {"D1": 5000, "H4": 20000, "H1": 50000, "M30": 99990, "M15": 99990}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--server-time", choices=["utc", "ny7"], required=True,
                    help="เวลาเซิร์ฟเวอร์ใน Market Watch: utc = ตรงกับ UTC, ny7 = เวลา New York + 7 ชม. (GMT+2/+3)")
    ap.add_argument("--tfs", nargs="+", choices=list(TFS), default=["D1", "H4", "H1", "M15"])
    a = ap.parse_args()
    br = MT5Broker(a.server_time, demo_only=True)
    for sym in a.symbols:
        spec = br.spec(sym)
        info = br.mt5.symbol_info(sym)
        extra = {"point": info.point, "digits": info.digits, "spread_points_now": info.spread,
                 "currency_profit": info.currency_profit, "swap_mode": info.swap_mode,
                 "swap_long_raw": info.swap_long, "swap_short_raw": info.swap_short}
        if info.swap_mode == br.mt5.SYMBOL_SWAP_MODE_POINTS:
            # MT5: ค่าติดลบ = ถูกหัก; backtest ใช้ค่าบวก = ต้นทุน
            extra["swap_long_price"] = -info.swap_long * info.point
            extra["swap_short_price"] = -info.swap_short * info.point
        elif info.swap_mode in (5, 6):  # % ต่อปี
            extra["swap_long_pct"] = -info.swap_long
            extra["swap_short_pct"] = -info.swap_short
        else:
            print(f"{sym}: swap_mode={info.swap_mode} แปลงอัตโนมัติไม่ได้ ให้ใส่ swap_long_price/swap_short_price ใน spec.json เอง")
        save_spec(spec, sym, extra)
        for tf, n in ((t, TFS[t]) for t in a.tfs):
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
