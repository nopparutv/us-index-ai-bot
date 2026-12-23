"""เช็กว่า MT5 ให้แท่ง 1 นาที ย้อนหลังได้ถึงเมื่อไหร่ พิมพ์เฉพาะจำนวนแท่งและวันที่ ไม่พิมพ์หรือบันทึกราคา
    python -m scripts.check_m1 --symbols US500 US30 NAS100 --server-time ny7"""
import argparse

import pandas as pd

from bot.mt5_broker import MT5Broker
from bot.servertime import to_utc

CHUNK = 99990


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", required=True)
    ap.add_argument("--server-time", choices=["utc", "ny7"], required=True)
    a = ap.parse_args()
    br = MT5Broker(a.server_time, demo_only=True)
    mt5 = br.mt5
    print(f"Max bars ของ terminal: {mt5.terminal_info().maxbars}")
    for sym in a.symbols:
        total, first, last, err = 0, None, None, None
        while total < 3_000_000:
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 1 + total, CHUNK)
            if rates is None or len(rates) == 0:
                err = mt5.last_error()
                break
            t = to_utc(pd.DataFrame(rates)["time"], a.server_time)
            first = t[0]
            last = last if last is not None else t[-1]
            total += len(rates)
        print(f"{sym} M1: {total} แท่ง {first} -> {last}" + (f" (หยุดที่ {err})" if err else ""))
    mt5.shutdown()


if __name__ == "__main__":
    main()
