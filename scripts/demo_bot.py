"""บอท demo US500 ทุนสมมติ 500 USD กฎ noise เดิม (ดู DEMO_BOT.md) ใช้ได้กับบัญชี demo เท่านั้น
    python -m scripts.demo_bot --check               ตรวจความพร้อม อ่านอย่างเดียว
    python -m scripts.demo_bot                       เดินบอทแบบไม้สมมติ ไม่ส่งคำสั่ง
    python -m scripts.demo_bot --send-demo-orders    ส่งคำสั่งเข้าบัญชี demo
หยุด: สร้างไฟล์ logs/demo_bot/STOP (ปิดไม้ของบอทแล้วจบ) · Ctrl+C จบทันทีโดยไม้ที่เปิดยังมี stop อยู่"""
import argparse
import csv
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from bot import demo_engine as de

OUT, POLL, ERROR_EVERY = Path("logs/demo_bot"), 2.0, 60.0


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-time", choices=["utc", "ny7"], default="ny7")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--send-demo-orders", action="store_true")
    return ap.parse_args(argv)


@contextmanager
def single_instance(out: Path):
    import msvcrt
    with open(out / "lock", "a+") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit("มีบอทเปิดอยู่แล้ว")
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def journal(out: Path, mode: str):
    """พิมพ์และต่อท้าย CSV ทุกเหตุการณ์"""
    path = out / f"events_{mode}.csv"

    def log(kind, **k):
        now = pd.Timestamp.now(tz="UTC").floor("s")
        detail = " ".join(f"{a}={b}" for a, b in k.items())
        print(f"{now.tz_convert('Asia/Bangkok'):%Y-%m-%d %H:%M:%S} {kind} {detail}", flush=True)
        if kind in ("error", "stale"):
            print("\a", end="")
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time_utc", "event", "detail"])
            w.writerow([now, kind, detail])
    return log


def loop(eng: de.Engine, out: Path, clock=lambda: pd.Timestamp.now(tz="UTC"), sleep=time.sleep) -> None:
    last, last_time = None, None
    while True:
        now = clock()
        try:
            if (out / "STOP").exists():
                if eng.b.position():
                    eng._close("stop_file", now)
                eng.log("stopped", why="STOP")
                return
            eng.step(now)
            last = None
        except Exception as e:
            if repr(e) != last or (now - last_time).total_seconds() >= ERROR_EVERY:
                last, last_time = repr(e), now
                eng.log("error", at="loop", error=repr(e))
        sleep(POLL)


def check(br) -> None:
    m, now = br.mt5, pd.Timestamp.now(tz="UTC")
    term, info, tick = m.terminal_info(), m.symbol_info(br.symbol), m.symbol_info_tick(br.symbol)
    bars = br.bars()
    signals, _ = de.session.noise(br.symbol, bars)
    state = de.account_state(br.deals(), now, de.CAPITAL, de.START)
    age = (now - br._utc(tick.time)).total_seconds()
    day = now.tz_convert(de.session.NY).strftime("%Y-%m-%d")
    end = de.close_minute(day)
    rows = [("บัญชี demo", True), ("เชื่อมต่อเซิร์ฟเวอร์", term.connected), ("ปุ่ม Algo Trading เปิด", term.trade_allowed),
            ("lot ขั้นต่ำ 0.1", info.volume_min <= de.MAX_LOTS), ("ไม่มีไม้อื่นบน US500", not br.has_foreign_position())]
    for name, ok in rows:
        print(f"{'ผ่าน   ' if ok else 'ไม่ผ่าน'} {name}")
    print(f"spread {tick.ask - tick.bid:.1f} จุด (เพดาน {de.MAX_SPREAD}) · ราคาล่าสุดเมื่อ {age:,.0f} วินาทีก่อน"
          " (ตอนตลาดเปิดควรไม่กี่วินาที ถ้าติดลบหรือห่างมาก นาฬิกาเครื่องหรือ --server-time ผิด)")
    print(f"แท่งล่าสุด {bars.index[-1]} · วันนี้ ({day}) {'ไม่เทรด' if end is None else f'ตลาดปิด {end // 60}:{end % 60:02d} New York'}")
    print(f"ทุนสมมติ {state['equity']:.2f} USD · stop ที่รับได้ไม่เกิน {state['equity'] / 100 / de.MAX_LOTS / br.spec.contract_size:.0f} จุด"
          f" · มูลค่า 0.1 lot {tick.ask * de.MAX_LOTS * br.spec.contract_size:,.0f} USD")
    code, note = br.try_order()
    print(f"MT5 ตรวจรูปแบบคำสั่ง (ไม่ได้ส่ง): {code} {note}")
    if signals:
        s = signals[-1]
        print(f"สัญญาณล่าสุด {s.time} {s.side} stop {s.stop_distance:.0f} จุด")


def main() -> None:
    a = parse()
    from bot.demo_broker import DemoBroker
    br = DemoBroker(a.server_time)
    if a.check:
        check(br)
        br.mt5.shutdown()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "STOP").exists():
        raise SystemExit(f"มีไฟล์ {OUT / 'STOP'} ค้างอยู่ ลบก่อนเริ่ม")
    mode = "demo" if a.send_demo_orders else "paper"
    if a.send_demo_orders and not br.mt5.terminal_info().trade_allowed:
        raise SystemExit("เปิดปุ่ม Algo Trading ใน MT5 ก่อน")
    trader = br if a.send_demo_orders else de.PaperBroker(br.bars, br.tick, br.spec.contract_size)
    with single_instance(OUT):
        log = journal(OUT, mode)
        log("start", mode=mode, first_day=de.START.date())
        try:
            loop(de.Engine(trader, log=log), OUT)
        except KeyboardInterrupt:
            log("stopped", why="Ctrl+C")
        finally:
            br.mt5.shutdown()


if __name__ == "__main__":
    main()
