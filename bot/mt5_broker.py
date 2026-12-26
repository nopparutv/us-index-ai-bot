"""ตัวเชื่อม MetaTrader 5 (ใช้ได้บน Windows ที่ติดตั้ง MT5 terminal เท่านั้น)
ค่าเริ่มต้น demo_only=True: ถ้าบัญชีไม่ใช่ demo จะหยุดทันที
ต่อกับ Pepperstone เท่านั้น: ถ้าเครื่องเปิด MT5 หลายโบรกเกอร์ ผลไปข้างหน้าต้องไม่สลับแหล่งราคา"""
from pathlib import Path

import pandas as pd

from bot.risk import SymbolSpec
from bot.servertime import to_utc

TIMEFRAMES = {"M1": "TIMEFRAME_M1", "M15": "TIMEFRAME_M15", "M30": "TIMEFRAME_M30", "H1": "TIMEFRAME_H1", "H4": "TIMEFRAME_H4", "D1": "TIMEFRAME_D1"}
TERMINAL = r"C:\Program Files\Pepperstone MetaTrader 5\terminal64.exe"  # ไม่พบไฟล์ = ให้ MT5 เลือกเอง แล้วตรวจ server
SERVER = "Pepperstone"


class MT5Broker:
    def __init__(self, server_time: str, demo_only: bool = True):
        """server_time = เวลาของเซิร์ฟเวอร์โบรกเกอร์: "utc" หรือ "ny7" (ดู bot/servertime.py)"""
        self.server_time = server_time
        import MetaTrader5 as mt5
        self.mt5 = mt5
        if not (mt5.initialize(TERMINAL) if Path(TERMINAL).exists() else mt5.initialize()):
            raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("ไม่พบบัญชี MT5 ที่ล็อกอินอยู่")
        if SERVER.lower() not in info.server.lower():
            mt5.shutdown()
            raise RuntimeError(f"ต่อกับ {info.server} ไม่ใช่ {SERVER}: หยุดเพื่อไม่ให้ราคาคนละโบรกเกอร์ปนกัน")
        if demo_only and info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            mt5.shutdown()
            raise RuntimeError("demo_only=True แต่บัญชีที่ล็อกอินไม่ใช่ demo: หยุดเพื่อความปลอดภัย")

    def bars(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        tf = getattr(self.mt5, TIMEFRAMES[timeframe])
        rates = self.mt5.copy_rates_from_pos(symbol, tf, 1, count)  # เริ่มที่ 1 = ข้ามแท่งที่ยังไม่ปิด
        if rates is None:
            raise RuntimeError(f"ดึงราคา {symbol} {timeframe} ไม่ได้: {self.mt5.last_error()}")
        df = pd.DataFrame(rates)
        df.index = to_utc(df["time"], self.server_time)
        return df[["open", "high", "low", "close", "tick_volume", "spread"]]

    def spec(self, symbol: str) -> SymbolSpec:
        s = self.mt5.symbol_info(symbol)
        if s is None:
            raise RuntimeError(f"ไม่พบ symbol {symbol}")
        # มูลค่าต่อ 1 จุดราคาต่อ 1 lot = tick_value / tick_size
        return SymbolSpec(s.trade_tick_value / s.trade_tick_size, s.volume_min, s.volume_step, s.volume_max)

    def equity(self) -> float:
        return float(self.mt5.account_info().equity)

    def send(self, symbol: str, side: str, lots: float, stop: float, tp: float | None = None, comment: str = "ai-bot"):
        mt5 = self.mt5
        tick = mt5.symbol_info_tick(symbol)
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": lots,
            "type": mt5.ORDER_TYPE_BUY if side == "buy" else mt5.ORDER_TYPE_SELL,
            "price": tick.ask if side == "buy" else tick.bid,
            "sl": stop, "deviation": 20, "magic": 240901, "comment": comment,
            "type_time": mt5.ORDER_TIME_GTC, "type_filling": mt5.ORDER_FILLING_IOC,
        }
        if tp:
            req["tp"] = tp
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            raise RuntimeError(f"order_send ล้มเหลว: {res}")
        return res
