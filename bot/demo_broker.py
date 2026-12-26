"""MT5 สำหรับบอท demo: ตรวจว่าเป็นบัญชี demo ก่อนส่งทุกคำสั่ง ไม่มีตัวเลือกให้ปิดการตรวจ"""
import pandas as pd

from bot import demo_engine as de
from bot.mt5_broker import MT5Broker
from bot.servertime import to_utc

BARS = 3000  # ราว 6 สัปดาห์ กฎใช้ย้อนหลัง 14 วันทำการ


class DemoBroker(MT5Broker):
    def __init__(self, server_time: str = "ny7", symbol: str = de.SYMBOL):
        super().__init__(server_time, demo_only=True)
        self.symbol = symbol
        self.mt5.symbol_select(symbol, True)
        self.spec = super().spec(symbol)

    def bars(self):
        return super().bars(self.symbol, "M15", BARS)

    def _utc(self, epoch) -> pd.Timestamp:
        return to_utc(pd.Series([epoch]), self.server_time)[0]

    def tick(self):
        t = self.mt5.symbol_info_tick(self.symbol)
        if t is None or t.bid <= 0:
            raise RuntimeError(f"ไม่มีราคา {self.symbol}")
        return t.bid, t.ask

    def _positions(self):
        found = self.mt5.positions_get(symbol=self.symbol)
        if found is None:  # None = อ่านไม่ได้ ไม่ใช่ "ไม่มีไม้"
            raise RuntimeError("อ่านไม้ที่เปิดอยู่ไม่ได้")
        return found

    def _ours(self):
        return [p for p in self._positions() if p.magic == de.MAGIC]

    def has_foreign_position(self) -> bool:
        return any(p.magic != de.MAGIC for p in self._positions())

    def position(self):
        ours = self._ours()
        if not ours:
            return None
        p = ours[0]
        side = "buy" if p.type == self.mt5.POSITION_TYPE_BUY else "sell"
        return de.Position(side, p.volume, p.price_open, p.sl, self._utc(p.time))

    def _history(self):
        """ทุก deal ของไม้ที่บอทเปิด รวมที่ stop หรือคนปิดเอง"""
        lo, hi = de.START - pd.Timedelta(days=3), pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=2)
        found = self.mt5.history_deals_get(lo.to_pydatetime(), hi.to_pydatetime())
        if found is None:
            raise RuntimeError("อ่านประวัติไม้ไม่ได้")
        ids = {d.position_id for d in found if d.magic == de.MAGIC and d.symbol == self.symbol}
        return [d for d in found if d.position_id in ids]

    def deals(self):
        return [de.Deal(self._utc(d.time), d.profit + d.commission + d.swap + d.fee, d.comment) for d in self._history()]

    def entered_since(self, t) -> bool:
        return any(d.entry == self.mt5.DEAL_ENTRY_IN and self._utc(d.time) >= t for d in self._history())

    def poll(self, now):
        pass  # stop อยู่ที่เซิร์ฟเวอร์ของโบรกเกอร์แล้ว

    def _request(self, side: str, lots: float, comment: str, **extra) -> dict:
        m, (bid, ask) = self.mt5, self.tick()
        return {"action": m.TRADE_ACTION_DEAL, "symbol": self.symbol, "volume": lots,
               "type": m.ORDER_TYPE_BUY if side == "buy" else m.ORDER_TYPE_SELL,
               "price": ask if side == "buy" else bid, "deviation": 20, "magic": de.MAGIC, "comment": comment,
               "type_time": m.ORDER_TIME_GTC, "type_filling": m.ORDER_FILLING_IOC, **extra}

    def try_order(self) -> tuple[int | None, str]:
        """ให้ MT5 ตรวจรูปแบบคำสั่ง (order_check) โดยไม่ส่งจริง"""
        req = self._request("buy", de.MAX_LOTS, "check", sl=round(self.tick()[0] - 40, 1))
        res = self.mt5.order_check(req)
        return (None, str(self.mt5.last_error())) if res is None else (res.retcode, res.comment)

    def _send(self, side: str, lots: float, comment: str, **extra) -> float:
        m = self.mt5
        info = m.account_info()
        if info is None or info.trade_mode != m.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError("บัญชีที่ล็อกอินไม่ใช่ demo: ไม่ส่งคำสั่ง")
        req = self._request(side, lots, comment, **extra)
        res = m.order_send(req)
        if res is None or res.retcode != m.TRADE_RETCODE_DONE:
            raise RuntimeError(f"order_send ล้มเหลว: {getattr(res, 'retcode', None)} {getattr(res, 'comment', '')}")
        return res.price

    def open(self, side, lots, stop, now):
        digits = self.mt5.symbol_info(self.symbol).digits
        sent = self._send(side, lots, "noise500", sl=round(stop, digits))
        pos = self.position()
        return pos.price if pos else sent

    def close(self, reason, now):
        price = None
        for p in self._ours():
            side = "sell" if p.type == self.mt5.POSITION_TYPE_BUY else "buy"
            price = self._send(side, p.volume, reason, position=p.ticket)
        return price
