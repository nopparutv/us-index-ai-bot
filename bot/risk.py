"""Risk manager: กฎตายตัว AI แก้ไม่ได้ ทุกคำสั่งต้องผ่านที่นี่"""
import math
from dataclasses import dataclass


@dataclass
class SymbolSpec:
    contract_size: float   # มูลค่าต่อ 1 จุดราคา ต่อ 1 lot (หน่วยเงินบัญชี) ดูจาก symbol_info ของโบรกเกอร์
    volume_min: float
    volume_step: float
    volume_max: float


@dataclass
class RiskLimits:
    risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 6.0
    max_drawdown_pct: float = 15.0
    max_open_positions: int = 3
    max_leverage: float = 2.0


class RiskManager:
    def __init__(self, limits: RiskLimits):
        self.l = limits

    def position_size(self, equity: float, stop_distance: float, spec: SymbolSpec, ai_scale: float = 1.0,
                      price: float | None = None, open_notional: float = 0.0) -> float:
        """คืน lot ที่ปัดลงตาม step; คืน 0 ถ้า lot ขั้นต่ำเสี่ยงหรือใช้ leverage เกินกำหนด
        ถ้าส่ง price มา จะจำกัดมูลค่าสถานะรวม (open_notional + ไม้ใหม่) ไม่เกิน equity * max_leverage"""
        if stop_distance <= 0 or equity <= 0:
            return 0.0
        ai_scale = min(max(ai_scale, 0.0), 1.0)  # AI ลดขนาดได้ แต่เพิ่มไม่ได้
        risk_money = equity * self.l.risk_per_trade_pct / 100 * ai_scale
        raw = risk_money / (stop_distance * spec.contract_size)
        if price is not None:
            room = max(equity * self.l.max_leverage - open_notional, 0.0)
            raw = min(raw, room / (price * spec.contract_size))
        lots = math.floor(raw / spec.volume_step + 1e-9) * spec.volume_step
        lots = min(round(lots, 8), spec.volume_max)
        return lots if lots >= spec.volume_min else 0.0

    def can_open(self, *, equity: float, peak_equity: float, day_start_equity: float,
                 week_start_equity: float, open_positions: int) -> tuple[bool, str]:
        if peak_equity > 0 and (peak_equity - equity) / peak_equity * 100 >= self.l.max_drawdown_pct:
            return False, "max_drawdown"
        if (day_start_equity - equity) / day_start_equity * 100 >= self.l.max_daily_loss_pct:
            return False, "daily_loss"
        if (week_start_equity - equity) / week_start_equity * 100 >= self.l.max_weekly_loss_pct:
            return False, "weekly_loss"
        if open_positions >= self.l.max_open_positions:
            return False, "max_positions"
        return True, "ok"
