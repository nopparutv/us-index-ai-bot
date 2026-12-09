from dataclasses import dataclass, field
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass
class Signal:
    time: object            # เวลาปิดของแท่งสัญญาณ
    symbol: str
    side: Side
    stop_distance: float    # ระยะ stop เป็นจุดราคา
    reason: str
    take_profit_distance: float | None = None
    meta: dict = field(default_factory=dict)
