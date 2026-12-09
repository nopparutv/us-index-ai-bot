"""Claude เป็นตัวกรองสัญญาณ ไม่ได้สร้างสัญญาณเอง
ตอบ JSON: {"action": "approve|reject|reduce", "confidence": 0-1, "size_scale": 0-1, "reason": "..."}
เรียกไม่สำเร็จหรือตอบผิดรูปแบบ = reject (ไม่เทรด)"""
import json
import os
from dataclasses import dataclass

from bot.signals import Signal

SYSTEM = (
    "You are a risk-aware trading signal filter for US index CFDs. "
    "You never create trades. You review one rule-based signal plus market context and reply with JSON only: "
    '{"action": "approve" | "reject" | "reduce", "confidence": number 0-1, "size_scale": number 0-1, "reason": short string}. '
    "Reject when high-impact events (FOMC, CPI, NFP) are within 30 minutes, when context contradicts the signal, "
    "or when information is missing. Use reduce when the setup is valid but risk is elevated."
)


@dataclass
class Decision:
    action: str
    confidence: float
    size_scale: float
    reason: str

    @property
    def tradable(self) -> bool:
        return self.action in ("approve", "reduce")


REJECT = Decision("reject", 0.0, 0.0, "ai_unavailable")


def parse(text: str, min_confidence: float) -> Decision:
    try:
        s = text[text.index("{"): text.rindex("}") + 1]
        d = json.loads(s)
        action = d["action"]
        conf = float(d["confidence"])
        scale = float(d.get("size_scale", 1.0 if action == "approve" else 0.5))
    except (ValueError, KeyError, TypeError):
        return Decision("reject", 0.0, 0.0, "bad_response")
    if action not in ("approve", "reject", "reduce"):
        return Decision("reject", 0.0, 0.0, "bad_action")
    if action != "reject" and conf < min_confidence:
        return Decision("reject", conf, 0.0, f"low_confidence:{conf}")
    scale = 0.0 if action == "reject" else min(max(scale, 0.0), 1.0)
    return Decision(action, conf, scale, str(d.get("reason", ""))[:300])


class ClaudeFilter:
    def __init__(self, model: str = "claude-sonnet-5-5", min_confidence: float = 0.6, timeout_sec: float = 20):
        import anthropic  # นำเข้าตอนใช้งาน เพื่อให้ backtest รันได้โดยไม่ต้องมี key
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=timeout_sec)
        self.model = model
        self.min_confidence = min_confidence

    def review(self, signal: Signal, context: dict) -> Decision:
        prompt = json.dumps({"signal": {"time": str(signal.time), "symbol": signal.symbol, "side": signal.side,
                                        "stop_distance": signal.stop_distance, "reason": signal.reason},
                             "context": context}, default=str)
        try:
            msg = self.client.messages.create(model=self.model, max_tokens=300, system=SYSTEM,
                                              messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        except Exception:  # noqa: BLE001  เครือข่าย/โควตา/อื่น ๆ = ไม่เทรด
            return REJECT
        return parse(text, self.min_confidence)
