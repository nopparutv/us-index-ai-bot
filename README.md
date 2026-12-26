# us-index-ai-bot

บอทเทรด CFD ดัชนีสหรัฐฯ (US30 / US500 / USTEC) บน MetaTrader 5
กฎเชิงปริมาณสร้างสัญญาณ → Claude กรองสัญญาณ → Risk manager (AI แก้ไม่ได้) → MT5

แผนโครงการ: https://claude.ai/artifact/TfYsXjqCkDN6CFqjvzMTKx

## โครงสร้าง
- `bot/indicators.py`   EMA, RSI, ATR
- `bot/strategies/swing.py`     Swing: D1 regime + H4 EMA cross / RSI(2) pullback
- `bot/strategies/intraday.py`  Intraday: Opening range breakout ตลาด New York
- `bot/risk.py`         ขนาดไม้จากความเสี่ยง %, daily/weekly loss, drawdown kill
- `bot/ai_filter.py`    เรียก Claude API ให้ตอบ approve/reject/reduce เป็น JSON
- `bot/backtest.py`     backtest แบบแท่งปิด, fill ที่ราคาเปิดแท่งถัดไป, คิด spread
- `bot/mt5_broker.py`   ดึงราคา/ส่งคำสั่งผ่าน MetaTrader5 Python API (Windows เท่านั้น)
- `bot/data.py`         อ่าน/เขียนราคาและ spec ในโฟลเดอร์ data/
- `scripts/export_mt5.py`  ดึงราคาย้อนหลัง + contract spec จาก MT5 (บัญชี demo)
- `scripts/run_backtest.py` รัน swing กับ intraday แล้วเทียบกับเกณฑ์ด่าน 1
- `config/settings.example.yaml`  ค่าตั้งต้น

## เริ่มใช้ (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy config\settings.example.yaml config\settings.yaml
pytest
```
ตั้งค่า `ANTHROPIC_API_KEY` เป็น environment variable ห้ามใส่ key ลงไฟล์ใน repo

## สถานะ
ยังเป็นโครงเริ่มต้น เดือนที่ 1 = backtest เท่านั้น ห้ามต่อบัญชีเงินจริงจนผ่านด่าน 1 และ 2

## เดือนที่ 1: backtest
1. เปิด MT5 และล็อกอินบัญชี **demo** ของโบรกเกอร์ที่เลือก
2. ดูชื่อ symbol ดัชนีใน Market Watch แล้วรัน
   `python -m scripts.export_mt5 --symbols US500 US30 USTEC --server-time ny7`
   (ใช้ `ny7` ถ้าเวลาใน Market Watch คือ GMT+2/+3, ใช้ `utc` ถ้าเป็น UTC)
3. รัน `python -m scripts.run_backtest --symbols US500 US30 USTEC --equity 1000`
   ผลที่ได้เป็นช่วง DEV (70% แรก) ห้ามปรับกฎโดยดูช่วง HOLDOUT
