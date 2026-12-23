"""อ่าน/เขียนข้อมูลราคาและ contract spec เป็นไฟล์ในโฟลเดอร์ data/ (ไม่ถูก commit)"""
import json
from pathlib import Path

import pandas as pd

from bot.risk import SymbolSpec

DATA = Path("data")


def bars_path(symbol: str, tf: str, root: Path = DATA) -> Path:
    return root / f"{symbol}_{tf}.csv"


def save_bars(df: pd.DataFrame, symbol: str, tf: str, root: Path = DATA) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    p = bars_path(symbol, tf, root)
    df.to_csv(p, index_label="time")
    return p


def load_bars(symbol: str, tf: str, root: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(bars_path(symbol, tf, root), index_col="time")
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def save_spec(spec: SymbolSpec, symbol: str, extra: dict, root: Path = DATA) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{symbol}_spec.json").write_text(json.dumps({**spec.__dict__, **extra}, indent=2))


def load_spec(symbol: str, root: Path = DATA) -> tuple[SymbolSpec, dict]:
    d = json.loads((root / f"{symbol}_spec.json").read_text())
    spec = SymbolSpec(d.pop("contract_size"), d.pop("volume_min"), d.pop("volume_step"), d.pop("volume_max"))
    return spec, d


def trim_sparse(df: pd.DataFrame, min_ratio: float = 0.5) -> pd.DataFrame:
    """ตัดประวัติช่วงต้นที่ข้อมูลขาด: เริ่มหลังเดือนสุดท้ายที่จำนวนแท่งต่ำกว่า min_ratio ของค่ากลาง 24 เดือนล่าสุด
    (ไม่นับเดือนปัจจุบันที่ยังไม่ครบ)"""
    month = df.index.tz_localize(None).to_period("M")
    counts = pd.Series(1, index=month).groupby(level=0).size()
    counts = counts.reindex(pd.period_range(month.min(), month.max(), freq="M"), fill_value=0)
    full = counts.iloc[:-1]
    sparse = full[full < full.iloc[-24:].median() * min_ratio]  # เทียบกับ 24 เดือนล่าสุด
    return df if sparse.empty else df[month > sparse.index[-1]]
