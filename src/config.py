"""Project-wide paths and defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                 # Hugging Face (crypto-lob-stream) files
TARDIS_RAW_DIR = DATA_DIR / "raw_tardis"   # Tardis.dev free days, converted to the same schema
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

HF_REPO = "Goooddy/crypto-lob-stream"
TARDIS_URL = "https://datasets.tardis.dev/v1"
TARDIS_EXCHANGE = "binance-futures"
EXCHANGE = "binance_futures"   # Binance USD-M perpetual futures
ASSET = "BTCUSDT"
TABLES = ("depth", "trades", "snapshots")

# Binance futures REST snapshots hold 1000 levels per side, so we keep at most that many.
MAX_DEPTH = 1000
TOP_LEVELS = 5


def table_dir(table: str, exchange: str = EXCHANGE, asset: str = ASSET, root: Path = RAW_DIR) -> Path:
    """Local folder holding one table, mirroring the dataset layout {table}/{exchange}/{asset}/."""
    return root / table / exchange / asset


def raw_root(source: str) -> Path:
    """Raw data folder for a source: "hf" or "tardis"."""
    return {"hf": RAW_DIR, "tardis": TARDIS_RAW_DIR}[source]

TICK = 0.1  # BTCUSDT perpetual price tick (USDT)
