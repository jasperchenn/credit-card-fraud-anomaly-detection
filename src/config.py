"""共用設定：路徑與隨機種子。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
CACHE_DIR = DATA_DIR / "openml_cache"

OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
OPENML_DATA_ID = 1597  # CreditCardFraudDetection
