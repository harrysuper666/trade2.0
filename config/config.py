import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent

DATA_DIR = BASE_DIR / "data"
LOG_DIR = BASE_DIR / "logs"
CACHE_DIR = DATA_DIR / "cache"

for d in [DATA_DIR, LOG_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

QMT_CONFIG = {
    "account_id": os.getenv("QMT_ACCOUNT_ID", ""),
    "trade_password": os.getenv("QMT_TRADE_PASSWORD", ""),
    "mini_qmt_path": os.getenv("QMT_MINI_PATH", r"C:\国金证券QMT\userdata_mini"),
    "is_simulation": os.getenv("QMT_SIMULATION", "true").lower() == "true",
}

TUSHARE_TOKEN = os.getenv("TUSHARE_TOKEN", "")

AI_CONFIG = {
    "api_key": os.getenv("OPENAI_API_KEY", ""),
    "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    "model": os.getenv("AI_MODEL", "gpt-4"),
}

TRADING_CONFIG = {
    "initial_capital": float(os.getenv("INITIAL_CAPITAL", "1000000")),
    "max_position_pct": float(os.getenv("MAX_POSITION_PCT", "0.3")),
    "stop_loss_pct": float(os.getenv("STOP_LOSS_PCT", "0.08")),
    "take_profit_pct": float(os.getenv("TAKE_PROFIT_PCT", "0.15")),
    "min_trade_amount": int(os.getenv("MIN_TRADE_AMOUNT", "100")),
}

DATA_CONFIG = {
    "default_start_date": "20200101",
    "cache_expire_hours": 4,
    "max_retries": 3,
    "retry_delay": 1,
}
