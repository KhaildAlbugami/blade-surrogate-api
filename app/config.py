"""Settings, read from environment variables (all optional)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
DEVICE = os.getenv("DEVICE", "auto")                       # auto | cpu | cuda
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "0"))       # 0 = PyTorch default
MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_BATCH = int(os.getenv("MAX_BATCH", "64"))
API_VERSION = "1.0.0"
