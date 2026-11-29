from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_SPLIT_DIR = DEFAULT_DATA_DIR / "splits"
DEFAULT_REPORT_DIR = DEFAULT_DATA_DIR / "reports"


def read_jsonl(path):
    """Read one JSON object per line."""
    return pd.read_json(Path(path), lines=True).to_dict(orient="records")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def resolve_image_path(image_path, data_root):
    p = Path(str(image_path))
    return p if p.is_absolute() else Path(data_root) / p
