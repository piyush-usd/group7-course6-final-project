import pandas as pd
from pathlib import Path
from common import DEFAULT_SPLIT_DIR


def build_split_csv(records, folder_name, split_dir=DEFAULT_SPLIT_DIR):
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    path = split_dir / f"{folder_name}.csv"
    columns = ["image_path", "image_url", "class_label", "label_idx"]
    df = pd.DataFrame(records)
    for col in columns:
        if col not in df.columns:
            df[col] = None
    df[columns].to_csv(path, index=False)
    print(f"{folder_name}: wrote {len(df)} rows -> {path}")
    return path
