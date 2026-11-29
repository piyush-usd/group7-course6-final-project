import pandas as pd
from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, read_jsonl, write_json

train_df = pd.read_csv(DEFAULT_DATA_DIR/"dataset_256/splits/train.csv")

print("Training records:", len(train_df))
print("\nClass distribution:")
print(train_df["label_idx"].value_counts().sort_index())

print("\nUnique classes:", train_df["label_idx"].nunique())