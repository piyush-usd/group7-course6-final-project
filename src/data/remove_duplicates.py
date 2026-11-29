"""Cross-split pHash deduplication; removes matching TRAIN records only."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import imagehash
from PIL import Image
from common import DEFAULT_DATA_DIR, DEFAULT_SPLIT_DIR, write_json, resolve_image_path

POPCOUNT_LUT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def _manifest_signature(records, data_root):
    parts = []
    for r in records:
        p = resolve_image_path(r["image_path"], data_root)
        try:
            st = p.stat()
            parts.append(f"{r['image_path']}|{st.st_size}|{st.st_mtime_ns}")
        except OSError:
            parts.append(f"{r['image_path']}|MISSING")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def compute_phashes(records, split_name, data_root=DEFAULT_DATA_DIR, cache_dir=None):
    data_root = Path(data_root)
    cache_path = Path(cache_dir) / f"{split_name}_phash.npz" if cache_dir else None
    signature = _manifest_signature(records, data_root)
    if cache_path and cache_path.exists():
        try:
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached["signature"].item()) == signature and len(cached["hashes"]) == len(records):
                print(f"Using cached {split_name} pHashes: {cache_path}")
                return cached["hashes"].astype(np.uint64, copy=False)
        except Exception:
            pass

    hashes = np.empty(len(records), dtype=np.uint64)
    for i, row in enumerate(records):
        path = resolve_image_path(row["image_path"], data_root)
        with Image.open(path) as im:
            hashes[i] = np.uint64(int(str(imagehash.phash(im.convert("RGB"), hash_size=8)), 16))
        if (i + 1) % 1000 == 0 or i + 1 == len(records):
            print(f"  pHash {split_name}: {i + 1}/{len(records)}")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, hashes=hashes, signature=np.array(signature))
    return hashes


def _band_candidates(train_hashes, query_hash, band_bits=13):
    """Candidate generator with no false negatives for Hamming threshold <=4.

    Five disjoint bit bands are used. If two 64-bit hashes differ in at most
    four bits, at least one of the five bands must match exactly.
    """
    starts = [0, 13, 26, 39, 52]
    widths = [13, 13, 13, 13, 12]
    buckets = _band_candidates.buckets
    candidates = set()
    q = int(query_hash)
    for start, width in zip(starts, widths):
        mask = (1 << width) - 1
        key = (start, width, (q >> start) & mask)
        candidates.update(buckets.get(key, ()))
    if not candidates:
        return np.empty(0, dtype=np.int64)
    return np.fromiter(candidates, dtype=np.int64)


def find_train_duplicates(train_hashes, query_hashes, threshold=4, chunk_size=128):
    """Return a bool mask for train hashes matching any query hash.

    Uses multi-index candidate generation followed by exact XOR/popcount checks
    in bounded query chunks. This avoids the enormous full train x query matrix.
    """
    train_hashes = np.asarray(train_hashes, dtype=np.uint64)
    query_hashes = np.asarray(query_hashes, dtype=np.uint64)
    starts, widths = [0, 13, 26, 39, 52], [13, 13, 13, 13, 12]
    buckets = defaultdict(list)
    for idx, value in enumerate(train_hashes):
        v = int(value)
        for start, width in zip(starts, widths):
            buckets[(start, width, (v >> start) & ((1 << width) - 1))].append(idx)
    _band_candidates.buckets = buckets

    duplicate = np.zeros(len(train_hashes), dtype=bool)
    for q_start in range(0, len(query_hashes), chunk_size):
        q_block = query_hashes[q_start:q_start + chunk_size]
        for q in q_block:
            candidates = _band_candidates(train_hashes, q)
            if candidates.size == 0:
                continue
            xor = np.bitwise_xor(train_hashes[candidates], q)
            # uint64 -> 8 bytes -> lookup-table popcount
            distances = POPCOUNT_LUT[xor.view(np.uint8).reshape(-1, 8)].sum(axis=1)
            duplicate[candidates[distances <= threshold]] = True
    return duplicate


def deduplicate_train_split(threshold=4, chunk_size=128, split_dir=DEFAULT_SPLIT_DIR,
                            data_root=DEFAULT_DATA_DIR, cache_dir=None, report_dir=None):
    split_dir, data_root = Path(split_dir), Path(data_root)
    train_df = pd.read_csv(split_dir / "train.csv").fillna("")
    val_df = pd.read_csv(split_dir / "val.csv").fillna("")
    test_df = pd.read_csv(split_dir / "test.csv").fillna("")
    train, val, test = train_df.to_dict("records"), val_df.to_dict("records"), test_df.to_dict("records")
    train_h = compute_phashes(train, "train", data_root, cache_dir)
    val_h = compute_phashes(val, "val", data_root, cache_dir)
    test_h = compute_phashes(test, "test", data_root, cache_dir)
    eval_h = np.concatenate((val_h, test_h))
    dup_mask = find_train_duplicates(train_h, eval_h, threshold=threshold, chunk_size=chunk_size)
    removed = Counter(str(r.get("class_label", "unknown")) for r, d in zip(train, dup_mask) if d)
    kept = [r for r, d in zip(train, dup_mask) if not d]
    pd.DataFrame(kept, columns=train_df.columns).to_csv(split_dir / "train.csv", index=False)
    report = {
        "threshold_hamming": threshold,
        "train_before": len(train), "train_removed": int(dup_mask.sum()),
        "train_after": len(kept), "val_unchanged": len(val), "test_unchanged": len(test),
        "removed_per_class": dict(sorted(removed.items())),
        "method": "5-band candidate index + exact XOR/popcount verification",
    }
    if report_dir:
        write_json(Path(report_dir) / "duplicate_report.json", report)
    print(json.dumps(report, indent=2))
    return report
