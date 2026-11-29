"""Download images from image_url when needed, validate them, and build split records."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
import math
import os
import tempfile
import threading

import requests
from PIL import Image, UnidentifiedImageError

from common import DEFAULT_DATA_DIR, resolve_image_path, write_json

_thread_local = threading.local()
_sessions_lock = threading.Lock()
_sessions = []


def _get_session():
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"User-Agent": "Mozilla/5.0 (compatible; dataset-image-validator/1.0)"})
        _thread_local.session = session
        with _sessions_lock:
            _sessions.append(session)
    return session


def _close_sessions():
    with _sessions_lock:
        while _sessions:
            try:
                _sessions.pop().close()
            except Exception:
                pass


def _has_value(value):
    if value is None:
        return False
    if isinstance(value, float) and math.isnan(value):
        return False
    return bool(str(value).strip())


def validate_image_bytes(image_bytes):
    """Return (valid, reason) after checking image structure and full decoding."""
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
        with Image.open(BytesIO(image_bytes)) as image:
            image.load()
        return True, None
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        return False, f"invalid_image: {exc}"


def validate_local_image(path):
    """Check an already-downloaded local image."""
    path = Path(path)
    if not path.is_file():
        return False, "missing_file"
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True, None
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        return False, f"unreadable_local_image: {exc}"


def download_and_validate_image(image_url, destination, session, timeout=(10, 30)):
    """Download image_url, validate bytes, then atomically save to destination."""
    try:
        response = session.get(image_url, timeout=timeout)
        response.raise_for_status()
        image_bytes = response.content
        if not image_bytes:
            return False, "empty_response"

        ok, reason = validate_image_bytes(image_bytes)
        if not ok:
            return False, reason

        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file in the destination folder, then atomically replace.
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{destination.stem}_", suffix=destination.suffix,
            dir=str(destination.parent)
        )
        try:
            with os.fdopen(fd, "wb") as image_file:
                image_file.write(image_bytes)
            os.replace(temp_name, destination)
        finally:
            if os.path.exists(temp_name):
                os.remove(temp_name)
        return True, None

    except requests.RequestException as exc:
        return False, f"download_failed: {exc}"
    except OSError as exc:
        return False, f"file_write_failed: {exc}"


def _process_one(row, data_root, timeout):
    image_path = row.get("image_path")
    image_url = row.get("image_url")

    if not _has_value(image_path):
        return False, "missing_image_path"

    destination = resolve_image_path(str(image_path), data_root)
    # Reuse already-downloaded, fully decodable local images so reruns resume fast.
    ok, _ = validate_local_image(destination)
    if ok:
        return True, None

    if not _has_value(image_url):
        return False, "missing_image_url"

    ok, reason = download_and_validate_image(
        str(image_url).strip(), destination, _get_session(), timeout=timeout
    )
    if ok:
        ok, reason = validate_local_image(destination)
    return ok, reason


def process_split(filtered_data, folder_name, limit=None, data_root=DEFAULT_DATA_DIR,
                  report_dir=None, verbose_every=500, timeout=(10, 30), max_workers=16):
    """Ensure each record has a valid local image, downloading from image_url if needed.

    limit=None processes all filtered records. A positive integer processes only
    the first N records (quick-test mode).
    """
    if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1):
        raise ValueError("limit must be None or a positive integer")

    rows = list(filtered_data if limit is None else filtered_data[:limit])
    data_root = Path(data_root)
    valid, dropped = [], Counter()
    dropped_examples = []

    print(
        f"\nProcessing {folder_name}: {len(rows)} records"
        + (f" (limited from {len(filtered_data)})" if limit is not None else " (all records)")
    )

    outcomes = [None] * len(rows)
    completed = 0
    valid_count = 0
    dropped_count = 0

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_one, row, data_root, timeout): idx
                for idx, row in enumerate(rows)
            }
            for future in as_completed(futures):
                idx = futures[future]
                ok, reason = future.result()
                outcomes[idx] = (ok, reason)
                completed += 1
                if ok:
                    valid_count += 1
                else:
                    dropped_count += 1

                if verbose_every and (completed % verbose_every == 0 or completed == len(rows)):
                    print(
                        f"  Processed {completed}/{len(rows)}; "
                        f"valid={valid_count}; dropped={dropped_count}"
                    )
    finally:
        _close_sessions()

    for row, (ok, reason) in zip(rows, outcomes):
        if ok:
            valid.append(dict(row))
        else:
            label = str(row.get("class_label", "unknown"))
            dropped[label] += 1
            dropped_examples.append({
                "image_path": row.get("image_path"),
                "image_url": row.get("image_url"),
                "class_label": label,
                "reason": reason,
            })

    report = {
        "split": folder_name,
        "records_considered": len(rows),
        "records_available_after_filter": len(filtered_data),
        "valid_records": len(valid),
        "dropped_records": sum(dropped.values()),
        "dropped_per_class": dict(sorted(dropped.items())),
        "dropped_examples": dropped_examples,
        "limit": limit,
    }
    if report_dir:
        write_json(Path(report_dir) / f"{folder_name}_validation_report.json", report)

    print(f"{folder_name}: valid={len(valid)}, dropped={sum(dropped.values())}")
    return valid
