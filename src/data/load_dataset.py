from common import read_jsonl


def load_json(file_path):
    """Backward-compatible JSONL loader."""
    return read_jsonl(file_path)
