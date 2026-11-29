from common import write_json


def generate_classes_json(train_records, output_file, include_classes=None):
    """Create a deterministic zero-based class mapping from training labels."""
    selected = None if include_classes is None else {str(x).strip().lower() for x in include_classes}
    labels = {
        str(row.get("class_label", "")).strip().lower()
        for row in train_records
        if str(row.get("class_label", "")).strip()
    }
    if selected is not None:
        labels &= selected
    classes = sorted(labels)
    if not classes:
        raise ValueError("No selected classes were found in the training JSONL file.")
    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    payload = {
        "total_classes": len(classes),
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(idx): name for name, idx in class_to_idx.items()},
        # Keep a list representation for compatibility with older consumers.
        "classes": [{"id": idx, "category": name} for name, idx in class_to_idx.items()],
    }
    write_json(output_file, payload)
    print(f"Created {output_file} with {len(classes)} zero-based classes")
    return payload
