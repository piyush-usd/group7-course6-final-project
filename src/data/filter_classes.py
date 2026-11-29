DEFAULT_INCLUDE_CLASSES = {
    "saree", "lehenga", "women_kurta", "leggings_and_salwars",
    "palazzos", "dupattas", "blouse", "gowns", "dhoti_pants", "petticoats",
}


def filter_classes(records, include_classes=None, class_to_idx=None):
    """Filter records and attach contiguous label_idx values.

    If class_to_idx is omitted, it is created from the supplied records; for a
    multi-split pipeline always pass the mapping created from train records.
    """
    selected = DEFAULT_INCLUDE_CLASSES if include_classes is None else {
        str(x).strip().lower() for x in include_classes
    }
    if class_to_idx is None:
        class_to_idx = {
            name: idx for idx, name in enumerate(sorted({
                str(r.get("class_label", "")).strip().lower() for r in records
                if str(r.get("class_label", "")).strip().lower() in selected
            }))
        }
    result = []
    unknown = set()
    for original in records:
        row = dict(original)
        label = str(row.get("class_label", "")).strip().lower()
        if label not in selected:
            continue
        if label not in class_to_idx:
            unknown.add(label)
            continue
        row["class_label"] = label
        row["label_idx"] = int(class_to_idx[label])
        result.append(row)
    if unknown:
        raise ValueError(f"Selected labels are missing from the training class mapping: {sorted(unknown)}")
    return result
