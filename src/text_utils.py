"""Thứ tự đọc và ghép các dòng thuộc cùng một trường."""

import unicodedata


def clean(text):
    if text is None:
        return None
    return " ".join(unicodedata.normalize("NFC", text).split()) or None


def vertical_overlap(top_a, bottom_a, top_b, bottom_b):
    height = min(bottom_a - top_a, bottom_b - top_b)
    shared = max(0, min(bottom_a, bottom_b) - max(top_a, top_b))
    return shared / height if height > 0 else 0.0


def order_lines(items):
    positioned, unpositioned = [], []
    for item in items:
        text = item["text"]
        if not text or not text.strip():
            continue
        polygon = item.get("polygon")
        if polygon:
            xs, ys = zip(*polygon)
            positioned.append((min(xs), min(ys), max(ys), text))
        elif item.get("bbox") is not None:
            x, top, _, bottom = item["bbox"]
            positioned.append((x, top, bottom, text))
        else:
            unpositioned.append(text)

    def mid(box):
        return (box[1] + box[2]) / 2

    def overlaps(a, b):
        return vertical_overlap(a[1], a[2], b[1], b[2]) >= 0.50

    rows = []
    for box in sorted(positioned, key=lambda box: (mid(box), box[0])):
        eligible = [row for row in rows if all(overlaps(box, member) for member in row)]
        if eligible:
            row = min(eligible, key=lambda row: abs(mid(box) - sum(map(mid, row)) / len(row)))
            row.append(box)
        else:
            rows.append([box])
    rows.sort(key=lambda row: (sum(map(mid, row)) / len(row), min(box[0] for box in row)))
    return [box[3] for row in rows for box in sorted(row, key=lambda box: (box[0], mid(box)))] + unpositioned


def join_lines(items):
    """Trả chuỗi ghép theo hàng, hoặc None khi trường vắng."""
    return " ".join(text.strip() for text in order_lines(items)) or None
