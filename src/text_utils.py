"""Thứ tự đọc và ghép các dòng thuộc cùng một trường."""

import math
from statistics import median
import unicodedata


def clean(text):
    if text is None:
        return None
    return " ".join(unicodedata.normalize("NFC", text).split()) or None


def vertical_overlap(top_a, bottom_a, top_b, bottom_b):
    height = min(bottom_a - top_a, bottom_b - top_b)
    shared = max(0, min(bottom_a, bottom_b) - max(top_a, top_b))
    return shared / height if height > 0 else 0.0


def quad_angle(quad):
    """Đưa bốn đỉnh về thứ tự bắt đầu ở góc trên trái, rồi lấy góc cạnh trên."""
    if quad is None or len(quad) != 4:
        return None
    cx = sum(x for x, _ in quad) / 4
    cy = sum(y for _, y in quad) / 4
    clockwise = sorted(quad, key=lambda point: math.atan2(point[1] - cy, point[0] - cx))
    start = min(range(4), key=lambda i: sum(clockwise[i]))
    (x0, y0), (x1, y1) = clockwise[start], clockwise[(start + 1) % 4]
    if (x0, y0) == (x1, y1):
        return None
    return math.atan2(y1 - y0, x1 - x0)


def order_lines(items, *, quad=None, image_center=None):
    items = list(items)
    angle = 0.0
    if quad is not None:
        quads = list(quad)
        if len(quads) != len(items):
            raise ValueError("Số quad phải bằng số dòng.")
        angles = [angle for item, points in zip(items, quads, strict=True)
                  if item["text"] and item["text"].strip() and (angle := quad_angle(points)) is not None]
        angle = median(angles) if angles else 0.0
    cx, cy = image_center or (0.0, 0.0)
    cos, sin = math.cos(angle), math.sin(angle)
    positioned, unpositioned = [], []
    for item in items:
        text = item["text"]
        if not text or not text.strip():
            continue
        polygon = item.get("polygon")
        if polygon:
            xs, ys = zip(*polygon)
            x0, x1, top, bottom = min(xs), max(xs), min(ys), max(ys)
        elif item.get("bbox") is not None:
            x0, top, x1, bottom = item["bbox"]
        else:
            unpositioned.append(text)
            continue
        x = (x0 + x1) / 2 - cx
        y = (top + bottom) / 2 - cy
        dy = cy - sin * x + cos * y - (top + bottom) / 2
        dx = cx + cos * x + sin * y - (x0 + x1) / 2
        positioned.append((x0 + dx, top + dy, bottom + dy, text))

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


def join_lines(items, *, quad=None, image_center=None):
    """Trả chuỗi ghép theo hàng, hoặc None khi trường vắng."""
    return " ".join(text.strip() for text in order_lines(items, quad=quad, image_center=image_center)) or None
