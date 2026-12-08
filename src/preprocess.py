"""Tiền xử lý ảnh MC-OCR và ghi ma trận tọa độ."""

import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from .config import DRIVE_ROOT, FIELDS
from .prepare_data import load_splits, train_records, write_new

INK_LIMITS = (2, 5, 10)
MARGINS = (0, 2, 4, 6)
COVERAGE_LIMITS = (99, 90, 50)
VERTICAL_ROTATION = 90  # Chính sách chiều ảnh leader đã duyệt cho MC-OCR.


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"OpenCV không đọc được {path}")
    return image


def transform_polygon(polygon, matrix):
    coords = np.asarray(polygon, dtype=np.float64).reshape(1, -1, 2)
    return cv2.perspectiveTransform(coords, np.asarray(matrix, dtype=np.float64))[0]


def paper_quad(points, image_area):
    corners = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centered = corners - corners.mean(axis=0)
    corners = corners[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]
    if not cv2.isContourConvex(corners) or not 0.30 <= cv2.contourArea(corners) / image_area <= 0.98:
        return None
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < 2 or lengths.max() / lengths.min() > 8:
        return None
    opposite_ratios = lengths[:2] / lengths[2:]
    if not np.all((opposite_ratios >= 0.5) & (opposite_ratios <= 2.0)):
        return None
    previous = np.roll(sides, 1, axis=0)
    cosine = np.sum(-previous * sides, axis=1) / (lengths * np.roll(lengths, 1))
    if np.max(np.abs(cosine)) > 0.5 + 1e-6:  # góc trong 60°–120°
        return None
    # Chọn cạnh phía trên theo trung điểm, kể cả khi góc trên trái không có x+y nhỏ nhất.
    top = int(np.argmin((corners[:, 1] + np.roll(corners[:, 1], -1)) / 2))
    return np.roll(corners, -top, axis=0)


def find_paper(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    height, width = edges.shape
    area = height * width

    def candidate(plane):
        contours, _ = cv2.findContours(plane, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < 0.30 * area:
                break
            corners = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(corners) != 4:
                continue
            quad = paper_quad(corners, area)
            if quad is not None:
                return quad
        return None

    corners = candidate(edges)
    if corners is None:
        # Khép contour của giấy bị cắt ở mép, bỏ ứng viên gần trùng khung ảnh.
        cv2.rectangle(edges, (0, 0), (width - 1, height - 1), 255, 1)
        corners = candidate(edges)
    if corners is not None:
        return corners, "canny"

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    brightness = int(np.clip(np.percentile(hsv[::4, ::4, 2], 60), 140, 180))
    size = max(3, (min(height, width) // 65) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    for value in dict.fromkeys((brightness, 160, 180)):
        paper = cv2.inRange(hsv, (0, 0, value), (179, 80, 255))
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kernel)
        paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.02, 0.035, 0.05):
            approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(approx) == 4 and cv2.contourArea(contour) >= 0.75 * cv2.contourArea(approx):
                quad = paper_quad(approx, area)
                if quad is not None:
                    return quad, "hsv_polygon"
        rectangle = cv2.boxPoints(cv2.minAreaRect(contour))
        if cv2.contourArea(contour) >= 0.82 * cv2.contourArea(rectangle):
            quad = paper_quad(rectangle, area)
            if quad is not None and np.all(quad >= -1) and np.all(quad <= (width, height)):
                return quad, "hsv_rectangle"
    return None, None


def text_is_vertical(image):
    """Ước lượng trục dòng chữ bằng các thành phần mực nối theo hai hướng."""
    height, width = image.shape[:2]
    scale = min(1.0, 720 / max(height, width))
    reduced = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY)
    if min(gray.shape) < 31:
        return False
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 12)
    # Bỏ họa tiết nền khi có một vùng giấy sáng chiếm diện tích đáng kể.
    hsv = cv2.cvtColor(reduced, cv2.COLOR_BGR2HSV)
    value = int(np.clip(np.median(hsv[::4, ::4, 2]), 105, 160))
    support = cv2.inRange(hsv, (0, 0, value), (179, 95, 255))
    size = max(5, (min(gray.shape) // 35) | 1)
    neighborhood = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    support = cv2.morphologyEx(support, cv2.MORPH_CLOSE, neighborhood)
    support = cv2.erode(support, neighborhood)
    if cv2.countNonZero(support) >= 0.10 * support.size:
        ink = cv2.bitwise_and(ink, support)

    def horizontal_score(mask):
        h, w = mask.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, round(min(h, w) / 45)), 1))
        bands = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        _, _, stats, _ = cv2.connectedComponentsWithStats(bands, connectivity=8)
        x, y, widths, heights, areas = stats[1:].T
        useful = ((x > 0) & (y > 0) & (x + widths < w) & (y + heights < h)
                  & (heights >= 3) & (heights <= 0.12 * h) & (widths >= 3 * heights)
                  & (areas >= 0.25 * widths * heights))
        return int(areas[useful].sum())

    return horizontal_score(ink.T.copy()) > max(30, 1.25 * horizontal_score(ink))


def orient_image(image, vertical_rotation):
    height, width = image.shape[:2]
    if vertical_rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]])
    if vertical_rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]])
    return image, np.eye(3)


def rectification(corners):
    tl, tr, br, bl = corners
    width = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))) + 1
    height = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))) + 1
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.getPerspectiveTransform(corners, target), width, height


def expand_quad(corners, margin, size):
    if not margin:
        return corners
    matrix, width, height = rectification(corners)
    dx, dy = (width - 1) * margin / 100, (height - 1) * margin / 100
    outer = [[-dx, -dy], [width - 1 + dx, -dy],
             [width - 1 + dx, height - 1 + dy], [-dx, height - 1 + dy]]
    # Chặn từng tia nới ở biên thay vì cắt rời x/y, giữ hướng từ góc giấy ra ngoài.
    bounds = np.asarray(size) - 1
    starts = np.clip(corners, 0, bounds)
    ends = transform_polygon(outer, np.linalg.inv(matrix))
    step = ends - starts
    room = np.where(step > 0, bounds - starts, starts)
    fractions = np.ones_like(step)
    np.divide(room, np.abs(step), out=fractions, where=step != 0)
    fractions = np.minimum(1, fractions.min(axis=1, keepdims=True))
    expanded = np.clip(starts + fractions * step, 0, bounds).astype(np.float32)
    if cv2.isContourConvex(expanded) and cv2.contourArea(expanded) >= cv2.contourArea(corners):
        return expanded
    return corners


def letter_ink(image):
    height, width = image.shape[:2]
    scale = min(1.0, 800 / max(height, width))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if min(gray.shape) < 5:
        return np.zeros_like(gray, dtype=bool)
    window = min(31, (min(gray.shape) - 1) | 1)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, window, 10)
    _, components, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    _, _, w, h, area = stats.T
    max_height = max(12, round(gray.shape[0] * 0.08))
    max_width = max(18, round(gray.shape[1] * 0.10))
    is_letter = ((h >= 3) & (h <= max_height) & (w >= 2) & (w <= max_width)
                 & (w <= 5 * h) & (h <= 8 * w) & (area >= 5) & (area >= 0.12 * w * h))
    is_letter[0] = False
    return is_letter[components]


def warp_options(image, vertical_rotation, margins):
    """Tính ứng viên và tỷ lệ mực ngoài vùng sẽ nắn, chỉ đọc pixel."""
    height, width = image.shape[:2]
    rotation = vertical_rotation if vertical_rotation and text_is_vertical(image) else 0
    oriented, rotate_matrix = orient_image(image, rotation)
    size = oriented.shape[:2][::-1]
    base = {"matrix": rotate_matrix.tolist(), "original_size": [width, height], "output_size": list(size),
            "status": "no_paper", "rotation": rotation}
    corners, method = find_paper(oriented)
    if corners is None:
        return base, {}
    ink = letter_ink(oriented)
    ink_total = int(ink.sum())
    scale = (np.array(ink.shape[::-1]) - 1) / np.maximum(1, np.array(size) - 1)
    options = {}
    for margin in margins:
        expanded = expand_quad(corners, margin, size)
        region = np.zeros(ink.shape, dtype=np.uint8)
        cv2.fillConvexPoly(region, np.rint(expanded * scale).astype(np.int32), 1)
        outside = int(np.count_nonzero(ink & (region == 0)))
        matrix, w, h = rectification(expanded)
        options[margin] = dict(base, matrix=(matrix @ rotate_matrix).tolist(), output_size=[w, h],
                               status="warped", method=method, ink_outside=outside / ink_total if ink_total else 0.0)
    return base, options


def select_warp(base, candidate, ink_limit):
    if candidate is None:
        return base
    if candidate["ink_outside"] * 100 <= ink_limit:
        return candidate
    return dict(base, status="ink_outside", rejected_method=candidate["method"],
                ink_outside=candidate["ink_outside"])


def preprocess(image, *, vertical_rotation, ink_limit, margin):
    base, options = warp_options(image, vertical_rotation, (margin,))
    meta = select_warp(base, options.get(margin), ink_limit)
    if meta["status"] == "warped":
        out = cv2.warpPerspective(image, np.asarray(meta["matrix"]), tuple(meta["output_size"]))
    else:
        out, _ = orient_image(image, meta["rotation"])
    return out, meta


def clip_polygon(points, axis, bound, sign):
    clipped = []
    for left, right in zip(points[-1:] + points[:-1], points):
        a, b = sign * (left[axis] - bound), sign * (right[axis] - bound)
        if (a >= 0) != (b >= 0):
            clipped.append(left + (right - left) * (a / (a - b)))
        if b >= 0:
            clipped.append(right)
    return clipped


def area_in_frame(polygon, size):
    """Tỷ lệ diện tích polygon sau chiếu nằm trong khung ảnh, tính ở biên pixel."""
    width, height = size
    polygon = np.asarray(polygon, dtype=np.float32)
    area = cv2.contourArea(polygon)
    if area <= 0:
        raise ValueError(f"Polygon suy biến: {polygon.tolist()}")
    if np.all(polygon >= -0.5) and np.all(polygon <= (width - 0.5, height - 0.5)):
        return 1.0
    points = list(polygon)
    for axis, bound, direction in ((0, -0.5, 1), (0, width - 0.5, -1),
                                    (1, -0.5, 1), (1, height - 0.5, -1)):
        points = clip_polygon(points, axis, bound, direction)
        if len(points) < 3:
            return 0.0
    return min(1.0, cv2.contourArea(np.asarray(points, dtype=np.float32)) / area)


def coverage(boxes, meta):
    return [area_in_frame(transform_polygon(box["polygon"], meta["matrix"]), meta["output_size"])
            for box in boxes]


def choose_config(grid, total_boxes):
    passing = [config for config, (_, n90, _) in grid.items() if n90 * 200 <= total_boxes]
    # Giữ nhiều ảnh nắn nhất khi đạt mục tiêu, ưu tiên ít mất nhãn nếu hòa.
    if passing:
        chosen = min(passing, key=lambda config: (-grid[config][0], grid[config][1], grid[config][2], *config))
    else:
        chosen = min(grid, key=lambda config: (grid[config][2], grid[config][1], -grid[config][0], *config))
    return chosen, bool(passing)


def calibrate(train, records, rotation):
    grid = {(limit, margin): [0, 0, 0] for limit in INK_LIMITS for margin in MARGINS}
    total_boxes = 0
    for key in train:
        row = records[key]
        boxes = row["boxes"]
        total_boxes += len(boxes)
        base, options = warp_options(read_image(row["path"]), rotation, MARGINS)
        scores = {}
        for (limit, margin), stats in grid.items():
            meta = select_warp(base, options.get(margin), limit)
            warped = meta["status"] == "warped"
            score_key = margin if warped else None
            if score_key not in scores:
                values = coverage(boxes, meta)
                scores[score_key] = sum(value < 0.90 for value in values), sum(value < 0.50 for value in values)
            n90, n50 = scores[score_key]
            stats[0] += warped
            stats[1] += n90
            stats[2] += n50
    (limit, margin), passed = choose_config(grid, total_boxes)
    print(f"4 | Lưới train: {len(train)} ảnh, {total_boxes} hộp nhãn.")
    print("T | m | Ảnh nắn | Hộp <90% | Hộp <50%")
    for (t, m), (warped, n90, n50) in grid.items():
        print(f"{t}% | {m}% | {warped}/{len(train)} ({warped / len(train):.2%}) | {n90} | {n50}")
    _, n90, n50 = grid[limit, margin]
    print(f"4 | Chọn T={limit}%, m={margin}%. Hộp còn <90%: {n90}/{total_boxes} "
          f"({n90 / total_boxes:.2%}). Hộp còn <50%: {n50}.")
    if not passed:
        print("BÁO LEADER: mọi cấu hình vượt 0,5% hộp còn <90%. Đã chọn cấu hình có ít hộp còn <50% nhất.")
    return limit, margin, passed


def crop_report(train, records, data, logs):
    counts = Counter()
    image_sets = {}
    worst = []
    for key in train:
        boxes = records[key]["boxes"]
        meta = json.loads((data / "transforms" / f"{key}.json").read_text(encoding="utf-8"))
        method = meta.get("method", meta["status"])
        if meta["status"] == "ink_outside":
            method += f" ({meta['rejected_method']})"
        box_scores = []
        for box, fraction in zip(boxes, coverage(boxes, meta), strict=True):
            field = box["label"]
            counts[field] += 1
            for threshold in COVERAGE_LIMITS:
                if fraction < threshold / 100:
                    counts[field, threshold] += 1
                    image_sets.setdefault((field, threshold), set()).add(key)
            box_scores.append({"image_id": key, "method": method, "field": field,
                               "text": box["text"], "retained": fraction})
        if box_scores:
            worst.append(min(box_scores, key=lambda box: box["retained"]))
    worst.sort(key=lambda box: (box["retained"], box["image_id"]))
    print("1 | Diện tích polygon còn trong khung sau tiền xử lý, train. Mỗi ô là số hộp / số ảnh.")
    print("Trường | Tổng hộp | <99% | <90% | <50%")
    for field in FIELDS:
        stats = [f"{counts[field, threshold]} / {len(image_sets.get((field, threshold), ()))}"
                 for threshold in COVERAGE_LIMITS]
        print(" | ".join([field, str(counts[field]), *stats]))
    print("10 ảnh tệ nhất theo hộp còn ít diện tích nhất:")
    for box in worst[:10]:
        print(f"- {box['image_id']} | {box['method']} | {box['field']} | "
              f"{box['text']!r} | còn {box['retained']:.2%}")
    write_new(logs / "crop_worst_train.json", (json.dumps(worst, ensure_ascii=False, indent=2) + "\n").encode())


def run(root, output_root):
    data = root / "data"
    records = train_records(data / "raw")
    splits = load_splits(data / "splits", records)
    data = output_root / "data"
    totals = Counter()
    methods = Counter()
    logs = output_root / "logs"
    limit, margin, passed = calibrate(splits["train"], records, VERTICAL_ROTATION)
    policy = {"source_split": "train", "vertical_rotation": VERTICAL_ROTATION, "ink_limit_percent": limit,
              "margin_percent": margin, "meets_crop_target": passed}
    write_new(logs / "preprocess_policy.json", (json.dumps(policy, indent=2) + "\n").encode())
    for split, ids in splits.items():
        for image_id in ids:
            row = records[image_id]
            original = read_image(row["path"])
            image, meta = preprocess(original, vertical_rotation=VERTICAL_ROTATION, ink_limit=limit, margin=margin)
            image_path = data / "images_pre" / image_id
            if meta["status"] == "warped":
                methods[meta["method"]] += 1
            if meta["status"] == "warped" or meta["rotation"]:
                ok, encoded = cv2.imencode(image_path.suffix, image)
                if not ok:
                    raise ValueError(f"Không mã hóa được {image_id}")
                image_bytes = encoded.tobytes()
            else:
                image_bytes = row["path"].read_bytes()
            write_new(image_path, image_bytes)
            write_new(data / "transforms" / f"{image_id}.json", (json.dumps(meta, allow_nan=False) + "\n").encode())
            totals[split, meta["status"]] += 1
    for split, ids in splits.items():
        warped = totals[split, "warped"]
        print(f"Nắn cuối {split}: {warped}/{len(ids)} ({warped / len(ids):.2%}). "
              f"Không tìm được mép: {totals[split, 'no_paper']}. Từ chối do mực ngoài: {totals[split, 'ink_outside']}.")
    warped = sum(methods.values())
    print(f"Nắn cuối toàn bộ: {warped}/{len(records)} ({warped / len(records):.2%}). "
          f"Canny: {methods['canny']}. HSV đa giác: {methods['hsv_polygon']}. HSV chữ nhật: {methods['hsv_rectangle']}.")
    crop_report(splits["train"], records, data, logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--output-root", type=Path, required=True, help="Thư mục mới lưu ảnh, ma trận và chính sách xử lý.")
    args = parser.parse_args()
    run(args.drive_root, args.output_root)


if __name__ == "__main__":
    main()
