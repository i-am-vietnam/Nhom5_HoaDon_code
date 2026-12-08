"""Tiền xử lý ảnh MC-OCR và ghi ma trận tọa độ."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .config import DRIVE_ROOT
from .prepare_data import load_splits, train_records, write_new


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
    brightness = int(np.clip(np.percentile(hsv[::4, ::4, 2], 60), 130, 205))
    paper = cv2.inRange(hsv, (0, 0, brightness), (179, 80, 255))
    size = max(3, (min(height, width) // 65) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, kernel)
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None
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
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA)
    if min(gray.shape) < 31:
        return False
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 31, 12)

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


def label_orientation(boxes):
    """Chẩn đoán train: trục cạnh dài, dấu theo SELLER→TOTAL_COST; None nếu mơ hồ."""
    votes = Counter()
    centers = {"SELLER": [], "TOTAL_COST": []}
    for box in boxes:
        points = np.asarray(box["polygon"], dtype=np.float32)
        corners = cv2.boxPoints(cv2.minAreaRect(points))
        sides = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(sides, axis=1)
        edge = sides[lengths.argmax()]
        if lengths.min() > 0 and lengths.max() >= 1.6 * lengths.min():
            votes["vertical" if abs(edge[1]) > abs(edge[0]) else "horizontal"] += 1
        if box["label"] in centers:
            centers[box["label"]].append(points.mean(axis=0))
    if not all(centers.values()) or votes["vertical"] == votes["horizontal"]:
        return None
    dx, dy = np.median(centers["TOTAL_COST"], axis=0) - np.median(centers["SELLER"], axis=0)
    if votes["vertical"] > votes["horizontal"]:
        return (90 if dx < 0 else 270) if abs(dx) >= max(10, abs(dy)) else None
    return (0 if dy > 0 else 180) if abs(dy) >= max(10, abs(dx)) else None


def orientation_policy(train, records):
    groups = {}
    for key in train:
        direction = label_orientation(records[key]["boxes"])
        groups.setdefault(direction, []).append(key)
    for direction in (0, 90, 180, 270, None):
        keys = groups.get(direction, [])
        name = "không xác định" if direction is None else f"~{direction}°"
        print(f"C | Hướng nhãn {name}: {len(keys)} ảnh. Ví dụ: {', '.join(keys[:5]) or 'không có'}")
    rotated = sum(len(groups.get(angle, [])) for angle in (90, 180, 270))
    # Khi ngang/dọc không cho biết chiều, chọn chiều 90° phổ biến hơn trên train.
    correction = (270 if len(groups.get(90, [])) >= len(groups.get(270, [])) else 90) if rotated * 100 >= len(train) else 0
    print(f"C | Train lệch chiều: {rotated}/{len(train)} ({rotated / len(train):.2%}). "
          f"Xoay {correction}° theo chiều kim đồng hồ nếu phát hiện chữ dọc. "
          f"Báo leader {len(groups.get(180, []))} ảnh ước lượng ~180°.")
    return correction, {key: angle for angle, keys in groups.items() for key in keys}


def orient_image(image, vertical_rotation):
    height, width = image.shape[:2]
    if vertical_rotation == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]])
    if vertical_rotation == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]])
    return image, np.eye(3)


def preprocess(image, *, vertical_rotation=0):
    height, width = image.shape[:2]
    meta = {"matrix": np.eye(3).tolist(), "original_size": [width, height],
            "output_size": [width, height], "status": "no_paper", "rotation": 0}
    vertical = bool(vertical_rotation and text_is_vertical(image))
    rotation = vertical_rotation if vertical else 0
    image, rotate_matrix = orient_image(image, rotation)
    meta.update(rotation=rotation, matrix=rotate_matrix.tolist(), output_size=list(image.shape[:2][::-1]))
    corners, method = find_paper(image)
    if corners is None:
        return image, meta
    tl, tr, br, bl = corners
    w = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))) + 1
    h = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))) + 1
    if w < 2 or h < 2:
        return image, meta
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    meta.update(matrix=(matrix @ rotate_matrix).tolist(), output_size=[w, h], status="warped", method=method)
    return cv2.warpPerspective(image, matrix, (w, h)), meta


def loses_labeled_text(image, boxes, meta):
    """Đếm chữ vốn nằm trong khung gốc nhưng bị cắt sau nắn, chỉ để báo cáo train."""
    original_h, original_w = image.shape[:2]
    width, height = meta["output_size"]
    matrix = meta["matrix"]
    for box in boxes:
        polygon = np.asarray(box["polygon"], dtype=np.float64)
        x, y = polygon.T
        # Bỏ nhiễu dưới nửa pixel ở biên và các đỉnh vốn ngoài ảnh gốc.
        inside = (x >= 0) & (x <= original_w - 1) & (y >= 0) & (y <= original_h - 1)
        if not inside.any():
            continue
        x, y = transform_polygon(polygon[inside], matrix).T
        if np.any((x < -0.5) | (x > width - 0.5) | (y < -0.5) | (y > height - 0.5)):
            return True
    return False


def restore(data, records, archives):
    expected = {f"images_pre/{key}" for key in records} | {f"transforms/{key}.json" for key in records}
    totals = Counter()
    with ExitStack() as stack:
        sources = [stack.enter_context(ZipFile(archive)) for archive in archives]
        entries = [(name, source) for source in sources for name in source.namelist()]
        if {name for name, _ in entries} != expected or len(entries) != len(expected):
            raise ValueError("ZIP tiền xử lý không có đúng danh sách 1.155 ảnh và ma trận đã duyệt.")
        for name, source in entries:
            content = source.read(name)
            if name.startswith("transforms/"):
                meta = json.loads(content)
                totals[meta["status"]] += 1
            write_new(data / name, content)
    print(f"Đã khôi phục ảnh và ma trận từ {len(archives)} tệp ZIP.")
    return totals


def run(root, archive=None):
    data = root / "data"
    records = train_records(data / "raw")
    splits = load_splits(data / "splits", records)
    totals = restore(data, records, archive) if archive else Counter()
    methods = Counter()
    cropped_train = train_warped = known = axis_correct = upright = side_known = side_upright = 0
    correction, directions = orientation_policy(splits["train"], records) if not archive else (0, {})
    for split, ids in (() if archive else splits.items()):
        for image_id in ids:
            row = records[image_id]
            original = read_image(row["path"])
            image, meta = preprocess(original, vertical_rotation=correction)
            if split == "train" and (angle := directions[image_id]) is not None:
                rotated = bool(meta["rotation"])
                sideways = angle in (90, 270)
                correct = (angle + meta["rotation"]) % 360 == 0
                known += 1
                axis_correct += rotated == sideways
                upright += correct
                side_known += sideways
                side_upright += sideways and correct
            image_path = data / "images_pre" / image_id
            if meta["status"] == "warped":
                methods[meta["method"]] += 1
                if split == "train":
                    train_warped += 1
                    cropped_train += loses_labeled_text(original, row["boxes"], meta)
            if meta["status"] == "warped" or meta["rotation"]:
                ok, encoded = cv2.imencode(image_path.suffix, image)
                if not ok:
                    raise ValueError(f"Không mã hóa được {image_id}")
                image_bytes = encoded.tobytes()
            else:
                image_bytes = row["path"].read_bytes()
            write_new(image_path, image_bytes)
            write_new(data / "transforms" / f"{image_id}.json", (json.dumps(meta, allow_nan=False) + "\n").encode())
            totals[meta["status"]] += 1
    total = sum(totals.values())
    print(f"Tiền xử lý: {totals['warped']}/{total} nắn thành công ({totals['warped'] / total:.1%}), "
          f"{totals['no_paper']} không tìm được mép.")
    if not archive:
        print(f"A | Train: {cropped_train}/{train_warped} ảnh nắn có ít nhất một đỉnh nhãn bị cắt.")
        print(f"B | Canny={methods['canny']}, HSV đa giác={methods['hsv_polygon']}, "
              f"HSV hình chữ nhật={methods['hsv_rectangle']}.")
        def rate(count, count_total):
            return f"{count}/{count_total} ({count / count_total:.2%})" if count_total else "0/0 (không có mẫu)"

        print(f"C | Độ chính xác train theo chẩn đoán nhãn: đúng trục {rate(axis_correct, known)}, "
              f"đúng chiều 0° {rate(upright, known)}, sửa đúng ảnh 90°/270° {rate(side_upright, side_known)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--restore-zip", type=Path, nargs="+", help="Dùng gói ảnh và ma trận đã kiểm thử thay vì tính lại.")
    args = parser.parse_args()
    run(args.drive_root, args.restore_zip)


if __name__ == "__main__":
    main()
