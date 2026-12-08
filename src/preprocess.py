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


def preprocess(image):
    height, width = image.shape[:2]
    meta = {"matrix": np.eye(3).tolist(), "original_size": [width, height],
            "output_size": [width, height], "status": "no_paper"}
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
    meta.update(matrix=matrix.tolist(), output_size=[w, h], status="warped", method=method)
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
    cropped_train = train_warped = 0
    for split, ids in (() if archive else splits.items()):
        for image_id in ids:
            row = records[image_id]
            original = read_image(row["path"])
            image, meta = preprocess(original)
            image_path = data / "images_pre" / image_id
            if meta["status"] == "warped":
                methods[meta["method"]] += 1
                if split == "train":
                    train_warped += 1
                    cropped_train += loses_labeled_text(original, row["boxes"], meta)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--restore-zip", type=Path, nargs="+", help="Dùng gói ảnh và ma trận đã kiểm thử thay vì tính lại.")
    args = parser.parse_args()
    run(args.drive_root, args.restore_zip)


if __name__ == "__main__":
    main()
