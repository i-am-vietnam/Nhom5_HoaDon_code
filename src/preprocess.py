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


def find_paper(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    height, width = edges.shape
    area = height * width

    def candidate(plane, ceiling):
        contours, _ = cv2.findContours(plane, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < 0.30 * area:
                break
            corners = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(corners) != 4 or not cv2.isContourConvex(corners):
                continue
            if not 0.30 * area <= cv2.contourArea(corners) <= ceiling * area:
                continue
            corners = corners.reshape(4, 2).astype(np.float32)
            centered = corners - corners.mean(axis=0)
            corners = corners[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]
            return np.roll(corners, -int(np.argmin(corners.sum(axis=1))), axis=0)
        return None

    corners = candidate(edges, 1.0)
    if corners is not None:
        return corners
    # Khép contour của giấy bị cắt ở mép ảnh, bỏ ứng viên là toàn bộ khung ảnh.
    cv2.rectangle(edges, (0, 0), (width - 1, height - 1), 255, 1)
    return candidate(edges, 0.98)


def preprocess(image, polygons):
    height, width = image.shape[:2]
    meta = {"matrix": np.eye(3).tolist(), "original_size": [width, height],
            "output_size": [width, height], "status": "no_paper", "inside_fraction": None}
    corners = find_paper(image)
    if corners is None:
        return image, meta
    tl, tr, br, bl = corners
    w = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))) + 1
    h = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))) + 1
    if w < 2 or h < 2:
        return image, meta
    target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    vertices = [point for polygon in polygons for point in polygon]
    coords = transform_polygon(vertices, matrix) if vertices else np.empty((0, 2))
    x, y = coords.T
    inside = np.isfinite(coords).all(axis=1) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    fraction = float(inside.mean()) if len(inside) else 0.0
    meta["inside_fraction"] = fraction
    if fraction < 0.95:
        meta["status"] = "blocked"
        return image, meta
    meta.update(matrix=matrix.tolist(), output_size=[w, h], status="warped")
    return cv2.warpPerspective(image, matrix, (w, h)), meta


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
    for ids in (() if archive else splits.values()):
        for image_id in ids:
            row = records[image_id]
            image, meta = preprocess(read_image(row["path"]), [box["polygon"] for box in row["boxes"]])
            image_path = data / "images_pre" / image_id
            if meta["status"] == "warped":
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
          f"{totals['blocked']} bị chặn bởi điều kiện 95%, {totals['no_paper']} không tìm được mép.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--restore-zip", type=Path, nargs="+", help="Dùng gói ảnh và ma trận đã kiểm thử thay vì tính lại.")
    args = parser.parse_args()
    run(args.drive_root, args.restore_zip)


if __name__ == "__main__":
    main()
