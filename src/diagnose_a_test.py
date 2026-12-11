"""Lưu dòng RapidOCR toàn ảnh test phục vụ chẩn đoán, dùng cấu hình CPU v1.0."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from .config import DRIVE_ROOT
from .evaluate import load_jsonl, paired_images
from .method_a_ppocr import make_engine, recognize, save_rows
from .post_test import SPLIT_PATH, load_test

CACHE_PATH = Path("cache/ppocr_test.jsonl")
PACKAGES = ("rapidocr", "onnxruntime", "opencv-python-headless")
WEIGHTS = ("ch_PP-OCRv5_det_mobile.onnx", "latin_PP-OCRv5_rec_mobile.onnx")


def run(root):
    gt, _ = load_test(root)
    output = root / CACHE_PATH
    if not output.is_file():
        lock = json.loads((root / "logs/test_v1.0_started.json").read_bytes())
        if lock.get("tag") != "v1.0" or lock["devices"]["A"] != "CPU (ONNX Runtime)":
            raise ValueError("Cần biên bản phương pháp A CPU của v1.0.")
        for name in PACKAGES:
            installed, expected = version(name), lock["versions"][name]
            if installed != expected:
                raise ValueError(f"{name}: phiên bản hiện tại {installed}, bản khóa {expected}.")
        for relative in (SPLIT_PATH, *(f"cache/rapidocr/{name}" for name in WEIGHTS)):
            with (root / relative).open("rb") as stream:
                summary = hashlib.file_digest(stream, "sha256").hexdigest()
            if summary != lock["sha256"][relative]:
                raise ValueError(f"SHA-256 khác cấu hình v1.0 tại {relative}.")
        images = root / "data/images_pre"
        for key in gt:
            if Path(key).name != key or not (images / key).is_file():
                raise FileNotFoundError(f"Thiếu ảnh tiền xử lý {key}.")
        engine = make_engine(root / "cache/rapidocr")
        print("Chẩn đoán dòng chữ RapidOCR PP-OCRv5 Latin mobile | ONNX Runtime CPU", flush=True)
        rows = []
        for index, key in enumerate(gt, 1):
            start = perf_counter()
            try:
                size, lines = recognize(engine, images / key)
                error = None
            except Exception as exc:
                size, lines, error = None, [], f"{type(exc).__name__}: {exc}"
                print(f"{key} | {error}", flush=True)
            rows.append({"image_id": key, "image_size": size, "lines": lines, "error": error,
                         "latency_ms": (perf_counter() - start) * 1000})
            if index % 10 == 0 or index == len(gt):
                print(f"RapidOCR | {index}/{len(gt)} ảnh", flush=True)
        save_rows(output, rows)
    cached = load_jsonl(output)
    paired_images(gt, cached)
    if any(not isinstance(row.get("lines"), list) or "image_size" not in row or "error" not in row
           for row in cached.values()):
        raise ValueError(f"Cache chưa đúng định dạng dòng OCR tại {output}.")
    print(f"Chẩn đoán A | {len(cached)} ảnh | {sum(row['error'] is not None for row in cached.values())} lỗi | {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    run(parser.parse_args(argv).drive_root)


if __name__ == "__main__":
    main()
