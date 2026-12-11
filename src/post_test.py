"""Đọc kết quả test v1.0 và tính E2 từ các dự đoán đã lưu."""

import argparse
import csv
import hashlib
import json
from io import StringIO
from pathlib import Path

from .config import DRIVE_ROOT, LABEL2ID
from .evaluate import evaluate, load_jsonl, paired_images, validate_method

GT_PATH = "data/gt/gt_test_v1.jsonl"
SPLIT_PATH = "data/splits/test.txt"
ORACLE_PATH = "cache/vietocr_gtcrops_test.jsonl"
METHODS = ("A", "B", "C")
OCR_FILES = ("vietocr-base.yml", "vietocr-vgg-transformer.yml", "vietocr-vgg-transformer.pth")


def load_test(root):
    """Đối chiếu nhãn khóa và danh sách test trước khi ghép các tệp dự đoán."""
    version = json.loads((root / "logs/gt_version.json").read_text(encoding="utf-8-sig"))
    if version.get("version") != "gt_v1" or version.get("paths", {}).get("test") != GT_PATH:
        raise ValueError("Biên bản nhãn phải trỏ tới gt_test_v1.jsonl đã khóa.")
    digest = hashlib.sha256((root / GT_PATH).read_bytes()).hexdigest()
    if digest != version["sha256"]["test"]:
        raise ValueError("Checksum nhãn test khác biên bản gt_v1.")
    gt = load_jsonl(root / GT_PATH)
    ids = (root / SPLIT_PATH).read_text(encoding="utf-8-sig").split()
    if len(ids) != 115 or len(set(ids)) != len(ids) or set(ids) != gt.keys():
        raise ValueError("Danh sách test và GT phải khớp đủ 115 ảnh duy nhất.")
    preds = {}
    for method in METHODS:
        pred = load_jsonl(root / "preds" / f"{method}_test.jsonl")
        validate_method(pred, method)
        paired_images(gt, pred)
        preds[method] = pred
    return gt, preds


def save_gt_crops(root, output):
    """Chỉ đọc các hộp GT đã khóa bằng VietOCR."""
    from .method_b_yolo_vietocr import join_detections, make_reader, recognize_regions
    from .prepare_data import write_new
    from .preprocess import read_image
    import torch

    gt, _ = load_test(root)
    lock = json.loads((root / "logs/test_v1.0_started.json").read_text(encoding="utf-8-sig"))
    if lock.get("tag") != "v1.0" or lock.get("gt_path") != GT_PATH:
        raise ValueError("Cần biên bản test v1.0 và đường dẫn gt_test_v1 đã khóa.")
    if (lock["B"]["margin_x"], lock["B"]["margin_y"]) != (3, 2):
        raise ValueError("Cấu hình B phải có lề ngang 3 px và lề dọc 2 px.")
    source = root / "data/images_pre"
    for key in gt:
        if Path(key).name != key or not (source / key).is_file():
            raise FileNotFoundError(f"Không thấy ảnh tiền xử lý: {key}")
    locked_files = (GT_PATH, SPLIT_PATH, *(f"cache/torch/{name}" for name in OCR_FILES))
    for name in locked_files:
        path = root / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != lock["sha256"][name]:
            raise ValueError(f"SHA-256 khác biên bản v1.0: {name}")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Chọn Colab GPU T4 để đọc hộp GT bằng VietOCR.")
    print(f"E2 | {torch.cuda.get_device_name(0)} | VietOCR | lề ngang 3, dọc 2 px", flush=True)
    reader = make_reader(root / "cache/torch")
    rows = []
    skipped = 0
    for key, row in gt.items():
        image = read_image(source / key)
        height, width = image.shape[:2]
        regions = []
        for box in row["boxes"]:
            x1, y1, x2, y2 = box["bbox"]
            if min(width, x2) <= max(0, x1) or min(height, y2) <= max(0, y1):
                skipped += 1
                continue
            regions.append((box["bbox"], LABEL2ID[box["label"]], 1.0))
        boxes = recognize_regions(image, reader, regions, 3, vertical_margin=2)
        rows.append({"image_id": key, "method": "B_GT", "fields": join_detections(boxes),
                     "boxes": boxes, "latency_ms": None, "error": None})
        if len(rows) % 20 == 0:
            print(f"E2 | Đã đọc {len(rows)}/{len(gt)} ảnh", flush=True)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    write_new(output, content.encode("utf-8"))
    print(f"E2 | {len(rows)} ảnh | {skipped} hộp ngoài ảnh hoặc rỗng | {output}", flush=True)


def run_e2(root, oracle_path):
    """So sánh CER trên cùng nhãn và ảnh với OCR từ hai nguồn hộp."""
    gt, preds = load_test(root)
    oracle = load_jsonl(oracle_path)
    if any(row.get("error") is not None for row in oracle.values()):
        raise ValueError("Tệp VietOCR hộp GT có lỗi suy luận, cần xác minh lượt đã lưu.")
    gt_score = evaluate(gt, oracle)
    yolo_score = evaluate(gt, preds["B"])
    rows = []
    for a, b in zip(
        [{"field": "ALL", **gt_score["summary"]}, *gt_score["per_field"]],
        [yolo_score["summary"], *yolo_score["per_field"]],
        strict=True,
    ):
        rows.append({"field": a["field"], "images": len(gt), "gt_characters": a["gt_characters"],
                     "cer_gt_crops": a["cer"], "cer_yolo_crops": b["cer"],
                     "gt_crop_source": str(oracle_path.relative_to(root) if oracle_path.is_relative_to(root)
                                           else oracle_path),
                     "yolo_crop_source": "preds/B_test.jsonl"})

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    payload = stream.getvalue().encode("utf-8-sig")
    output = root / "results/e2_test.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output.open("xb") as target:
            target.write(payload)
    except FileExistsError:
        if output.read_bytes() != payload:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3. Bảng đã có tại {output}.")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--oracle", type=Path, help="Tệp pred JSONL VietOCR trên hộp GT test đã lưu")
    parser.add_argument("--read-gt-crops", action="store_true", help="Đọc hộp GT bằng VietOCR khi chưa có cache")
    parser.add_argument("--update-report", action="store_true", help="Sao lưu và bổ sung bang_bao_cao.md")
    args = parser.parse_args(argv)
    oracle_path = args.oracle or args.drive_root / ORACLE_PATH
    if args.read_gt_crops and not oracle_path.exists():
        save_gt_crops(args.drive_root, oracle_path)
    print("=== BAO CAO ===")
    if oracle_path.is_file():
        rows = run_e2(args.drive_root, oracle_path)
        lines = [f"{row['field']} | CER hộp GT {row['cer_gt_crops']} | CER hộp YOLO {row['cer_yolo_crops']}"
                 for row in rows]
        print("\n".join(lines))
        if args.read_gt_crops:
            from .prepare_data import write_new

            report = "\n".join(["# E2 test v1.0 — CER theo trường", *lines, ""])
            write_new(args.drive_root / "logs/e2_test.md", report.encode())
    else:
        print(f"E2 chưa tính được vì thiếu dự đoán VietOCR hộp GT đã lưu tại {oracle_path}.")
    if args.update_report:
        from .analyze_test import update_report_addenda

        print(f"Báo cáo: {update_report_addenda(args.drive_root)}")


if __name__ == "__main__":
    main()
