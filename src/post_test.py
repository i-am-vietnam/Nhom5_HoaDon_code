"""Đọc kết quả test v1.0 và tính E2 từ các dự đoán đã lưu."""

import argparse
import csv
import hashlib
import json
from io import StringIO
from pathlib import Path

from .config import DRIVE_ROOT
from .evaluate import evaluate, load_jsonl, paired_images, validate_method

GT_PATH = "data/gt/gt_test_v1.jsonl"
SPLIT_PATH = "data/splits/test.txt"
ORACLE_PATH = "cache/vietocr_gtcrops_test.jsonl"
METHODS = ("A", "B", "C")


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
    args = parser.parse_args(argv)
    oracle_path = args.oracle or args.drive_root / ORACLE_PATH
    if not oracle_path.is_file():
        print(f"E2 chưa tính được vì thiếu dự đoán VietOCR hộp GT đã lưu tại {oracle_path}.")
        return
    rows = run_e2(args.drive_root, oracle_path)
    print("E2 từ tệp đã lưu. Cần đối chiếu cấu hình cắt hộp GT trong biên bản của bộ đệm.")
    for row in rows:
        print(f"{row['field']} | CER hộp GT {row['cer_gt_crops']} | CER hộp YOLO {row['cer_yolo_crops']}")


if __name__ == "__main__":
    main()
