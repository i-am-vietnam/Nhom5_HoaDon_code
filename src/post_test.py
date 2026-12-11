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
GT_V0_PATH = "data/gt/gt_test.jsonl"
SPLIT_PATH = "data/splits/test.txt"
ORACLE_PATH = "cache/vietocr_gtcrops_test.jsonl"
E2_PATH = "results/e2_test.csv"
E2_APPENDIX = "results/e2_test_unfiltered.csv"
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


def changed_test_fields(root, gt_v1):
    """Đối chiếu trực tiếp hai GT đã khóa để tái tạo phần test của changelog."""
    version = json.loads((root / "logs/gt_version.json").read_bytes())
    v0_path = root / GT_V0_PATH
    if hashlib.sha256(v0_path.read_bytes()).hexdigest() != version["gt_v0_sha256"]["test"]:
        raise ValueError("Checksum nhãn test v0 khác biên bản gt_version.json.")
    gt_v0 = load_jsonl(v0_path)
    changes = set()
    for key, before, after in paired_images(gt_v0, gt_v1):
        if before["boxes"] != after["boxes"]:
            raise ValueError(f"{key}: Hình học hoặc nội dung hộp GT khác giữa v0 và v1.")
        changes.update((key, field) for field, value in before["fields"].items()
                       if value != after["fields"][field])
    return changes


def e2_rows(root, gt, yolo, oracle, oracle_path, excluded):
    from .config import FIELDS
    from .evaluate import ratio, summarize

    sources = [evaluate(gt, pred)["detail"] for pred in (oracle, yolo)]
    source = oracle_path.relative_to(root) if oracle_path.is_relative_to(root) else oracle_path
    rows = []
    for field in ("ALL", *FIELDS):
        groups = [[row for row in source_rows if (field == "ALL" or row["field"] == field)
                   and (row["image_id"], row["field"]) not in excluded] for source_rows in sources]
        a, b = (summarize(group) for group in groups)
        rows.append({"field": field, "images": len(gt), "field_pairs": len(groups[0]),
                     "excluded_fields": sum(field == "ALL" or name == field for _, name in excluded),
                     "gt_characters": a["gt_characters"],
                     "cer_gt_crops": ratio(a["edit_distance_sum"], a["gt_characters"]),
                     "cer_yolo_crops": ratio(b["edit_distance_sum"], a["gt_characters"]),
                     "gt_crop_source": source.as_posix(),
                     "yolo_crop_source": "preds/B_test.jsonl"})
    return rows


def csv_payload(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def run_e2(root, oracle_path, *, replace=False):
    """So sánh CER sau khi bỏ cùng các cặp ảnh–trường đã đổi ở gt_v1."""
    from .official_val import replace_with_backup
    from .prepare_data import write_new

    gt, preds = load_test(root)
    oracle = load_jsonl(oracle_path)
    if any(row.get("error") is not None for row in oracle.values()):
        raise ValueError("Tệp VietOCR hộp GT có lỗi suy luận, cần xác minh lượt đã lưu.")
    rows = e2_rows(root, gt, preds["B"], oracle, oracle_path, changed_test_fields(root, gt))
    payload = csv_payload(rows)
    output = root / E2_PATH
    appendix = root / E2_APPENDIX
    old = output.read_bytes() if output.is_file() else None
    if old is not None and old != payload and not replace:
        raise FileExistsError(f"CẦN XÁC NHẬN – G3. Bảng đã có tại {output}.")
    if not appendix.is_file():
        old_schema = old and "excluded_fields" not in old.decode("utf-8-sig").splitlines()[0]
        unfiltered = old if old_schema else csv_payload(e2_rows(root, gt, preds["B"], oracle, oracle_path, set()))
        write_new(appendix, unfiltered)
    if old is not None and old != payload:
        backup = root / "results/runs" / f"e2_test_before_{hashlib.sha256(old).hexdigest()}.csv"
        replace_with_backup(output, payload, old, backup)
    else:
        write_new(output, payload)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--oracle", type=Path, help="Tệp pred JSONL VietOCR trên hộp GT test đã lưu")
    parser.add_argument("--read-gt-crops", action="store_true", help="Đọc hộp GT bằng VietOCR khi chưa có cache")
    parser.add_argument("--update-report", action="store_true", help="Sao lưu và bổ sung bang_bao_cao.md")
    parser.add_argument("--replace-e2", action="store_true", help="Lưu phụ lục và thay bảng E2 cũ")
    args = parser.parse_args(argv)
    oracle_path = args.oracle or args.drive_root / ORACLE_PATH
    if args.read_gt_crops and not oracle_path.exists():
        save_gt_crops(args.drive_root, oracle_path)
    if args.replace_e2 and not oracle_path.is_file():
        raise FileNotFoundError(f"Cần cache VietOCR hộp GT đã lưu tại {oracle_path}.")
    print("=== BAO CAO ===")
    if oracle_path.is_file():
        rows = run_e2(args.drive_root, oracle_path, replace=args.replace_e2)
        lines = [f"{row['field']} | Loại {row['excluded_fields']} cặp | "
                 f"CER hộp GT {row['cer_gt_crops']} | CER hộp YOLO {row['cer_yolo_crops']}"
                 for row in rows]
        print("\n".join(lines))
        if args.read_gt_crops or args.replace_e2:
            from .prepare_data import write_new

            report = "\n".join(["# E2 test v1.0 — CER theo trường", *lines, ""])
            write_new(args.drive_root / "logs/e2_test_filtered.md", report.encode())
    else:
        print(f"E2 chưa tính được vì thiếu dự đoán VietOCR hộp GT đã lưu tại {oracle_path}.")
    if args.update_report:
        from .analyze_test import update_report_addenda

        print(f"Báo cáo: {update_report_addenda(args.drive_root)}")


if __name__ == "__main__":
    main()
