"""Tạo bảng duyệt lỗi từ GT, dự đoán, cache OCR và E2 đã lưu."""

import argparse
from collections import Counter
import csv
from io import BytesIO
import json
from pathlib import Path
from random import Random

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as ExcelImage
from PIL import Image, ImageDraw

from .config import DRIVE_ROOT, FIELDS
from .eval_detection import iou
from .evaluate import evaluate, load_jsonl, paired_images
from .export_sheets import make_table, thumbnail_jpeg
from .export_test_errors import ERROR_CODES
from .official_val import digest, replace_with_backup
from .post_test import E2_PATH, METHODS, ORACLE_PATH, changed_test_fields, load_test
from .prepare_data import write_new
from .test_error_rules import classify

KEY_COLUMNS = ("image_id", "phuong_phap", "truong")
HEADERS = (*KEY_COLUMNS, "gt", "du_doan", "cer", "loai_loi_goi_y", "do_tin_cay", "ly_do", "kiem_mau",
           "loai_loi", "ghi_chu")
WIDTHS = (37, 14, 17, 39, 39, 10, 29, 12, 52, 12, 29, 33)
CODES = tuple(code for code, _ in ERROR_CODES)
ORIGINAL = Path("sheets/phan_tich_loi.xlsx")
CANDIDATE = Path("sheets/phan_tich_loi_tu_dong.xlsx")
CANDIDATE_V2 = Path("sheets/phan_tich_loi_tu_dong_v2.xlsx")


def sample_high_confidence(keys, confidences):
    ordered = sorted(keys, key=lambda key: (key[0], key[1], FIELDS.index(key[2])))
    rng = Random(42)
    sampled = set()
    for method in METHODS:
        eligible = [key for key in ordered if key[1] == method and confidences[key] == "CAO"]
        sampled.update(rng.sample(eligible, round(len(eligible) * 0.20)))
    return sampled


def collect_errors(gt, predictions, oracle, ocr, excluded=frozenset()):
    errors = []
    for method in METHODS:
        for row in evaluate(gt, predictions[method])["detail"]:
            if row["match"]:
                continue
            key, field = row["image_id"], row["field"]
            evidence = ocr.get(key)
            if not evidence or evidence.get("error") or not isinstance(evidence.get("lines"), list):
                evidence = {"lines": predictions["A"][key]["boxes"], "partial": True}
            changed_b = method == "B" and (key, field) in excluded
            code, confidence, reason = classify(method, row, gt[key], predictions[method][key],
                                                oracle=None if changed_b else oracle.get(key), ocr=evidence)
            if changed_b:
                confidence = "THAP"
                reason += " E2 loại cặp này vì chữ GT đổi ở v1 và hộp giữ v0."
            errors.append(dict(zip(HEADERS, (
                key, method, field, gt[key]["fields"][field], predictions[method][key]["fields"][field],
                row["cer"], code, confidence, reason, None, None, None,
            ), strict=True)))
    errors.sort(key=lambda row: (row["image_id"], row["phuong_phap"], FIELDS.index(row["truong"])))
    indexed = {tuple(row[column] for column in KEY_COLUMNS): row for row in errors}
    for key in sample_high_confidence(indexed, {key: row["do_tin_cay"] for key, row in indexed.items()}):
        indexed[key]["kiem_mau"] = "X"
    return errors


def previous_reviews(content):
    decisions = {}
    if content is None:
        return decisions
    book = load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        for name in ("phan_tich_loi", "tat_ca", "can_duyet"):
            if name not in book:
                continue
            rows = book[name].values
            headers = next(rows)
            for values in rows:
                row = dict(zip(headers, values))
                decision = row.get("loai_loi"), row.get("ghi_chu")
                if not any(value is not None for value in decision):
                    continue
                key = tuple(row[column] for column in KEY_COLUMNS)
                if key in decisions:
                    before = decisions[key]
                    if any(a is not None and b is not None and a != b for a, b in zip(before, decision)):
                        raise ValueError(f"Bản cũ có chỉnh sửa mâu thuẫn ở {key}.")
                    decision = tuple(b if b is not None else a for a, b in zip(before, decision))
                if decision[0] is not None and decision[0] not in CODES:
                    raise ValueError(f"Mã duyệt cũ không hợp lệ ở {key}: {decision[0]!r}.")
                decisions[key] = decision
    finally:
        book.close()
    return decisions


def combine_reviews(left, right):
    for key, (new_code, new_note) in right.items():
        old_code, old_note = left.get(key, (None, None))
        if ((old_code and new_code and old_code != new_code)
                or (old_note and new_note and old_note != new_note)):
            raise ValueError(f"Hai workbook có nhận xét mâu thuẫn ở {key}.")
        left[key] = (new_code or old_code, new_note or old_note)
    return left


def region_crop(photo, field, truth, pred):
    gt = [box["bbox"] for box in truth["boxes"] if box["label"] == field]
    yolo = [box["bbox"] for box in pred["boxes"]
            if box["label"] == field or any(iou(box["bbox"], target) >= 0.5 for target in gt)] if pred else []
    marked = [
        (tuple(round(max(0, min(limit, v))) for v, limit in zip(box, (*photo.size, *photo.size))), color)
        for boxes, color in ((gt, "#1FA650"), (yolo, "#E13232")) for box in boxes
    ]
    marked = [(box, color) for box, color in marked if box[0] < box[2] and box[1] < box[3]]
    if not marked:
        return None
    left = max(0, min(box[0] for box, _ in marked) - 10)
    top = max(0, min(box[1] for box, _ in marked) - 10)
    right = min(photo.width, max(box[2] for box, _ in marked) + 10)
    bottom = min(photo.height, max(box[3] for box, _ in marked) + 10)
    crop = photo.crop((left, top, right, bottom))
    draw = ImageDraw.Draw(crop)
    stroke = max(2, round(max(crop.size) / 190))
    for box, color in marked:
        x1, y1, x2, y2 = box
        offset = stroke if color == "#E13232" else 0  # Giữ hai màu khi hộp trùng nhau.
        draw.rectangle((x1-left-offset, y1-top-offset, x2-left+offset, y2-top+offset), outline=color, width=stroke)
    crop.thumbnail((600, 600), Image.Resampling.LANCZOS)
    data = BytesIO()
    crop.save(data, "JPEG", quality=82)
    return data.getvalue()


def add_picture(sheet, row, column, data):
    picture = ExcelImage(BytesIO(data))
    picture.width = round(picture.width * 0.8)
    picture.height = round(picture.height * 0.8)
    sheet.add_image(picture, f"{column}{row}")
    height = sheet.row_dimensions[row].height or 0
    sheet.row_dimensions[row].height = max(height, picture.height * 0.75 + 6)


def make_workbook(errors, gt, predictions, images_root, *, v2=False):
    book = Workbook()
    guide = book.active
    guide.title = "huong_dan"
    guide.column_dimensions["A"].width = 120
    for line in (
        "Duyệt thẻ can_duyet gồm các dòng THAP và mẫu kiểm CAO đánh dấu X (20% mỗi phương pháp, seed 42).",
        "Điền loai_loi nếu đã duyệt, kể cả khi đồng ý với máy. Có thể giải thích trong ghi_chu.",
        "Hộp màu xanh là GT. Hộp màu đỏ là dự đoán YOLO của B, gồm hộp lớp khác nếu chồng vùng GT.",
        "Ảnh cắt dựa trên vùng đã lưu. Khi không có hộp trường, hãy xem ảnh đầy đủ.",
        "Thẻ tat_ca giữ toàn bộ trường sai. Các dòng chưa duyệt dùng mã máy khi tổng hợp.",
        "Nghi nhãn sai được đánh dấu KHAC để kiểm tra. Nhãn test gt_v1 đã khóa.",
        *(f"{code} — {description}" for code, description in ERROR_CODES),
    ):
        guide.append((line,))
    review = [row for row in errors if row["do_tin_cay"] == "THAP" or row["kiem_mau"]]
    if v2:
        review.sort(key=lambda row: -METHODS.index(row["phuong_phap"]))
    rows = [tuple(row[column] for column in HEADERS) for row in errors]
    review_rows = [tuple(row[column] for column in HEADERS) for row in review]
    all_sheet = make_table(book, "tat_ca", HEADERS, rows, WIDTHS, "K", ",".join(CODES))
    sheet = make_table(book, "can_duyet", (*HEADERS, "anh_xem", "anh_cat_vung"),
                       [(*row, None, None) for row in review_rows], (*WIDTHS, 72, 72), "K", ",".join(CODES))
    book.move_sheet(sheet, offset=-1)
    book.active = sheet
    for table in (all_sheet, sheet):
        table.freeze_panes = "B2"
        for cells in table.iter_rows(min_row=2, min_col=6, max_col=6):
            cells[0].number_format = "0.0000"
    current_key = None
    for index, row in enumerate(review, 2):
        key, method, field = (row[column] for column in KEY_COLUMNS)
        if key != current_key:
            path = images_root / key
            with Image.open(path) as source:
                photo = source.convert("RGB")
            full_image = thumbnail_jpeg(path)
            current_key = key
        add_picture(sheet, index, "M", full_image)
        cropped = region_crop(photo, field, gt[key], predictions["B"][key] if method == "B" else None)
        if cropped:
            add_picture(sheet, index, "N", cropped)
        else:
            sheet.cell(index, 14, "Không có hộp của trường")
    return book, len(review)


def run(root, oracle_path, ocr_path, output, *, estimate=False, confirm_g3=False, v2=False):
    gt, predictions = load_test(root)
    if not estimate and (not oracle_path.is_file() or not (root / E2_PATH).is_file()):
        raise FileNotFoundError("Chờ E2 test. Cần cache VietOCR hộp GT và results/e2_test.csv đã lưu.")
    oracle = load_jsonl(oracle_path) if oracle_path.is_file() else {}
    if oracle_path.is_file():
        paired_images(gt, oracle)
    ocr = load_jsonl(ocr_path) if ocr_path.is_file() else {}
    excluded = changed_test_fields(root, gt) if v2 else frozenset()
    if v2 and not estimate:
        if not ocr:
            raise FileNotFoundError("Chờ cache RapidOCR toàn ảnh test đã lưu cho workbook v2.")
        paired_images(gt, ocr)
        with (root / E2_PATH).open(encoding="utf-8-sig", newline="") as stream:
            first = next(csv.DictReader(stream), {})
        if first.get("field") != "ALL" or first.get("excluded_fields") != str(len(excluded)):
            raise ValueError("Bảng E2 chưa khớp số cặp bị loại của nhãn test đã khóa.")
    if not ocr:
        print("Thiếu cache OCR toàn ảnh test. Chỉ dùng dòng A đã lưu làm bằng chứng hiện diện.")
    errors = collect_errors(gt, predictions, oracle, ocr, excluded)
    print("=== BAO CAO ===")
    for method in METHODS:
        counts = Counter(row["do_tin_cay"] for row in errors if row["phuong_phap"] == method)
        checked = sum(row["kiem_mau"] == "X" for row in errors if row["phuong_phap"] == method)
        print(f"{method} | CAO {counts['CAO']} | THAP {counts['THAP']} | mẫu {checked} | cần duyệt {counts['THAP'] + checked}")
    total = sum(row["do_tin_cay"] == "THAP" or row["kiem_mau"] == "X" for row in errors)
    print(f"{'Ước tính' if estimate else 'Cần duyệt'} {total}/{len(errors)} dòng.")
    if estimate:
        return
    original = root / ORIGINAL
    previous = output.read_bytes() if output.is_file() else None
    if previous is not None and not confirm_g3:
        raise FileExistsError(f"CẦN XÁC NHẬN – G3. Tệp đã có tại {output}.")
    reviews = previous_reviews(previous)
    if original != output and original.is_file():
        combine_reviews(reviews, previous_reviews(original.read_bytes()))
    candidate = root / CANDIDATE
    if (output == original or v2) and candidate != output and candidate.is_file():
        combine_reviews(reviews, previous_reviews(candidate.read_bytes()))
    for row in errors:
        key = tuple(row[column] for column in KEY_COLUMNS)
        if key in reviews:
            row["loai_loi"], row["ghi_chu"] = reviews.pop(key)
    if reviews:
        raise ValueError("Bản cũ có dòng đã duyệt không khớp tập dự đoán v1.0.")
    book, _ = make_workbook(errors, gt, predictions, root / "data/images_pre", v2=v2)
    buffer = BytesIO()
    book.save(buffer)
    content = buffer.getvalue()
    if previous is None:
        write_new(output, content)
    else:
        backup = root / "results/runs" / f"phan_tich_loi_before_{digest(previous)}.xlsx"
        replace_with_backup(output, content, previous, backup)
    counts_log = {"workbook": str(output.relative_to(root) if output.is_relative_to(root) else output),
                  "tong_so": len(errors), "can_duyet": total, "ocr_cached_images": len(ocr),
                  "can_duyet_theo_phuong_phap": dict(Counter(
                      row["phuong_phap"] for row in errors if row["do_tin_cay"] == "THAP" or row["kiem_mau"]
                  ))}
    write_new(root / "logs" / f"phan_tich_loi_tu_dong_{digest(content)}.json",
              (json.dumps(counts_log, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"CẦN XÁC NHẬN – G4. Bảng cho H1 tại {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--ocr-cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--estimate", action="store_true")
    parser.add_argument("--confirm-g3", action="store_true")
    parser.add_argument("--v2", action="store_true", help="Dùng E2 đã lọc và xuất workbook mới có hậu tố _v2")
    args = parser.parse_args(argv)
    root = args.drive_root
    if args.v2 and args.confirm_g3:
        parser.error("Workbook v2 dùng tên mới, giữ nguyên workbook hiện có.")
    run(root, args.oracle or root / ORACLE_PATH, args.ocr_cache or root / "cache/ppocr_test.jsonl",
        args.output or root / (CANDIDATE_V2 if args.v2 else ORIGINAL if args.confirm_g3 else CANDIDATE),
        estimate=args.estimate, confirm_g3=args.confirm_g3, v2=args.v2)


if __name__ == "__main__":
    main()
