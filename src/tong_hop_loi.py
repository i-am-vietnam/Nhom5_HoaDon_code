"""Tổng hợp mã lỗi từ workbook đã duyệt và dự đoán đã lưu."""

import argparse
from collections import Counter
from html import escape
from itertools import product
from math import isfinite
from pathlib import Path

from openpyxl import load_workbook

from .analyze_test import save_outputs, table
from .auto_test_errors import HEADERS, KEY_COLUMNS, sample_high_confidence
from .config import DRIVE_ROOT, FIELDS
from .export_test_errors import ERROR_CODES
from .normalize_business import csv_content
from .post_test import METHODS

HUMAN_COLUMNS = ("loai_loi", "ghi_chu")
MACHINE_COLUMNS = tuple(column for column in HEADERS if column not in (*KEY_COLUMNS, *HUMAN_COLUMNS))
CODES = tuple(code for code, _ in ERROR_CODES)


def read_tab(sheet):
    values = sheet.values
    headers = next(values, ())
    positions = {name: index for index, name in enumerate(headers) if name is not None}
    if (len(positions) != sum(name is not None for name in headers)
            or not set(HEADERS) <= positions.keys()):
        raise ValueError(f"Sheet {sheet.title} có tên cột bị trùng hoặc thiếu cột bắt buộc.")

    records = {}
    for number, values in enumerate(values, start=2):
        if all(value is None for value in values):
            continue
        row = {name: values[positions[name]] for name in HEADERS}
        key = tuple(row[column] for column in KEY_COLUMNS)
        image_id, method, field = key
        location = f"{sheet.title}, dòng {number}"
        if (not isinstance(image_id, str) or not image_id.strip() or image_id != image_id.strip()
                or any(char in image_id for char in "\\/:") or not image_id.isprintable()
                or image_id in (".", "..") or method not in METHODS or field not in FIELDS):
            raise ValueError(f"{location}: khóa image_id/phuong_phap/truong không hợp lệ {key!r}.")
        if key in records:
            raise ValueError(f"{location}: trùng khóa {key!r}.")
        for column in HUMAN_COLUMNS:
            value = row[column]
            if value is not None and not isinstance(value, str):
                raise ValueError(f"{location}: {column} phải là văn bản.")
            row[column] = (value or "").strip() or None
        if row["loai_loi"] is not None and row["loai_loi"] not in CODES:
            raise ValueError(f"{location}: loai_loi không hợp lệ {row['loai_loi']!r}.")
        if row["loai_loi_goi_y"] not in CODES or row["do_tin_cay"] not in ("CAO", "THAP"):
            raise ValueError(f"{location}: mã gợi ý hoặc độ tin cậy không hợp lệ.")
        if any(row[column] is not None and not isinstance(row[column], str) for column in ("gt", "du_doan", "ly_do")):
            raise ValueError(f"{location}: GT, dự đoán và lý do phải là văn bản hoặc để trống.")
        if row["kiem_mau"] not in (None, "", "X"):
            raise ValueError(f"{location}: kiem_mau phải là X hoặc để trống.")
        row["kiem_mau"] = row["kiem_mau"] or None
        cer = row["cer"]
        if cer is not None and (type(cer) not in (int, float) or not isfinite(cer) or cer < 0):
            raise ValueError(f"{location}: CER phải là số hữu hạn không âm hoặc để trống.")
        records[key] = row
    return records


def merge_review(path):
    book = load_workbook(path, read_only=True)
    try:
        if not {"tat_ca", "can_duyet"} <= set(book.sheetnames):
            raise ValueError("Workbook phải có cả sheet tat_ca và can_duyet.")
        all_rows = read_tab(book["tat_ca"])
        review = read_tab(book["can_duyet"])
    finally:
        book.close()

    confidence = {key: row["do_tin_cay"] for key, row in all_rows.items()}
    sampled = sample_high_confidence(all_rows, confidence)
    if sampled != {key for key, row in all_rows.items() if row["kiem_mau"] == "X"}:
        raise ValueError("Cột kiem_mau ở tat_ca khác mẫu ngẫu nhiên cần đối chiếu.")
    eligible = sampled | {key for key, value in confidence.items() if value == "THAP"}
    missing, extra = eligible - review.keys(), review.keys() - eligible
    if missing or extra:
        raise ValueError(f"Sheet can_duyet thiếu {len(missing)} dòng hoặc thừa {len(extra)} dòng. "
                         f"Ví dụ thiếu: {min(missing, default=None)!r}, thừa: {min(extra, default=None)!r}.")

    for key, reviewed in review.items():
        row = all_rows[key]
        differences = [column for column in MACHINE_COLUMNS if row[column] != reviewed[column]]
        if differences:
            raise ValueError(f"Hai sheet khác cột tự động {', '.join(differences)} ở {key!r}.")
        for column in HUMAN_COLUMNS:
            original, decision = row[column], reviewed[column]
            if original and decision and original != decision:
                raise ValueError(f"Hai sheet có {column} của H1 mâu thuẫn ở {key!r}.")
            row[column] = decision or original

    return sorted(all_rows.values(), key=lambda row: (
        row["image_id"], row["phuong_phap"], FIELDS.index(row["truong"])
    ))


def sample_agreement(rows):
    sampled = [row for row in rows if row["kiem_mau"] == "X"]
    pairs = [(row["loai_loi_goi_y"], row["loai_loi"]) for row in sampled if row["loai_loi"]]
    machine = Counter(guess for guess, _ in pairs)
    human = Counter(code for _, code in pairs)
    total = len(pairs)
    matches = sum(guess == code for guess, code in pairs)
    expected = sum(count * human[code] for code, count in machine.items())
    denominator = total**2 - expected
    agreement = matches / total if total else None
    kappa = (matches * total - expected) / denominator if denominator else None
    return len(sampled), total, matches, agreement, kappa


def final_code(row):
    return row.get("loai_loi_moi") or row["loai_loi"] or row["loai_loi_goi_y"]


def frequencies(rows):
    human = Counter((row["phuong_phap"], row["truong"], final_code(row))
                    for row in rows if row["loai_loi"] or row.get("loai_loi_moi"))
    counts = Counter((row["phuong_phap"], row["truong"], final_code(row)) for row in rows)
    return [
        {"phuong_phap": method, "truong": field, "loai_loi": code, "so_luong": counts[method, field, code],
         "so_nguoi_duyet": human[method, field, code],
         "so_tu_dong": counts[method, field, code] - human[method, field, code]}
        for method, field, code in product(METHODS, FIELDS, CODES)
    ]


def example_rows(rows):
    # Ưu tiên ví dụ đã duyệt và chọn tối đa hai dòng mỗi phương pháp nếu đủ.
    ordered = sorted(rows, key=lambda row: (
        not row["loai_loi"], row["loai_loi"] == row["loai_loi_goi_y"],
        row["image_id"], FIELDS.index(row["truong"]),
    ))
    chosen = [row for method in METHODS for row in
              [item for item in ordered if item["phuong_phap"] == method][:2]]
    chosen_ids = {tuple(row[column] for column in KEY_COLUMNS) for row in chosen}
    remaining = [row for row in ordered if tuple(row[column] for column in KEY_COLUMNS) not in chosen_ids]
    return (chosen + remaining)[:6]


def make_report(rows, audit_total=None):
    def agreement_row(label, subset):
        sampled, paired, matched, agreement, kappa = sample_agreement(subset)
        needs_review = [row for row in subset if row["do_tin_cay"] == "THAP" or row["kiem_mau"] == "X"]
        return (label, len(subset), sum(row["loai_loi"] is not None for row in subset),
                len(needs_review), sum(row["loai_loi"] is None for row in needs_review),
                sampled, paired, matched, "—" if agreement is None else f"{agreement:.2%}",
                "—" if kappa is None else f"{kappa:.4f}")

    summaries = [agreement_row(method, [row for row in rows if row["phuong_phap"] == method])
                 for method in METHODS]
    total = agreement_row("Gộp", rows)
    examples = [
        (
            escape(row["image_id"]), row["phuong_phap"], row["truong"],
            escape(row["gt"]) if row["gt"] is not None else None,
            escape(row["du_doan"]) if row["du_doan"] is not None else None,
            row["loai_loi_goi_y"], final_code(row),
            "Hậu kiểm" if row.get("loai_loi_moi") else "H1" if row["loai_loi"] else "Tự động",
            escape(row.get("ghi_chu_hau_kiem") or row["ghi_chu"] or row["ly_do"] or ""),
        )
        for row in example_rows(rows)
    ]
    audit = ()
    if audit_total is not None:
        completed = sum(bool(row.get("loai_loi_moi")) for row in rows)
        changed = sum(bool(row.get("loai_loi_moi")) and row["loai_loi_moi"] != row["loai_loi"] for row in rows)
        audit = ("## Hậu kiểm",
                 f"Đã điền {completed}/{audit_total} mã hậu kiểm, trong đó {changed} mã thay đổi. "
                 "Tần suất ưu tiên mã hậu kiểm đã điền. Các dòng còn lại dùng mã H1 hoặc mã máy theo thứ tự. "
                 "Độ đồng ý và Cohen’s kappa giữ theo mã H1 trên mẫu kiểm gốc.")
    report = "\n\n".join((
        "# Tổng hợp lỗi trên test v1.0",
        table(("Phương pháp", "Số lỗi", "H1 đã duyệt", "Cần duyệt", "Còn thiếu mã",
               "Mẫu chọn", "Mẫu đã duyệt", "Khớp mã", "Tỷ lệ khớp", "Cohen’s kappa"), [*summaries, total]),
        ("Tỷ lệ khớp và Cohen’s kappa chỉ tính trên mẫu CAO đã có mã H1. "
         "Dấu — thể hiện chỉ số không xác định. "
         "Các dòng chưa có mã H1 dùng gợi ý tự động trong bảng [tần suất](tan_suat_loi.csv)."),
        *audit,
        "## Ví dụ",
        table(("ID ảnh", "Phương pháp", "Trường", "GT", "Dự đoán",
               "Mã gợi ý", "Mã tổng hợp", "Nguồn", "Ghi chú"), examples)
        if examples else "Workbook không có dòng lỗi.",
    )) + "\n"
    return total, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--sheet", type=Path, help="Workbook đã duyệt, mặc định sheets/phan_tich_loi.xlsx trên Drive.")
    parser.add_argument("--hau-kiem", type=Path, help="Workbook can_sua với cột loai_loi_moi đã điền.")
    parser.add_argument("--confirm-g3", action="store_true", help="Cho phép sao lưu và cập nhật kết quả có nội dung khác.")
    args = parser.parse_args(argv)
    root = args.drive_root
    rows = merge_review(args.sheet or root / "sheets/phan_tich_loi.xlsx")
    audit_total = None
    if args.hau_kiem:
        from .review_audit import constraint_reason, read_corrections

        corrections, audit_total = read_corrections(args.hau_kiem, rows)
        for row in rows:
            key = tuple(row[name] for name in KEY_COLUMNS)
            if key in corrections:
                row["loai_loi_moi"], row["ghi_chu_hau_kiem"] = corrections[key]
        invalid = [tuple(row[name] for name in KEY_COLUMNS) for row in rows
                   if constraint_reason(row, final_code(row))]
        if invalid:
            raise ValueError(f"Còn {len(invalid)} mã cuối vi phạm ràng buộc. Ví dụ {invalid[0]!r}.")
    (_, total, human, needs_review, pending, sampled, paired, matches, rate, kappa), report = make_report(rows, audit_total)
    results = root / "results"
    save_outputs(root, {
        results / "tan_suat_loi.csv": csv_content(frequencies(rows)),
        results / "tong_hop_loi.md": report.encode("utf-8"),
    }, args.confirm_g3)
    print("=== BAO CAO ===")
    print(f"Số lỗi = {total} | H1 đã duyệt = {human} | Gợi ý tự động = {total - human}")
    print(f"Danh sách cần duyệt | Còn thiếu mã H1 = {pending}/{needs_review}")
    print(f"Mẫu CAO | Đã duyệt = {paired}/{sampled} | Khớp = {matches}/{paired} "
          f"| Tỷ lệ = {rate} | Cohen’s kappa = {kappa}")
    if audit_total is not None:
        print(f"Hậu kiểm | Có mã mới {len(corrections)}/{audit_total}")
    print(f"{results / 'tan_suat_loi.csv'} | {results / 'tong_hop_loi.md'}")


if __name__ == "__main__":
    main()
