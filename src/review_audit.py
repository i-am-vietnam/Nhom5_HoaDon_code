"""Hậu kiểm nhãn lỗi H1 và đo chỉ số phụ về kiểu đặt dấu."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path
import re
import unicodedata

from openpyxl import Workbook, load_workbook

from .analyze_test import metric, table
from .auto_test_errors import CANDIDATE_V2, CODES, KEY_COLUMNS
from .config import DRIVE_ROOT, FIELDS
from .evaluate import evaluate
from .export_sheets import make_table, thumbnail_jpeg
from .normalize_business import csv_content
from .official_val import digest, replace_with_backup
from .post_test import METHODS, load_test
from .prepare_data import write_new

AUDIT_PATH = Path("sheets/phan_tich_loi_hau_kiem.xlsx")
AUDIT_HEADERS = (*KEY_COLUMNS, "gt", "du_doan", "ma_H1", "ly_do_can_sua",
                 "loai_loi_moi", "ghi_chu", "anh_xem")
RULES = {
    "DONUT_SINH_SAI": ("phuong_phap", "C"),
    "CAT_MAT_CHU": ("phuong_phap", "B"),
    "CHON_SAI_TONG_TIEN": ("truong", "TOTAL_COST"),
    "SAI_NGAY": ("truong", "TIMESTAMP"),
}
TONE_STYLE = dict(zip(
    "oà oá oả oã oạ oè oé oẻ oẽ oẹ uỳ uý uỷ uỹ uỵ".split(),
    "òa óa ỏa õa ọa òe óe ỏe õe ọe ùy úy ủy ũy ụy".split(), strict=True,
))
# Hai kiểu đặt dấu áp dụng ở cuối âm tiết. Trong “quý”, u là phần của phụ âm qu.
STYLE_PATTERN = re.compile(
    r"(?:o[àáảãạèéẻẽẹ]|(?<!q)u[ỳýỷỹỵ])(?![^\W\d_])", re.IGNORECASE,
)
AUDIT_START = "<!-- buoc-8.4:start -->"
AUDIT_END = "<!-- buoc-8.4:end -->"


def tone_style(value):
    if value is None:
        return None

    def change(match):
        pair = match.group()
        return "".join(new.upper() if old.isupper() else new
                       for old, new in zip(pair, TONE_STYLE[pair.lower()], strict=True))

    return STYLE_PATTERN.sub(change, unicodedata.normalize("NFC", value))


def normalized_records(records):
    return {key: {**row, "fields": {field: tone_style(value) for field, value in row["fields"].items()}}
            for key, row in records.items()}


def style_scores(gt, predictions):
    counts, flagged, results = [], set(), {}
    normalized_gt = normalized_records(gt)
    all_errors = set()
    for method in METHODS:
        before = evaluate(gt, predictions[method])
        after = evaluate(normalized_gt, normalized_records(predictions[method]))
        resolved = Counter()
        errors = Counter()
        for old, new in zip(before["detail"], after["detail"], strict=True):
            if not old["match"]:
                key = old["image_id"], method, old["field"]
                all_errors.add(key)
                errors[old["field"]] += 1
                if new["match"]:
                    flagged.add(key)
                    resolved[old["field"]] += 1
        results[method] = after["summary"]
        for score in ({"field": "ALL", **after["summary"]}, *after["per_field"]):
            field = score["field"]
            counts.append({"phuong_phap": method, "truong": field,
                           "so_loi_goc": errors.total() if field == "ALL" else errors[field],
                           "so_kieu_dau": resolved.total() if field == "ALL" else resolved[field],
                           "cer_sau_chuan_hoa": score["cer"], "em_sau_chuan_hoa": score["exact_match"],
                           "macro_f1_sau_chuan_hoa": score.get("macro_f1")})
    return counts, flagged, results, all_errors


def constraint_reason(row, code):
    if code in RULES:
        key, required = RULES[code]
        if row[key] != required:
            return f"{code} chỉ dùng cho {required}."
    return None


def audit_rows(rows, flagged):
    needs_fix = []
    violations = Counter()
    for row in rows:
        code = row["loai_loi"]
        if not code:
            continue
        reasons = []
        if reason := constraint_reason(row, code):
            violations["rang_buoc"] += 1
            reasons.append(reason)
        if "nghi nhãn sai" in (row["ly_do"] or "").casefold() and code != "KHAC":
            violations["nghi_nhan_sai"] += 1
            reasons.append("Luật ghi nghi nhãn sai. Đối chiếu mã KHAC.")
        key = tuple(row[name] for name in KEY_COLUMNS)
        if key in flagged and code != "DOC_SAI_KY_TU":
            violations["kieu_dau"] += 1
            reasons.append("Chỉ khác kiểu đặt dấu thanh. Đối chiếu mã DOC_SAI_KY_TU.")
        if reasons:
            needs_fix.append((row, " ".join(reasons)))
    return needs_fix, violations


def workbook_payload(needs_fix, style_rows, images_root):
    book = Workbook()
    guide = book.active
    guide.title = "huong_dan"
    guide.column_dimensions["A"].width = 120
    for line in (
        "Đối chiếu ảnh và lý do. Điền loai_loi_moi cho dòng đã hậu kiểm.",
        "Mã H1 và mẫu kiểm gốc được giữ để báo cáo độ đồng ý. Mã mới dùng cho bảng tần suất cuối.",
        "DONUT_SINH_SAI chỉ dùng cho C, CAT_MAT_CHU chỉ dùng cho B.",
        "CHON_SAI_TONG_TIEN chỉ dùng cho TOTAL_COST, SAI_NGAY chỉ dùng cho TIMESTAMP.",
        "Khi mã cũ hợp lệ và vẫn phù hợp sau hậu kiểm, có thể chọn lại cùng mã.",
    ):
        guide.append((line,))
    rows = [(*[row[key] for key in KEY_COLUMNS], row["gt"], row["du_doan"], row["loai_loi"], reason,
             None, None, None) for row, reason in needs_fix]
    thumbnails = {key: thumbnail_jpeg(images_root / key) for key in dict.fromkeys(row[0] for row in rows)}
    review = make_table(book, "can_sua", AUDIT_HEADERS, rows, (38, 14, 18, 43, 43, 30, 59, 29, 28, 72),
                        "H", ",".join(CODES), thumbnails, image_header="anh_xem")
    make_table(book, "kieu_dau", (*KEY_COLUMNS, "gt", "du_doan", "ma_H1", "kieu_dau"),
               [(*[row[key] for key in KEY_COLUMNS], row["gt"], row["du_doan"], row["loai_loi"], "X")
                for row in style_rows], (38, 14, 18, 43, 43, 30, 14))
    review.freeze_panes = "B2"
    book.active = review
    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def read_corrections(path, rows):
    by_key = {tuple(row[name] for name in KEY_COLUMNS): row for row in rows}
    corrections = {}
    seen = set()
    book = load_workbook(path, read_only=True)
    try:
        sheet = iter(book["can_sua"].values)
        headers = next(sheet, ())
        required = (*KEY_COLUMNS, "gt", "du_doan", "ma_H1", "loai_loi_moi", "ghi_chu")
        if len(headers) != len(set(headers)) or not set(required) <= set(headers):
            raise ValueError("Thẻ can_sua thiếu cột bắt buộc hoặc có cột trùng.")
        for number, values in enumerate(sheet, 2):
            if not any(value is not None for value in values):
                continue
            row = dict(zip(headers, values))
            key = tuple(row[name] for name in KEY_COLUMNS)
            if key in seen or key not in by_key:
                raise ValueError(f"can_sua dòng {number}: khóa lặp hoặc thiếu trong workbook H1 {key!r}.")
            seen.add(key)
            original = by_key[key]
            if (row["ma_H1"], row["gt"], row["du_doan"]) != (original["loai_loi"], original["gt"], original["du_doan"]):
                raise ValueError(f"can_sua dòng {number}: dữ liệu gốc đã đổi.")
            code = row["loai_loi_moi"]
            if code in (None, ""):
                continue
            if code not in CODES or constraint_reason(row, code):
                raise ValueError(f"can_sua dòng {number}: mã mới không hợp lệ {code!r}.")
            if row["ghi_chu"] is not None and not isinstance(row["ghi_chu"], str):
                raise ValueError(f"can_sua dòng {number}: ghi_chu phải là chuỗi.")
            corrections[key] = code, row["ghi_chu"]
    finally:
        book.close()
    return corrections, len(seen)


def update_report(root, scores, counts, needs_fix, violations, agreement):
    path = root / "results/bang_bao_cao.md"
    old = path.read_bytes()
    original = old.decode("utf-8")
    sample_n, reviewed, matches, rate, kappa = agreement
    rate_text, kappa_text = ("—" if rate is None else f"{rate:.2%}"), metric(kappa)
    lines = [
        AUDIT_START,
        "## Hậu kiểm mã lỗi và kiểu đặt dấu thanh",
        (f"H1 đã duyệt đủ 500 dòng ban đầu. Hậu kiểm cần {len(needs_fix)} dòng gồm "
         f"{violations['rang_buoc']} vi phạm ràng buộc mã, {violations['nghi_nhan_sai']} ca nghi nhãn sai "
         f"có mã khác KHAC và {violations['kieu_dau']} ca kiểu dấu có mã khác DOC_SAI_KY_TU. "
         "Một dòng có thể có nhiều lý do."),
        (f"Mẫu kiểm gốc gồm {sample_n} dòng CAO, có {reviewed} mã H1 và {matches} mã khớp máy "
         f"({rate_text}), Cohen’s kappa {kappa_text}. Mã hậu kiểm chỉ dùng để cập nhật bảng tần suất lỗi."),
        ("Chỉ số phụ quy đổi kiểu đặt dấu ở oa, oe và uy cuối âm tiết về cùng một dạng. "
         "Giữ dấu thanh, dấu phụ và cách chấm gốc. Tính trên toàn bộ test v1.0."),
        table(("Phương pháp", "Lỗi chỉ khác kiểu dấu", "CER", "EM", "Macro F1"), [
            (method, next(row["so_kieu_dau"] for row in counts
                          if row["phuong_phap"] == method and row["truong"] == "ALL"),
             *(metric(scores[method][name]) for name in ("cer", "exact_match", "macro_f1"))) for method in METHODS
        ]),
        "Xem [số lỗi theo trường và chỉ số phụ](kieu_dau.csv).",
        AUDIT_END,
    ]
    section = "\n\n".join(lines)
    start, end = original.find(AUDIT_START), original.find(AUDIT_END)
    if start == end == -1:
        updated = f"{original.rstrip()}\n\n{section}\n"
    elif 0 <= start < end:
        updated = original[:start] + section + original[end + len(AUDIT_END):]
    else:
        raise ValueError("Mốc phần hậu kiểm trong báo cáo không hợp lệ.")
    payload = updated.encode("utf-8")
    if payload != old:
        backup = root / "results/runs" / f"bang_bao_cao_before_hau_kiem_{digest(old)}.md"
        replace_with_backup(path, payload, old, backup)


def run(root, sheet, *, update=False):
    from .tong_hop_loi import merge_review, sample_agreement

    rows = merge_review(sheet)
    reviewed = sum(bool(row["loai_loi"]) for row in rows if row["do_tin_cay"] == "THAP" or row["kiem_mau"] == "X")
    if reviewed != 500:
        raise ValueError(f"Workbook gốc cần đủ 500 mã H1 trong mẫu duyệt, hiện có {reviewed}.")
    gt, predictions = load_test(root)
    counts, flagged, scores, all_errors = style_scores(gt, predictions)
    if {tuple(row[name] for name in KEY_COLUMNS) for row in rows} != all_errors or len(rows) != 923:
        raise ValueError("Workbook thiếu hoặc thừa dòng so với 923 lỗi v1.0 đã lưu.")
    needs_fix, violations = audit_rows(rows, flagged)
    workbook_path = root / AUDIT_PATH
    if not workbook_path.exists():
        style_rows = [row for row in rows if tuple(row[name] for name in KEY_COLUMNS) in flagged]
        write_new(workbook_path, workbook_payload(needs_fix, style_rows, root / "data/images_pre"))
    else:
        read_corrections(workbook_path, rows)
    write_new(root / "results/kieu_dau.csv", csv_content(counts))
    if update:
        update_report(root, scores, counts, needs_fix, violations, sample_agreement(rows))
    print("=== BAO CAO ===")
    by_method = Counter(row["phuong_phap"] for row, _ in needs_fix)
    print(f"Hậu kiểm {len(needs_fix)} dòng | " + ", ".join(f"{m}={by_method[m]}" for m in METHODS))
    for row, reason in needs_fix:
        print(f"{row['image_id']} | {row['phuong_phap']} | {row['truong']} | {row['loai_loi']} | {reason}")
    print(f"Kiểu dấu {len(flagged)}/923 | Vi phạm mã {violations['rang_buoc']} | "
          f"Nghi nhãn sai {violations['nghi_nhan_sai']} | Mã kiểu dấu cần xem {violations['kieu_dau']}")
    print(f"CẦN XÁC NHẬN – G4. {workbook_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--update-report", action="store_true")
    args = parser.parse_args(argv)
    run(args.drive_root, args.sheet or args.drive_root / CANDIDATE_V2, update=args.update_report)


if __name__ == "__main__":
    main()
