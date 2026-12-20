"""Minh họa bằng dự đoán v1.0 đã lưu, không suy luận lại."""
import argparse
import json
from pathlib import Path
import random
import re
from textwrap import wrap
from urllib.parse import quote

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from rapidfuzz.distance import Levenshtein

from .config import DRIVE_ROOT, SEED
from .evaluate import evaluate, load_jsonl, summarize, validate_method, without_diacritics


def examples(rows):
    def money(r):
        a, b = r["gt"], r["pred"] or ""
        return (r["field"] == "TOTAL_COST" and r["distance"] == 1 and len(a) == len(b)
                and any(x != y and x in ".," and y in ".," and a[i-1].isdigit()
                        for i, (x, y) in enumerate(zip(a, b)) if i))

    tests = [
        ("Khớp hoàn toàn", lambda r: r["match"] and r["method"] == "A"),
        ("Sai một ký tự phân cách số tiền", money),
        ("Sai dấu tiếng Việt", lambda r: r["distance"] == 1 and r["method"] == "B"
         and without_diacritics(r["gt"]) == without_diacritics(r["pred"])),
        ("Thiếu trường", lambda r: r["pred"] is None),
        ("Donut lặp cụm từ", lambda r: r["method"] == "C" and
         re.search(r"\b(\w+ \w+)(?: \1){3,}\b", r["pred"] or "", re.I)),
    ]
    for title, test in tests:
        candidates = [r for r in rows if r["gt"] and test(r)]
        if not candidates:
            raise ValueError("Thiếu ví dụ thật cho " + title)
        yield title, min(candidates, key=lambda r: len(r["gt"])+len(r["pred"] or ""))


def alignment(a, b):
    for tag, i, j, k, l in Levenshtein.opcodes(a, b):
        for offset in range(max(j-i, l-k)):
            yield (a[i+offset] if tag != "insert" else "∅",
                   b[k+offset] if tag != "delete" else "∅",
                   {"equal": "=", "replace": "T", "insert": "C", "delete": "X"}[tag])


def markdown(rows):
    lines = ["# Bộ chấm đối chiếu từng ký tự như thế nào?", "",
             "Năm trường thật từ dự đoán v1.0 và nhãn gt_v1. Sau NFC và gộp khoảng trắng, "
             "bộ chấm giữ nguyên dấu, hoa thường và định dạng tiền, ngày.",
             "", "Đọc từ nhãn sang dự đoán. Dấu = giữ nguyên, T thay, X xóa, C chèn. "
             "Ký hiệu ␠ là khoảng trắng, ∅ là vị trí trống. Mỗi lần thay, xóa hoặc chèn tính một lỗi.",
             "", "Một trường có nhãn nhưng sai dù chỉ một ký tự vừa tạo một dự đoán sai (FP) "
             "vừa bỏ lỡ giá trị đúng (FN). CER có thể vượt 100% khi chèn nhiều ký tự.", ""]
    for i, (title, r) in enumerate(examples(rows), 1):
        a, b = r["gt"], r["pred"] or ""
        counts = summarize([r])
        lines.extend([f"## {i}. {title}", "", f'{r["method"]} · {r["image_id"]} · {r["field"]}', "",
                      f"- Nhãn `{a}`", f"- Dự đoán `{b or '∅'}`",
                      f'- Khoảng cách {r["distance"]}, độ dài nhãn {len(a)}, '
                      f'CER = {r["distance"]}/{len(a)} = {r["cer"]:.4f}',
                      f'- Khớp tuyệt đối {"có" if r["match"] else "không"}. '
                      f'TP = {counts["tp"]}, FP = {counts["fp"]}, FN = {counts["fn"]}', "", "~~~text"])
        pairs = list(alignment(a, b))
        for pos in range(0, len(pairs), 32):
            for label, chars in zip(("Nhãn", "Đoán", "Phép"), zip(*pairs[pos:pos+32])):
                lines.append(label + "  " + " ".join(c.replace(" ", "␠") for c in chars))
            lines.append("")
        lines.extend(["~~~", ""])
    return "\n".join(lines)


def workbook(sample, links):
    wb = Workbook()
    ws = wb.active
    ws.title = "Kiểm chéo"
    ws.sheet_view.showGridLines = False
    ws.append("image_id link_anh phuong_phap truong nhan du_doan cer bo_cham_ket_luan nguoi_ket_luan ghi_chu".split())
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = "A1:J31"
    validation = DataValidation(type="list", formula1='"DUNG,SAI"', allow_blank=True, showErrorMessage=True)
    validation.error = "Chọn DUNG hoặc SAI."
    ws.add_data_validation(validation)
    validation.add("I2:I31")
    for col, width in zip("ABCDEFGHIJ", (36, 13, 18, 17, 42, 42, 12, 24, 21, 32)):
        ws.column_dimensions[col].width = width
    for i, r in enumerate(sample, 2):
        key = r["image_id"]
        ws.append([key, "Mở ảnh", r["method"], r["field"], r["gt"], r["pred"], r["cer"],
                   "DUNG" if r["match"] else "SAI", None, None])
        ws[f"B{i}"].hyperlink = links[key] if links else "https://drive.google.com/drive/search?q="+quote(key)
        ws[f"G{i}"].number_format = "0.0000"
        ws.row_dimensions[i].height = 16*max(1, *(len(wrap(r[k] or "", 33)) for k in ("gt", "pred")))
    for row in ws:
        for cell in row:
            header = cell.row == 1
            link = not header and cell.column == 2
            if cell.data_type == "f":
                cell.data_type = "s"
            cell.font = Font(name="Helvetica Neue", size=10, bold=header, underline="single" if link else None,
                             color="FFFFFF" if header else "1260A0" if link else "233B50")
            cell.alignment = Alignment(vertical="center", wrap_text=True, horizontal="center" if header else None)
            color = "233B50" if header else "FFF2CC" if cell.column >= 9 else "EEF5FA" if cell.row%2 else "FFFFFF"
            cell.fill = PatternFill("solid", fgColor=color)
    ws.print_title_rows = "1:1"
    ws.page_setup.orientation = "landscape"
    return wb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--links", type=Path, help="JSON ánh xạ image_id sang URL Drive, mặc định tìm theo tên")
    args = parser.parse_args()
    root = args.root
    gt = load_jsonl(root / "data/gt/gt_test_v1.jsonl")
    if len(gt) != 115:
        raise ValueError("Cần 115 nhãn gt_v1.")
    rng = random.Random(SEED)
    rows, sample = [], []
    for method in "ABC":
        pred = load_jsonl(root / f"preds/{method}_test.jsonl")
        validate_method(pred, method)
        scores = evaluate(gt, pred)
        print(method, scores["summary"]["macro_f1"], scores["summary"]["cer"])
        group = [dict(method=method, **r) for r in scores["detail"]]
        rows.extend(group)
        sample.extend(rng.sample(group, 10))
    report = markdown(rows)
    print(report)
    links = json.loads(args.links.read_text(encoding="utf-8-sig")) if args.links else {}
    wb = workbook(sample, links)
    doc = root / "results/vi_du_bo_cham.md"
    sheet = root / "sheets/kiem_cheo_bo_cham.xlsx"
    for target in (doc, sheet):
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
    with doc.open("x", encoding="utf-8") as f:
        f.write(report)
    with sheet.open("xb") as f:
        wb.save(f)
    print("BAO CAO 5 ví dụ và 30 cặp kiểm chéo", doc, sheet)


if __name__ == "__main__":
    main()
