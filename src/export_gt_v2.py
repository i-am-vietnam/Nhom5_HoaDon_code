"""10.7b G4. Tạo phiếu kiểm độc lập từ dữ liệu đã lưu, không ghi lại nhãn."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .config import DRIVE_ROOT, FIELDS, SEED
from .evaluate import load_jsonl, paired_images, validate_method
from .export_sheets import make_table
from .gt_v2_rules import normalize

PEOPLE = ("Thành", "Hậu", "Ly", "Trà")
METHODS = ("C23", "C21", "C", "A", "B")
HEAD = ["image_id", "link_anh", "truong", "nhan_v1", "nhan_sau_quy_uoc"]
CODES = "NHAN_DUNG,NHAN_SAI"
OUTPUT = Path("sheets/kiem_tra_gt_v2_test.xlsx")


def select_rows(gt, preds):
    rng = random.Random(SEED)
    diff, same = [], []
    for key in sorted(gt):
        for field in FIELDS:
            old = gt[key]["fields"][field]
            label = normalize(old)
            values = [preds[m][key]["fields"][field] for m in METHODS]
            target = diff if any(normalize(v) != label for v in values[:3]) else same
            target.append((key, "Mở ảnh", field, old, label, *values))
    rows = diff + rng.sample(same, 30)
    rng.shuffle(rows)
    sample = set(rng.sample(range(len(rows)), round(len(rows)*.20)))
    # Ghép các suất kiểm chéo cân bằng, không cho tự kiểm.
    slots = [PEOPLE[(i + len(rows)) % len(PEOPLE)] for i in range(len(sample))]
    selected = sorted(sample)
    # Xử lý trước người có nhiều dòng được lấy mẫu nhất.
    owners = Counter(PEOPLE[i % len(PEOPLE)] for i in selected)
    selected.sort(key=lambda i: -owners[PEOPLE[i % len(PEOPLE)]])
    available = Counter(slots)
    cross = {}
    for i in selected:
        owner = PEOPLE[i % len(PEOPLE)]
        choices = [p for p in PEOPLE if p != owner and available[p]]
        if not choices:
            # Đổi một suất đã xếp với người khác để tránh trùng.
            j = next(j for j in cross if PEOPLE[j % len(PEOPLE)] != owner and cross[j] != owner)
            cross[i], cross[j] = cross[j], owner
            available[owner] -= 1
        else:
            cross[i] = max(choices, key=available.get)
            available[cross[i]] -= 1
    return [(*row, None, None, PEOPLE[i % len(PEOPLE)], None, cross.get(i))
            for i, row in enumerate(rows)]


def style_review(ws, links, decision, correction, note):
    ws.freeze_panes = "D2"
    for i in range(2, ws.max_row+1):
        ws[f"B{i}"].hyperlink = links[ws[f"A{i}"].value]
        ws[f"B{i}"].style = "Hyperlink"
        ws.row_dimensions[i].height = 68
        for col in (decision, correction, note):
            cell = ws[f"{col}{i}"]
            cell.number_format = "@"
            cell.fill = PatternFill("solid", fgColor="E8F4FF")
            cell.font = Font(name="Calibri", color="003EAD")
    region = f"{correction}2:{correction}{ws.max_row}"
    missing = f'AND(${decision}2="NHAN_SAI",LEN(TRIM(${correction}2))=0)'
    ws.conditional_formatting.add(region, FormulaRule(
        formula=[missing], fill=PatternFill("solid", fgColor="FFD2C6")))
    rule = DataValidation(type="custom", formula1=f"NOT({missing})", allow_blank=False,
                          showErrorMessage=True, error="Nhập chữ đúng hoặc TRONG khi nhãn sai.")
    ws.add_data_validation(rule)
    rule.add(region)


def build(rows, links):
    book = Workbook()
    book.remove(book.active)
    tail = ["ket_luan", "gia_tri_dung", "nguoi_kiem", "ghi_chu", "nguoi_kiem_cheo"]
    widths = [33, 12, 17, 38, 38]
    main = make_table(book, "kiem_tra", HEAD + ["du_doan_"+m for m in METHODS] + tail,
                      rows, widths + [38]*5 + [18, 42, 17, 28, 21], "K", CODES)
    main.column_dimensions.group("F", "J", hidden=True)
    style_review(main, links, "K", "L", "N")
    independent = [(*row[:5], None, None, row[-1], None) for row in rows if row[-1]]
    other = make_table(book, "kiem_cheo", HEAD + ["ket_luan", "gia_tri_dung", "nguoi_kiem_cheo", "ghi_chu"],
                       independent, widths + [18, 42, 21, 28], "F", CODES)
    style_review(other, links, "F", "G", "I")
    guide = [
        ("Kiểm chính", "Trong kiem_tra, lọc nguoi_kiem theo tên bạn. Bấm Mở ảnh và tự đọc đúng trường trên hóa đơn. So với nhan_sau_quy_uoc. Ô nhãn trống nghĩa là trường vắng."),
        ("Kiểm chéo", "Trong kiem_cheo, lọc nguoi_kiem_cheo theo tên bạn. Ghi kết luận độc lập ở trang này trước khi xem ý kiến người kiểm chính. Không sửa ý kiến của nhau."),
        ("Căn cứ", "Không dùng AI. KHÔNG chọn theo dự đoán của mô hình. Các cột dự đoán F đến J được ẩn ở trang kiem_tra để tránh ảnh hưởng đến nhận định."),
        ("NHAN_DUNG", "Chọn khi nhãn đúng hoặc bạn không chắc. Để trống gia_tri_dung. Nếu ảnh mờ, ghi lý do trong ghi_chu."),
        ("NHAN_SAI", "Bắt buộc điền gia_tri_dung bằng toàn bộ chữ đúng trên ảnh theo quy ước bên dưới. Nếu ảnh không có trường này, nhập TRONG. Kiểm tra các ô màu đỏ trước khi nộp."),
        ("Từ khóa", "Giữ nguyên chữ hoa, chữ thường và từ khóa như “Ngày:” hay “Tổng cộng:” nếu có trong vùng MC-OCR gán cho trường. Không tự thêm hoặc bỏ chữ."),
        ("Dấu câu", "Bỏ khoảng trắng trước dấu chấm, phẩy, hai chấm, chấm phẩy và ngoặc đóng. Sau dấu hai chấm và chấm phẩy, cách một khoảng nếu tiếp theo là chữ hoặc số. Ví dụ “Ngày: 12/08” và “Tổng cộng: 68,000”."),
        ("Số và gạch nối", "Giữ nguyên 68,000 và 68.000, giờ 12:30 và khoảng trắng quanh dấu gạch nối như nhãn gốc."),
        ("Dấu thanh", "Dùng Hòa, khỏe, Thủy khi oa, oe, uy đứng cuối âm tiết. Giữ nguyên quý, hoàng và chữ hoa tương ứng."),
        ("Trước khi nộp", "Chỉ nhập kết luận, giá trị đúng và ghi chú. Không thêm, xóa hoặc đổi mã dòng. Khi sửa, ghi ngắn gọn loại lỗi như sai chữ, sai số, thiếu dòng hoặc sai trường."),
    ]
    ws = make_table(book, "huong_dan", ["Nội dung", "Cách kiểm nhãn MC-OCR"], guide, [24, 104])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = None
    for i in range(2, ws.max_row+1):
        ws.row_dimensions[i].height = 60
    return book


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--links", type=Path, help="JSON ánh xạ image_id sang liên kết Drive")
    args = parser.parse_args(argv)
    gt = load_jsonl(args.root/"data/gt/gt_test_v1.jsonl")
    links = json.loads((args.links or args.root/"links.json").read_text(encoding="utf-8-sig"))
    if len(gt) != 115 or any(not re.match(r"https://drive\.google\.com/file/d/[\w-]+/", links.get(k, "")) for k in gt):
        raise ValueError("Cần đủ 115 ảnh và liên kết Drive")
    preds = {}
    for m in METHODS:
        preds[m] = load_jsonl(args.root/f"preds/{m}_test.jsonl")
        validate_method(preds[m], m)
        paired_images(gt, preds[m])
    rows = select_rows(gt, preds)
    book = build(rows, links)
    dest = args.root/OUTPUT
    dest.parent.mkdir(exist_ok=True)
    with dest.open("xb") as stream:
        book.save(stream)
    print(dest, len(rows), "dòng, gồm 30 đối chứng")
    for p in PEOPLE:
        print(p, sum(r[12] == p for r in rows), sum(r[14] == p for r in rows))


if __name__ == "__main__":
    main()
