"""Xuất bảng kiểm tra nhãn val + test cho H1."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .config import DRIVE_ROOT, FIELDS
from .prepare_data import TRAIN_IMAGES, write_new

HEADERS = ("image_id", "link_anh", "split", *FIELDS, "loi_nhan", "ghi_chu")
VALIDATION = '"OK,SAI_CHU,THIEU_DONG,SAI_TRUONG,ANH_HONG"'


def export(root, image_root, links):
    rows = []
    for split in ("val", "test"):
        path = root / "data/gt" / f"gt_{split}.jsonl"
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["image_id"]
                link = links.get(key) or (image_root / "data/raw" / TRAIN_IMAGES / key).as_posix()
                rows.append((key, link, split, *(row["fields"][name] for name in FIELDS)))
    if len({row[0] for row in rows}) != len(rows) or not rows:
        raise ValueError("GT val/test phải có dữ liệu và ID duy nhất.")
    output = root / "sheets/kiem_tra_nhan.xlsx"
    if output.exists():
        with output.open("rb") as stream:
            book = load_workbook(stream)
            existing = list(book.active.iter_rows(values_only=True))
            rules = book.active.data_validations.dataValidation
            if not (existing and existing[0] == HEADERS and [row[:7] for row in existing[1:]] == rows
                    and any(rule.formula1 == VALIDATION and str(rule.sqref) == f"H2:H{len(rows) + 1}" for rule in rules)):
                raise FileExistsError(f"CẦN XÁC NHẬN – G3: bảng khác nội dung đã có tại {output}")
        print(f"Sheet H1 đã có, giữ nhận xét H1: {output} | {len(rows)} ảnh.")
        return

    book = Workbook()
    sheet = book.active
    sheet.title = "kiem_tra_nhan"
    sheet.append(HEADERS)
    for cell in sheet[1]:
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="274661")
    for row_index, row in enumerate(rows, 2):
        for column, value in enumerate(row, 1):
            cell = sheet.cell(row_index, column, value)
            if isinstance(value, str):
                cell.data_type = "s"
            if column == 2 and value.startswith(("https://", "http://")):
                cell.hyperlink = value
                cell.style = "Hyperlink"
            if column >= 4:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        sheet.row_dimensions[row_index].height = 32
    for column, width in zip("ABCDEFGHI", (35, 64, 10, 34, 62, 34, 29, 18, 42), strict=True):
        sheet.column_dimensions[column].width = width
    sheet.freeze_panes = "D2"
    sheet.auto_filter.ref = f"A1:I{sheet.max_row}"
    rule = DataValidation(type="list", formula1=VALIDATION, allow_blank=True, showErrorMessage=True,
                          errorTitle="Mã lỗi không hợp lệ", error="Chọn mã lỗi trong danh sách.")
    sheet.add_data_validation(rule)
    rule.add(f"H2:H{sheet.max_row}")
    data = BytesIO()
    book.save(data)
    write_new(output, data.getvalue())
    print(f"Sheet H1: {output} | {len(rows)} ảnh | {sum(row[1].startswith('https://') for row in rows)} link Drive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--image-root", type=Path, help="Thư mục dự án MyDrive dùng làm đường dẫn dự phòng.")
    parser.add_argument("--links-json", type=Path, help="Ánh xạ image_id sang link Drive khi có.")
    args = parser.parse_args()
    links = json.loads(args.links_json.read_text(encoding="utf-8")) if args.links_json else {}
    export(args.drive_root, args.image_root or args.drive_root, links)


if __name__ == "__main__":
    main()
