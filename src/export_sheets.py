"""Xuất bảng kiểm tra nhãn và điều kiện ảnh sau lượt tiền xử lý trên Colab."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .config import FIELDS
from .prepare_data import write_new

LABEL_CODES = "OK,SAI_CHU,THIEU_DONG,SAI_TRUONG,ANH_HONG"
IMAGE_CODES = "RO,MO_NGHIENG,LOA_BONG,PHAI_MUC,NHAU_GAP"
INSTRUCTIONS = (
    "1. Mở thẻ kiem_tra_nhan để đối chiếu bốn trường trên từng ảnh val hoặc test.",
    "2. Bấm link_anh để mở ảnh đã tiền xử lý trên Google Drive bằng tài khoản nhóm đã cấp quyền.",
    "3. Chọn OK nếu nhãn đúng. Nếu có lỗi, chọn mã phù hợp trong cột loi_nhan.",
    "4. Ghi rõ trường, chữ hoặc dòng cần sửa trong ghi_chu. Giữ nguyên giá trị nhãn gốc.",
    "5. Mở thẻ dieu_kien_anh và chọn một tình trạng cho từng ảnh test.",
    "6. Nếu có nhiều tình trạng, chọn tình trạng nặng nhất và ghi thêm tình trạng phụ trong ghi_chu.",
    "7. Báo lại nếu một link không mở được hoặc ảnh không khớp image_id.",
)


def drive_view_url(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    command = shutil.which("xattr")
    if command:
        result = subprocess.run([command, "-p", "user.drive.id", str(path)],
                                capture_output=True, text=True, check=False)
        if result.returncode:
            raise OSError(f"xattr thất bại ({result.returncode}) với {path}: {result.stderr.strip()}")
        file_id = result.stdout.strip()
    else:
        file_id = os.getxattr(path, "user.drive.id").decode("ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", file_id):
        raise ValueError(f"user.drive.id không hợp lệ cho {path}: {file_id!r}")
    return f"https://drive.google.com/file/d/{file_id}/view"


def make_table(book, name, headers, rows, widths, validation_col, codes):
    sheet = book.create_sheet(name)
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="274661")
    for row_index, row in enumerate(rows, 2):
        for column, value in enumerate(row, 1):
            cell = sheet.cell(row_index, column, value)
            if isinstance(value, str):
                cell.data_type = "s"
            if column == 2:
                cell.hyperlink = value
                cell.style = "Hyperlink"
            elif column >= 4:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        sheet.row_dimensions[row_index].height = 32
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.freeze_panes = "C2"
    last = get_column_letter(len(headers))
    sheet.auto_filter.ref = f"A1:{last}{sheet.max_row}"
    rule = DataValidation(type="list", formula1=f'"{codes}"', allow_blank=True, showErrorMessage=True,
                          errorTitle="Mã không hợp lệ", error="Chọn mã trong danh sách.")
    sheet.add_data_validation(rule)
    rule.add(f"{validation_col}2:{validation_col}{sheet.max_row}")


def export(output_root):
    rows = []
    conditions = []
    result = output_root / "results/check_gt"
    for name in ("check_gt_train_seed42.jpg", "check_gt_review_8.jpg"):
        path = result / name
        if not path.is_file():
            raise FileNotFoundError(f"Bước E chưa có ảnh kiểm tra: {path}")
        try:
            print(f"E | Link {name}: {drive_view_url(path)}")
        except (OSError, ValueError) as error:
            print(f"E | Link chưa lấy được cho {path}: {error}")
    for split in ("val", "test"):
        with (output_root / "data/gt" / f"gt_{split}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["image_id"]
                image = output_root / "data/images_pre" / key
                link = drive_view_url(image)
                rows.append((key, link, split, *(row["fields"][name] for name in FIELDS)))
                if split == "test":
                    conditions.append((key, link))
    if len({row[0] for row in rows}) != len(rows) or not 0 < len(conditions) < len(rows):
        raise ValueError("GT val/test phải có dữ liệu và ID duy nhất.")

    book = Workbook()
    guide = book.active
    guide.title = "HUONG_DAN"
    guide.column_dimensions["A"].width = 114
    for instruction in INSTRUCTIONS:
        guide.append([instruction])
        guide.cell(guide.max_row, 1).alignment = Alignment(wrap_text=True, vertical="center")
        guide.row_dimensions[guide.max_row].height = 28
    make_table(book, "kiem_tra_nhan", ("image_id", "link_anh", "split", *FIELDS, "loi_nhan", "ghi_chu"),
               rows, (35, 64, 10, 34, 62, 34, 29, 18, 42), "H", LABEL_CODES)
    make_table(book, "dieu_kien_anh", ("image_id", "link_anh", "dieu_kien", "ghi_chu"),
               conditions, (35, 64, 22, 50), "C", IMAGE_CODES)
    data = BytesIO()
    book.save(data)
    output = output_root / "sheets/kiem_tra_nhan.xlsx"
    write_new(output, data.getvalue())
    print(f"F | Bảng H1: {output} | {len(rows)} ảnh có link Drive, {len(conditions)} ảnh test chờ gắn điều kiện.")
    try:
        print(f"F | Link workbook: {drive_view_url(output)}")
    except (OSError, ValueError) as error:
        print(f"F | Chưa lấy được link workbook: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True, help="Thư mục lượt chạy đã hoàn tất bước E.")
    export(parser.parse_args().output_root)


if __name__ == "__main__":
    main()
