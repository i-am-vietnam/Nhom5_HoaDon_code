"""Xuất bảng kiểm tra nhãn và điều kiện ảnh sau lượt tiền xử lý trên Colab."""

import argparse
from io import BytesIO
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.drawing.image import Image as ExcelImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image

from .config import FIELDS
from .prepare_data import write_new

LABEL_CODES = "OK,SAI_CHU,THIEU_DONG,SAI_TRUONG,ANH_HONG"
IMAGE_CODES = "RO,MO_NGHIENG,LOA_BONG,PHAI_MUC,NHAU_GAP"
INSTRUCTIONS = (
    "1. Mở thẻ kiem_tra_nhan để đối chiếu bốn trường trên từng ảnh val hoặc test.",
    "2. Xem ảnh tiền xử lý nhúng ở cột anh_xem. Dùng duong_dan_drive để tìm tệp gốc của ảnh này trên Drive.",
    "3. Chọn OK nếu nhãn đúng. Nếu có lỗi, chọn mã phù hợp trong cột loi_nhan.",
    "4. Ghi rõ trường, chữ hoặc dòng cần sửa trong ghi_chu. Giữ nguyên giá trị nhãn gốc.",
    "5. Mở thẻ dieu_kien_anh và chọn một tình trạng cho từng ảnh test.",
    "6. Nếu có nhiều tình trạng, chọn tình trạng nặng nhất và ghi thêm tình trạng phụ trong ghi_chu.",
    "7. Báo lại nếu ảnh nhúng không khớp image_id hoặc phần chữ cần kiểm tra khó đọc.",
)


def thumbnail_jpeg(path):
    with Image.open(path) as source:
        photo = source.convert("RGB")
    factor = 600 / max(photo.size)
    size = tuple(max(1, round(side * factor)) for side in photo.size)
    photo = photo.resize(size, Image.Resampling.LANCZOS)
    jpeg = BytesIO()
    photo.save(jpeg, format="JPEG", quality=80)
    return jpeg.getvalue()


def make_table(book, name, headers, rows, widths, validation_col=None, codes=None, images=None, *, image_header=None):
    sheet = book.create_sheet(name)
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="274661")
    image_index = headers.index(image_header) + 1 if image_header else len(headers)
    image_column = get_column_letter(image_index)
    for row_index, row in enumerate(rows, 2):
        for column, value in enumerate(row, 1):
            cell = sheet.cell(row_index, column, value)
            if isinstance(value, str):
                cell.data_type = "s"
            cell.alignment = Alignment(vertical="top", wrap_text=column >= 2)
        if images is None:
            continue
        if row[0] not in images:
            sheet.cell(row_index, image_index, "Không đọc được ảnh")
            continue
        picture = ExcelImage(BytesIO(images[row[0]]))
        # Giữ JPEG 600 px trong workbook, thu kích thước hiển thị để vừa giới hạn chiều cao hàng Excel.
        picture.width = round(picture.width * 0.8)
        picture.height = round(picture.height * 0.8)
        sheet.add_image(picture, f"{image_column}{row_index}")
        sheet.row_dimensions[row_index].height = max(32, picture.height * 0.75 + 6)
    for column, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(column)].width = width
    sheet.freeze_panes = "C2"
    last = get_column_letter(len(headers))
    sheet.auto_filter.ref = f"A1:{last}{sheet.max_row}"
    if validation_col and sheet.max_row > 1:
        rule = DataValidation(type="list", formula1=f'"{codes}"', allow_blank=True, showErrorMessage=True,
                              errorTitle="Mã không hợp lệ", error="Chọn mã trong danh sách.")
        sheet.add_data_validation(rule)
        rule.add(f"{validation_col}2:{validation_col}{sheet.max_row}")
    return sheet


def export(output_root):
    rows = []
    conditions = []
    images = {}
    result = output_root / "results/check_gt"
    for name in ("check_gt_train_seed42.jpg", "check_gt_review_12.jpg"):
        path = result / name
        if not path.is_file():
            raise FileNotFoundError(f"Bước E chưa có ảnh kiểm tra: {path}")
    for split in ("val", "test"):
        with (output_root / "data/gt" / f"gt_{split}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["image_id"]
                image = output_root / "data/images_pre" / key
                images[key] = thumbnail_jpeg(image)
                rows.append((key, image.as_posix(), split, *(row["fields"][name] for name in FIELDS)))
                if split == "test":
                    conditions.append((key, image.as_posix()))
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
    make_table(book, "kiem_tra_nhan",
               ("image_id", "duong_dan_drive", "split", *FIELDS, "loi_nhan", "ghi_chu", "anh_xem"),
               rows, (35, 55, 10, 34, 62, 34, 29, 18, 42, 72), "H", LABEL_CODES, images)
    make_table(book, "dieu_kien_anh", ("image_id", "duong_dan_drive", "dieu_kien", "ghi_chu", "anh_xem"),
               conditions, (35, 55, 22, 50, 72), "C", IMAGE_CODES, images)
    data = BytesIO()
    book.save(data)
    output = output_root / "sheets/kiem_tra_nhan.xlsx"
    content = data.getvalue()
    write_new(output, content)
    print(f"F | Bảng H1: {output} | {len(content) / 1024 ** 2:.2f} MiB ({len(content)} byte). "
          f"Ảnh nhúng: {len(rows)} dòng kiểm tra nhãn và {len(conditions)} dòng điều kiện ảnh test.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True, help="Thư mục lượt chạy đã hoàn tất bước E.")
    export(parser.parse_args().output_root)


if __name__ == "__main__":
    main()
