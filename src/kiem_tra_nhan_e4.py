"""Xuất phiếu kiểm bằng mắt trước khi sửa nhãn E4."""
import argparse
from io import BytesIO
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .config import DRIVE_ROOT
from .eval_e4 import COLUMNS, CONDITIONS

IDS = [f"hd{i}" for i in range(1, 7)]
FIELDS = COLUMNS[3:7]
NOTES = {
    "hd4": "ảnh in KOHNAN JAPAN, nhãn ghi KOHAN JAPAN",
    "hd2": "ảnh in tên cửa hàng có dấu (SIEU THỊ ĐIỆN MÁY NỘI THAT CHỢ LỚN?) — đối chiếu bản gốc",
}


def representatives(source):
    book = load_workbook(source, read_only=True, data_only=True)
    try:
        header, *rows = book["test_image"].values
    finally:
        book.close()
    expected = {(f"{r}_{c}.jpg", r, c) for r in IDS for c in CONDITIONS}
    if header != COLUMNS or len(rows) != len(expected) or {v[:3] for v in rows} != expected:
        raise ValueError("Cần đủ 6 hóa đơn × 5 điều kiện theo mẫu test_image.xlsx.")
    result = {}
    for rid in IDS:
        values = {v[3:7] for v in rows if v[1] == rid}
        if len(values) != 1:
            raise ValueError(f"Nhãn khác nhau giữa các điều kiện của {rid}.")
        result[rid] = values.pop()
    return result


def style(sheet, widths, height):
    sheet.sheet_view.showGridLines = False
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    for row in sheet.rows:
        sheet.row_dimensions[row[0].row].height = 36 if row[0].row == 1 else height
        for cell in row:
            header = cell.row == 1
            edit = cell.column >= 7
            bg = "233B50" if header else "FFF2CC" if edit else "EDF5FA" if cell.row % 2 == 0 else "FFFFFF"
            fg = "FFFFFF" if header else "1155AB" if edit or cell.hyperlink else "233B50"
            cell.fill = PatternFill("solid", fgColor=bg)
            cell.font = Font(name="Calibri", size=11, bold=header or cell.column == 1,
                             color=fg, underline="single" if cell.hyperlink else None)
            cell.alignment = Alignment(vertical="center", wrap_text=True)


def export(root, links):
    labels = representatives(root / "data/e4/raw/test_image.xlsx")
    book = Workbook()
    sheet = book.active
    sheet.title = "kiem_tra"
    sheet.freeze_panes = "C2"
    sheet.append(["receipt_id", "link_anh", *FIELDS, *(f"ket_luan_{f}" for f in FIELDS),
                  *(f"gia_tri_dung_{f}" for f in FIELDS), "ghi_chu"])
    for i, (rid, values) in enumerate(labels.items(), 2):
        name = f"{rid}_ro.jpg"
        sheet.append([rid, name, *values, *([None] * 8), NOTES.get(rid)])
        sheet[f"B{i}"].hyperlink = links[name]
        for col in "EM":
            sheet[f"{col}{i}"].number_format = "dd/mm/yyyy"
        for col in "FN":
            sheet[f"{col}{i}"].number_format = "#,##0"
        for col in "KL":
            sheet[f"{col}{i}"].number_format = "@"
    dv = DataValidation(type="list", formula1='"DUNG,SAI"', allow_blank=True,
                        showErrorMessage=True, error="Chọn DUNG hoặc SAI.", errorStyle="stop")
    sheet.add_data_validation(dv)
    dv.add("G2:J7")
    style(sheet, [14, 18, 32, 48, 17, 16, *([24] * 4), 32, 48, 28, 29, 44], 94)
    guide = book.create_sheet("huong_dan")
    for row in [
        ("Kiểm nhãn E4", "Kiểm bằng mắt từng hóa đơn. KHÔNG dùng AI."),
        ("1. Mở ảnh", "Bấm tên ảnh _ro ở cột B. Đối chiếu cả bốn trường với ảnh gốc. Giữ nguyên cột A–F."),
        ("2. Kết luận", "Chọn DUNG hoặc SAI ở G–J cho từng trường. Kiểm đủ 24 ô, kể cả khi đã có ghi chú."),
        ("3. Sửa nhãn", "Nếu SAI, nhập toàn bộ giá trị đúng ở cột tương ứng K–N. Nếu DUNG, để trống ô sửa."),
        ("seller, address", "Chép nguyên văn tên và địa chỉ cửa hàng, giữ dấu, chữ hoa, chữ thường và dấu câu."),
        ("timestamp", "Chỉ nhập ngày theo dạng ngày/tháng/năm, không ghi giờ."),
        ("total_cost", "Nhập số nguyên đồng, không thêm ký hiệu tiền tệ hay dấu phân cách."),
        ("ghi_chu", "Ghi điểm còn nghi vấn. Không chép thông tin cá nhân của khách hàng hoặc chia sẻ ảnh ra ngoài nhóm."),
    ]:
        guide.append(row)
    style(guide, [24, 87], 43)
    data = BytesIO()
    book.save(data)
    target = root / "sheets/kiem_tra_nhan_e4.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as out:
        out.write(data.getvalue())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--links", type=Path, help="JSON ánh xạ tên ảnh _ro sang liên kết Drive.")
    args = parser.parse_args()
    if args.links:
        links = json.loads(args.links.read_text(encoding="utf-8-sig"))
    else:
        import google.auth
        from googleapiclient.discovery import build
        from .gan_nhan_moi import drive_links

        service = build("drive", "v3", credentials=google.auth.default()[0])
        links = drive_links(service, [f"{r}_ro.jpg" for r in IDS], folders_path=("data", "e4", "raw"))
    print(export(args.root, links))


if __name__ == "__main__":
    main()
