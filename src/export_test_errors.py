"""Xuất workbook cho H1 từ dự đoán test v1.0 đã lưu và nhãn khóa gt_v1."""

import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment

from .config import DRIVE_ROOT, FIELDS
from .eval_detection import iou
from .evaluate import evaluate
from .export_sheets import make_table, thumbnail_jpeg
from .normalize_business import normalize_amount, normalize_date
from .post_test import load_test

ERROR_CODES = (
    ("BO_SOT_VUNG", "Bỏ sót vùng chứa toàn bộ hoặc một phần giá trị của trường."),
    ("SAI_LOP", "Vùng chữ bị gán sang trường khác."),
    ("CAT_MAT_CHU", "Cắt mất một phần chữ trong vùng."),
    ("DOC_SAI_KY_TU", "Đọc sai ký tự, dấu hoặc khoảng trắng."),
    ("GHEP_SAI_DONG", "Ghép sai thứ tự hoặc ghép nhầm dòng."),
    ("CHON_SAI_TONG_TIEN", "Lấy một số tiền khác với tổng thanh toán trên ảnh."),
    ("SAI_NGAY", "Chọn hoặc đọc sai ngày giao dịch."),
    ("DONUT_SINH_SAI", "Donut sinh sai nội dung khi đối chiếu ảnh."),
    ("KHAC", "Lỗi khác hoặc chưa đủ thông tin để chọn một mã cụ thể."),
)


def suggestion(method, detail, truth_boxes, pred_boxes):
    field, expected, actual = detail["field"], detail["gt"], detail["pred"]
    if method == "B" and expected:
        for box in truth_boxes:
            if box["label"] != field:
                continue
            overlap = [other for other in pred_boxes if iou(box["bbox"], other["bbox"]) >= 0.5]
            if overlap and all(other["label"] != field for other in overlap):
                return "SAI_LOP", "Hộp YOLO trùng vùng GT (IoU ≥ 0,50) mang nhãn khác."
    if not actual:
        if method == "C":
            return "DONUT_SINH_SAI", "Trường có trong GT nhưng Donut để trống."
        if not any(box["label"] == field for box in pred_boxes):
            return "BO_SOT_VUNG", "Trường có trong GT, thiếu giá trị và hộp dự đoán đúng lớp."
        return "KHAC", "Có hộp đúng lớp nhưng chuỗi dự đoán trống."
    if not expected:
        if method == "C":
            return "DONUT_SINH_SAI", "Donut sinh giá trị cho trường trống trong GT."
        return "KHAC", "Có giá trị dự đoán cho trường trống trong GT."
    if field in {"TIMESTAMP", "TOTAL_COST"}:
        normalize = normalize_date if field == "TIMESTAMP" else normalize_amount
        expected_value, predicted_value = normalize(expected), normalize(actual)
        if expected_value is not None and predicted_value is not None and expected_value != predicted_value:
            if field == "TIMESTAMP":
                return "SAI_NGAY", "Ngày nhận được khác ngày trong GT."
            return "CHON_SAI_TONG_TIEN", "Giá trị tiền khác GT. Kiểm tra chọn nhầm dòng hay đọc sai chữ số."
    if Counter(expected.split()) == Counter(actual.split()):
        return "GHEP_SAI_DONG", "Các từ giống nhau, thứ tự khác."
    if method == "C":
        return "DONUT_SINH_SAI", "Chuỗi sinh khác GT. Đối chiếu nội dung trực tiếp trên ảnh."
    if len(actual) >= 3 and (expected.startswith(actual) or expected.endswith(actual)):
        return "CAT_MAT_CHU", "Dự đoán khớp một đầu chuỗi GT. Kiểm tra mép vùng cắt và dòng bị thiếu."
    if detail["distance"] <= max(2, len(expected) / 5):
        return "DOC_SAI_KY_TU", "Hai chuỗi khác nhau ở ít ký tự."
    return "KHAC", "Đối chiếu ảnh, nhãn và dự đoán để chọn nguyên nhân."


def make_workbook(gt, predictions, images_dir):
    errors = []
    for method, pred in sorted(predictions.items()):
        errors.extend((row["image_id"], method, row["field"], row)
                      for row in evaluate(gt, pred)["detail"] if not row["match"])
    errors.sort(key=lambda error: (error[0], error[1], FIELDS.index(error[2])))

    images = {}
    rows, suggestions = [], []
    for key, method, field, detail in errors:
        if key not in images:
            images[key] = thumbnail_jpeg(images_dir / key)
        truth, prediction = gt[key], predictions[method][key]
        rows.append((key, None, method, field, truth["fields"][field], prediction["fields"][field],
                     detail["cer"], None, None))
        code, reason = suggestion(method, detail, truth["boxes"], prediction["boxes"])
        suggestions.append((key, method, field, code, reason))

    book = Workbook()
    book.remove(book.active)
    sheet = make_table(book, "phan_tich_loi",
                       ("image_id", "anh_xem", "phuong_phap", "truong", "gt", "du_doan", "cer", "loai_loi", "ghi_chu"),
                       rows, (38, 72, 15, 17, 45, 45, 11, 30, 36), "H",
                       ",".join(code for code, _ in ERROR_CODES), images, image_header="anh_xem")
    # Chỉ cố định ID khi cuộn ngang để ảnh rộng không che cột nhập liệu.
    sheet.freeze_panes = "B2"
    for row in range(2, sheet.max_row + 1):
        sheet.cell(row, 7).number_format = "0.0000"
    make_table(book, "goi_y", ("image_id", "phuong_phap", "truong", "loai_loi_goi_y", "ly_do"),
               suggestions, (38, 15, 17, 30, 90))
    guide = book.create_sheet("huong_dan")
    guide.column_dimensions["A"].width = 110
    for line in (
        "Đối chiếu ảnh nhúng, nhãn chuẩn (GT) và dự đoán ở thẻ phan_tich_loi.",
        "Chọn một mã lỗi chính ở cột loai_loi rồi ghi rõ chi tiết cần thiết vào ghi_chu.",
        "Thẻ goi_y chứa nhận xét tự động sơ bộ. H1 quyết định mã cuối cùng sau khi xem ảnh.",
        "CER để trống khi GT trống. Ảnh vẫn có dòng lỗi nếu dự đoán thừa trường.",
        *(f"{code} — {description}" for code, description in ERROR_CODES),
    ):
        guide.append((line,))
        guide.cell(guide.max_row, 1).alignment = Alignment(wrap_text=True, vertical="center")
        guide.row_dimensions[guide.max_row].height = 24

    counts = Counter(row[2] for row in rows)
    return book, counts, len(images)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--output", type=Path, help="Đường dẫn mới nếu workbook mặc định đã được H1 mở để duyệt.")
    args = parser.parse_args(argv)
    root = args.drive_root
    output = args.output or root / "sheets/phan_tich_loi.xlsx"
    if output.exists():
        raise FileExistsError(f"CẦN XÁC NHẬN – G3: {output} đã có. Chọn tệp mới bằng --output.")
    truth, predictions = load_test(root)
    book, counts, images = make_workbook(truth, predictions, root / "data/images_pre")
    buffer = BytesIO()
    book.save(buffer)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(buffer.getbuffer())
    print("BAO CAO | Bước 8.3 | Nhãn gt_v1")
    print(f"{output} | {counts.total()} trường sai trên {images} ảnh | "
          + ", ".join(f"{method}={counts[method]}" for method in predictions))
    print("CẦN XÁC NHẬN – G4: Gửi workbook cho H1 điền cột loai_loi và ghi_chu.")


if __name__ == "__main__":
    main()
