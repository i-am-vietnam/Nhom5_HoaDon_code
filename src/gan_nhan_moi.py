"""Tạo phiếu gán nhãn sau khi đã lọc trùng. Không thay đổi quyền chia sẻ."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re
from textwrap import wrap

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl, validate_method
from .moi_filter import review_pairs, waves
from .normalize_business import normalize
from .prepare_data import write_new

STATUS = ("OK", "KHONG_DOC_DUOC", "TRUNG", "CO_THONG_TIN_CA_NHAN")
HEADERS = ["image_id", "link_anh", "cua_hang_tam", "nguoi_gan", *FIELDS, "trang_thai", "ghi_chu",
           "dot", "link_mcocr", "link_mcocr_2", "link_mcocr_3",
           *(f"goi_y_{m}_{f}" for f in FIELDS for m in "ABC")]


def drive_links(service, keys, *, mcocr=False, folders_path=None):
    """Lấy liên kết thật theo thư mục. Không cấp quyền hoặc tạo link công khai."""
    def children(parent, query):
        token = None
        while True:
            page = service.files().list(q=f"'{parent}' in parents and trashed=false and {query}",
                                        fields="nextPageToken,files(id,name,webViewLink)",
                                        pageSize=1000, pageToken=token).execute()
            yield from page.get("files", [])
            token = page.get("nextPageToken")
            if not token:
                break

    parent = "root"
    if folders_path is None:
        folders_path = ("data", "images_pre") if mcocr else ("data", "moi", "images_pre")
    for name in ("Nhom5_HoaDon", *folders_path):
        folders = list(children(parent, f"name='{name}' and mimeType='application/vnd.google-apps.folder'"))
        if len(folders) != 1:
            raise ValueError(f"Cần đúng một thư mục {name}. Kiểm tra tài khoản Drive và chờ đồng bộ.")
        parent = folders[0]["id"]
    links = {}
    for item in children(parent, "mimeType!='application/vnd.google-apps.folder'"):
        key = item["name"]
        if key in keys:
            if key in links:
                raise ValueError(f"Trùng tên trên Drive: {key}")
            links[key] = item["webViewLink"]
    if set(links) != set(keys):
        raise ValueError(f"Drive mới đồng bộ {len(links)}/{len(keys)} liên kết. Chạy lại ô xuất bảng.")
    return links


def examples(train, field):
    # Đưa cả ca có và không có từ khóa vào hướng dẫn.
    values = {}
    for key, row in train.items():
        value = row["fields"][field]
        if not value or value in values:
            continue
        if field == "TOTAL_COST" and normalize(row)["total_cost_vnd"] is None:
            continue
        if field == "TIMESTAMP" and not normalize(row)["date"]:
            continue
        values[value] = key
    selected = []
    if field in ("TIMESTAMP", "TOTAL_COST"):
        patterns = ([r"^Ngày.*\d:\d", r"^Ngày: \d\d-\d\d-\d{4}$", r"^\d\d/\d\d/\d{4} \d\d:\d\d$"]
                    if field == "TIMESTAMP" else [r"^Tổng cộng", r"^\d{1,3}[.,]\d{3}$"])
        for pattern in patterns:
            match = next((v for v in values if re.search(pattern, v)), None)
            if match and match not in selected:
                selected.append(match)
    selected.extend(v for v in values if v not in selected)
    if len(selected) < 5:
        raise ValueError(f"Không đủ ví dụ {field}")
    return [(field, v, values[v]) for v in selected[:5]]


def style(ws, widths, headers):
    ws.sheet_view.showGridLines = False
    for i, width in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = width
    for i, row in enumerate(ws, 1):
        lines = 1
        for cell, width in zip(row, widths):
            if isinstance(cell.value, str):
                cell.data_type = "s"  # Văn bản OCR có thể bắt đầu bằng dấu bằng.
                lines = max(lines, len(wrap(cell.value, int(width*.8))))
            header = i in headers
            editable = ws.title == "gan_nhan" and 5 <= cell.column <= 10
            color = "233B50" if header else "FFF2CC" if editable else "EBF3F8" if i % 2 else "FFFFFF"
            cell.fill = PatternFill("solid", fgColor=color)
            cell.font = Font(name="Helvetica Neue", size=10, bold=header,
                             color="FFFFFF" if header else "125997" if cell.hyperlink else "233B50",
                             underline="single" if cell.hyperlink else None)
            cell.alignment = Alignment(vertical="center", horizontal="center" if header else "left", wrap_text=True)
        ws.row_dimensions[i].height = min(400, 16*lines+4)


def workbook(assignments, links, pred, train, *, local=None, mc=None, mc_links=None):
    local, mc = local or {}, mc or {}
    rounds = waves(assignments)
    wb = Workbook()
    guide = wb.active
    guide.title = "huong_dan"
    guide.append(["Mục", "Cách gán nhãn hóa đơn", "Lưu ý"])
    guide.append(["Bắt đầu", "Lọc theo nguoi_gan và dot (làm đợt 1 trước), mở ảnh và kiểm tra cả bốn ô đã điền từ A. "
                  "Sửa trực tiếp các ô E–H. Đối chiếu gợi ý A/B/C ở bên phải nếu cần.",
                  "Nếu nghi trùng, tìm mã ảnh trong bảng hoặc mở các link_mcocr. So số biên lai, ngày và tiền trước khi chọn TRUNG."])
    guide.append(["Chép nguyên văn", "Giữ dấu tiếng Việt, chữ hoa, chữ thường, dấu câu, khoảng cách và cách viết số. "
                  "Đọc từ trên xuống dưới, cùng hàng từ trái qua phải. Nối các đoạn bằng một dấu cách.",
                  "Xóa gợi ý và để trống nếu trên ảnh không có trường. Không đoán."])
    guide.append(["SELLER", "Chép tên cửa hàng hoặc đơn vị bán trên hóa đơn.", "Không lấy tên khách hàng."])
    guide.append(["ADDRESS", "Chép địa chỉ điểm bán, gồm các dòng tiếp theo của địa chỉ.", "Không lấy địa chỉ khách."])
    guide.append(["TIMESTAMP", "Chép ngày giao dịch và giờ in kèm, giữ cả từ khóa và dấu câu như trên ảnh. "
                  "Nếu chỉ in ngày, chỉ ghi ngày.", "Không thêm chữ Ngày: hoặc giờ khi không có. Không đổi sang ISO."])
    guide.append(["TOTAL_COST", "Chép cả từ khóa tổng thanh toán và số tiền nếu in riêng dòng hoặc cùng dòng. "
                  "Nếu chỉ có số thì chép số.", "Giữ dấu phân cách, ký hiệu tiền. Bỏ qua tiền khách đưa và tiền thừa."])
    guide.append(["Trạng thái", "Chọn OK sau khi kiểm tra. Ảnh không đọc được chọn KHONG_DOC_DUOC. "
                  "Nếu trùng chọn TRUNG và ghi mã ảnh đối chiếu.", "Nếu có dữ liệu cá nhân chọn CO_THONG_TIN_CA_NHAN. "
                  "Không chép thông tin khách hàng vào bảng."])
    guide.append(["Trường", "Ví dụ nguyên văn từ tập huấn luyện MC-OCR", "Mã ảnh nguồn"])
    for field in FIELDS:
        for example in examples(train, field):
            guide.append(example)
    style(guide, [24, 82, 46], {1, 9})
    guide.freeze_panes = "A2"
    ws = wb.create_sheet("gan_nhan")
    ws.append(HEADERS)
    for i, (key, (store, owner)) in enumerate(assignments.items(), 2):
        notes = [f"nghi trùng với {other} — kiểm tra" for other in sorted(local.get(key, ())) if other in assignments]
        refs = mc.get(key, ())
        notes.extend(f"nghi trùng MC-OCR {ref} — kiểm tra" for ref in refs)
        ws.append([key, "Mở ảnh", store, owner, *(pred["A"][key]["fields"][f] for f in FIELDS),
                   None, "\n".join(notes) or None, rounds[key], None, None, None,
                   *(pred[m][key]["fields"][f] for f in FIELDS for m in "ABC")])
        ws.cell(i, 2).hyperlink = links[key]
        for col, ref in enumerate(refs, 12):
            ws.cell(i, col, ref).hyperlink = mc_links[ref]
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "E2"
    dv = DataValidation(type="list", formula1='"'+",".join(STATUS)+'"', allow_blank=True, showErrorMessage=True)
    dv.error = "Chọn một trạng thái trong danh sách."
    ws.add_data_validation(dv)
    dv.add(f"I2:I{ws.max_row}")
    style(ws, [28, 13, 18, 15, 32, 48, 34, 34, 32, 60, 9]+[34]*15, {1})
    return wb


def export(root, links, mc_links=None):
    dest = root / "data/moi"
    assignments = json.loads((dest / "phan_cong.json").read_text(encoding="utf-8"))
    train = load_jsonl(root / "data/gt/gt_train.jsonl")
    pred = {m: load_jsonl(root / f"preds/{m}_moi.jsonl") for m in "ABC"}
    for m, rows in pred.items():
        validate_method(rows, m)
        if set(rows) != set(assignments):
            raise ValueError(f"Danh sách ảnh {m} khác bảng phân công.")
    target = root / "sheets/gan_nhan_moi.xlsx"
    if target.exists():
        raise FileExistsError(f"CẦN XÁC NHẬN – G3. Đã có {target}")
    buf = BytesIO()
    local, mc = review_pairs(dest)
    workbook(assignments, links, pred, train, local=local, mc=mc, mc_links=mc_links).save(buf)
    check = load_workbook(BytesIO(buf.getvalue()))
    sheet = check["gan_nhan"]
    if sheet.max_row != len(assignments)+1 or check["huong_dan"].max_row != 29:
        raise ValueError("Thiếu dòng trong bảng.")
    for i, key in enumerate(assignments, 2):
        for col, ref in enumerate(mc.get(key, ()), 12):
            if sheet.cell(i, col).hyperlink.target != mc_links[ref]:
                raise ValueError(f"Lỗi liên kết MC-OCR dòng {i}")
        if sheet.cell(i, 2).hyperlink.target != links[key] or sheet.cell(i, 9).value is not None:
            raise ValueError(f"Lỗi liên kết hoặc trạng thái dòng {i}")
    write_new(target, buf.getvalue())
    report = (dest / "bao_cao.json").read_bytes()
    write_new(root / "logs/gan_nhan_moi.json", report)
    print("BAO CAO", report.decode(), target, "CẦN XÁC NHẬN – G4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--links", type=Path, required=True, help="JSON ánh xạ image_id sang liên kết Drive")
    args = parser.parse_args()
    links = json.loads(args.links.read_text(encoding="utf-8"))
    export(args.root, links, links)


if __name__ == "__main__":
    main()
