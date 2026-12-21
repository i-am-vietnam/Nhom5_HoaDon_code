"""Xuất phiếu kiểm bằng mắt từ đúng phiên bản đã chốt, không dùng dự đoán."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .build_gt_moi import ACCEPT, json_bytes, source_gt, verify
from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl
from .gan_nhan_moi import style
from .moi_filter import PEOPLE
from .prepare_data import write_new
from .text_utils import clean

TESTS = ("test_seen", "test_unseen")
FORM = "sheets/kiem_tra_nhan_test_moi.xlsx"
PLAN = "logs/phan_cong_kiem_tra_test_moi.json"
COLUMNS = ["image_id", "link_anh", "tap", "nguoi_kiem",
           *(f"{part}_{field}" for field in FIELDS for part in ("nhan_ai", "ket_luan", "gia_tri_dung", "ghi_chu"))]


def distribute(owners):
    """Chia đều nhất trong giới hạn mỗi người chỉ nhận ảnh mình không gán."""
    counts = Counter(owners.values())
    if set(counts)-set(PEOPLE):
        raise ValueError("Người gán không nằm trong danh sách nhóm.")
    quota = dict.fromkeys(PEOPLE, 0)
    assigned = {}
    for key in sorted(owners):
        person = min((p for p in PEOPLE if quota[p] < len(owners)-counts[p]), key=quota.get)
        assigned[key] = person
        quota[person] += 1
    # Đổi chỗ để xóa mọi xung đột mà không làm thay đổi số ảnh mỗi người.
    for key, owner in owners.items():
        if assigned[key] == owner:
            other = next(k for k in assigned if owners[k] != owner and assigned[k] != owner)
            assigned[key], assigned[other] = assigned[other], owner
    return assigned


def preliminary(root):
    if json.loads((root/"logs/gt_moi.json").read_bytes())["trial"]:
        raise ValueError("Không dùng dữ liệu thử để kiểm nhãn test.")
    groups = {}
    for split in TESTS:
        verify(root, split)
        groups[split] = load_jsonl(root / source_gt(split))
        ids = (root / f"data/moi/splits/{split}.txt").read_text(encoding="utf8").splitlines()
        if not ids or list(groups[split]) != ids:
            raise ValueError(f"Danh sách ảnh khác nhãn sơ bộ {split}.")
    if groups[TESTS[0]].keys() & groups[TESTS[1]].keys():
        raise ValueError("Hai tập test trùng ảnh.")
    return groups


def make_plan(data, groups):
    sheet = load_workbook(BytesIO(data), data_only=True)["gan_nhan"]
    header = [c.value for c in sheet[1]]
    parts = {key: split for split, rows in groups.items() for key in rows}
    owners, links = {}, {}
    for cells in sheet.iter_rows(min_row=2):
        row = dict(zip(header, cells))
        key = row["image_id"].value
        if key not in parts or clean(row["trang_thai"].value) not in ACCEPT:
            continue
        owners[key] = clean(row["nguoi_gan"].value)
        link = row["link_anh"].hyperlink
        url = link.target if link else row["link_anh"].value
        if not isinstance(url, str) or not url.startswith("https://drive.google.com/"):
            raise ValueError(f"Thiếu liên kết Drive của {key}")
        links[key] = url
    if owners.keys() != parts.keys():
        raise ValueError("Thiếu mã ảnh trong phiếu nguồn.")
    reviewers = distribute(owners)
    return {k: dict(tap=parts[k], nguoi_gan=owners[k], nguoi_kiem=reviewers[k], link=links[k]) for k in parts}


def workbook(plan, groups):
    wb = Workbook()
    guide = wb.active
    guide.title = "huong_dan"
    for row in [
        ("Kiểm bằng mắt", "KHÔNG dùng AI, OCR hoặc gợi ý mô hình để kiểm hay sửa nhãn."),
        ("Phân công", "Lọc nguoi_kiem theo tên mình. Mở từng ảnh bằng link_anh. Không đổi mã ảnh, tập, người kiểm hay nhãn sơ bộ."),
        ("Mỗi ảnh", "Kiểm đủ cả bốn trường, kể cả trường trống. Đối chiếu từng ký tự với chữ in trên ảnh."),
        ("DUNG", "Chọn khi nhãn khớp ảnh hoặc cả ảnh và nhãn đều thiếu trường. Để trống gia_tri_dung."),
        ("SAI", "Chép đầy đủ giá trị đúng vào gia_tri_dung. Nếu trên ảnh không có trường, nhập TRONG. Không bỏ trống ô sửa khi chọn SAI."),
        ("Cách chép", "Giữ chữ hoa, dấu tiếng Việt, dấu câu, từ khóa, giờ và định dạng tiền. Nối các dòng từ trên xuống dưới, trái sang phải bằng một dấu cách."),
        ("Chưa rõ", "Ghi lý do ở ghi_chu và hỏi nhóm. Để trống kết luận cho đến khi xác minh được. Không chép thông tin khách hàng vào ghi chú."),
        ("Hoàn tất", "Giữ nguyên tên trang và tiêu đề cột. Lưu lại cùng tệp Excel trên Drive để tổng hợp kết quả."),
    ]:
        guide.append(row)
    style(guide, [24, 92], {1})
    ws = wb.create_sheet("kiem_tra")
    ws.append(COLUMNS)
    ws.freeze_panes = "E2"
    for key, meta in sorted(plan.items(), key=lambda pair: (pair[1]["nguoi_kiem"], pair[1]["tap"], pair[0])):
        fields = groups[meta["tap"]][key]["fields"]
        ws.append([key, "Mở ảnh", meta["tap"], meta["nguoi_kiem"],
                   *(v for f in FIELDS for v in (fields[f], None, None, None))])
        ws.cell(ws.max_row, 2).hyperlink = meta["link"]
    ws.auto_filter.ref = ws.dimensions
    style(ws, [30, 14, 18, 16]+[40, 24, 40, 26]*4, {1})
    dv = DataValidation(type="list", formula1='"DUNG,SAI"', allow_blank=True, showErrorMessage=True)
    dv.error = "Chọn DUNG hoặc SAI."
    ws.add_data_validation(dv)
    for col in (6, 10, 14, 18):
        dv.add(f"{ws.cell(2, col).coordinate}:{ws.cell(ws.max_row, col).coordinate}")
        for i in range(2, ws.max_row+1):
            for j in (col, col+1, col+2):
                cell = ws.cell(i, j)
                cell.number_format = "@"
                cell.fill = PatternFill("solid", fgColor="FFF2CC")
            ws.cell(i, col-1).number_format = "@"
    return wb


def export(root, data):
    source = (root/"logs/gt_moi.json").read_bytes()
    log = json.loads(source)
    if log["trial"] or log["sheet_sha256"] != sha256(data).hexdigest():
        raise ValueError("Cần đúng phiếu tại thời điểm chốt.")
    groups = preliminary(root)
    plan = make_plan(data, groups)
    receipt = json_bytes(dict(source=sha256(source).hexdigest(), rows=plan))
    path = root/FORM
    if path.exists():
        if not (root/PLAN).exists() or (root/PLAN).read_bytes() != receipt:
            raise FileExistsError("G3: Phiếu kiểm đã tồn tại và không khớp phân công.")
        print("Giữ nguyên phiếu đang kiểm", path)
        return
    buf = BytesIO()
    workbook(plan, groups).save(buf)
    check = load_workbook(BytesIO(buf.getvalue()))["kiem_tra"]
    if check.max_row != len(plan)+1 or not check.data_validations.count:
        raise ValueError("Phiếu kiểm chưa đủ dòng hoặc thiếu danh sách chọn.")
    write_new(root/PLAN, receipt)
    write_new(path, buf.getvalue())
    print("CẦN XÁC NHẬN – G4", path, len(plan), "ảnh", dict(Counter(r["nguoi_kiem"] for r in plan.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--xlsx", type=Path, required=True, help="Phiếu gán nhãn đúng bản chốt")
    args = parser.parse_args()
    export(args.root, args.xlsx.read_bytes())


if __name__ == "__main__":
    main()
