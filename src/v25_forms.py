"""Phiếu G3 đã duyệt. Tái lập phân công từ bản nháp, không sửa bản nháp."""
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
import re

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation

from .build_gt_moi import VN, fetch_sheet
from .config import DRIVE_FOLDER_ID
from .drive_project import children, FOLDER
from .gt_v2_rules import normalize
from .v25_review import PEOPLE, HEAD

FILES = {k: f"kiem_tra_v25_{k}_G3.xlsx" for k in HEAD}
CUTOFF = datetime(2026, 12, 24, 14, tzinfo=VN)
STATUS = ("NHAN_DUNG", "SUA", "KHONG_DOC_DUOC")
PRIORITY = {"TIMESTAMP": 1, "TOTAL_COST": 1, "SELLER": 2, "ADDRESS": 3}


def distribute(plan, suspects, raw):
    bad = {r["image_id"] for r in suspects}
    errors = {k for k, r in raw.items() if r["error"]}
    skip = bad | errors
    if not skip <= raw.keys():
        raise ValueError("Ảnh loại ngoài tập ứng viên")
    result = dict(auto=sorted(set(plan["auto"])-skip), thay=[], mc=[])
    shops = defaultdict(list)
    for row in plan["thay"]:
        if row[0] not in skip:
            shops[row[2]].append(row)
    loads = Counter()
    for rows in sorted(shops.values(), key=len, reverse=True):
        owner = min(PEOPLE, key=lambda p: loads[p])
        loads[owner] += len(rows)
        result["thay"].extend([*r[:3], owner, *r[4:]] for r in rows)
    # Gán cặp kiểm chéo cho hai người kế tiếp nhau. Giữ đúng mẫu G3.
    cross = {(r[0], r[2]) for r in plan["mc"] if r[7] == "CHEO"}
    tasks = defaultdict(list)
    primary = [r for r in plan["mc"] if r[7] == "CHINH"]
    case = lambda r: (r[0], r[2]) in cross
    for i, r in enumerate(sorted(primary, key=lambda r: (not case(r), PRIORITY[r[2]]))):
        for j, role in enumerate(("CHINH", "CHEO") if case(r) else ("CHINH",)):
            person = PEOPLE[(i+j) % len(PEOPLE)]
            tasks[person, PRIORITY[r[2]], role].append([*r[:6], person, role])
    for person in PEOPLE:
        for level in (1, 2, 3):
            queue = tasks[person, level, "CHINH"]
            checks = tasks[person, level, "CHEO"]
            n = len(queue)+len(checks)
            for j, row in enumerate(checks):
                queue.insert(int((j+.5)*n/len(checks)), row)
            result["mc"].extend(queue)
    result["thay"].sort(key=lambda r: PEOPLE.index(r[3]))
    return result, skip


def assigned(plan, kind, person):
    return [r for r in plan[kind] if r[3 if kind == "thay" else 6] == person]


def form(plan, kind, links):
    book = Workbook()
    guide = book.active
    guide.title = "HUONG_DAN"
    guide.column_dimensions["A"].width = 120
    notes = ["Nhóm 5   •   Hạn 14:00 ngày 24/12/2026 (giờ Việt Nam)",
             "Mở trang mang tên mình, bấm Mở ảnh và tự đọc hóa đơn, không dùng ChatGPT/AI.",
             "Làm ảnh thầy và ngày, tiền MC trước. Tiếp theo là SELLER rồi ADDRESS. Kiểm chéo độc lập.",
             "Chọn NHAN_DUNG nếu cả hai chuỗi C24 đúng. Chọn SUA và điền lại cả ngày và tiền nếu sai."
             if kind == "thay" else
             "Đối chiếu nhãn train với ảnh. Chọn NHAN_DUNG hoặc SUA và điền giá trị đúng. Giữ kín cột E.",
             "Ngày theo dd/mm/yyyy (ví dụ 09/08/2022). Tiền ghi số nguyên VND (ví dụ 125000), không dấu chấm.",
             "Chỉ điền ô vàng. Không đọc rõ thì chọn KHONG_DOC_DUOC. Giữ nguyên các dòng và tên trang.",
             "Dòng trống hoặc không đọc được sẽ bị loại khỏi phần học tương ứng. Lưu trực tiếp trên tệp này."]
    for i, note in enumerate(notes, 1):
        cell = guide.cell(i, 1, note)
        cell.font = Font(name="Calibri", size=14 if i == 1 else 11, bold=i == 1,
                         color="FFFFFF" if i == 1 else "16334B")
        cell.fill = PatternFill("solid", fgColor="16334B" if i == 1 else "EDF4F7")
        cell.alignment = Alignment(wrap_text=True, vertical="center", indent=1)
        guide.row_dimensions[i].height = 38
    for person in PEOPLE:
        ws = book.create_sheet(person)
        rows = assigned(plan, kind, person)
        headers = HEAD[kind][:8]+["Trạng thái"]+(
            ["Ngày sửa", "Tiền sửa (VND)"] if kind == "thay" else ["Giá trị sửa"])
        ws.append(headers)
        widths = [24, 14, 22, 16, 29, 27, 28, 20, 23, 18, 19] if kind == "thay" else [
            30, 14, 18, 48, 32, 26, 16, 13, 23, 45]
        for c, w in zip(ws[1], widths):
            ws.column_dimensions[c.column_letter].width = w
            c.font = Font(name="Calibri", bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="16334B")
            c.alignment = Alignment(vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 34
        ws.freeze_panes = "C2"
        ws.column_dimensions["E"].hidden = kind == "mc"
        ws.sheet_view.zoomScale = 80
        ws.sheet_view.showGridLines = False
        status = DataValidation(type="list", formula1='"'+','.join(STATUS)+'"')
        date = DataValidation(type="date", operator="between", formula1="DATE(1900,1,1)", formula2="DATE(9999,12,31)")
        money = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0")
        for rule, message in ((status, "Chọn trạng thái trong danh sách."), (date, "Nhập ngày dd/mm/yyyy."),
                              (money, "Nhập số nguyên VND không có dấu phân cách.")):
            rule.allow_blank = True
            rule.showErrorMessage = True
            rule.error = message
            rule.errorStyle = "stop"
            ws.add_data_validation(rule)
        status.add(f"I2:I{len(rows)+1}")
        for i, row in enumerate(rows, 2):
            ws.append(row)
            ws.row_dimensions[i].height = max(52, 17*(1+max(len(str(v))//(w-3) for v,w in zip(row,widths))))
            ws[f"B{i}"].hyperlink = links[row[0]]
            for c in ws[i]:
                if c.value is not None:
                    c.data_type = "s"
                c.alignment = Alignment(vertical="center", wrap_text=True)
                c.fill = PatternFill("solid", fgColor="FFF2CC" if c.column >= 9 else
                                     "DAF1EF" if c.column == 8 and row[7] == "CHEO" else
                                     "EFF5F8" if i % 2 == 0 else "FFFFFF")
                c.font = Font(name="Calibri", size=10, underline="single" if c.column == 2 else None,
                              color="065DB4" if c.column == 2 or c.column >= 9 else "16334B")
            for col, field in zip("JK", ("TIMESTAMP", "TOTAL_COST") if kind == "thay" else (row[2],)):
                c = ws[f"{col}{i}"]
                c.number_format = "@"
                if field in ("TIMESTAMP", "TOTAL_COST"):
                    is_date = field == "TIMESTAMP"
                    c.number_format = "dd/mm/yyyy" if is_date else "0"
                    (date if is_date else money).add(c)
        ws.auto_filter.ref = ws.dimensions
    out = BytesIO()
    book.save(out)
    return out.getvalue()


def corrected(field, value):
    if field == "TIMESTAMP":
        if isinstance(value, datetime):
            return value.strftime("%d/%m/%Y")
        if re.fullmatch(r"[0-9]{2}/[0-9]{2}/[0-9]{4}", str(value)):
            return datetime.strptime(value, "%d/%m/%Y").strftime("%d/%m/%Y")
    elif field == "TOTAL_COST":
        if re.fullmatch(r"[0-9]+", str(value)):
            return str(int(value))
    elif isinstance(value, str) and value.strip():
        return normalize(value.strip())
    raise ValueError(f"Giá trị sửa {field} sai định dạng")


def responses(plan, kind, content):
    book = load_workbook(BytesIO(content))
    for person in PEOPLE:
        ws = book[person]
        expected = {tuple(r) for r in assigned(plan, kind, person)}
        if list(next(ws.values))[:8] != HEAD[kind][:8]:
            raise ValueError(f"Sai tiêu đề {kind} {person}")
        for i, cells in enumerate(ws.iter_rows(min_row=2), 2):
            values = [c.value for c in cells]
            if not any(v is not None for v in values):
                continue
            row = tuple(values[:8])
            status = values[8]
            if (row not in expected or status not in (*STATUS, None, "")
                    or any(c.data_type == "f" for c in cells)):
                raise ValueError(f"Sai dòng {kind} {person} {i}")
            expected.remove(row)
            fields = ("TIMESTAMP", "TOTAL_COST") if kind == "thay" else (row[2],)
            result = None
            if status == "NHAN_DUNG":
                result = row[4:6] if kind == "thay" else (row[3],)
                if kind == "thay" and not all(result):
                    status, result = None, None
            elif status == "SUA":
                inputs = values[9:9+len(fields)]
                if len(inputs) != len(fields) or any(v is None or not str(v).strip() for v in inputs):
                    status = None
                else:
                    try:
                        result = tuple(corrected(f, v) for f, v in zip(fields, inputs))
                    except ValueError as error:
                        raise ValueError(f"{kind} {person} dòng {i} sai định dạng") from error
            yield person, row, status, result
        if expected:
            raise ValueError(f"Thiếu dòng {kind} của {person}")


def reconcile(plan, books):
    stats = {p: dict(da_lam=0, chua_lam=0, khong_doc_duoc=0) for p in PEOPLE}
    answers = defaultdict(list)
    teachers = {}
    for kind in FILES:
        for person, row, status, result in responses(plan, kind, books[kind]):
            stats[person]["da_lam" if status else "chua_lam"] += 1
            stats[person]["khong_doc_duoc"] += int(status == "KHONG_DOC_DUOC")
            if kind == "mc":
                answers[row[0], row[2]].append(result)
            elif result is not None:
                teachers[row[0]] = result
    edits, masks = {}, defaultdict(list)
    cross = paired = agree = 0
    for (k, field), values in answers.items():
        complete = None not in values
        same = complete and len(set(values)) == 1
        if len(values) == 2:
            cross += 1
            paired += int(complete)
            agree += int(same)
        if same:
            edits[k, field] = values[0][0]
        else:
            masks[k].append(field)
    report = dict(theo_nguoi=stats, kiem_cheo=cross, du_hai_nhan=paired, dong_y=agree,
                  bat_dong=paired-agree, dong_thuan=agree/paired if paired else None,
                  mc_che=sum(map(len, masks.values())),
                  thay_loai_them=len(plan["thay"])-len(teachers))
    return teachers, edits, masks, report


def snapshot(service):
    if datetime.now(VN) < CUTOFF:
        raise ValueError("Chưa đến 14:00 ngày 24/12/2026 giờ Việt Nam")
    api = service.files()
    def unique(parent, query):
        items = list(children(api, parent, query, "id"))
        if len(items) != 1:
            raise ValueError(f"Không xác định được đúng một mục {query}")
        return items[0]["id"]
    folder = unique(DRIVE_FOLDER_ID, f"name='sheets' and mimeType='{FOLDER}'")
    books, revisions = {}, {}
    for kind, name in FILES.items():
        file_id = unique(folder, f"name='{name}'")
        books[kind], revisions[kind] = fetch_sheet(service, CUTOFF, file_id=file_id)
    return books, revisions


def internal_matches(hashes, suspects):
    """Đếm ảnh, không đếm số cặp. Không thay đổi danh sách loại đã duyệt."""
    seen, near = [], set()
    pairs = 0
    for name, codes in hashes:
        for other, previous in seen:
            if any((a ^ b).bit_count() <= 6 for a, b in zip(codes, previous)):
                pairs += 1
                near.update((name, other))
        seen.append((name, codes))
    return dict(cap=pairs, anh=len(near), trong_212=len(near & suspects))
