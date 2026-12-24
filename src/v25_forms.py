"""Phiếu G3 đã duyệt. Tái lập phân công từ bản nháp, không sửa bản nháp."""
from collections import Counter, defaultdict
from datetime import date, datetime
from io import BytesIO
import re

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation

from .build_gt_moi import VN
from .config import DRIVE_FOLDER_ID
from .drive_project import children, FOLDER
from .gt_v2_rules import normalize
from .thay_data import parsed_record, parse_thay_timestamp
from .v25_review import PEOPLE, HEAD

FILES = {k: f"kiem_tra_v25_{k}_G3.xlsx" for k in HEAD}
STATUS = ("NHAN_DUNG", "SUA", "KHONG_DOC_DUOC")
PRIORITY = {"TIMESTAMP": 1, "TOTAL_COST": 1, "SELLER": 2, "ADDRESS": 3}
HEADERS = {kind: HEAD[kind][:8]+["Trạng thái"]+(
    ["Ngày sửa", "Tiền sửa (VND)"] if kind == "thay" else ["Giá trị sửa"]) for kind in FILES}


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
             "Chọn NHAN_DUNG nếu nhãn đúng hoặc BO_TRONG thực sự vắng. Chọn SUA để chép nguyên văn vào J.",
             "Ngày theo dd/mm/yyyy (ví dụ 09/08/2022). Tiền ghi số nguyên VND (ví dụ 125000), không dấu chấm."
             if kind == "thay" else
             "Cột J là văn bản. Giữ từ khóa, dấu phân cách, giờ và ký hiệu tiền như trên ảnh. Giữ kín cột E.",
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
        ws.append(HEADERS[kind])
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
        money = DataValidation(type="whole", operator="greaterThanOrEqual", formula1="0")
        for rule, message in ((status, "Chọn trạng thái trong danh sách."),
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
            ws[f"J{i}"].number_format = "@"
            if kind == "thay":
                ws[f"K{i}"].number_format = "0"
                money.add(ws[f"K{i}"])
        ws.auto_filter.ref = ws.dimensions
    out = BytesIO()
    book.save(out)
    return out.getvalue()


def text(value):
    return "" if value is None else str(value).strip()


def corrected(field, value):
    """Trả None nếu không xác định được giá trị sửa của phiếu thầy."""
    try:
        if field == "TIMESTAMP":
            if isinstance(value, datetime):
                return value.date().isoformat()
            if isinstance(value, date):
                return value.isoformat()
            stamp = re.sub(r"\s*([/-])\s*", r"\1", text(value))
            if re.fullmatch(r"[0-9]{1,2}([/-])[0-9]{1,2}\1[0-9]{4}", stamp):
                return datetime.strptime(stamp.replace("-", "/"), "%d/%m/%Y").date().isoformat()
            if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", stamp):
                return date.fromisoformat(stamp).isoformat()
        elif field == "TOTAL_COST":
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            amount = re.sub(r"\s*([.,])\s*", r"\1", text(value))
            if re.fullmatch(r"[0-9]+|[0-9]{1,3}([.,])[0-9]{3}(?:\1[0-9]{3})*", amount):
                return int(re.sub(r"[.,]", "", amount))
    except ValueError:
        return None
    return None


def answer(kind, person, row, cells, audit):
    status = text(cells[8].value)
    j = cells[9]
    if kind == "mc" and j.value is not None and (not isinstance(j.value, str) or j.data_type in ("f", "e")):
        audit["mc_sai_kieu"].append(dict(nguoi=person, o=j.coordinate, image_id=row[0], truong=row[2],
                                         kieu=j.data_type if j.data_type in ("f", "e") else type(j.value).__name__))
        return "KHONG_DOC_DUOC", None
    if status == "NHAN_DUNG":
        if kind == "mc":
            return status, (None if row[5] == "BO_TRONG" else normalize(text(row[3])),)
        return status, row[4:6]
    if status != "SUA":
        if status and status not in STATUS:
            audit["canh_bao"].append(f"{kind} {person} I{j.row} sai trạng thái")
        return ("KHONG_DOC_DUOC" if status else None), None
    if kind == "mc":
        return (status, (normalize(text(j.value)),)) if text(j.value) else (None, None)

    result = []
    invalid = False
    for field, cell in zip(("TIMESTAMP", "TOTAL_COST"), cells[9:11]):
        value = corrected(field, cell.value)
        if value is None and text(cell.value):
            invalid = True
            audit["thay_sai_kieu"].append(dict(nguoi=person, o=cell.coordinate, image_id=row[0],
                                                gia_tri=str(cell.value)))
        result.append(value)
    if invalid:
        return "KHONG_DOC_DUOC", None
    return (None, None) if None in result else (status, tuple(result))


def responses(plan, kind, content, audit):
    book = load_workbook(BytesIO(content))
    columns = (0,) if kind == "thay" else (0, 2, 7)
    owner = 3 if kind == "thay" else 6
    warnings = audit["canh_bao"]

    def key(row):
        return tuple(text(row[i]) for i in columns)

    expected = {key(r): tuple(r) for r in plan[kind]}
    found = {}
    for person in PEOPLE:
        if person not in book.sheetnames:
            raise ValueError(f"Thiếu trang {kind} {person}")
        ws = book[person]
        headers = HEADERS[kind]
        if [text(c.value) for c in ws[1][:len(headers)]] != headers:
            raise ValueError(f"Sai tiêu đề {kind} {person}")
        for cells in ws.iter_rows(min_row=2, max_col=len(headers)):
            values = [c.value for c in cells]
            if not any(text(v) for v in values):
                continue
            k = key(values)
            where = f"{kind} {person} dòng {cells[0].row}"
            if k not in expected:
                raise ValueError(f"{where} có khóa ngoài kế hoạch {k}")
            row = expected[k]
            changed = [c.coordinate for c, v in zip(cells, row) if text(c.value) != text(v)]
            if changed or row[owner] != person:
                warnings.append(f"{where} lệch bản gốc {', '.join(changed)} (phân công {row[owner]})")
            if k in found:
                warnings.append(f"{where} trùng khóa {k}, bỏ kết quả của khóa này")
                found[k] = ("KHONG_DOC_DUOC", None)
            else:
                found[k] = answer(kind, person, row, cells, audit)
    for k, row in expected.items():
        if k not in found:
            warnings.append(f"{kind} {row[owner]} thiếu dòng {k}, tính chưa làm")
        # Dùng dữ liệu nền và phân công gốc kể cả khi cột hiển thị đã thay đổi.
        yield row[owner], row, *found.get(k, (None, None))


def reconcile(plan, books):
    stats = {p: dict(da_lam=0, chua_lam=0, khong_doc_duoc=0) for p in PEOPLE}
    answers = defaultdict(list)
    teachers = {}
    audit = dict(thay_sua={}, mc_sai_kieu=[], thay_sai_kieu=[], canh_bao=[])
    counts = dict.fromkeys(("NHAN_DUNG", "SUA", "SUA_TRUNG_NGAY_TIEN",
                            "KHONG_DOC_DUOC", "CHUA_LAM"), 0)
    quality = {f: dict(so_sanh=0, sai=0) for f in ("TIMESTAMP", "TOTAL_COST")}
    for kind in FILES:
        for person, row, status, result in responses(plan, kind, books[kind], audit):
            stats[person]["da_lam" if status else "chua_lam"] += 1
            stats[person]["khong_doc_duoc"] += int(status == "KHONG_DOC_DUOC")
            if kind == "mc":
                answers[row[0], row[2]].append(result)
                continue
            if result is None:
                counts[status or "CHUA_LAM"] += 1
                continue
            k = row[0]
            parsed = parsed_record(dict(image_id=k, fields=dict(TIMESTAMP=row[4], TOTAL_COST=row[5])))
            c24 = (parsed["date"], parsed["total_cost_vnd"])
            label = (parse_thay_timestamp(row[6])[0], corrected("TOTAL_COST", row[7]))
            verified = result if status == "SUA" else c24
            for field, ref, value in zip(quality, label, verified):
                if ref is not None and value is not None:
                    quality[field]["so_sanh"] += 1
                    quality[field]["sai"] += int(ref != value)
            if status == "SUA":
                audit["thay_sua"][k] = dict(date=result[0], total_cost_vnd=result[1])
                if c24 == result:
                    counts["SUA_TRUNG_NGAY_TIEN"] += 1
            counts[status] += 1
            if status == "NHAN_DUNG":
                teachers[k] = ["SELLER", "ADDRESS"]
    for q in quality.values():
        q["ty_le_sai"] = q["sai"]/q["so_sanh"] if q["so_sanh"] else None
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
    report = dict(theo_nguoi=stats, thay=counts, nhan_thay_tren_phieu=quality,
                  pham_vi_nhan_thay="Tỷ lệ trên ảnh CAN_SUA có nhãn thầy và giá trị đối chiếu đọc được, không đại diện toàn bộ dữ liệu thầy.",
                  mc_sai_kieu=len(audit["mc_sai_kieu"]), thay_sai_kieu=len(audit["thay_sai_kieu"]),
                  canh_bao=len(audit["canh_bao"]),
                  kiem_cheo=cross, du_hai_nhan=paired, dong_y=agree,
                  bat_dong=paired-agree, dong_thuan=agree/paired if paired else None,
                  mc_che=sum(map(len, masks.values())),
                  thay_loai_them=len(plan["thay"])-len(teachers))
    return teachers, edits, masks, report, audit


def snapshot(service):
    api = service.files()
    def unique(parent, query):
        items = list(children(api, parent, query, "id"))
        if len(items) != 1:
            raise ValueError(f"Không xác định được đúng một mục {query}")
        return items[0]["id"]
    folder = unique(DRIVE_FOLDER_ID, f"name='sheets' and mimeType='{FOLDER}'")
    books, revisions, ids = {}, {}, {}
    for kind, name in FILES.items():
        file_id = unique(folder, f"name='{name}'")
        ids[kind] = file_id
        info = api.get(fileId=file_id, fields="headRevisionId,modifiedTime").execute()
        revisions[kind] = {"revisionId": info["headRevisionId"], "modifiedTime": info["modifiedTime"]}
        books[kind] = api.get_media(fileId=file_id).execute()
    for kind, file_id in ids.items():
        info = api.get(fileId=file_id, fields="headRevisionId,modifiedTime").execute()
        if (info["headRevisionId"] != revisions[kind]["revisionId"]
                or info["modifiedTime"] != revisions[kind]["modifiedTime"]):
            raise RuntimeError(f"Phiếu {kind} thay đổi trong lúc đọc. Chạy lại ô đọc phiếu.")
    return books, revisions, datetime.now(VN)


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
