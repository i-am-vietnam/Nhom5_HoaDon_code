"""Phiếu G3 v2.5. Dự kiến người kiểm, không chia sẻ hay thay quyền Drive."""
from collections import Counter, defaultdict
from io import BytesIO
import json
from math import ceil
import random

from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from .build_gt_moi import json_bytes
from .config import FIELDS, SEED
from .evaluate import clean, load_jsonl, paired_images, validate_method
from .export_gt_v2 import PEOPLE
from .gan_nhan_moi import drive_links, style
from .gt_v2_rules import normalize as convention
from .moi_filter import store_name
from .normalize_business import csv_content
from .phan_loai_loi_khop import classify, GROUPS
from .test_v21 import digest, publish
from .thay_data import parsed_record
from .v25_data import BASE, REPORT, group_data

SHEETS = {k: f"sheets/kiem_tra_v25_{k}.xlsx" for k in ("thay", "mc")}
HEAD = {
    "thay": ["image_id", "link_anh", "cua_hang", "nguoi_kiem", "TIMESTAMP_C24", "TOTAL_COST_C24",
             "timestamp_thay", "total_cost_thay", "trang_thai", "TIMESTAMP_dung", "TOTAL_COST_dung"],
    "mc": ["image_id", "link_anh", "truong", "nhan_train", "C24", "nhom", "nguoi_kiem",
           "vai_tro", "trang_thai", "chuoi_dung"],
}
PLAN = BASE/"plan.json"


def verified(label, pred):
    p = parsed_record(pred)
    return (not pred["error"] and label["date"] is not None and label["date"] == p["date"]
            and label["total_cost_vnd"] is not None and label["total_cost_vnd"] == p["total_cost_vnd"]
            and (label["time"] is None or p["time"] == label["time"]))


def drafts(candidates, pred, mc, predicted):
    paired_images(candidates, pred)
    paired_images(mc, predicted)
    for rows in (pred, predicted):
        validate_method(rows, "C24")
    auto, shops = [], defaultdict(list)
    for k, label in candidates.items():
        if verified(label, pred[k]):
            auto.append(k)
        else:
            shops[store_name(label["seller"]) or "(trống)"].append(k)
    teacher, loads = [], Counter()
    for shop in sorted(shops, key=lambda s: (-len(shops[s]), s)):
        owner = min(PEOPLE, key=lambda p: loads[p])
        for k in sorted(shops[shop]):
            raw, ref = pred[k]["fields"], candidates[k]["raw"]
            teacher.append([k, "Mở ảnh", shop, owner, raw["TIMESTAMP"], raw["TOTAL_COST"],
                            ref["TIMESTAMP"], ref["TOTAL_COST"]])
            loads[owner] += 1
    differences = []
    for k in sorted(mc):
        for f in FIELDS:
            a, b = (clean(convention(r[k]["fields"][f])) for r in (mc, predicted))
            if a != b:
                group = classify(a, b) if a is not None else "BO_TRONG"
                differences.append(dict(image_id=k, field=f, gt=a, pred=b, group=group))
    selected = [r for r in differences if r["group"] in GROUPS[-3:]]
    rng = random.Random(SEED)
    rng.shuffle(selected)
    cross = set(rng.sample(range(len(selected)), round(.2*len(selected))))
    reviews, assigned = [], Counter()
    for i, r in enumerate(selected):
        owner = PEOPLE[i % 4]
        row = [r["image_id"], "Mở ảnh", r["field"], r["gt"], r["pred"], r["group"]]
        reviews.append([*row, owner, "CHINH"])
        if i in cross:
            other = min((p for p in PEOPLE if p != owner), key=lambda p: assigned[p])
            assigned[other] += 1
            reviews.append([*row, other, "CHEO"])
    rng.shuffle(reviews)
    plan = dict(thay=teacher, mc=reviews, auto=auto)
    return plan, differences


def workbook(kind, rows, links):
    book = Workbook()
    ws = book.active
    ws.title = kind
    ws.append(HEAD[kind])
    for i, row in enumerate(rows, 2):
        ws.append(row+[None]*(len(HEAD[kind])-len(row)))
        ws[f"B{i}"].hyperlink = links[row[0]]
    widths = [28, 13, 29, 16, 36, 32, 32, 22, 19, 42, 42] if kind == "thay" else [
        31, 13, 19, 47, 38, 28, 16, 15, 20, 48]
    style(ws, widths, {1})
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    if kind == "mc":
        ws.column_dimensions["E"].hidden = True
    codes = "DUNG,SUA,BO" if kind == "thay" else "NHAN_DUNG,SUA"
    rule = DataValidation(type="list", formula1=f'"{codes}"', showErrorMessage=True)
    ws.add_data_validation(rule)
    rule.add(f"I2:I{max(2, ws.max_row)}")
    for cells in ws.iter_rows(min_row=2, min_col=9):
        for c in cells:
            c.fill = PatternFill("solid", fgColor="FFF2CC")
            c.number_format = "@"
    guide = book.create_sheet("Huong_dan")
    notes = ["Mở ảnh và đọc trực tiếp, không dùng AI. Lọc theo tên người kiểm sau khi nhóm duyệt G3.",
             "Chỉ điền ô vàng. Giữ nguyên chữ in, từ khóa, dấu câu và thứ tự dòng. Nối dòng bằng một dấu cách.",
             "DUNG nếu cả hai chuỗi C24 đúng. SUA cần điền cả hai chuỗi theo ảnh. BO khi không đọc được hoặc trùng."
             if kind == "thay" else
             "Đối chiếu nhãn train với ảnh. NHAN_DUNG nếu đúng. SUA cần điền chuỗi đúng, ghi [TRONG] nếu trường vắng.",
             "Không đổi tên cột hay xóa dòng. Người kiểm chéo đọc độc lập, không mở cột ẩn."]
    for note in notes:
        guide.append([note])
    style(guide, [110], {1})
    data = BytesIO()
    book.save(data)
    saved = load_workbook(BytesIO(data.getvalue()))[kind]
    if saved.max_row != len(rows)+1 or any(not saved[f"B{i}"].hyperlink for i in range(2, len(rows)+2)):
        raise ValueError("Thiếu dòng hoặc liên kết")
    if kind == "mc" and not saved.column_dimensions["E"].hidden:
        raise ValueError("Cột dự đoán chưa ẩn")
    return data.getvalue()


def read_sheet(kind, source, rows):
    ws = load_workbook(source)[kind]
    if [c.value for c in ws[1]] != HEAD[kind] or ws.max_row != len(rows)+1:
        raise ValueError(f"Sai mẫu {kind}")
    expected = {tuple(r) for r in rows}
    result = []
    for i, cells in enumerate(ws.iter_rows(min_row=2), 2):
        base = tuple(c.value for c in cells[:8])
        if base not in expected or any(c.data_type == "f" for c in cells):
            raise ValueError(f"Dòng {kind} {i} khác phiếu gốc")
        expected.remove(base)
        status, *fields = [c.value for c in cells[8:]]
        allowed = ("DUNG", "BO", "SUA") if kind == "thay" else ("NHAN_DUNG", "SUA")
        if status not in allowed or (status == "SUA" and any(not isinstance(v, str) or not clean(v) for v in fields)):
            raise ValueError(f"Chưa kiểm đủ {kind} dòng {i}")
        if status != "SUA" and any(v is not None for v in fields):
            raise ValueError(f"Có chuỗi sửa nhưng chưa chọn SUA ở {kind} dòng {i}")
        result.append((base, status, fields))
    return result


def summary(plan, differences):
    primary = [r for r in plan["mc"] if r[7] == "CHINH"]
    tasks = Counter(r[6] for r in plan["mc"])
    teachers = Counter(r[3] for r in plan["thay"])
    return dict(TU_DONG=len(plan["auto"]), CAN_SUA=len(plan["thay"]), mc_diff=len(differences),
                mc_chinh=len(primary), mc_cheo=len(plan["mc"])-len(primary),
                mc_nhom=dict(Counter(r[5] for r in primary)), mc_truong=dict(Counter(r[2] for r in primary)),
                phan_cong_du_kien={p: dict(thay=teachers[p], mc=tasks[p]) for p in PEOPLE},
                nhom_truong={g: dict(Counter(r[2] for r in primary if r[5] == g)) for g in GROUPS[-3:]},
                phut_uoc_tinh={p: ceil((45*teachers[p]+30*tasks[p])/60) for p in PEOPLE},
                gia_dinh="45 giây/ảnh thầy, 30 giây/trường MC, kể cả kiểm chéo")


def review(root, service, images):
    if (root/REPORT).exists():
        print("BAO CAO G3", json.loads((root/REPORT).read_bytes()), "CẦN XÁC NHẬN – G3.")
        return
    candidates = {r["filename"]: r for r in json.loads((root/BASE/"candidates.json").read_bytes())}
    if candidates.keys() != images.keys():
        raise ValueError("Danh sách ứng viên khác logs/v25_ready.json")
    links = {"thay": drive_links(service, candidates, folders_path=("data", "v25", "jpeg"))}
    print(f"Drive data/v25/jpeg khớp {len(candidates)}/{len(images)} ảnh.")
    mc = group_data(root)[0]
    teacher = load_jsonl(root/"preds/v25_thay_C24.jsonl")
    predicted = load_jsonl(root/"preds/v25_mc_C24.jsonl")
    plan, differences = drafts(candidates, teacher, mc, predicted)
    keys = {r[0] for r in plan["mc"]}
    links["mc"] = drive_links(service, keys, mcocr=True) if keys else {}
    publish(root/PLAN, json_bytes(plan))
    if differences:
        publish(root/"results/v25_mc_diff.csv", csv_content(differences))
    for kind, name in SHEETS.items():
        path = root/name
        if not path.exists():
            publish(path, workbook(kind, plan[kind], links[kind]))
        else:
            ws = load_workbook(path)[kind]
            if [list(r[:8]) for r in list(ws.values)[1:]] != plan[kind]:
                raise ValueError("Phiếu đã có khác dữ liệu, không ghi đè")
    files = [PLAN, BASE/"candidates.json", BASE/"exclusions.json", "preds/v25_thay_C24.jsonl", "preds/v25_mc_C24.jsonl"]
    info = dict(**summary(plan, differences), sha256={str(p).replace("\\", "/"): digest(root/p) for p in files},
                errors={k: sum(bool(r["error"]) for r in rows.values()) for k, rows in
                        (("mc", predicted), ("thay", teacher))})
    publish(root/REPORT, json_bytes(info))
    print("BAO CAO G3", info, "CẦN XÁC NHẬN – G3. Chưa gửi phiếu.")
