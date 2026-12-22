"""10.6a — Tạo phiếu đợt 2 từ bản chốt, chỉ suy luận trên ảnh đợt 2."""
import argparse
from collections import Counter
from datetime import datetime, time
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from rapidfuzz.fuzz import ratio

from .apply_kiem_tra_test import verified_gt
from .build_gt_moi import VN, fetch_sheet, json_bytes, verify
from .config import DRIVE_ROOT, FIELDS
from .donut_train import predict_fields
from .evaluate import cleaned_fields, load_jsonl
from .gan_nhan_moi import HEADERS, STATUS, style
from .method_c_donut import load_checkpoint
from .moi_filter import PEOPLE, store_name, transaction
from .prepare_moi import archive, inventory
from .test_v21 import EXCLUDE, LOCK, digest, publish, shop_counts
from .text_utils import clean

COLUMNS = HEADERS + ["goi_y_C21_"+f for f in FIELDS] + ["loai_tru"]
REASONS = ("CUA_HANG_TEST_UNSEEN", "CUA_HANG_E4", "TRUNG_VAL_TEST")
NOTICE = "Không dùng AI bên ngoài; mở ảnh và sửa cho đúng chữ in. Chữ bị in mất dấu thì ghi theo chính tả đúng."


def source(root):
    log = json.loads((root/"logs/gt_moi.json").read_bytes())
    path = root/"sheets/gan_nhan_moi.xlsx"
    data = path.read_bytes() if path.is_file() else b""
    if sha256(data).hexdigest() != log["sheet_sha256"]:
        import google.auth
        from googleapiclient.discovery import build
        service = build("drive", "v3", credentials=google.auth.default()[0], cache_discovery=False)
        data, _ = fetch_sheet(service, datetime.fromisoformat(log["cutoff"]))
    if sha256(data).hexdigest() != log["sheet_sha256"]:
        raise ValueError("Phiếu khác bản đã chốt đợt 1.")
    return load_workbook(BytesIO(data))


def select(book):
    ws = book["gan_nhan"]
    if [c.value for c in ws[1]] != HEADERS or ws.max_row != 665:
        raise ValueError("Sai mẫu phiếu 10.2b.")
    rows = {}
    seen = set()
    for row in ws.iter_rows(min_row=2):
        key = row[0].value
        if key in seen or Path(key).name != key or row[10].value not in (1, 2, "1", "2"):
            raise ValueError("Mã ảnh hoặc đợt không hợp lệ.")
        seen.add(key)
        if int(row[10].value) == 2:
            if not row[1].hyperlink or row[3].value not in PEOPLE:
                raise ValueError(f"Thiếu liên kết hoặc người gán {key}")
            rows[key] = dict(zip(HEADERS, row))
    if len(rows) != 364:
        raise ValueError(f"Cần 364 ảnh đợt 2, có {len(rows)}.")
    return rows


def sale(fields):
    day, amount, seller = transaction(dict(image_id="", fields=fields))
    seller = store_name(seller)
    if day and amount is not None and seller:
        return day, amount, seller


def exclusions(groups, hashes):
    refs = {k: r["fields"] for rows in groups.values() for k, r in rows.items()}
    shops = {store_name(r["fields"]["SELLER"]) for r in groups["test_unseen"].values()} - {""}
    sales = {sale(f) for f in refs.values()} - {None}
    codes = {hashes[k] for k in refs}

    def check(key, fields):
        name = store_name(fields["SELLER"])
        reasons = []
        if name and any(ratio(name, shop) >= 85 for shop in shops):
            reasons.append(REASONS[0])
        counts = shop_counts({key: {"fields": fields}})
        counts.pop("Long Châu")
        if any(counts.values()):
            reasons.append(REASONS[1])
        if sale(fields) in sales or any((hashes[key] ^ h).bit_count() <= 2 for h in codes):
            reasons.append(REASONS[2])
        return reasons
    return check


def render(book, rows, predictions, check, cutoff):
    guide = book["huong_dan"]
    guide["B2"] = ("Lọc theo nguoi_gan và loai_tru trống. Bỏ qua dòng màu xám. "
                   "Kiểm tra E–H từ C21 (ô thiếu lấy từ A), sửa rồi chọn trạng thái. Chốt " + cutoff)
    guide.append(["Đợt 2", NOTICE, "Không sửa cột loai_tru hoặc gợi ý."])
    style(guide, [24, 82, 46], {1, 9})
    del book["gan_nhan"]
    sheet = book.create_sheet("gan_nhan")
    sheet.append(COLUMNS)
    owners = {p: dict(tong=0, can_gan=0) for p in PEOPLE}
    counts = Counter(dict.fromkeys(REASONS, 0))
    excluded = {}
    for i, (key, row) in enumerate(rows.items(), 2):
        c = cleaned_fields(predictions[key], key)
        a = {f: clean(row["goi_y_A_"+f].value) for f in FIELDS}
        fields = {f: c[f] or a[f] for f in FIELDS}
        reasons = check(key, fields)
        counts.update(reasons)
        if reasons:
            excluded[key] = reasons
        values = {h: cell.value for h, cell in row.items()}
        owner = owners[values["nguoi_gan"]]
        owner["tong"] += 1
        owner["can_gan"] += int(not reasons)
        values.update(fields, trang_thai=None, loai_tru=" | ".join(reasons) or None)
        values.update({"goi_y_C21_"+f: c[f] for f in FIELDS})
        sheet.append([values[h] for h in COLUMNS])
        for j, cell in enumerate(row.values(), 1):
            if cell.hyperlink:
                sheet.cell(i, j).hyperlink = cell.hyperlink.target
        for j in range(5, 9):
            sheet.cell(i, j).number_format = "@"
    style(sheet, [28, 13, 18, 15, 32, 48, 34, 34, 32, 60, 9]+[34]*19+[42], {1})
    for row in sheet.iter_rows(min_row=2):
        if row[-1].value:
            for cell in row:
                cell.fill = PatternFill("solid", fgColor="D9DDE2")
    sheet.freeze_panes = "E2"
    sheet.auto_filter.ref = sheet.dimensions
    dv = DataValidation(type="list", formula1='"'+",".join(STATUS)+'"', allow_blank=True, showErrorMessage=True)
    sheet.add_data_validation(dv)
    dv.add(f"I2:I{sheet.max_row}")
    buf = BytesIO()
    book.save(buf)
    out = load_workbook(BytesIO(buf.getvalue()))["gan_nhan"]
    if [r[0].value for r in out.iter_rows(min_row=2) if r[1].hyperlink] != list(rows):
        raise ValueError("Sai mã ảnh hoặc mất liên kết sau khi lưu.")
    summary = dict(cutoff=cutoff, tong=len(rows), nguoi_gan=owners, ly_do=counts,
                   loai_tru=len(excluded), can_gan=len(rows)-len(excluded),
                   loi_C21=sum(bool(r["error"]) for r in predictions.values()))
    return buf.getvalue(), summary, excluded


def infer_c21(root, lock):
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != lock["gpu"]:
        raise RuntimeError("Chọn GPU T4.")
    for pkg, expected in lock["versions"].items():
        if version(pkg) != expected:
            raise RuntimeError(f"Cần {pkg}=={expected}.")
    model, processor, size, length = load_checkpoint(root/lock["checkpoint"])
    model.eval().to("cuda")

    def predict(key):
        fields, ok = predict_fields(torch, model, processor, root/"data/moi/images_pre", key, size, length)
        return dict(image_id=key, method="C21", fields=fields if ok else dict.fromkeys(FIELDS),
                    boxes=[], latency_ms=None, error=None if ok else "parse_fail")
    return predict


def collect(root, rows, lock):
    out = root/"preds/C21_dot2.jsonl"
    cache = root/"preds/C21_dot2_progress"
    marker = root/"logs/C21_dot2_inputs.json"
    if not marker.exists() and (out.exists() or cache.exists()):
        raise ValueError("Đã có dự đoán đợt 2 chưa rõ nguồn.")
    publish(marker, json_bytes(dict(lock=digest(LOCK), ids=list(rows))))
    predict = None
    result = {}
    for key in rows:
        path = cache/(key+".json")
        if not path.exists():
            if predict is None:
                predict = infer_c21(root, lock)
            publish(path, json_bytes(predict(key)))
        record = json.loads(path.read_bytes())
        if record["image_id"] != key or record["method"] != "C21":
            raise ValueError(f"Sai dự đoán {key}")
        cleaned_fields(record, key)
        result[key] = record
        if len(result) % 25 == 0:
            print(len(result), "/", len(rows), flush=True)
    publish(out, b"".join(map(json_bytes, result.values())))
    return result


def run(root, cutoff):
    target = root/"sheets/gan_nhan_dot2.xlsx"
    log = root/"logs/gan_nhan_dot2.json"
    if log.exists():
        saved = json.loads(log.read_bytes())
        pending = target.with_suffix("."+saved["sha256"]+".part")
        if not target.exists() and pending.exists() and digest(pending) == saved["sha256"]:
            pending.rename(target)
        if target.exists() and digest(target) == saved["sha256"]:
            return saved["summary"]
    if target.exists() or log.exists():
        raise FileExistsError("G3. Phiếu đợt 2 đã tồn tại hoặc đang được nhóm sửa.")
    lock = json.loads(LOCK.read_bytes())
    for path, expected in lock["sha256"].items():
        if path.startswith("models/") or path in ("logs/gt_moi.json", "logs/gt_moi_v1.json"):
            if digest(root/path) != expected:
                raise ValueError(f"Sai bản khóa {path}")
    book = source(root)
    rows = select(book)
    groups = verified_gt(root)
    verify(root, "val")
    verify(root, "train")
    groups["val"] = load_jsonl(root/"data/gt/gt_moi_val.jsonl")
    protected = set(load_jsonl(root/"data/gt/gt_moi_train.jsonl")).union(*groups.values())
    if len(protected) != 240 or protected.intersection(rows) or EXCLUDE in rows:
        raise ValueError("Đợt 2 giao với đợt 1 hoặc sai danh sách.")
    with ZipFile(archive(root)) as z:
        hashes = {k: item["raw_hash"] for k, item in inventory(z).items()}
    if not rows.keys() <= hashes.keys() or not all((root/"data/moi/images_pre"/k).is_file() for k in rows):
        raise ValueError("Thiếu ảnh đợt 2 trong kiểm kê hoặc thư mục tiền xử lý.")
    check = exclusions(groups, hashes)
    pred = collect(root, rows, lock)
    data, summary, excluded = render(book, rows, pred, check, cutoff)
    checksum = sha256(data).hexdigest()
    pending = target.with_suffix("."+checksum+".part")
    publish(pending, data)
    publish(log, json_bytes(dict(summary=summary, excluded=excluded, sha256=checksum,
                                 predictions=digest(root/"preds/C21_dot2.jsonl"))))
    if target.exists():
        raise FileExistsError("G3. Đã có phiếu đợt 2.")
    pending.rename(target)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--cutoff", default="12:30", help="Giờ Việt Nam ngày 22/12/2026")
    args = parser.parse_args()
    cutoff = datetime.combine(datetime(2026, 12, 22).date(), time.fromisoformat(args.cutoff), VN)
    summary = run(args.root, cutoff.isoformat())
    print("BAO CAO", json.dumps(summary, ensure_ascii=False, indent=2))
    print("Một ảnh có thể có nhiều lý do. CẦN XÁC NHẬN – G4. sheets/gan_nhan_dot2.xlsx")


if __name__ == "__main__":
    main()
