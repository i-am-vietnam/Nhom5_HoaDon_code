"""Chốt phiếu đợt 2 và đối chiếu nhãn người gán một chiều với các tập đã khóa."""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, time
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re

from openpyxl import load_workbook
from rapidfuzz.fuzz import ratio

from .apply_kiem_tra_test import verified_gt
from .build_gt_moi import ACCEPT, VN, displayed, fetch_sheet, json_bytes, verify
from .config import DRIVE_ROOT, FIELDS
from .drive_trash import MOUNT
from .eval_e4 import labels
from .evaluate import load_jsonl
from .gan_nhan_dot2 import COLUMNS, STATUS
from .moi_filter import csv_new, store_name, transaction
from .normalize_business import normalize_date
from .test_v21 import LOCK, EXCLUDE, digest, publish, shop_counts
from .text_utils import clean

TRAIN = "data/gt/gt_moi_train_dot2.jsonl"
AUDIT = "data/moi/loai_tru_dot2_lan2.csv"
LOG = "logs/gt_dot2.json"
E4 = "data/e4/test_image_v2.xlsx"
THRESHOLD = 85
LONG_CHAU = "hd3_ro.jpg"


def read_sheet(data, ids, excluded):
    ws = load_workbook(BytesIO(data))["gan_nhan"]
    header = [c.value for c in ws[1]]
    if sorted(header) != sorted(COLUMNS):
        raise ValueError("Sai cột phiếu đợt 2.")
    seen, records, warnings, counts = set(), {}, defaultdict(list), Counter()
    for cells in ws.iter_rows(min_row=2):
        if all(c.value is None for c in cells):
            continue
        row = dict(zip(header, cells))
        key = row["image_id"].value
        if key not in ids or key in seen or key == EXCLUDE or Path(key).name != key:
            raise ValueError(f"Mã ảnh sai hoặc trùng ở dòng {cells[0].row}")
        seen.add(key)
        if key in excluded or clean(row["loai_tru"].value):
            counts["loai_lan_1"] += 1
            continue
        status = clean(row["trang_thai"].value)
        if status and status not in STATUS:
            raise ValueError(f"Trạng thái lạ ở {key}")
        counts[status or "chua_gan"] += 1
        if status not in ACCEPT:
            continue
        if any(row[f].data_type == "f" for f in FIELDS):
            raise ValueError(f"Cần nhãn văn bản ở {key}")
        fields = {f: displayed(row[f]) for f in FIELDS}
        records[key] = dict(image_id=key, fields=fields, boxes=[], quality=None)
        if all(fields[f] == displayed(row["goi_y_C21_"+f]) for f in FIELDS):
            warnings["trung_C21_ca_4"].append(key)
        for f, value in fields.items():
            if f in ("TIMESTAMP", "TOTAL_COST") and not re.search(r"\d", value or ""):
                warnings[f+"_khong_so"].append(key)
            if re.search(r"(?<!\d)(?:\+84|0)(?:[ .-]?\d){9,10}(?!\d)|(?<!\d)\d{10,11}(?!\d)", value or ""):
                warnings["nghi_dien_thoai_"+f].append(key)
    if seen != set(ids):
        raise ValueError("Thiếu ảnh đợt 2.")
    return records, warnings, counts


def references(root):
    locked = json.loads(LOCK.read_bytes())["sha256"]
    for name in ("logs/gt_moi.json", "logs/gt_moi_v1.json", "data/gt/gt_test_v1.jsonl", "data/splits/val.txt"):
        if digest(root/name) != locked[name]:
            raise ValueError(f"Khác bản khóa {name}")
    groups = verified_gt(root)
    verify(root, "val")
    groups["val"] = load_jsonl(root/"data/gt/gt_moi_val.jsonl")
    for split in ("val", "test"):
        rows = load_jsonl(root/f"data/gt/gt_{split}_v1.jsonl")
        if rows.keys() != set((root/f"data/splits/{split}.txt").read_text(encoding="utf-8-sig").split()):
            raise ValueError(f"Sai danh sách MC-OCR {split}")
        groups["mc_"+split] = rows
    with redirect_stdout(StringIO()):
        e4 = labels((root/E4).read_bytes())
    if not shop_counts({LONG_CHAU: {"fields": e4[LONG_CHAU]}})["Long Châu"]:
        raise ValueError("Kiểm tra lại hd3 trong nhãn E4 v2.")
    # Năm điều kiện cùng một hóa đơn, lấy ảnh rõ làm mã đối chiếu.
    groups["e4"] = {}
    for k, fields in e4.items():
        ref = k.split("_")[0]+"_ro.jpg"
        if any(fields[f] != e4[ref][f] for f in FIELDS):
            raise ValueError(f"Nhãn E4 không nhất quán {ref}")
        groups["e4"][ref] = dict(image_id=ref, fields=fields)
    return groups


def features(row, e4=False):
    fields = row["fields"]
    day, money = (fields["TIMESTAMP"], fields["TOTAL_COST"]) if e4 else transaction(row)[:2]
    if not day:
        text = clean(fields["TIMESTAMP"]) or ""
        text = re.sub(r"(\d{1,2})\s*tháng\s*(\d{1,2})\s*năm\s*(\d{4})", r"\1/\2/\3", text, flags=re.I)
        text = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", r"\3/\2/\1", text)
        day = normalize_date(text)
    return (day, money) if day and money is not None else None, {
        f: store_name(fields[f]) for f in ("SELLER", "ADDRESS")}


def filter_records(records, groups):
    refs = [(split, key, *features(row, split == "e4"))
            for split, rows in groups.items() for key, row in rows.items()]
    matches, near, kept = [], [], {}
    reasons = defaultdict(set)
    for key, row in records.items():
        sale, names = features(row)
        start = len(matches)
        candidates = []
        for split, other, ref_sale, ref_names in refs:
            if key == other:
                raise ValueError(f"Mã ảnh giao tập đã chốt {key}")
            if sale and sale == ref_sale:
                matches.append((key, split, other, "TRUNG_NGAY_TIEN", "TIMESTAMP+TOTAL_COST", ""))
                reasons["TRUNG_NGAY_TIEN"].add(key)
            if split not in ("test_unseen", "e4") or (split == "e4" and other == LONG_CHAU):
                continue
            scores = {f: ratio(names[f], ref_names[f]) for f in names if names[f] and ref_names[f]}
            if not scores:
                continue
            best = max(scores, key=scores.get)
            if scores[best] < THRESHOLD:
                candidates.append((scores[best], key, split, other, best))
            for f, score in scores.items():
                if score >= THRESHOLD:
                    reason = "CUA_HANG_"+split.upper()
                    matches.append((key, split, other, reason, f, score))
                    reasons[reason].add(key)
        if start == len(matches):
            kept[key] = row
            near.extend(candidates)
    counts = {r: len(reasons[r]) for r in ("CUA_HANG_TEST_UNSEEN", "CUA_HANG_E4", "TRUNG_NGAY_TIEN")}
    return kept, matches, counts, sorted(near, key=lambda x: (-x[0], *x[1:]))[:10]


def show(report):
    print("BAO CAO", report["cutoff"], "Trạng thái", report["status"])
    print("Lý do                       Số ảnh (có thể trùng lý do)")
    for name, n in report["reasons"].items():
        print(f"{name:28} {n}")
    print("Loại lần 2", report["removed"], "Đưa vào train", report["train"])
    print("Long Châu đợt 2 vào train (theo SELLER)", report["long_chau_train"])
    print("Cảnh báo", {k: len(v) for k, v in report["warnings"].items()})
    if "review" in report:
        info = report["review"]
        print("Trùng C21 cả 4 trường theo SELLER", info["sellers"])
        print("Nhãn hỏng", len(info["invalid"]), "Tạm loại chờ kiểm", *info["pending"])
    print("10 cặp gần nhất dưới 85 còn trong train | điểm | ảnh đợt 2 | tập | ảnh đối chiếu | trường")
    for score, *pair in report["near"]:
        print(f"{score:.4f}", *pair)


def build(root, data, revision, cutoff):
    form = json.loads((root/"logs/gan_nhan_dot2.json").read_bytes())
    ids = set(json.loads((root/"logs/C21_dot2_inputs.json").read_bytes())["ids"])
    if len(ids) != 364 or not set(form["excluded"]) <= ids:
        raise ValueError("Sai danh sách đợt 2.")
    records, warnings, status = read_sheet(data, ids, form["excluded"])
    kept, pairs, counts, near = filter_records(records, references(root))
    content = b"".join(json_bytes(kept[k]) for k in sorted(kept))
    report = dict(cutoff=cutoff.isoformat(), revision=revision, sheet_sha256=sha256(data).hexdigest(),
                  e4_sha256=digest(root/E4), status=status, warnings=warnings, reasons=counts,
                  long_chau_train=shop_counts(kept)["Long Châu"], near=near,
                  removed=len(records)-len(kept), train=len(kept), train_sha256=sha256(content).hexdigest())
    show(report)
    if not kept:
        raise ValueError("Không có ảnh đủ điều kiện. Kiểm tra phiếu và mốc chốt.")
    csv_new(root/AUDIT, ["image_id", "tap", "anh_khop", "ly_do", "truong", "diem"], pairs)
    publish(root/TRAIN, content)
    report["audit_sha256"] = digest(root/AUDIT)
    publish(root/LOG, json_bytes(report))


def dot2_sheet_id(files):
    """Tra đúng đường dẫn qua API vì bản gắn trên Colab có thể chậm cập nhật."""
    from .config import DRIVE_FOLDER_ID
    parent = DRIVE_FOLDER_ID
    for name, is_folder in (("sheets", True), ("gan_nhan_dot2.xlsx", False)):
        page = files.list(q=f"'{parent}' in parents and name='{name}' and trashed=false",
                          fields="nextPageToken,files(id,mimeType)", pageSize=2).execute()
        if page.get("nextPageToken") or len(page.get("files", [])) != 1:
            raise ValueError(f"Cần đúng một mục {name} tại đường dẫn phiếu đợt 2 trên Drive.")
        item = page["files"][0]
        if (item["mimeType"] == "application/vnd.google-apps.folder") != is_folder:
            raise ValueError(f"Sai loại tệp hoặc thư mục trên Drive tại {name}.")
        parent = item["id"]
    return parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--cutoff", default="12:30")
    args = parser.parse_args()
    root = args.root
    cutoff = datetime.combine(datetime(2026, 12, 22).date(), time.fromisoformat(args.cutoff), VN)
    if datetime.now(VN) < cutoff:
        parser.error("Chưa đến giờ chốt 22/12/2026.")
    if (root/LOG).exists():
        report = json.loads((root/LOG).read_bytes())
        if (report["cutoff"] != cutoff.isoformat() or digest(root/TRAIN) != report["train_sha256"]
                or digest(root/AUDIT) != report["audit_sha256"]):
            raise ValueError("G3. Khác bản chốt đợt 2.")
        return show(report)
    import google.auth
    from googleapiclient.discovery import build as connect
    service = connect("drive", "v3", credentials=google.auth.default()[0], cache_discovery=False)
    if root != MOUNT:
        parser.error("Chốt phiếu trên Drive trước khi chuyển sang môi trường khác.")
    file_id = dot2_sheet_id(service.files())
    data, revision = fetch_sheet(service, cutoff, file_id=file_id)
    build(root, data, revision, cutoff)


if __name__ == "__main__":
    main()
