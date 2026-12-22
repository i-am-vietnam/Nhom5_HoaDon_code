"""Chốt phiếu 21/12/2026 theo giờ Việt Nam. Chế độ thử không ghi tập chính thức."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

from openpyxl import load_workbook
from rapidfuzz.fuzz import ratio

from .config import DRIVE_ROOT, FIELDS, SEED
from .moi_filter import components, csv_new, store_name
from .prepare_data import write_new
from .prepare_moi import archive, inventory
from .text_utils import clean

FILE_ID_HASH = "0f873ee282b4526e7a874c37590f3955f27c08a29a87c157c8a77c4c09513e1d"
VN = timezone(timedelta(hours=7))
SPLITS = ("train", "val", "test_seen", "test_unseen")
ACCEPT = {"OK", "CO_THONG_TIN_CA_NHAN"}


def cutoff_time(value):
    return datetime.combine(datetime(2026, 12, 21).date(), time.fromisoformat(value), VN)


def sheet_id(files):
    # Không đưa liên kết phiếu chứa dữ liệu cá nhân vào kho mã công khai.
    token = None
    while True:
        page = files.list(q="name='gan_nhan_moi.xlsx' and trashed=false",
                          fields="nextPageToken,files(id)", pageToken=token).execute()
        for row in page.get("files", []):
            if sha256(row["id"].encode()).hexdigest() == FILE_ID_HASH:
                return row["id"]
        token = page.get("nextPageToken")
        if not token:
            raise FileNotFoundError("Không tìm thấy đúng mã phiếu gan_nhan_moi.xlsx trên Drive.")


def fetch_sheet(service, cutoff=None, *, file_id=None):
    """Nếu phiếu tiếp tục thay đổi sau giờ chốt, lấy đúng phiên bản Drive trước mốc."""
    files = service.files()
    file_id = file_id or sheet_id(files)
    info = files.get(fileId=file_id, fields="modifiedTime,headRevisionId").execute()
    revision = info["headRevisionId"]
    if cutoff and datetime.fromisoformat(info["modifiedTime"].replace("Z", "+00:00")) > cutoff:
        revisions, token = [], None
        while True:
            page = service.revisions().list(fileId=file_id, pageToken=token,
                                            fields="nextPageToken,revisions(id,modifiedTime)").execute()
            for r in page.get("revisions", []):
                stamp = datetime.fromisoformat(r["modifiedTime"].replace("Z", "+00:00"))
                if stamp <= cutoff:
                    revisions.append((stamp, r["id"]))
            token = page.get("nextPageToken")
            if not token:
                break
        if not revisions:
            raise ValueError("Không tìm thấy phiên bản phiếu trước giờ chốt. Không dùng nhãn muộn.")
        revision = max(revisions)[1]
    if revision == info["headRevisionId"]:
        data = files.get_media(fileId=file_id).execute()
        if files.get(fileId=file_id, fields="headRevisionId").execute()["headRevisionId"] != revision:
            raise RuntimeError("Phiếu thay đổi trong lúc tải. Chạy lại ô đọc phiếu.")
    else:
        data = service.revisions().get_media(fileId=file_id, revisionId=revision).execute()
    return data, revision


def displayed(cell):
    value = cell.value
    if value is None or isinstance(value, str):
        return clean(value)
    if isinstance(value, datetime) and cell.number_format == '"Ngày "d "tháng "m "năm "yyyy':
        return f"Ngày {value.day} tháng {value.month} năm {value.year}"
    if isinstance(value, (float, int)) and cell.number_format in ("General", "0"):
        return str(int(value)) if int(value) == value else str(value)
    raise ValueError(f"Cần kiểm tra cách hiển thị ô {cell.coordinate}, định dạng {cell.number_format}")


def read_labels(data):
    sheet = load_workbook(BytesIO(data), data_only=True)["gan_nhan"]
    header = [c.value for c in sheet[1]]
    required = ["image_id", "trang_thai", *FIELDS, *("goi_y_C_"+f for f in FIELDS)]
    if any(header.count(name) != 1 for name in required):
        raise ValueError("Sai tiêu đề phiếu gan_nhan.")
    records, warnings, counts = {}, defaultdict(list), Counter()
    for cells in sheet.iter_rows(min_row=2):
        row = dict(zip(header, cells))
        status = clean(row["trang_thai"].value)
        if not status:
            continue
        counts[status] += 1
        if status not in ACCEPT:
            if status not in ("KHONG_DOC_DUOC", "TRUNG"):
                raise ValueError(f"Trạng thái lạ ở {row['trang_thai'].coordinate}")
            continue
        key = row["image_id"].value
        if not key or key in records or Path(key).name != key:
            raise ValueError(f"Mã ảnh trống, trùng hoặc sai ở {row['image_id'].coordinate}")
        fields = {f: displayed(row[f]) for f in FIELDS}
        records[key] = dict(image_id=key, fields=fields, boxes=[], quality=None)
        for f, value in fields.items():
            if f in ("TIMESTAMP", "TOTAL_COST") and not re.search(r"\d", value or ""):
                warnings[f+("_trong" if not value else "_khong_so")].append(key)
            if value and value == displayed(row["goi_y_C_"+f]):
                warnings["trung_C_"+f].append(key)
            if value and re.search(r"(?<!\d)\d{10,11}(?!\d)", value):
                warnings["nghi_dien_thoai_"+f].append(key)
    return records, dict(warnings), dict(counts)


def shops(records):
    names = {}
    for k, row in records.items():
        for field in ("SELLER", "ADDRESS"):
            name = store_name(row["fields"][field])
            if name:
                names[k] = (field, name[:12])
                break
    edges = ((a, b) for a, b in combinations(sorted(names), 2)
             if names[a][0] == names[b][0] and ratio(names[a][1], names[b][1]) >= 85)
    groups = sorted(components(records, edges), key=lambda g: (-len(g), g[0]))
    return {f"CH{i:03}": group for i, group in enumerate(groups, 1)}


def choose(blocks, target, rng, reserve):
    # Tổng gần nhất bằng quy hoạch động, chọn ngẫu nhiên khi có nhiều phương án.
    blocks = list(blocks)
    rng.shuffle(blocks)
    options = {0: ()}
    total = sum(map(len, blocks))
    for i, block in enumerate(blocks):
        for n, indices in list(options.items()):
            size = n + len(block)
            if size <= total-reserve:
                options.setdefault(size, indices+(i,))
    amount = min(options, key=lambda n: (abs(n-target), -n))
    selected = set(options[amount])
    return ([k for i in selected for k in blocks[i]], [b for i, b in enumerate(blocks) if i not in selected])


def partition(groups, hashes):
    rng = random.Random(SEED)
    owner = {k: shop for shop, members in groups.items() for k in members}
    edges = [(a, b) for a, b in combinations(sorted(owner), 2) if (hashes[a]^hashes[b]).bit_count() <= 2]
    for members in groups.values():
        if len(members) < 10:
            edges.extend((members[0], b) for b in members[1:])
    by_shop, small = defaultdict(list), []
    split = {s: [] for s in SPLITS}
    for block in components(owner, edges):
        stores = {owner[k] for k in block}
        if all(len(groups[s]) < 10 for s in stores):
            small.append(block)
        elif len(stores) > 1:
            # Giao giữa chuỗi lớn và cửa hàng khác không được lọt vào test_unseen.
            split["train"].extend(block)
        else:
            by_shop[owner[block[0]]].append(block)
    for shop, blocks in sorted(by_shop.items()):
        n = len(groups[shop])
        reserve = int(sum(map(len, blocks)) == n)
        seen, rest = choose(blocks, n*.25, rng, reserve)
        val, rest = choose(rest, n*.1, rng, reserve)
        split["test_seen"].extend(seen)
        split["val"].extend(val)
        split["train"].extend(k for b in rest for k in b)
    nsmall = sum(len(g) for g in groups.values() if len(g) < 10)
    unseen, rest = choose(small, nsmall*.50, rng, 0)
    val, rest = choose(rest, nsmall*.10, rng, 0)
    split["test_unseen"].extend(unseen)
    split["val"].extend(val)
    split["train"].extend(k for b in rest for k in b)
    where = {k: s for s, ids in split.items() for k in ids}
    if set(where) != set(owner) or sum(map(len, split.values())) != len(owner):
        raise ValueError("Thiếu hoặc trùng ảnh sau chia.")
    if any(where[a] != where[b] for a, b in edges):
        raise ValueError("Tách nhóm dHash hoặc cửa hàng nhỏ.")
    return {s: sorted(ids) for s, ids in split.items()}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True)+"\n").encode()


def source_gt(split):
    folder = "data/gt/so_bo" if split.startswith("test_") else "data/gt"
    return f"{folder}/gt_moi_{split}.jsonl"


def build(root, data, revision, cutoff, trial):
    if not trial and (not cutoff or datetime.now(VN) < datetime.fromisoformat(cutoff)):
        raise ValueError("Chưa đến thời điểm chốt.")
    records, warnings, counts = read_labels(data)
    with ZipFile(archive(root)) as z:
        items = inventory(z)
    groups = shops(records)
    split = partition(groups, {k: items[k]["raw_hash"] for k in records})
    if not all(split.values()):
        raise ValueError("Có tập rỗng. Kiểm tra phân bố cửa hàng.")
    owner = {k: s for s, g in groups.items() for k in g}
    parts = {k: s for s, ids in split.items() for k in ids}
    sizes = {s: [len(ids), len({owner[k] for k in ids})] for s, ids in split.items()}
    large_train = [k for k in split["train"] if len(groups[owner[k]]) >= 10]
    report = dict(cutoff=cutoff, revision=revision, sheet_sha256=sha256(data).hexdigest(), seed=SEED,
                  status=counts, sizes=sizes, warnings=warnings, trial=trial)
    print("Trạng thái", counts, "Tập [ảnh, cửa hàng]", sizes)
    for shop, ids in list(groups.items())[:10]:
        name = records[ids[0]]["fields"]["SELLER"] or "(không có SELLER)"
        print(shop, name if not re.search(r"\d{10,11}", name) else "(ẩn)", len(ids), dict(Counter(parts[k] for k in ids)))
    for reason, keys in warnings.items():
        print(reason, len(keys), *keys)
    base = root / "data/moi"
    if trial:
        temp = base / "thu_nghiem" / report["sheet_sha256"][:16]
        write_new(temp / "train_preview.jsonl", b"".join(json_bytes(records[k]) for k in split["train"]))
        write_new(temp / "large_train.json", json_bytes(large_train))
        write_new(temp / "report.json", json_bytes(report))
        print("THU_NGHIEM", temp)
        return temp
    outputs = {}
    for s, ids in split.items():
        outputs[f"data/moi/splits/{s}.txt"] = ("\n".join(ids)+"\n").encode()
        outputs[source_gt(s)] = b"".join(json_bytes(records[k]) for k in ids)
    report["files"] = {p: sha256(b).hexdigest() for p, b in outputs.items()}
    log = root / "logs/gt_moi.json"
    if log.exists() and log.read_bytes() != json_bytes(report):
        raise FileExistsError("G3: Đã chốt một phiên bản khác.")
    for path, content in outputs.items():
        write_new(root/path, content)
    csv_new(base/"cua_hang.csv", ["image_id", "cua_hang", "split"],
            ((k, owner[k], parts[k]) for k in sorted(records)))
    csv_new(base/"thong_ke.csv", ["split", "anh", "cua_hang"], ((s, *sizes[s]) for s in SPLITS))
    write_new(base/"large_train.json", json_bytes(large_train))
    write_new(log, json_bytes(report))
    return base


def verify(root, split):
    report = json.loads((root/"logs/gt_moi.json").read_text(encoding="utf8"))
    for path in (f"data/moi/splits/{split}.txt", source_gt(split)):
        if sha256((root/path).read_bytes()).hexdigest() != report["files"][path]:
            raise ValueError(f"Dữ liệu khác bản chốt: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--cutoff", default="17:00")
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--xlsx", type=Path, help="Bản tải cục bộ chỉ cho chạy thử")
    args = parser.parse_args()
    cutoff = cutoff_time(args.cutoff)
    if not args.trial and datetime.now(VN) < cutoff:
        parser.error("Chưa đến giờ chốt. Dùng --trial.")
    if args.xlsx:
        if not args.trial:
            parser.error("Phiếu chính thức cần đọc trực tiếp từ Drive.")
        data, revision = args.xlsx.read_bytes(), "local"
    else:
        import google.auth
        from googleapiclient.discovery import build as connect
        service = connect("drive", "v3", credentials=google.auth.default()[0], cache_discovery=False)
        data, revision = fetch_sheet(service, None if args.trial else cutoff)
    build(args.root, data, revision, None if args.trial else cutoff.isoformat(), args.trial)


if __name__ == "__main__":
    main()
