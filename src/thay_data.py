"""Kiểm kê trên Colab và lập danh sách trước suy luận."""
import csv
from hashlib import sha256
from datetime import date, datetime, time
import re
import unicodedata
import json
from pathlib import Path
import shutil
import subprocess
from collections import Counter

import cv2

from .apply_gt_v2 import revised
from .apply_kiem_tra_test import verified_gt
from .build_dot2 import LOG, TRAIN
from .build_gt_moi import json_bytes, verify
from .compare_val_108 import SIGNATURE, truths
from .config import FIELDS
from .demo import load_policy
from .donut_v23_train import samples
from .donut_v24_train import LOCK, EPOCHS, SIZE
from .evaluate import load_jsonl
from .moi_filter import compare_sale, fingerprint, transaction
from .normalize_business import normalize, csv_content
from .preprocess import preprocess, read_image
from .review_dot2 import full_rows
from .test_v21 import EXCLUDE, digest, publish
from .thay_score import DIMS, groups

FOLDER_HASH = "cfc78a8e70112cd669e587e01fad8e92390a060ed178c210f5882aa21eeb7f2f"
FILES = ("Test/test.rar", "Reality/reality.rar", "test.csv", "train.csv")
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def source(mount, files=FILES):
    shortcut = mount/"MyDrive"/"Du_lieu_thay"
    hidden = mount/".shortcut-targets-by-id"
    parents = [shortcut]
    if hidden.is_dir():
        parents.extend(p for p in hidden.iterdir() if sha256(p.name.encode()).hexdigest() == FOLDER_HASH)
    for parent in parents:
        if parent.is_dir():
            for folder in [parent, *(p for p in parent.iterdir() if p.is_dir())]:
                if (any(sha256(p.encode()).hexdigest() == FOLDER_HASH for p in folder.resolve().parts)
                        and all((folder/f).is_file() for f in files)):
                    return folder
    raise FileNotFoundError("Mở thư mục gốc thầy chia sẻ → Sắp xếp → "
                            "Thêm lối tắt vào Drive → MyDrive, đặt tên Du_lieu_thay. "
                            "Gắn lại Drive bằng đúng tài khoản, kiểm tra quyền xem Test và Reality.")


def extract(archive, dest):
    names = subprocess.run(["unrar", "lb", "-p-", str(archive)], capture_output=True,
                           text=True, check=True).stdout.splitlines()
    for name in names:
        path = Path(name.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Đường dẫn không an toàn trong RAR.")
    dest.mkdir()
    subprocess.run(["unrar", "x", "-ai", "-o-", "-p-", "-idq", str(archive), str(dest)+"/"], check=True)
    if any(p.is_symlink() for p in dest.rglob("*")):
        raise ValueError("Không sử dụng liên kết trong RAR.")


DATE = re.compile(
    r"(?<!\d:)(?<!\d)(?:(\d{4})\s*-\s*(\d{1,2})\s*-\s*(\d{1,2})"
    r"|(\d{1,2})\s*([./-])\s*(\d{1,2})\s*\5\s*(\d{4}|\d{2})"
    r"|(\d{1,2})\s*(?:tháng|thg)\s*(\d{1,2})\s*(?:năm|,)\s*(\d{4}|\d{2}))(?!\d)",
    re.IGNORECASE)
CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\d:])"
                   r"|-\s*(\d{1,2})\s+(\d{2})(?![\d:])")


def parse_thay_timestamp(s):
    """Lấy mốc đầu, kiểm riêng ngày và giờ. Giữ giờ như in kể cả SA/CH."""
    value = unicodedata.normalize("NFC", str(s or ""))
    day = hour = None
    match = DATE.search(value)
    if match:
        if match[1]:
            y, m, d = match.group(1, 2, 3)
        elif match[4]:
            d, m, y = match.group(4, 6, 7)
        else:
            d, m, y = match.group(8, 9, 10)
        try:
            day = date(int(y) + (2000 if len(y) == 2 else 0), int(m), int(d)).isoformat()
        except ValueError:
            pass
    # Không nhận nhầm phần cuối ngày có dấu gạch và khoảng trắng là giờ.
    clock = CLOCK.search(DATE.sub("#", value))
    if clock:
        h, minute = clock.group(1, 2) if clock[1] else clock.group(4, 5)
        try:
            hour = time(int(h), int(minute), int(clock[3] or 0)).isoformat(timespec="minutes")
        except ValueError:
            pass
    return day, hour


def parsed_record(record):
    item = normalize(record)
    item["date"], item["time"] = parse_thay_timestamp(record["fields"].get("TIMESTAMP"))
    return item


def sale_key(record):
    _, amount, seller = transaction(record)
    return parse_thay_timestamp(record["fields"].get("TIMESTAMP"))[0], amount, seller


def label(row):
    key = row["filename"].strip()
    if not key or Path(key).name != key or "\\" in key:
        raise ValueError("filename không hợp lệ")
    fields = {f: (str(row[f.lower()]).strip() or None) if row[f.lower()] is not None else None for f in FIELDS}
    record = dict(image_id=key, fields=fields)
    item = parsed_record(record)
    item.update(filename=key, seller=fields["SELLER"], address=fields["ADDRESS"],
                sale=sale_key(record))
    day = item["date"]
    item["era"] = ("<=2021" if day[:4] <= "2021" else "2022+") if day else "unknown"
    for field in ("bucket", DIMS[0]):
        item[field] = (row.get(field) or "").strip() or "unknown"
    if fields["TOTAL_COST"] and item["total_cost_vnd"] is None:
        raise ValueError(f"Kiểm tra định dạng total_cost ở {key}")
    return item


def read_records(path):
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book:
                cells = sheet.values
                header = next(cells, ())
                if "filename" in header:
                    for row in cells:
                        if any(row):
                            yield dict(zip(header, row))
        finally:
            book.close()
    elif suffix == ".json":
        data = json.loads(path.read_bytes())
        yield from data if isinstance(data, list) else [data]
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if suffix == ".jsonl":
                yield from (json.loads(line) for line in stream if line.strip())
            else:
                yield from csv.DictReader(stream, delimiter="," if suffix == ".csv" else "\t")


def labels(path, test=False):
    required = {"filename", *(f.lower() for f in FIELDS)}
    if test:
        required.update(["bucket", DIMS[0], "split"])
    rows = []
    for row in read_records(path):
        if missing := required.difference(row):
            raise ValueError(f"{path.name} thiếu {sorted(missing)}")
        r = {k: (v.strftime("%d/%m/%Y %H:%M") if isinstance(v, datetime)
                 else "" if v is None else str(v)) for k, v in row.items()}
        if test and r["split"].strip().lower() != "test":
            raise ValueError("test.csv có dòng ngoài test")
        rows.append(label(r))
    if not rows:
        raise ValueError(f"Không tìm thấy dòng nhãn trong {path.name}")
    if len({r["filename"].casefold() for r in rows}) != len(rows):
        raise ValueError(f"Trùng filename trong {path.name}")
    return rows


def inventory(folder, rows):
    files = sorted(p for p in folder.rglob("*") if p.is_file() and "__MACOSX" not in p.parts)
    images = {}
    sizes = Counter()
    for path in files:
        if path.suffix.lower() in IMAGES and not path.name.startswith("._"):
            key = path.name
            if key in images:
                if rows:
                    raise ValueError(f"Trùng tên tệp ảnh trong {folder.name}: {key}")
                key = sha256(path.relative_to(folder).as_posix().encode()).hexdigest()+path.suffix
            images[key] = path
            h, w = read_image(path).shape[:2]
            sizes[f"{w}x{h}"] += 1
    keys = {r["filename"] for r in rows}
    info = dict(images=len(images), sizes=dict(sizes), missing=sorted(keys-images.keys()),
                paths={k: v.relative_to(folder).as_posix() for k, v in images.items()},
                extra=sorted(images.keys()-keys) if rows else [],
                files=[p.relative_to(folder).as_posix() for p in files])
    return images, info


def timestamp_audit(path):
    counts = dict(rows=0, blank=0, missing_date=0, missing_time=0, both_missing=0)
    examples = {"date": [], "time": []}
    for n, row in enumerate(read_records(path), 2):
        if "timestamp" not in row:
            raise ValueError(f"{path.name} thiếu cột timestamp")
        value = (row["timestamp"] or "").strip()
        day, hour = parse_thay_timestamp(value)
        counts["rows"] += 1
        counts["blank"] += not value
        counts["missing_date"] += day is None
        counts["missing_time"] += hour is None
        counts["both_missing"] += day is None and hour is None
        for field, parsed in (("date", day), ("time", hour)):
            if value and parsed is None and len(examples[field]) < 20:
                examples[field].append(dict(line=n, timestamp=value))
    return dict(**counts, examples=examples)


def output_root(root):
    info = root/"logs/thay_timestamp.json"
    if info.exists() and json.loads(info.read_bytes())["legacy"]:
        return root/"thay_10_11a"
    return root


def stage(root, work, folder):
    meta = dict(folder_id_sha256=FOLDER_HASH, sha256={})
    for name in FILES:
        dest = work/Path(name).name
        shutil.copyfile(folder/name, dest)
        meta["sha256"][name] = digest(dest)
        if dest.suffix == ".rar":
            extract(dest, work/dest.stem)
    log = root/"logs/thay_timestamp.json"
    legacy = (output_root(root) != root if log.exists() else (root/"results/thay_test_loc.csv").exists())
    audit = {s: timestamp_audit(work/f"{s}.csv") for s in ("test", "train")}
    publish(log, json_bytes(dict(legacy=legacy, splits=audit)))
    rows = labels(work/"test.csv", True)
    real = work/"reality"
    candidates = sorted(p for p in real.rglob("*") if p.suffix.lower() in
                        {".csv", ".xlsx", ".json", ".jsonl", ".tsv", ".txt"} and "__MACOSX" not in p.parts
                        and p.stem.lower() != "readme" and not p.name.startswith("._"))
    actual = [r for path in candidates for r in labels(path)]
    if len({r["filename"] for r in actual}) != len(actual):
        raise ValueError("Nhãn Reality trùng ảnh")
    images, meta["test"] = inventory(work/"test", rows)
    reality, meta["reality"] = inventory(real, actual)
    meta.update(test_rows=len(rows), reality_rows=len(actual))
    publish(root/"logs/thay_data.json", json_bytes(meta))
    for part in ("test", "reality"):
        info = meta[part]
        print(part, info["images"], "ảnh,", len(info["sizes"]), "kích thước, thiếu",
              len(info["missing"]), "thừa", len(info["extra"]))
    if len(rows) != 636 or meta["test"]["missing"] or not reality or meta["reality"]["missing"]:
        raise ValueError("Kiểm tra logs/thay_data.json trước khi chạy.")
    return rows, images, actual, reality


def references(root):
    for split in ("train", "val"):
        verify(root, split)
    old, new, _ = truths(root)
    gt = root/"data/gt"
    mc = load_jsonl(gt/"gt_train.jsonl")
    first = load_jsonl(gt/"gt_moi_train.jsonl")
    report = json.loads((root/LOG).read_bytes())
    if digest(root/TRAIN) != report["train_sha256"]:
        raise ValueError("Sai dữ liệu đợt 2")
    second = load_jsonl(root/TRAIN)
    full = full_rows(second, report)
    if (len(mc), len(first), len(full)) != (924, 135, 304) or EXCLUDE not in first:
        raise ValueError("Sai tập tham chiếu")
    # Tính cả ảnh từng qua lượt thử trước khi rà nhãn đợt 2.
    base = {k: v for k, v in first.items() if k != EXCLUDE}
    lock_hash = sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    signature = ["v2.4", lock_hash, EPOCHS, SIZE, revised(mc, {}), revised(base | full, {}), new]
    if sha256(json_bytes(signature)).hexdigest() != SIGNATURE:
        raise ValueError("Sai chữ ký train/val v2.4")
    probe = samples(mc, base | second, True)
    seen = first | full | {k: second[k] for k in probe if k in second} | old["moi"]
    tests = verified_gt(root)
    human = first | full | old["moi"] | tests["test_seen"] | tests["test_unseen"]
    if len(human) != 135+304+25+41+39:
        raise ValueError("Giao tập mới")
    return (mc | old["mc"], revised(mc, {}) | new["mc"]), (seen, revised(seen, {})), tests, human


def ref_index(root, versions, directory):
    sales = {}
    hashes = []
    for k in versions[0]:
        hashes.append(fingerprint(read_image(root/directory/k)))
        for records in versions:
            sale = sale_key(records[k])
            sales.setdefault(sale[:2], set()).add(sale)
    return sales, hashes


def match(sale, index):
    for ref in index.get(sale[:2], ()):
        _, same, cer = compare_sale(sale, ref, reference=True)
        if same and (cer is None or cer <= .5):
            return True
    return False


def select(rows, names, tests, mc, new, codes):
    audit, rest, clean, extended = [], [], [], []
    names = {k.casefold() for k in names}
    for r in rows:
        k = r["filename"]
        name = k.casefold() in names
        old = match(r["sale"], mc[0])
        recent = match(r["sale"], new[0])
        suspect = any((codes[k] ^ h).bit_count() <= 6 for h in mc[1]+new[1])
        group = next((s for s in tests if k in tests[s]), "")
        if not name:
            rest.append(r)
            if not old and not recent:
                clean.append(r)
        if not old:
            extended.append(r)
        audit.append(dict(filename=k, **{d: r[d] for d in DIMS}, trong_test_nhom=group,
                          trung_ten=name, trung_mc=old, trung_moi=recent, nghi_dhash=suspect,
                          sach=not (name or old or recent), mo_rong=not old))
    stages = dict(goc=rows, sau_a=rest, thay_test_sach=clean, v10_mo_rong=extended)
    counts = [dict(buoc=s, theo=d, nhom=v, n=len(g)) for s, part in stages.items() for d, v, g in groups(part)]
    return clean, extended, counts, audit


def prepare(root, work, folder):
    rows, images, actual, reality = stage(root, work, folder)
    mc, new, tests, human = references(root)
    policy = load_policy(root)
    codes = {}
    for part, paths in (("test_pre", images), ("reality_pre", reality)):
        dest = work/part
        dest.mkdir()
        for k, path in paths.items():
            image, meta = preprocess(read_image(path), **policy)
            if meta["rotation"] or meta["status"] == "warped":
                if not cv2.imwrite(str(dest/k), image):
                    raise IOError(k)
            else:
                shutil.copyfile(path, dest/k)
            if part == "test_pre":
                codes[k] = fingerprint(read_image(dest/k))
    clean, extended, counts, audit = select(rows, new[0], tests, ref_index(root, mc, "data/images_pre"),
                                            ref_index(root, new, "data/moi/images_pre"), codes)
    out = output_root(root)
    for name, data in (("loc", audit), ("so_luong", counts)):
        publish(out/f"results/thay_test_{name}.csv", csv_content(data))
    publish(out/"results/thay_test_sach.csv", csv_content([r for r in audit if r["sach"]])
            if clean else csv_content(audit).split(b"\n", 1)[0]+b"\n")
    print("Sau lọc", {r["buoc"]: r["n"] for r in counts if r["theo"] == "all"})
    checked = {k: dict(parsed_record(r), seller=r["fields"]["SELLER"], address=r["fields"]["ADDRESS"])
               for k, r in human.items()}
    return rows, clean, extended, actual, sorted(reality), counts, checked
