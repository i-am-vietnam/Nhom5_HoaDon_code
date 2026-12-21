"""Bước 10.2. Chạy trên Colab T4, lưu từng lô và dừng trước gán nhãn."""
import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path, PurePosixPath
from time import perf_counter
from zipfile import ZipFile

import cv2

from .config import DRIVE_ROOT, FIELDS
from .demo import load_a, load_b, load_c, load_lock, load_policy
from .donut_v11 import measure
from .evaluate import load_jsonl, validate_method
from .method_a_ppocr import save_rows
from .moi_filter import assign, external, file_md5, fingerprint, internal, mc_index, review_pairs, waves
from .prepare_data import write_new
from .preprocess import preprocess, read_image

FOLDERS = {"anh_test_1": 318, "anh_test_2": 318, "Tien_suu_tam": 86}


def archive(root):
    path = root / "data/anh_moi_nho.zip"
    if not path.is_file():
        found = list(root.rglob("anh_moi_nho.zip"))
        if len(found) != 1:
            raise FileNotFoundError(f"Cần một tệp anh_moi_nho.zip, tìm thấy {found}")
        path = found[0]
    print("ZIP", path, flush=True)
    return path


def inventory(z):
    items = {}
    for folder, expected in FOLDERS.items():
        content = z.read(f"anh_moi_nho/_kiem_ke_{folder}.csv").decode("utf-8-sig")
        rows = list(csv.DictReader(StringIO(content)))
        if len(rows) != expected:
            raise ValueError(folder)
        for row in rows:
            path = PurePosixPath(row["file"])
            if (path.parent.as_posix() != folder or path.suffix != ".jpg" or path.name in items
                    or "\\" in path.name or len(row["dhash"]) != 16):
                raise ValueError(f"Tên ảnh hoặc dhash không hợp lệ: {path}")
            items[path.name] = dict(folder=folder, raw_hash=int(row["dhash"], 16), md5=row["md5"].strip().lower(),
                                    member="anh_moi_nho/"+row["file"])
    if Counter(n for n in z.namelist() if n.lower().endswith(".jpg")) != Counter(v["member"] for v in items.values()):
        raise ValueError("Ảnh trong ZIP khác kiểm kê.")
    return items


def prepare(root):
    policy = load_policy(root)
    dest = root / "data/moi"
    with ZipFile(archive(root)) as z:
        items = inventory(z)
        for i, (key, item) in enumerate(items.items(), 1):
            path = dest / "raw" / item["folder"] / key
            target = dest / "images_pre" / key
            meta_path = dest / "transforms" / (key+".json")
            content = z.read(item["member"])
            write_new(path, content)
            if not target.exists() or not meta_path.exists():
                original = read_image(path)
                if max(original.shape[:2]) > 2000:
                    raise ValueError(key)
                image, meta = preprocess(original, **policy)
                if meta["rotation"] or meta["status"] == "warped":
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise ValueError(key)
                    content = encoded.tobytes()
                write_new(target, content)
                write_new(meta_path, json.dumps(meta, allow_nan=False).encode())
            image = read_image(target)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            item.update(pre_hash=fingerprint(image), pre_md5=file_md5(target),
                        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if i % 100 == 0:
                print("Tiền xử lý", i, flush=True)
    return items


def infer(root, method, keys):
    import torch

    lock = load_lock(root)
    folder = root / "data/moi/images_pre"
    model = None
    results = {}

    def predict(key):
        path = folder / key
        if method == "C":
            fields, parsed = model(path, {})
            return (fields, [], None) if parsed else (dict.fromkeys(FIELDS), [], "parse_fail")
        fields, boxes = model(path)
        return fields, boxes, None

    for start in range(0, len(keys), 20):
        batch = keys[start:start+20]
        token = hashlib.sha256(json.dumps(batch).encode()).hexdigest()[:16]
        cache = root / f"data/moi/cache/{method}_{start:04}_{token}.jsonl"
        if not cache.exists():
            if model is None:
                model = {"A": load_a, "B": load_b, "C": load_c}[method](root, lock)
            rows = list(measure(batch, method, predict, torch.cuda.synchronize))
            if all(r["error"] not in (None, "parse_fail") for r in rows):
                raise RuntimeError(f"Lỗi toàn bộ lô {method} tại {start}: {rows[0]['error']}")
            save_rows(cache, rows)
            elapsed = sum(r["latency_ms"] for r in rows)
            print(method, start+len(batch), "/", len(keys), "còn khoảng",
                  round(elapsed/len(batch)*(len(keys)-start-len(batch))/60000, 1), "phút", flush=True)
        records = load_jsonl(cache)
        validate_method(records, method)
        if list(records) != batch:
            raise ValueError(f"Lô chưa đủ ảnh: {cache}")
        results.update(records)
    return results


def run(root):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU T4 cho B và C.")
    start = perf_counter()
    items = prepare(root)
    dest = root / "data/moi"
    a = infer(root, "A", sorted(items))
    first = internal(items, a, dest)
    final = external(first, items, a, mc_index(root), dest)
    if not final:
        raise ValueError("Không còn ảnh sau lọc.")
    report = {"goc": len(items), "sau_noi_bo": len(first), "sau_mcocr": len(final)}
    local, mc = review_pairs(dest)
    for stage, removed, suspects in (("noi_bo", items.keys()-set(first), local),
                                     ("mcocr", set(first)-set(final), mc)):
        report[stage] = {}
        for name, keys in (("loai_chac_chan", removed), ("nghi_trung", suspects)):
            counts = Counter(items[k]["folder"] for k in keys)
            report[stage][name] = {folder: counts[folder] for folder in FOLDERS}
    assignments, report["cua_hang_tam"], report["phan_cong"] = assign(final, items, a)
    report["so_anh_theo_dot"] = dict(Counter(waves(assignments).values()))
    write_new(dest / "phan_cong.json", json.dumps(assignments, ensure_ascii=False).encode())
    for method in "ABC":
        rows = a if method == "A" else infer(root, method, final)
        save_rows(root / f"preds/{method}_moi.jsonl", (rows[k] for k in final))
        report["loi_"+method] = sum(rows[k]["error"] is not None for k in final)
        torch.cuda.empty_cache()
    write_new(dest / "bao_cao.json", json.dumps(report, ensure_ascii=False, indent=2).encode())
    print("BAO CAO", report, "Phút chạy phiên này", round((perf_counter()-start)/60, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.prepare_only:
        print("Đã chuẩn bị", len(prepare(args.root)), "ảnh")
    else:
        run(args.root)


if __name__ == "__main__":
    main()
