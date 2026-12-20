"""E4 ngoài MC-OCR. Chỉ lưu chỉ số và mã ảnh trong bảng chi tiết."""
import argparse
from collections import Counter
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook
from rapidfuzz.distance import Levenshtein

from .config import DRIVE_ROOT, FIELDS
from .evaluate import load_jsonl, paired_images, ratio, validate_method, write_csv
from .normalize_business import normalize
from .text_utils import clean

CONDITIONS = ("ro", "nghieng", "bong", "loa", "nhau")
COLUMNS = ("file_name", "receipt_id", "condition", "seller", "address", "timestamp", "total_cost", "status")


def labels(data):
    sheet = load_workbook(BytesIO(data), read_only=True, data_only=True)["test_image"]
    header, *rows = sheet.values
    print(header)
    for row in rows[:5]:
        print(row if row[1] != "hd3" else row[0])
    if header != COLUMNS:
        raise ValueError("Khác cấu trúc test_image.xlsx đã kiểm tra.")
    result = {}
    for name, receipt, condition, seller, address, day, amount, status in rows:
        if (name != f"{receipt}_{condition}.jpg" or name in result or
                status not in {"ok", *("unreadable_"+f.lower() for f in FIELDS)} or
                not isinstance(day, datetime) or not isinstance(amount, int) or
                not clean(seller) or not clean(address)):
            raise ValueError(f"Kiểm tra nhãn {name}")
        result[name] = dict(condition=condition, status=status, SELLER=seller, ADDRESS=address,
                            TIMESTAMP=day.date().isoformat(), TOTAL_COST=amount)
    if set(result) != {f"hd{i}_{c}.jpg" for i in range(1, 7) for c in CONDITIONS}:
        raise ValueError("Cần đúng 6 hóa đơn × 5 điều kiện.")
    print(Counter(r["status"] for r in result.values()))
    return result


def prepare(root):
    import cv2
    from .demo import load_policy
    from .prepare_data import write_new
    from .preprocess import preprocess, read_image

    dest = root / "data/e4"
    policy = load_policy(root)
    stats = Counter()
    with ZipFile(root / "demo/test_ngoai/test.zip") as z:
        workbook = z.read("test/test_image.xlsx")
        truth = labels(workbook)
        write_new(dest / "raw/test_image.xlsx", workbook)
        for key in truth:
            raw = dest / "raw" / key
            content = z.read("test/" + key)
            write_new(raw, content)
            image, meta = preprocess(read_image(raw), **policy)
            stats[meta["status"]] += 1
            stats["rotated"] += bool(meta["rotation"])
            if meta["rotation"] or meta["status"] == "warped":
                ok, encoded = cv2.imencode(".jpg", image)
                if not ok:
                    raise ValueError(key)
                content = encoded.tobytes()
            write_new(dest / "images_pre" / key, content)
            write_new(dest / "transforms" / (key+".json"), json.dumps(meta, allow_nan=False).encode())
    print("E4", len(truth), stats)
    return truth


def infer(root, truth):
    import torch
    from .demo import load_a, load_b, load_c, load_lock
    from .donut_v11 import measure
    from .prepare_data import write_new
    from .run_test import warm_model

    lock = load_lock(root)
    warm = (root / "data/splits/val.txt").read_text(encoding="utf-8-sig").split()
    for method, loader in zip("ABC", (load_a, load_b, load_c)):
        path = root / f"preds/{method}_e4.jsonl"
        if path.exists():
            print("Đọc lại", path)
            continue
        model = loader(root, lock)

        def predict(path):
            if method != "C":
                fields, boxes = model(path)
                return fields, boxes, None
            fields, parsed = model(path, {})
            return (fields, [], None) if parsed else (dict.fromkeys(FIELDS), [], "parse_fail")

        sync = torch.cuda.synchronize
        warm_model(warm, method, lambda k: predict(root / "data/images_pre" / k), sync)
        rows = list(measure(truth, method, lambda k: predict(root / "data/e4/images_pre" / k), sync))
        write_new(path, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows).encode())
        del model
        torch.cuda.empty_cache()


def details(method, truth, pred):
    validate_method(pred, method)
    for key, gt, row in paired_images(truth, pred):
        value = normalize(row)
        item = dict(image_id=key, method=method, condition=gt["condition"], error=int(bool(row["error"])))
        for field in FIELDS:
            excluded = gt["status"] == "unreadable_"+field.lower()
            if field in FIELDS[:2]:
                a = clean(gt[field]).casefold()
                b = (clean(row["fields"][field]) or "").casefold()
                edits = Levenshtein.distance(a, b)
                item[field+"_edits"] = None if excluded else edits
                item[field+"_length"] = None if excluded else len(a)
                item[field+"_cer"] = None if excluded else edits/len(a)
                correct = edits/len(a) <= .1
            else:
                correct = value["date" if field == "TIMESTAMP" else "total_cost_vnd"] == gt[field]
            item[field+"_ok"] = None if excluded else int(correct)
        yield item


def summary(rows):
    out = dict(images=len(rows), errors=sum(r["error"] for r in rows))
    for field in FIELDS:
        valid = [r for r in rows if r[field+"_ok"] is not None]
        out[field+"_excluded"] = len(rows)-len(valid)
        if field in FIELDS[:2]:
            out[field+"_cer"] = ratio(sum(r[field+"_edits"] for r in valid), sum(r[field+"_length"] for r in valid))
        out[field+("_soft_pct" if field in FIELDS[:2] else "_pct")] = ratio(
            100*sum(r[field+"_ok"] for r in valid), len(valid))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--mode", choices=("inspect", "prepare", "run", "score"), default="inspect")
    args = parser.parse_args()
    root = args.root
    if args.mode == "inspect":
        with ZipFile(root / "demo/test_ngoai/test.zip") as z:
            labels(z.read("test/test_image.xlsx"))
        return
    if args.mode == "score":
        truth = labels((root / "data/e4/raw/test_image.xlsx").read_bytes())
    else:
        truth = prepare(root)
        if args.mode == "prepare":
            return
        infer(root, truth)
    totals, groups, all_rows = [], [], []
    for method in ("A", "B", "C"):
        path = root / f"preds/{method}_e4.jsonl"
        rows = list(details(method, truth, load_jsonl(path)))
        totals.append(dict(method=method, **summary(rows)))
        all_rows.extend(rows)
        for c in CONDITIONS:
            groups.append(dict(method=method, condition=c, **summary([r for r in rows if r["condition"] == c])))
    print("BAO CAO E4", totals)
    log = root / "logs/e4_v10.json"
    if not log.exists():
        with log.open("x", encoding="utf-8") as f:
            json.dump(totals, f, indent=2)
    for name, rows in (("tong", totals), ("dieu_kien", groups), ("chi_tiet", all_rows)):
        write_csv(root / f"results/e4_{name}.csv", rows, exclusive=True)


if __name__ == "__main__":
    main()
