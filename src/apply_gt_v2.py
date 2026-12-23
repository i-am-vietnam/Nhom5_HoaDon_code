"""10.7b – kiểm phiếu G4, tạo nhãn song song và chấm dự đoán thô đã lưu."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from openpyxl import load_workbook

from .config import DRIVE_ROOT, FIELDS
from .evaluate import evaluate, load_jsonl, paired_images, validate_method
from .export_gt_v2 import METHODS, OUTPUT, select_rows
from .gt_v2_rules import clean, normalize
from .normalize_business import csv_content
from .phan_loai_loi_khop import classify
from .prepare_data import write_new

SHEET = Path(__file__).resolve().parents[1]/OUTPUT
METRICS = ("macro_f1", "micro_f1", "cer", "precision", "recall", "exact_match",
           "receipt_accuracy", "correct_receipts", "eligible_receipts", "gt_fields", "tp", "fp", "fn")


def decisions(ws, expected, cross):
    rows = iter(ws.values)
    headers = next(rows)
    result = {}
    for i, values in enumerate(rows, 2):
        if all(v is None for v in values):
            continue
        row = dict(zip(headers, values, strict=True))
        key = row["image_id"], row["truong"]
        ref = expected.get(key)
        if not ref or key in result:
            raise ValueError(f"{ws.title} dòng {i} lạ hoặc trùng {key}")
        if (row["nhan_v1"], row["nhan_sau_quy_uoc"], row["nguoi_kiem_cheo"]) != (ref[3], ref[4], ref[14]):
            raise ValueError(f"{key} sai phiếu, nhãn hoặc phân công chéo")
        if not cross and row["nguoi_kiem"] != ref[12]:
            raise ValueError(f"{key} sai người kiểm")
        vote, value = row["ket_luan"], row["gia_tri_dung"]
        if vote == "NHAN_DUNG" and value is None:
            answer = ref[4]
        elif vote == "NHAN_SAI" and isinstance(value, str) and clean(value) and not value.startswith("="):
            answer = None if value.strip() == "TRONG" else normalize(value.strip())
            if answer == ref[4]:
                raise ValueError(f"{key} chọn NHAN_SAI nhưng giá trị không đổi")
        else:
            raise ValueError(f"{ws.title} dòng {i} cần kiểm lại kết luận và giá trị đúng")
        result[key] = (vote, answer)
    if result.keys() != expected.keys():
        raise ValueError(f"Thiếu dòng {expected.keys()-result.keys()}")
    return result


def review(sheet, rows):
    book = load_workbook(sheet, read_only=True)
    try:
        refs = {(r[0], r[2]): r for r in rows}
        main = decisions(book["kiem_tra"], refs, False)
        other = decisions(book["kiem_cheo"], {k: r for k, r in refs.items() if r[14]}, True)
    finally:
        book.close()
    conflicts = [k for k in other if other[k] != main[k]]
    print("Đồng ý kiểm chéo", len(other)-len(conflicts), "/", len(other))
    for k in conflicts:
        print(k, "chính", main[k], "chéo", other[k])
    if conflicts:
        raise ValueError("Dừng, chờ người phụ trách phân xử trước khi ghi gt_v2.")
    return {k: v for k, (vote, v) in main.items() if vote == "NHAN_SAI"}, len(other)


def revised(gt, edits):
    return {k: {**r, "fields": {f: edits.get((k, f), normalize(r["fields"][f])) for f in FIELDS}}
            for k, r in gt.items()}


def labels_bytes(records):
    return b"".join((json.dumps(r, ensure_ascii=False)+"\n").encode() for r in records.values())


def predictions(root, gt):
    preds = {}
    for method in METHODS:
        records = load_jsonl(root/f"preds/{method}_test.jsonl")
        validate_method(records, method)
        paired_images(gt, records)
        preds[method] = records
    for name, export, base in [("v2.2", "v22", "C21"), ("v2.3 kết hợp", "v23", "C23")]:
        saved = json.loads((root/f"exports/{export}_test.json").read_bytes())
        raw = {r["image_id"]: r["raw"] for r in saved}
        if len(saved) != len(gt) or raw != {k: v["fields"] for k, v in preds[base].items()}:
            raise ValueError(f"Trường thô của {name} không khớp {base}")
        preds[name] = {k: {**preds[base][k], "fields": fields} for k, fields in raw.items()}
    return preds


def compare(old, new, preds):
    rows = []
    for method in ("A", "B", "C", "C21", "C23", "v2.2", "v2.3 kết hợp"):
        row = {"method": method}
        for version, gt in (("v1", old), ("v2", new)):
            result = evaluate(gt, preds[method])
            row.update({f"{key}_{version}": result["summary"][key] for key in METRICS})
            for item in result["per_field"]:
                for key in ("f1", "cer", "precision", "recall", "exact_match"):
                    row[f"{item['field']}_{key}_{version}"] = item[key]
        row["delta_macro_f1"] = row["macro_f1_v2"] - row["macro_f1_v1"]
        rows.append(row)
    return rows


def run(root, sheet):
    old = {split: load_jsonl(root/"data/gt"/name) for split, name in
           [("train", "gt_train.jsonl"), ("val", "gt_val_v1.jsonl"), ("test", "gt_test_v1.jsonl")]}
    if (list(map(len, old.values())) != [924, 116, 115] or len(set().union(*old.values())) != 1155
            or any("boxes" not in r for group in old.values() for r in group.values())):
        raise ValueError("Thiếu nhãn gốc đầy đủ hoặc giao tập.")
    gt = old["test"]
    preds = predictions(root, gt)
    edits, checked = review(sheet, select_rows(gt, preds))
    new = {s: revised(group, edits if s == "test" else {}) for s, group in old.items()}
    counts = Counter()
    audit = []
    for (key, field), value in sorted(edits.items()):
        before = normalize(gt[key]["fields"][field])
        kind = "THIEU_NHAN" if before is None else "THUA_NHAN" if value is None else classify(before, value)
        counts[kind, field] += 1
        audit.append(dict(image_id=key, truong=field, sau_quy_uoc=before, da_sua=value, loai=kind))
    types = [dict(loai=t, **{f: counts[t, f] for f in FIELDS}) for t in sorted({k[0] for k in counts})]
    scores = compare(gt, new["test"], preds)
    outputs = {f"data/gt/gt_{s}_v2.jsonl": labels_bytes(group) for s, group in new.items()}
    outputs["results/bang_gt_v2.csv"] = csv_content(scores)
    outputs["results/loai_sua_gt_v2.csv"] = csv_content(types)
    if audit:
        outputs["results/chi_tiet_sua_gt_v2.csv"] = csv_content(audit)
    log = dict(sheet_sha256=sha256(sheet.read_bytes()).hexdigest(), checked=checked, agreed=checked,
               edits=len(edits), images=len({k for k, _ in edits}), types=types,
               files={p: sha256(data).hexdigest() for p, data in outputs.items()})
    outputs["logs/gt_v2.json"] = json.dumps(log, indent=2, ensure_ascii=False).encode()
    for name, data in outputs.items():
        if (root/name).exists() and (root/name).read_bytes() != data:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3 {name}")
    for name, data in outputs.items():
        write_new(root/name, data)
    print("BAO CAO", len(edits), "sửa trên", log["images"], "ảnh", types)
    for row in scores:
        print(row["method"], *(round(row[f"{k}_{v}"], 6) for k in ("macro_f1", "cer", "exact_match") for v in ("v1", "v2")),
              row["correct_receipts_v2"], row["eligible_receipts_v2"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--sheet", type=Path, default=SHEET)
    args = parser.parse_args(argv)
    run(args.root, args.sheet)


if __name__ == "__main__":
    main()
