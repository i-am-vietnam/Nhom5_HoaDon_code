"""10.12. Chỉ đọc nhãn hiệu chỉnh và các dự đoán đã lưu."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from rapidfuzz.distance import Levenshtein

from .config import DRIVE_ROOT, FIELDS
from .evaluate import clean, evaluate, load_jsonl, paired_images, precision_recall, ratio, validate_method
from .normalize_business import csv_content, normalize
from .prepare_data import write_new
from .supplement_v24 import labels as corrected, sources
from .test_v21 import digest
from .thay_data import labels, parsed_record
from .thay_score import text

MC, SEEN, UNSEEN, E4, TEACHER = "test", "test_seen", "test_unseen", "e4", "thay_test_sach"
SIZES = {MC: 115, SEEN: 41, UNSEEN: 39, E4: 30, TEACHER: 177}
MODELS = ("A", "B", "C", "C21", "C23", "C24", "R3")
VALUE = ("SELLER", "ADDRESS", "date", "total_cost_vnd")
METRICS = ("precision", "recall", "f1")
COUNTS = ("gt_fields", "pred_fields", "tp", "fp", "fn", "blank", "extra")


def index(path):
    rows = json.loads(path.read_bytes())
    result = {r["image_id"]: r for r in rows}
    if len(rows) != len(result):
        raise ValueError(f"Trùng ảnh {path}")
    return result


def group_inputs(root, split, checked):
    if split == MC:
        gt = load_jsonl(checked("data/gt/gt_test_v2.jsonl"))
    else:
        _, gt = corrected(checked, split)
        if split != E4:
            saved = root/f"data/gt/gt_moi_{split}_v2.jsonl"
            if saved.exists() and load_jsonl(saved) != gt:
                raise ValueError(f"Nhãn hiệu chỉnh không khớp {split}")
        else:
            gt = {k: dict(image_id=k, fields={f: None if r["status"] == "unreadable_"+f.lower()
                                              else r[f] for f in FIELDS}) for k, r in gt.items()}
    pred = {}
    for m in MODELS[:-1]:
        suffix = split if split in (MC, E4) else "moi" if m in ("A", "B", "C") else "moi_"+split
        rows = load_jsonl(checked(f"preds/{m}_{suffix}.jsonl"))
        if suffix == "moi":
            rows = {k: rows[k] for k in gt}
        paired_images(gt, rows)
        validate_method(rows, m)
        pred[m] = rows
    return gt, pred, index(checked(f"exports/v24_{split}.json"))


def teacher_inputs(root, csv_path):
    done = json.loads((root/"logs/thay_done.json").read_bytes())
    meta = json.loads((root/"logs/thay_data.json").read_bytes())
    if digest(csv_path) != meta["sha256"]["test.csv"] or done["clean"] != SIZES[TEACHER]:
        raise ValueError("Sai nguồn nhãn hoặc tập sạch 10.11a")
    rows = {r["filename"]: r for r in labels(csv_path, test=True)}
    with (root/"results/thay_test_sach.csv").open(encoding="utf-8-sig", newline="") as f:
        keys = [r["filename"] for r in csv.DictReader(f) if r["sach"] == "True"]
    if len(keys) != len(set(keys)):
        raise ValueError("Trùng tên ảnh tập sạch")
    gt = {k: dict(image_id=k, fields=rows[k]["raw"]) for k in keys}
    pred = {}
    for m in MODELS:
        path = root/f"exports/thay_test_{m}.json"
        if m == "C21" and not path.exists():
            continue
        saved = index(path)
        if m in ("C23", "C24", "R3"):
            paired_images(gt, saved)
        if m == "R3":
            return gt, pred, saved
        pred[m] = {k: dict(image_id=k, fields=saved[k]["raw"], latency_ms=saved[k]["ms"],
                           error=saved[k]["error"], method=m) for k in keys}


def values(row, split, *, target=False, fused=None):
    raw = row["fields"]
    if target and split == E4:
        v = dict(date=raw["TIMESTAMP"], time=None, total_cost_vnd=raw["TOTAL_COST"])
    else:
        v = parsed_record(row) if split == TEACHER else normalize(row)
    if fused is not None:
        if fused["raw"] != raw:
            raise ValueError("R3 khác dự đoán thô C24")
        v.update(date=fused["date"], total_cost_vnd=fused["total_cost_vnd"])
    return {f: clean(raw[f]) for f in FIELDS[:2]} | {f: v[f] for f in ("date", "time", "total_cost_vnd")}


def prf(tp, fp, fn):
    p, r = precision_recall(tp, fp, fn)
    return dict(precision=p, recall=r, f1=ratio(2*tp, 2*tp+fp+fn) or 0.0)


def count(pairs):
    n_gt = sum(a is not None for a, b in pairs)
    n_pred = sum(b is not None for a, b in pairs)
    tp = sum(a is not None and a == b for a, b in pairs)
    fp, fn = n_pred-tp, n_gt-tp
    return dict(gt_fields=n_gt, pred_fields=n_pred, tp=tp, fp=fp, fn=fn,
                blank=sum(a is not None and b is None for a, b in pairs),
                extra=sum(a is None and b is not None for a, b in pairs), **prf(tp, fp, fn))


def total(fields):
    counts = {key: sum(r[key] for r in fields) for key in COUNTS}
    macro = {k: mean(r[k] for r in fields) for k in METRICS}
    micro = prf(counts["tp"], counts["fp"], counts["fn"])
    return dict(field="ALL", **counts, **macro,
                **{"macro_"+k: v for k, v in macro.items()}, **{"micro_"+k: v for k, v in micro.items()})


def raw_scores(gt, pred):
    result = evaluate(gt, pred)
    fields = []
    for entry in result["per_field"]:
        part = [r for r in result["detail"] if r["field"] == entry["field"]]
        info = count([(r["gt"], r["pred"]) for r in part])
        if any(info[k] != entry[k] for k in (*METRICS, "tp", "fp", "fn")):
            raise ValueError("Không khớp bộ chấm cấp 1")
        soft = sum(r["gt"] is not None and 10*r["distance"] <= len(r["gt"]) for r in part)
        fields.append(dict(field=entry["field"], **info, cer=entry["cer"],
                           soft_match=ratio(soft, entry["gt_fields"])))
    summary = result["summary"]
    fields.append(dict(total(fields), cer=summary["cer"], receipt_accuracy=summary["receipt_accuracy"],
                       eligible_receipts=summary["eligible_receipts"], correct_receipts=summary["correct_receipts"]))
    return fields


def joint(gt, pred, fields):
    def complete(r):
        values = tuple(r[f] for f in fields)
        return values if None not in values else None
    return count([(complete(gt[k]), complete(pred[k])) for k in gt])


def reference_cer(split, gt, pred, field):
    convert = text if split == TEACHER else lambda s: (clean(s) or "").casefold()
    pairs = [(convert(gt[k]["fields"][field]), convert(pred[k]["fields"][field])) for k in gt]
    return ratio(sum(Levenshtein.distance(a, b) for a, b in pairs if a), sum(len(a) for a, b in pairs))


def value_scores(split, gt, pred, target, actual):
    external = split in (E4, TEACHER)
    refs = {f+"_cer": reference_cer(split, gt, pred, f) for f in FIELDS[:2]} if external else {}
    rows = []
    for field in (*VALUE, "time"):
        if external and field in FIELDS[:2]:
            continue
        pairs = [(target[k][field], actual[k][field]) for k in gt]
        if split == E4 and field == "time":
            rows.append(dict(field=field, status="Không có nhãn giờ", **refs))
            continue
        rows.append(dict(field=field, **count(pairs), **refs))
    if not external:
        rows.append(total(rows[:4]))
    hour = next(row for row in rows if row["field"] == "time")
    for row in rows:
        if row["field"] in ("date", "ALL"):
            row.update({"time_"+k: hour.get(k) for k in ("gt_fields", "pred_fields", *METRICS)})
    return rows


def receipt(split, gt, pred, target, actual, times):
    both = joint(target, actual, VALUE[2:])
    full = joint(target, actual, VALUE)
    row = dict(n=len(gt), **{"pair_"+k: v for k, v in both.items()},
               day_money_pct=ratio(100*both["tp"], both["gt_fields"]),
               latency_n=sum(t is not None for t in times),
               ms=mean(times) if all(t is not None for t in times) else None)
    if split != E4:
        raw = joint({k: {f: clean(v) for f, v in r["fields"].items()} for k, r in gt.items()},
                    {k: {f: clean(v) for f, v in r["fields"].items()} for k, r in pred.items()}, FIELDS)
        row.update(cap1_n=raw["gt_fields"], cap1_ok=raw["tp"], cap1_pct=ratio(100*raw["tp"], raw["gt_fields"]))
    row.update(cap2_n=full["gt_fields"], cap2_ok=full["tp"], cap2_pct=ratio(100*full["tp"], full["gt_fields"]))
    return row


def score(split, gt, models, fused):
    if len(gt) != SIZES[split]:
        raise ValueError(f"Sai số ảnh {split}")
    paired_images(gt, fused)
    target = {k: values(r, split, target=True) for k, r in gt.items()}
    one, two, bills = [], [], []
    for m in MODELS:
        base = dict(split=split, method=m, status="OK")
        if m == "C21" and m not in models and split == TEACHER:
            base["status"] = "Không có dự đoán 10.11a"
            two.extend(dict(base, field=f) for f in ("date", "total_cost_vnd", "time"))
            bills.append(dict(base, n=len(gt)))
            continue
        combo = m == "R3"
        pred = models["C24" if combo else m]
        paired_images(gt, pred)
        actual = {k: values(p, split, fused=fused[k] if combo else None) for k, p in pred.items()}
        if not combo and split not in (E4, TEACHER):
            one.extend(dict(base, **r) for r in raw_scores(gt, pred))
        two.extend(dict(base, **r) for r in value_scores(split, gt, pred, target, actual))
        times = []
        for k in gt:
            parts = [models[j][k]["latency_ms"] for j in (("A", "B", "C24") if combo else (m,))]
            times.append(sum(parts) if None not in parts else None)
        bills.append(dict(base, **receipt(split, gt, pred, target, actual, times)))
    return one, two, bills


def csv_table(rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    return csv_content([keys | row for row in rows])


def verify_teacher(root, two, bills):
    done = json.loads((root/"logs/thay_done.json").read_bytes())
    previous = {r["ban"]: r for r in done["totals"] if r["tap"] == TEACHER and r["theo"] == "all"}
    for r in two:
        if r["status"] != "OK":
            continue
        old = previous[r["method"]]
        key = {"date": "ngay", "time": "gio", "total_cost_vnd": "tien"}[r["field"]]
        if (r["gt_fields"] != old[key+"_n"] or round(100*r["recall"], 4) != old[key+"_pct"]
                or r["SELLER_cer"] != old["seller_cer"] or r["ADDRESS_cer"] != old["address_cer"]):
            raise ValueError(f"Không khớp biên bản 10.11a ở {r['method']} {key}")
    for r in bills:
        if r["status"] == "OK":
            old = previous[r["method"]]
            if round(r["day_money_pct"], 4) != old["ngay_tien_pct"] or r["ms"] != old["ms"]:
                raise ValueError(f"Sai tỷ lệ hoặc thời gian 10.11a ở {r['method']}")


def run(root, dest, teacher_csv):
    from .prf_report import report
    checked, _ = sources(root)
    a, b, c = [], [], []
    for split in SIZES:
        inputs = teacher_inputs(root, teacher_csv) if split == TEACHER else group_inputs(root, split, checked)
        one, two, bills = score(split, *inputs)
        if split == TEACHER:
            verify_teacher(root, two, bills)
        if split == MC:
            gt, pred, _ = inputs
            example = next((k, r["fields"]["TOTAL_COST"], pred["C24"][k]["fields"]["TOTAL_COST"],
                            normalize(r)["total_cost_vnd"]) for k, r in gt.items()
                           if clean(r["fields"]["TOTAL_COST"]) != clean(pred["C24"][k]["fields"]["TOTAL_COST"])
                           and normalize(r)["total_cost_vnd"] is not None
                           and normalize(r)["total_cost_vnd"] == normalize(pred["C24"][k])["total_cost_vnd"])
        a.extend(one)
        b.extend(two)
        c.extend(bills)
    outputs = {f"bang_{n}.csv": csv_table(rows) for n, rows in (("prf_cap1", a), ("prf_cap2", b), ("hoa_don", c))}
    outputs["BAO_CAO_10_12.md"] = report(a, b, c, example).encode()
    for name, content in outputs.items():
        write_new(dest/name, content)
    print("BAO CAO 10.12", dest, len(a), len(b), len(c))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--teacher-csv", type=Path)
    args = parser.parse_args()
    run(args.root, args.out or args.root/"results", args.teacher_csv or args.root/"test.csv")


if __name__ == "__main__":
    main()
