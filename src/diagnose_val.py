"""A vòng 1 từ cache và chẩn đoán E2 của B trên val."""

import argparse
from collections import Counter
import filecmp
import json
from pathlib import Path
import re
from time import perf_counter
import traceback

from .config import DRIVE_ROOT, FIELDS, LABEL2ID
from .eval_detection import iou
from .evaluate import evaluate, load_jsonl, make_run_dir, write_csv
from .method_a_ppocr import apply_rules, cached_split
from .method_b_yolo_vietocr import detect, join_detections, make_reader, recognize_regions
from .preprocess import read_image
from .rules_a import AMOUNT, EXCLUDED, NEGATIVE_CUE, TOTAL_KEYS, bbox, line_prefix, normalized, phrase
from .text_utils import clean
from .validate_methods import fmt, report, save_scores


def train_profile(gt, cache):
    tables = {group: Counter() for group in ("TOTAL_COST", "TIMESTAMP", "GT_KHAC_CO_SO_TIEN", "OCR_NGOAI_TOTAL_COST")}
    positives, negatives = Counter(), Counter()

    def pattern(text):
        return re.sub(r"\d+(?:[.,/:h-]\d+)*", "#", text)

    for key, row in gt.items():
        costs = [box["bbox"] for box in row["boxes"] if box["label"] == "TOTAL_COST"]
        for box in row["boxes"]:
            field, text = box["label"], normalized(box["text"])
            if not text:
                continue
            if field in ("TOTAL_COST", "TIMESTAMP"):
                tables[field][pattern(text)] += 1
                if field == "TOTAL_COST":
                    positives[line_prefix(text)] += 1
            elif AMOUNT.search(text):
                tables["GT_KHAC_CO_SO_TIEN"][pattern(text)] += 1
        # GT chỉ gán 4 lớp. Dòng như 'tiền khách trả' thường không có hộp GT.
        for line in cache[key]["lines"]:
            text = normalized(line["text"])
            if AMOUNT.search(text) and not any(iou(bbox(line["polygon"]), cost) >= 0.5 for cost in costs):
                tables["OCR_NGOAI_TOTAL_COST"][pattern(text)] += 1
                prefix = line_prefix(text)
                if NEGATIVE_CUE.search(prefix) and len(prefix.split()) <= 8:
                    negatives[prefix] += 1
    priority = [prefix for prefix, count in positives.most_common() if count >= 2 and 1 < len(prefix.split()) <= 8
                and not NEGATIVE_CUE.search(prefix) and any(phrase(key).search(prefix) for key in TOTAL_KEYS)][:30]
    broad = {"thanh toan", "total", "tong", "cong"}
    priority = list(dict.fromkeys([*(key for key in priority if key not in broad), *TOTAL_KEYS]))
    exclusion = list(dict.fromkeys([*EXCLUDED, *(key for key, _ in negatives.most_common(30) if key not in positives)]))
    return {"priority": priority, "exclude": exclusion}, tables


def wrong_examples(scores, predictions=None):
    lines = []
    for field in FIELDS:
        wrong = [row for row in scores["detail"] if row["field"] == field and not row["match"]]
        lines.append(f"{field}: {len(wrong)} sai. Ví dụ tối đa 5 ảnh.")
        for row in wrong[:5]:
            key = row["image_id"]
            components = ""
            if predictions is not None:
                boxes = [box for box in predictions[key]["boxes"] if box["label"] == field]
                components = " | dòng=" + repr([(box["text"], round(box["conf"], 3)) for box in boxes])
            lines.append(f"- {key}: GT={row['gt']!r} | pred={row['pred']!r}{components}")
    return lines


def run_a(root, gt):
    train_ids, train_cache = cached_split(root, "train", create=False)
    val_ids, val_cache = cached_split(root, "val", create=False)
    train_gt = load_jsonl(root / "data/gt/gt_train.jsonl")
    if set(train_ids) != train_gt.keys():
        raise ValueError("GT train và cache train khác danh sách ảnh.")
    profile, tables = train_profile(train_gt, train_cache)
    output = make_run_dir(root / "results/runs", "A_round1_val")
    (output / "rules_from_train.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = [{"nhom": group, "mau_bo_dau": text, "so_dong": count}
             for group, counts in tables.items() for text, count in counts.most_common(30)]
    if stats:
        write_csv(output / "train_patterns.csv", stats)
    path = output / "A_val.jsonl"
    apply_rules(val_cache, val_ids, path, profile=profile)
    current = evaluate(gt, load_jsonl(path))
    save_scores(output, "A", current)
    baseline_path = root / "preds/A_val.jsonl"
    if not baseline_path.is_file():
        baseline_path = next((path for path in sorted((root / "results/runs").glob("A_val_*/A_val.jsonl"))), baseline_path)
    previous = evaluate(gt, load_jsonl(baseline_path))
    lines = ["A vòng 1/4. Từ khóa lấy từ train. Dự đoán val dùng lại cache.", f"Vòng trước: {baseline_path}",
             "Chỉ số | Vòng trước | Vòng 1 | Chênh lệch"]
    compare = []

    def append_metrics(label, before, after, keys):
        for key in keys:
            old, new = before[key], after[key]
            delta = new - old if old is not None and new is not None else None
            compare.append({"field": label, "metric": key, "before": old, "round1": new, "delta": delta})
            lines.append(f"{label} {key} | {fmt(old)} | {fmt(new)} | {fmt(delta)}")

    append_metrics("ALL", previous["summary"], current["summary"], ("macro_f1", "cer", "exact_match"))
    for before, after in zip(previous["per_field"], current["per_field"], strict=True):
        append_metrics(after["field"], before, after, ("f1", "cer", "exact_match"))
    write_csv(output / "A_round1_vs_baseline.csv", compare)
    lines.extend(wrong_examples(current))
    lines.extend(["Mẫu train đã bỏ dấu. # đại diện cụm số.", "Nhóm | Mẫu | Số dòng"])
    lines.extend(f"{row['nhom']} | {row['mau_bo_dau']} | {row['so_dong']}" for row in stats)
    lines.extend([f"Thứ tự ưu tiên: {profile['priority']}", f"Loại trừ: {profile['exclude']}"])
    report(root, output, lines)


def order_only(gt, pred):
    expected, actual = clean(gt), clean(pred)
    return bool(expected and actual and expected != actual and Counter(expected) == Counter(actual))


def predict_regions(key, image, detections, reader, margin, observer=None):
    try:
        boxes = recognize_regions(image, reader, detections, margin, observe=observer)
        return {"fields": join_detections(boxes), "boxes": boxes, "error": None}
    except Exception as error:
        print(f"Lỗi VietOCR ở {key}: {error}", flush=True)
        traceback.print_exc()
        return {"fields": dict.fromkeys(FIELDS), "boxes": [], "error": f"{type(error).__name__}: {error}"}


def run_b(root, gt):
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("E2 cần Colab GPU cho YOLO và VietOCR.")
    weights = root / "models/yolo/best.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    output = make_run_dir(root / "results/runs", "B_e2_val")
    detector = YOLO(str(weights))
    if detector.names != {index: label for label, index in LABEL2ID.items()}:
        raise ValueError(f"Sơ đồ lớp YOLO không khớp: {detector.names}")
    reader = make_reader(root / "cache/torch")
    margin, conf = 3, 0.25
    source = root / "data/images_pre"
    predictions, oracle = {}, {}
    samples = []
    unusable = Counter()
    for key in gt:
        if Path(key).name != key:
            raise ValueError(f"ID ảnh val không hợp lệ: {key}")
        image = source / key
        training_copy = root / "data/yolo/images/val" / key
        if not filecmp.cmp(image, training_copy, shallow=False):
            raise ValueError(f"Ảnh YOLO val và images_pre khác nhau: {key}")

    def save_example(key, kind, boxes, crops):
        if not boxes or len(samples) >= 3 or sum(sample["source"] == kind for sample in samples) >= 2:
            return
        box, crop = boxes[0], crops[0]
        folder = output / "crops"
        folder.mkdir(exist_ok=True)
        path = folder / f"{len(samples) + 1}_{kind}_{Path(key).stem}.png"
        crop.save(path)
        samples.append({"image_id": key, "source": kind, "bbox": box["bbox"], "field": box["label"],
                        "size": crop.size, "ocr": box["text"], "file": str(path)})

    @torch.inference_mode()
    def collect(key, save):
        torch.cuda.synchronize()
        start = perf_counter()
        try:
            image = read_image(source / key)
        except Exception as error:
            print(f"Không đọc được images_pre tại {key}: {error}", flush=True)
            traceback.print_exc()
            if save:
                elapsed = (perf_counter() - start) * 1000
                row = {"method": "B", "fields": dict.fromkeys(FIELDS), "boxes": [], "latency_ms": elapsed,
                       "error": f"{type(error).__name__}: {error}"}
                predictions[key] = oracle[key] = row
            return
        examples = (lambda boxes, crops: save_example(key, "YOLO", boxes, crops)) if save and len(samples) < 3 else None
        try:
            detections = detect(image, detector, conf, 960)
        except Exception as error:
            print(f"Lỗi YOLO tại {key}: {error}", flush=True)
            traceback.print_exc()
            pred = {"fields": dict.fromkeys(FIELDS), "boxes": [], "error": f"{type(error).__name__}: {error}"}
        else:
            pred = predict_regions(key, image, detections, reader, margin, examples)
        torch.cuda.synchronize()
        elapsed = (perf_counter() - start) * 1000
        clock = perf_counter()
        height, width = image.shape[:2]
        truth = []
        for box in gt[key]["boxes"]:
            x1, y1, x2, y2 = box["bbox"]
            if min(width, x2) <= max(0, x1) or min(height, y2) <= max(0, y1):
                if save:
                    unusable[box["label"]] += 1
                continue
            truth.append((box["bbox"], LABEL2ID[box["label"]], 1.0))
        examples = (lambda boxes, crops: save_example(key, "GT", boxes, crops)) if save and len(samples) < 3 else None
        labeled = predict_regions(key, image, truth, reader, margin, examples)
        torch.cuda.synchronize()
        if save:
            predictions[key] = dict(pred, method="B", latency_ms=elapsed)
            oracle[key] = dict(labeled, method="B", latency_ms=(perf_counter() - clock) * 1000)

    for key in list(gt)[:10]:
        collect(key, False)
    for index, key in enumerate(gt, 1):
        collect(key, True)
        if index % 20 == 0:
            print(f"E2: {index}/{len(gt)} ảnh val", flush=True)
    scores, upper = evaluate(gt, predictions), evaluate(gt, oracle)
    save_scores(output / "yolo_crops", "B", scores, predictions)
    save_scores(output / "gt_crops", "B", upper, oracle, shared_latency=True)
    lines = ["B val: cố định conf=0,25, lề 3 px, imgsz=960 và ghép (a) cho cả hai đường.",
             "Crop lấy từ data/images_pre, chuyển cv2 BGR→RGB trước Image.fromarray.",
             "Đã đối chiếu từng byte của images_pre với bản sao YOLO val. Cả hai đường dùng chung hàm crop và VietOCR.",
             f"Hộp GT nằm hoàn toàn ngoài ảnh: {dict(unusable)}. Các trường tương ứng vẫn được chấm.",
             "Trường | CER hộp GT | CER hộp YOLO | Sai chỉ khác thứ tự ký tự"]
    rows = []
    for raw, gold in zip(scores["per_field"], upper["per_field"], strict=True):
        field = raw["field"]
        count = sum(order_only(item["gt"], item["pred"]) for item in scores["detail"] if item["field"] == field)
        rows.append({"field": field, "cer_gt_crops": gold["cer"], "cer_yolo_crops": raw["cer"], "order_only": count})
        lines.append(f"{field} | {fmt(gold['cer'])} | {fmt(raw['cer'])} | {count}")
    write_csv(output / "E2_val.csv", rows)
    lines.append(f"CER tổng hộp GT={fmt(upper['summary']['cer'])}, hộp YOLO={fmt(scores['summary']['cer'])}. "
                 f"Macro F1 B={fmt(scores['summary']['macro_f1'])}.")
    lines.extend(f"Crop {sample['source']} {sample['image_id']} {sample['field']}: bbox={sample['bbox']}, "
                 f"size={sample['size']}, OCR={sample['ocr']!r} | {sample['file']}" for sample in samples)
    if len(samples) != 3:
        lines.append(f"Có {len(samples)}/3 crop mẫu hợp lệ.")
    lines.extend(wrong_examples(scores, predictions))
    report(root, output, lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--method", choices=("A", "B"), required=True)
    args = parser.parse_args()
    gt = load_jsonl(args.drive_root / "data/gt/gt_val.jsonl")
    (run_a if args.method == "A" else run_b)(args.drive_root, gt)


if __name__ == "__main__":
    main()
