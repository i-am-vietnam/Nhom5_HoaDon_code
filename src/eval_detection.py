"""Chấm khoanh vùng phương pháp B theo mục 8.4."""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

if __package__:
    from .config import DRIVE_ROOT, FIELDS
    from .evaluate import load_jsonl, make_run_dir, paired_images, precision_recall, validate_method, write_csv
else:
    from config import DRIVE_ROOT, FIELDS
    from evaluate import load_jsonl, make_run_dir, paired_images, precision_recall, validate_method, write_csv


def iou(left, right):
    x0, y0, x1, y1 = left
    a0, b0, a1, b1 = right
    overlap = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
    union = (x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - overlap
    return overlap / union if union else 0.0


def checked_boxes(record, image_id, *, prediction=False):
    boxes = record.get("boxes")
    source = "pred" if prediction else "GT"
    if not isinstance(boxes, list):
        raise ValueError(f"{image_id} ({source}): boxes phải là danh sách.")
    for index, box in enumerate(boxes):
        context = f"{image_id} ({source}), boxes[{index}]"
        if not isinstance(box, dict) or box.get("label") not in FIELDS:
            raise ValueError(f"{context}: label phải thuộc {', '.join(FIELDS)}.")
        coords = box.get("bbox")
        if (not isinstance(coords, list) or len(coords) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in coords)
                or not (coords[0] < coords[2] and coords[1] < coords[3])):
            raise ValueError(f"{context}: bbox phải là [x1, y1, x2, y2] hữu hạn, có diện tích dương.")
        if prediction:
            conf = box.get("conf")
            if type(conf) not in (int, float) or not 0 <= conf <= 1:
                raise ValueError(f"{context}: conf phải là số từ 0 đến 1.")
    return boxes


def summarize(gt_count, pred_count, matched_ious):
    tp = len(matched_ious)
    fp, fn = pred_count - tp, gt_count - tp
    precision, recall = precision_recall(tp, fp, fn)
    return {"gt_boxes": gt_count, "pred_boxes": pred_count, "tp": tp, "fp": fp, "fn": fn,
            "mean_iou": mean(matched_ious) if matched_ious else None,
            "precision_at_50": precision, "recall_at_50": recall}


def match_class(predictions, truth):
    """Trả (chỉ số dự đoán, IoU) cho các cặp đã ghép trong một lớp và một ảnh."""
    remaining = list(truth)
    matches = []
    for index, box in sorted(enumerate(predictions), key=lambda pair: pair[1]["conf"], reverse=True):
        if not remaining:
            break
        overlap, pos = max(((iou(box["bbox"], bbox), pos) for pos, bbox in enumerate(remaining)),
                           key=lambda pair: pair[0])
        if overlap >= 0.5:
            matches.append((index, overlap))
            remaining.pop(pos)
    return matches


def evaluate_detection(gt, pred):
    gt_count, pred_count = Counter(), Counter()
    matched = defaultdict(list)
    for key, truth_row, pred_row in paired_images(gt, pred):
        truth_by_class = defaultdict(list)
        for box in checked_boxes(truth_row, key):
            field = box["label"]
            gt_count[field] += 1
            truth_by_class[field].append(box["bbox"])
        pred_by_class = defaultdict(list)
        for box in checked_boxes(pred_row, key, prediction=True):
            pred_count[box["label"]] += 1
            pred_by_class[box["label"]].append(box)
        for field, boxes in pred_by_class.items():
            matched[field].extend(overlap for _, overlap in match_class(boxes, truth_by_class[field]))
    totals = summarize(sum(gt_count.values()), sum(pred_count.values()),
                       [overlap for pairs in matched.values() for overlap in pairs])
    per_field = [{"field": field, **summarize(gt_count[field], pred_count[field], matched[field])} for field in FIELDS]
    return totals, per_field


def run_ultralytics_val(weights, data, split, *, device=None, imgsz=None):
    """Gọi val của Ultralytics và lấy kết quả COCO từ đúng chỉ số lớp có AP."""
    from ultralytics import YOLO

    kwargs = {} if device is None else {"device": device}
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    with TemporaryDirectory() as work:
        metrics = YOLO(str(weights)).val(data=str(data), split=split, project=work,
                                         plots=False, verbose=False, **kwargs).box
    average = {"map50": float(metrics.map50), "map50_95": float(metrics.map)}
    by_field = {FIELDS[int(index)]: {"ap50": float(ap50), "ap50_95": float(ap)}
                for index, ap50, ap in zip(metrics.ap_class_index, metrics.ap50, metrics.ap, strict=True)}
    return average, by_field


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--gt", type=Path)
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--weights", type=Path, help="Checkpoint YOLOv8 để chạy val và lấy mAP.")
    parser.add_argument("--yolo-data", type=Path, help="Tệp data.yaml tương ứng với GT, dùng kèm --weights.")
    parser.add_argument("--device", help="Thiết bị truyền cho Ultralytics val, ví dụ 0 hoặc cpu.")
    args = parser.parse_args(argv)
    if (args.weights is None) != (args.yolo_data is None):
        parser.error("Để tính mAP, cần truyền cả --weights và --yolo-data.")
    stem = f"B_{args.split}"
    gt = load_jsonl(args.gt or args.drive_root / "data/gt" / f"gt_{args.split}.jsonl")
    pred = load_jsonl(args.pred or args.drive_root / "preds" / f"{stem}.jsonl")
    validate_method(pred, "B")
    summary, per_field = evaluate_detection(gt, pred)
    mean_ap, by_field = {"map50": None, "map50_95": None}, {}
    if args.weights is not None:
        for path in (args.weights, args.yolo_data):
            if not path.is_file():
                raise FileNotFoundError(path)
        mean_ap, by_field = run_ultralytics_val(args.weights, args.yolo_data, args.split, device=args.device)
    summary.update(mean_ap)
    for row in per_field:
        row.update(by_field.get(row["field"], {"ap50": None, "ap50_95": None}))
    output = make_run_dir(args.output_dir or args.drive_root / "results/runs", f"{stem}_detection")
    for name, rows in (("summary", [summary]), ("per_field", per_field)):
        destination = output / f"{stem}_detection_{name}.csv"
        write_csv(destination, rows)
        print(destination)


if __name__ == "__main__":
    main()
