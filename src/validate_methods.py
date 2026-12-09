"""Chạy đánh giá val lần đầu cho A hoặc B và tạo báo cáo G8."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from .config import DRIVE_ROOT, FIELDS, LABEL2ID
from .eval_detection import evaluate_detection, match_class, run_ultralytics_val
from .evaluate import evaluate, load_jsonl, make_run_dir, write_csv
from .method_a_ppocr import apply_rules, cached_split, save_rows
from .method_b_yolo_vietocr import detect, join_detections, make_reader, recognize_regions
from .prepare_data import write_new
from .preprocess import read_image
from .text_utils import clean, join_lines
from .yolo_convert import dataset_yaml

CONFIDENCES = (0.10, 0.25, 0.40, 0.55)
MARGINS = (2, 3, 4)


def save_scores(directory, method, scores, predictions=None, *, shared_latency=False):
    if predictions is not None:
        save_rows(directory / f"{method}_val.jsonl", [dict(row, image_id=key) for key, row in predictions.items()])
    for name, rows in scores.items():
        if name == "summary":
            rows = [{key: value for key, value in rows.items() if not shared_latency or not key.startswith("latency_")}]
        write_csv(directory / f"{method}_val_{name}.csv", rows)


def report(root, output, sections):
    message = "\n".join(("=== BAO CAO ===", *sections, f"Kết quả: {output}",
                         "CẦN XÁC NHẬN – G8: gửi leader xem trước khi chỉnh luật hoặc khóa cấu hình.")) + "\n"
    (output / "bao_cao.md").write_text(message, encoding="utf-8")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{output.name}.md").open("x", encoding="utf-8") as stream:
        stream.write(message)
    print(message, end="")


def fmt(value):
    return "—" if value is None else f"{value:.4f}"


def publish_initial(root, method, path):
    canonical = root / "preds" / f"{method}_val.jsonl"
    if not canonical.exists():
        try:
            write_new(canonical, path.read_bytes())
        except FileExistsError:
            print(f"Giữ nguyên dự đoán đã có: {canonical}")


def run_a(root, gt):
    output = make_run_dir(root / "results/runs", "A_val")
    train_ids, _ = cached_split(root, "train")
    val_ids, cache = cached_split(root, "val")
    path = output / "A_val.jsonl"
    apply_rules(cache, val_ids, path)
    scores = evaluate(gt, load_jsonl(path))
    save_scores(output, "A", scores)
    publish_initial(root, "A", path)
    summary = scores["summary"]
    lines = [f"A / RapidOCR CPU. Cache train {len(train_ids)} ảnh, val {len(val_ids)} ảnh.",
             f"Macro F1={fmt(summary['macro_f1'])}, CER={fmt(summary['cer'])}, EM={fmt(summary['exact_match'])}."]
    for row in scores["per_field"]:
        field = row["field"]
        wrong = [item for item in scores["detail"] if item["field"] == field and not item["match"]]
        lines.append(f"{field}: {len(wrong)} trường sai, F1={fmt(row['f1'])}, EM={fmt(row['exact_match'])}.")
        for item in wrong[:5]:
            lines.append(f"- {item['image_id']}: GT={item['gt']!r} | pred={item['pred']!r}")
    report(root, output, lines)


def cached_b(source, gt, detector, reader, torch):
    caches = {margin: {} for margin in MARGINS}

    @torch.inference_mode()
    def collect(key, save):
        torch.cuda.synchronize()
        start = perf_counter()
        try:
            image = read_image(source / key)
            detections = detect(image, detector, min(CONFIDENCES), 960)
            torch.cuda.synchronize()
            detection_ms = (perf_counter() - start) * 1000
        except Exception as error:
            print(f"Lỗi đọc ảnh hoặc YOLO B tại {key}", flush=True)
            traceback.print_exc()
            torch.cuda.synchronize()
            if save:
                for cache in caches.values():
                    cache[key] = ([], (perf_counter() - start) * 1000, f"{type(error).__name__}: {error}")
            return
        for margin, cache in caches.items():
            start = perf_counter()
            error_text = None
            try:
                boxes = recognize_regions(image, reader, detections, margin)
            except Exception as error:
                print(f"Lỗi VietOCR B tại {key}, lề {margin} px", flush=True)
                traceback.print_exc()
                boxes, error_text = [], f"{type(error).__name__}: {error}"
            torch.cuda.synchronize()
            if save:
                cache[key] = (boxes, detection_ms + (perf_counter() - start) * 1000, error_text)

    for key in list(gt)[:10]:
        collect(key, False)
    for count, key in enumerate(gt, 1):
        collect(key, True)
        if count % 20 == 0:
            print(f"YOLO/VietOCR B val: {count}/{len(gt)} ảnh.", flush=True)
    return caches


def filter_predictions(cache, thresholds):
    rows = {}
    for key, (boxes, baseline_ms, error) in cache.items():
        start = perf_counter()
        kept = [box for box in boxes if box["conf"] > thresholds[box["label"]]]
        fields = join_detections(kept)
        rows[key] = {"method": "B", "fields": fields, "boxes": kept, "error": error,
                     "latency_ms": baseline_ms + (perf_counter() - start) * 1000}
    return rows


def diagnose_cost(gt, baseline):
    field = "TOTAL_COST"
    counts = Counter(dict.fromkeys(("thua", "thieu", "sai_khac", "loi_anh", "fp_boxes"), 0))
    for key, row in gt.items():
        pred = baseline[key]
        boxes = [box for box in pred["boxes"] if box["label"] == field]
        truth = [box["bbox"] for box in row["boxes"] if box["label"] == field]
        matched = {index for index, _ in match_class(boxes, truth)}
        counts["fp_boxes"] += len(boxes) - len(matched)
        expected, actual = clean(row["fields"][field]), clean(pred["fields"][field])
        if expected == actual:
            continue
        if pred["error"]:
            counts["loi_anh"] += 1
        elif len(matched) < len(boxes) and clean(join_lines([box for i, box in enumerate(boxes) if i in matched])) == expected:
            counts["thua"] += 1
        elif actual is None or (len(matched) == len(boxes) and len(matched) < len(truth)):
            counts["thieu"] += 1
        else:
            counts["sai_khac"] += 1
    return counts


def rank(summary):
    return summary["macro_f1"], -(summary["cer"] if summary["cer"] is not None else float("inf"))


def class_thresholds(by_conf):
    # Macro F1 là trung bình bốn F1 độc lập. Tối đa từng F1 rồi dùng số lỗi CER để phân hòa.
    return {field: max(CONFIDENCES, key=lambda conf: (by_conf[conf][i]["f1"], -by_conf[conf][i]["edit_distance_sum"]))
            for i, field in enumerate(FIELDS)}


def grid_entry(name, margin, thresholds, scores):
    return {"config": name, "margin": margin, **{f"conf_{f}": thresholds[f] for f in FIELDS},
            "macro_f1": scores["summary"]["macro_f1"], "cer": scores["summary"]["cer"],
            **{f"em_{row['field']}": row["exact_match"] for row in scores["per_field"]}}


def sweep(output, gt, caches):
    rows = []
    per_field = {}
    for margin, cache in caches.items():
        per_field[margin] = {}
        for conf in CONFIDENCES:
            name = f"global_{conf:.2f}_m{margin}"
            thresholds = dict.fromkeys(FIELDS, conf)
            pred = filter_predictions(cache, thresholds)
            scores = evaluate(gt, pred)
            per_field[margin][conf] = scores["per_field"]
            save_scores(output / name, "B", scores, pred, shared_latency=True)
            rows.append(grid_entry(name, margin, thresholds, scores))

    baseline = filter_predictions(caches[3], dict.fromkeys(FIELDS, 0.25))
    diagnostics = diagnose_cost(gt, baseline)
    global_best = max(rows, key=rank)
    class_best = None
    if diagnostics["thua"] > 0 and diagnostics["thua"] >= max(diagnostics[k] for k in ("thieu", "sai_khac", "loi_anh")):
        by_class = []
        for margin, cache in caches.items():
            thresholds = class_thresholds(per_field[margin])
            name = f"per_class_m{margin}"
            pred = filter_predictions(cache, thresholds)
            scores = evaluate(gt, pred)
            save_scores(output / name, "B", scores, pred, shared_latency=True)
            by_class.append(grid_entry(name, margin, thresholds, scores))
        rows.extend(by_class)
        class_best = max(by_class, key=rank)
    write_csv(output / "B_val_grid.csv", rows)
    return rows, global_best, class_best, baseline, diagnostics


def run_b(root, gt):
    import torch
    from ultralytics import YOLO

    weights = root / "models/yolo/best.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not torch.cuda.is_available():
        raise RuntimeError("Notebook B cần Colab GPU.")
    output = make_run_dir(root / "results/runs", "B_val")
    with TemporaryDirectory(prefix="nhom5_yolo_val_") as temp:
        local = Path(temp)
        for bucket in ("images", "labels"):
            shutil.copytree(root / "data/yolo" / bucket / "val", local / bucket / "val")
        (local / "images/train").mkdir()
        yaml = local / "data.yaml"
        yaml.write_bytes(dataset_yaml(local))
        source = local / "images/val"
        if {p.name for p in source.iterdir() if p.is_file()} != gt.keys():
            raise ValueError("Ảnh YOLO val khác danh sách GT val.")
        detector = YOLO(str(weights))
        if detector.names != {index: label for label, index in LABEL2ID.items()}:
            raise ValueError(f"Sơ đồ lớp YOLO không khớp: {detector.names}")
        ap, per_class_ap = run_ultralytics_val(weights, yaml, "val", device="0", imgsz=960)
        reader = make_reader(root / "cache/torch")
        caches = cached_b(source, gt, detector, reader, torch)

    rows, global_best, class_best, baseline, diagnostics = sweep(output, gt, caches)
    summary, per_field = evaluate_detection(gt, baseline)
    summary.update(ap)
    for row in per_field:
        row.update(per_class_ap.get(row["field"], {"ap50": None, "ap50_95": None}))
    write_csv(output / "B_val_detection_summary.csv", [summary])
    write_csv(output / "B_val_detection_per_field.csv", per_field)
    publish_initial(root, "B", output / "global_0.25_m3/B_val.jsonl")
    lines = [f"B val GPU={torch.cuda.get_device_name(0)}. IoU/P/R theo conf=0.25, IoU≥0.5; AP từ Ultralytics val.",
             f"IoU={fmt(summary['mean_iou'])}, mAP50={fmt(ap['map50'])}, mAP50–95={fmt(ap['map50_95'])}.",
             "Lớp | IoU | P@0.5 | R@0.5 | AP50 | AP50–95"]
    for row in per_field:
        lines.append(" | ".join([row["field"], *(fmt(row[key]) for key in
                     ("mean_iou", "precision_at_50", "recall_at_50", "ap50", "ap50_95"))]))
    lines.extend(["Lưới val. Ngưỡng và EM theo thứ tự SELLER, ADDRESS, TIMESTAMP, TOTAL_COST.",
                  "Cấu hình | lề | conf theo lớp | macro F1 | CER | EM từng trường"])
    for row in rows:
        lines.append(f"{row['config']} | {row['margin']} | " + "/".join(f"{row[f'conf_{field}']:.2f}" for field in FIELDS)
                     + f" | {fmt(row['macro_f1'])} | {fmt(row['cer'])} | "
                     + "/".join(fmt(row[f"em_{field}"]) for field in FIELDS))
    lines.extend([f"TOTAL_COST ở baseline: {dict(diagnostics)}. 'thua' = bỏ hộp không khớp thì trường trở lại khớp chính xác.",
                  f"Tốt nhất ngưỡng chung: {global_best['config']} (macro F1 {fmt(global_best['macro_f1'])}).",
                  f"Tốt nhất theo lớp: {class_best['config']} (macro F1 {fmt(class_best['macro_f1'])})." if class_best
                  else "Lỗi chỉ do thừa dòng chưa dẫn đầu ở baseline. Chưa quét ngưỡng theo lớp.",
                  "Quét từ hộp NMS ở conf=0.10. Thời gian cache dùng chung và không phải độ trễ riêng của từng cấu hình."])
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
