"""Chạy một lượt kiểm thử A/B/C với tag, xác nhận và cấu hình đã khóa (G5)."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from .config import DRIVE_ROOT, FIELDS, LABEL2ID

TAG = "v1.0"
G5 = "CẦN XÁC NHẬN – G5"
METHODS = ("A", "B", "C")
C_EPOCH = 8


def tagged_commit(confirmed, *, code=None):
    if not confirmed:
        raise RuntimeError(f"{G5}: thiếu --confirm-g5.")
    code = code or Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.run(["git", *args], cwd=code, capture_output=True, text=True, check=True).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        tagged = git("rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}")
        dirty = git("status", "--porcelain", "--untracked-files=all", "--", "src", "requirements.txt",
                    "requirements-nodeps.txt")
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"{G5}: chưa có checkout của tag {TAG}.") from error
    if head != tagged or dirty:
        raise RuntimeError(f"{G5}: cần checkout đúng tag {TAG} với mã và requirements sạch.")
    return tagged


def locked_inputs(root, commit):
    from .donut_v2_val import CHECKPOINT, published_v2
    from .official_val import B_CONF, B_CONFIG, B_IMGSZ, B_MARGIN_X, B_MARGIN_Y, approved_predictions

    def read_json(relative):
        return json.loads((root / relative).read_text(encoding="utf-8"))

    gt_version = read_json("logs/gt_version.json")
    if gt_version["version"] != "gt_v1":
        raise RuntimeError(f"{G5}: chưa công bố gt_v1 sau G3.")
    gt_path = gt_version.get("paths", {}).get("test")
    if gt_path != "data/gt/gt_test_v1.jsonl":
        raise RuntimeError(f"{G5}: biên bản gt_v1 chưa trỏ đúng tệp nhãn.")
    approved_predictions(root)
    official = read_json("logs/val_official.json")
    profile_source = Path(official["A_profile"])
    if profile_source.name != "rules_from_train.json" or not profile_source.parent.name.startswith("A_round2_val_"):
        raise RuntimeError(f"{G5}: nguồn luật A phải là bản vòng 2 đã duyệt.")
    if Path(official["B_cache"]).parent.name != B_CONFIG:
        raise RuntimeError(f"{G5}: nguồn val của B phải khớp cấu hình {B_CONFIG}.")
    a_profile = (Path(official["run"]) / "rules_from_train.json").relative_to(root)
    accepted_c = published_v2(root)
    if accepted_c["checkpoint_epoch"] != C_EPOCH:
        raise RuntimeError(f"{G5}: release {TAG} chỉ dùng Donut v2 epoch {C_EPOCH}.")
    checkpoint = root / CHECKPOINT
    if not (checkpoint / "state.json").is_file() or not list(checkpoint.glob("*.safetensors")):
        raise RuntimeError(f"{G5}: chưa có Donut best đã chọn trên val.")
    if read_json(CHECKPOINT / "tokenizer_config.json").get("tokenizer_class") != "TokenizersBackend":
        raise RuntimeError(f"{G5}: cần TokenizersBackend để giữ tokenizer metaspace_never khi nạp.")
    paths = [a_profile, Path("models/yolo/best.pt"), Path(gt_path),
             Path("data/splits/test.txt"), Path("data/splits/val.txt"),
             Path("cache/torch/vietocr-base.yml"), Path("cache/torch/vietocr-vgg-transformer.yml"),
             Path("cache/torch/vietocr-vgg-transformer.pth")]
    paths.extend(path.relative_to(root) for path in sorted((root / "cache/rapidocr").rglob("*.onnx")))
    paths.extend(path.relative_to(root) for path in sorted(checkpoint.iterdir())
                 if path.is_file() and path.name != "training.pt")
    checksums = {}
    for path in paths:
        with (root / path).open("rb") as stream:
            checksums[path.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksums[a_profile.as_posix()] != official["A_profile_sha256"]:
        raise RuntimeError(f"{G5}: tệp luật A khác bản đã chấm val.")
    if checksums[gt_path] != gt_version["sha256"]["test"]:
        raise RuntimeError(f"{G5}: GT test khác bản đã công bố ở G3.")
    if (checksums[(CHECKPOINT / "state.json").as_posix()] != accepted_c["state_sha256"]
            or checksums[(CHECKPOINT / "tokenizer.json").as_posix()] != accepted_c["tokenizer_sha256"]):
        raise RuntimeError(f"{G5}: Donut v2 đổi trong khi ghi biên bản khóa.")
    import torch

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Chọn Colab GPU T4 theo mục 8.5.")
    packages = ("rapidocr", "onnxruntime", "ultralytics-opencv-headless", "vietocr", "torch", "transformers",
                "opencv-python-headless")
    return {"tag": TAG, "commit": commit, "gt": "gt_v1", "gt_path": gt_path,
            "a_profile": a_profile.as_posix(), "a_rule_round": 2, "sha256": checksums,
            "C": {"checkpoint": CHECKPOINT.as_posix(), "run": accepted_c["checkpoint_run"],
                  "epoch": accepted_c["checkpoint_epoch"], "tokenizer": "metaspace_never"},
            "B": {"conf": B_CONF, "margin_x": B_MARGIN_X, "margin_y": B_MARGIN_Y, "imgsz": B_IMGSZ},
            "devices": {"A": "CPU (ONNX Runtime)", "B": torch.cuda.get_device_name(0), "C": torch.cuda.get_device_name(0)},
            "versions": {name: version(name) for name in packages}}


def warm_model(candidates, method, predict, sync):
    successful = 0
    for key in candidates:
        try:
            predict(key)
            sync()
        except Exception as error:
            print(f"{method}, làm nóng lỗi ở {key}: {error}", flush=True)
            continue
        successful += 1
        if successful == 10:
            return
    raise RuntimeError(f"{method}: chỉ làm nóng được {successful}/10 ảnh val.")


def measured_rows(ids, method, predict, sync):
    for index, key in enumerate(ids, 1):
        sync()
        start = perf_counter()
        error = None
        try:
            fields, boxes, error = predict(key)
        except Exception as exc:
            traceback.print_exc()
            fields, boxes, error = dict.fromkeys(FIELDS), [], f"{type(exc).__name__}: {exc}"
        sync()
        elapsed = (perf_counter() - start) * 1000
        if index % 20 == 0:
            print(f"{method}: {index}/{len(ids)} ảnh test", flush=True)
        yield {"image_id": key, "method": method, "fields": fields, "boxes": boxes,
               "latency_ms": elapsed, "error": error}


def score_detection(root, gt, pred, imgsz):
    import yaml
    from PIL import Image

    from .eval_detection import evaluate_detection, run_ultralytics_val
    from .yolo_convert import to_yolo

    summary, per_field = evaluate_detection(gt, pred)
    with TemporaryDirectory(prefix="nhom5_detection_") as folder:
        local = Path(folder)
        images, labels = local / "images/test", local / "labels/test"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        stems = set()
        for key, row in gt.items():
            source = root / "data/images_pre" / key
            shutil.copyfile(source, images / key)
            with Image.open(source) as image:
                boxes = [to_yolo(box, *image.size) for box in row["boxes"]]
            label_path = labels / f"{Path(key).stem}.txt"
            if label_path.name.casefold() in stems:
                raise ValueError(f"Trùng tên nhãn YOLO: {label_path.name}")
            stems.add(label_path.name.casefold())
            label_path.write_text("".join(" ".join(map(str, box)) + "\n" for box in boxes if box is not None),
                                  encoding="utf-8")
        data = local / "data.yaml"
        # Ultralytics yêu cầu khóa train và val, phép chấm chỉ đọc split test.
        data.write_text(yaml.safe_dump({"path": folder, "train": "images/test", "val": "images/test",
                                        "test": "images/test",
                                        "names": {index: label for label, index in LABEL2ID.items()}}),
                        encoding="utf-8")
        ap, by_field = run_ultralytics_val(root / "models/yolo/best.pt", data, "test", device="0", imgsz=imgsz)
    return [{"field": "ALL", **summary, "ap50": ap["map50"], "ap50_95": ap["map50_95"]},
            *[{**row, **by_field.get(row["field"], {"ap50": None, "ap50_95": None})} for row in per_field]]


def run(root, lock):
    import torch
    from ultralytics import YOLO

    from .donut_train import predict_fields
    from .evaluate import load_jsonl, score_files, write_csv
    from .method_a_ppocr import make_engine, recognize, save_rows
    from .method_b_yolo_vietocr import infer, make_reader
    from .method_c_donut import load_checkpoint
    from .prepare_data import write_new
    from .rules_a import assign_fields

    # OMP/ORT và thiết bị CUDA dùng chung runtime, với RapidOCR cố định CPU.
    source = root / "data/images_pre"
    gt_path = root / lock["gt_path"]
    gt = load_jsonl(gt_path)
    ids = (root / "data/splits/test.txt").read_text(encoding="utf-8-sig").split()
    warmup = (root / "data/splits/val.txt").read_text(encoding="utf-8-sig").split()
    if not ids or list(gt) != ids or len(warmup) < 10 or len(set(warmup)) != len(warmup) or set(ids) & set(warmup):
        raise ValueError("GT test và danh sách test phải khớp, và cần 10 ảnh val riêng để làm nóng.")
    if any(Path(key).name != key for key in (*ids, *warmup)) or any(not (source / key).is_file() for key in ids):
        raise ValueError("Danh sách ảnh chứa tên sai hoặc thiếu ảnh test tiền xử lý.")
    pred_paths = {method: root / "preds" / f"{method}_test.jsonl" for method in METHODS}
    names = ("bang_chinh.csv", "bang_tung_truong.csv", "bang_detection.csv")
    result_paths = [root / "results" / name for name in names]
    marker = root / "logs/test_v1.0_started.json"
    for path in (*pred_paths.values(), *result_paths, marker):
        if path.exists():
            raise FileExistsError(f"{G5}: đã có dấu vết lượt test tại {path}.")

    engine = make_engine(root / "cache/rapidocr")
    profile = json.loads((root / lock["a_profile"]).read_text(encoding="utf-8"))
    detector = YOLO(str(root / "models/yolo/best.pt"))
    if detector.names != {index: label for label, index in LABEL2ID.items()}:
        raise ValueError("Sơ đồ lớp YOLO khác cấu hình.")
    reader = make_reader(root / "cache/torch")
    model, processor, size, max_length = load_checkpoint(root / lock["C"]["checkpoint"])
    model.eval()
    b = lock["B"]

    def predict_a(key):
        image_size, lines = recognize(engine, source / key)
        fields, boxes = assign_fields(lines, image_size, profile=profile)
        return fields, boxes, None

    @torch.inference_mode()
    def predict_b(key):
        fields, boxes = infer(source / key, detector, reader, b["conf"], b["margin_x"], b["imgsz"],
                              vertical_margin=b["margin_y"])
        return fields, boxes, None

    def predict_c(key):
        fields, parsed = predict_fields(torch, model, processor, source, key, size, max_length)
        return fields if parsed else dict.fromkeys(FIELDS), [], None if parsed else "parse_fail"

    summaries, fields, lines = [], [], []
    for method, predict in zip(METHODS, (predict_a, predict_b, predict_c), strict=True):
        if method == "C":
            del detector, reader
            torch.cuda.empty_cache()
            model.to("cuda")
        warm_model(warmup, method, predict, torch.cuda.synchronize)
        if method == "A":
            # Tạo độc quyền ngay trước ảnh test đầu tiên.
            with marker.open("x", encoding="utf-8") as stream:
                json.dump({"started_at": datetime.now(timezone.utc).isoformat(), **lock}, stream, indent=2)
        save_rows(pred_paths[method], measured_rows(ids, method, predict, torch.cuda.synchronize))
        _, scores = score_files(method, "test", gt_path, pred_paths[method], root / "results/runs")
        device = lock["devices"][method]
        summary = scores["summary"]
        summaries.append({"method": method, "device": device, **summary})
        fields.extend({"method": method, **row} for row in scores["per_field"])
        lines.append(f"{method} ({device}): {summary['images']} ảnh, {summary['images_with_error']} lỗi, "
                     f"F1={summary['macro_f1']:.4f}, CER={summary['cer']}, "
                     f"ms trung bình/trung vị={summary['latency_mean_ms']:.1f}/{summary['latency_median_ms']:.1f}")
    del model
    torch.cuda.empty_cache()
    write_csv(result_paths[0], summaries, exclusive=True)
    write_csv(result_paths[1], fields, exclusive=True)
    detection = score_detection(root, gt, load_jsonl(pred_paths["B"]), b["imgsz"])
    write_csv(result_paths[2], detection, exclusive=True)
    report = "\n".join(("=== BAO CAO ===", *lines, f"B mAP50={detection[0]['ap50']:.4f}, "
                       f"mAP50–95={detection[0]['ap50_95']:.4f}", f"Kết quả: {root / 'results'}")) + "\n"
    write_new(root / "logs/test_v1.0.md", report.encode())
    print(report, end="", flush=True)


def record_lock(path, lock):
    from .prepare_data import write_new

    archive = path.parent / "src_v1.0.zip"
    source = subprocess.run(["git", "archive", "--format=zip", lock["commit"], "src"],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, check=True).stdout
    data = (json.dumps(lock, ensure_ascii=False, indent=2) + "\n").encode()
    for target, content in ((path, data), (archive, source)):
        if target.exists() and target.read_bytes() != content:
            raise FileExistsError(f"CẦN XÁC NHẬN – G3: {target} khác nội dung đang khóa.")
    write_new(archive, source)
    write_new(path, data)
    log = path.parent / "run_log.md"
    entry = (f"- Khóa {TAG} tại commit `{lock['commit']}`. Cấu hình, checkpoint, thiết bị, phiên bản thư viện "
             f"và SHA-256 ở `{path.name}`. Bản mã nguồn ở `{archive.name}`.")
    if not log.exists() or entry not in log.read_text(encoding="utf-8"):
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"\n{entry}\n")
    print(f"BAO CAO | Đã ghi cấu hình 6.1: {path} | {archive} | {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--confirm-g5", action="store_true")
    parser.add_argument("--record-lock", action="store_true", help="Ghi cấu hình ở bước 6.1, không suy luận.")
    args = parser.parse_args()
    commit = tagged_commit(args.confirm_g5)
    root = args.drive_root.resolve()
    path = root / "logs/test_lock_v1.0.json"
    if not args.record_lock and not path.is_file():
        raise RuntimeError(f"{G5}: thiếu biên bản khóa {path}.")
    lock = locked_inputs(root, commit)
    if args.record_lock:
        record_lock(path, lock)
    elif lock != json.loads(path.read_text(encoding="utf-8")):
        raise RuntimeError(f"{G5}: dữ liệu, thư viện hoặc checkpoint khác biên bản đã khóa.")
    else:
        run(root, lock)


if __name__ == "__main__":
    main()
