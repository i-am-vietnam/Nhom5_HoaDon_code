"""Chạy thử, huấn luyện hoặc tiếp tục YOLOv8s trên dữ liệu cục bộ Colab."""

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from .config import DRIVE_ROOT, SEED
from .prepare_data import write_new
from .yolo_convert import dataset_yaml

LOCAL = Path("/content/yolo_local")


def image_files(directory):
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.casefold()
                  in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


def stage_local(source):
    if not (source / "data.yaml").is_file():
        raise FileNotFoundError(f"Chạy bước 4.1 trước: {source / 'data.yaml'}")
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=LOCAL.parent) as temp:
        fresh = Path(temp) / "dataset"
        shutil.copytree(source, fresh, ignore=shutil.ignore_patterns("*.cache"))
        if LOCAL.is_symlink() or (LOCAL.exists() and not (LOCAL / ".nhom5_yolo").is_file()):
            raise ValueError(f"Không thể thay thư mục cục bộ có sẵn chưa do notebook tạo: {LOCAL}")
        if LOCAL.exists():
            LOCAL.rename(Path(temp) / "previous")
        (fresh / "data.yaml").write_bytes(dataset_yaml(LOCAL))
        (fresh / ".nhom5_yolo").touch()
        fresh.rename(LOCAL)
    print(f"Dữ liệu huấn luyện cục bộ: {LOCAL}", flush=True)


def trial_data(output):
    rng = random.Random(SEED)
    for split in ("train", "val"):
        images = image_files(LOCAL / "images" / split)
        if not images or (split == "train" and len(images) < 20):
            raise ValueError(f"Tập {split} thiếu ảnh cho chạy thử: {len(images)}.")
        for source in rng.sample(images, min(20, len(images))):
            for folder, name in (("images", source.name), ("labels", source.stem + ".txt")):
                target = output / folder / split / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(LOCAL / folder / split / name, target)
    (output / "data.yaml").write_bytes(dataset_yaml(output))
    return output / "data.yaml"


def is_cuda_oom(exc):
    detail = str(exc).lower()
    return (("out of memory" in detail and ("cuda" in detail or "cudnn" in detail))
            or exc.__class__.__name__ == "OutOfMemoryError")


def train(root, *, trial, resume, imgsz):
    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class ResumableTrainer(DetectionTrainer):
        def save_model(self):
            last, best = self.last, self.best
            staged_last, staged_best = (path.with_name(f".{path.name}.next") for path in (last, best))
            try:
                for staged in (staged_last, staged_best):
                    staged.unlink(missing_ok=True)
                self.last, self.best = staged_last, staged_best
                saved = super().save_model()
                if saved:
                    if staged_best.exists():
                        staged_best.replace(best)
                    staged_last.replace(last)
                return saved
            finally:
                self.last, self.best = last, best
                for staged in (staged_last, staged_best):
                    staged.unlink(missing_ok=True)

        def final_eval(self):
            # Ultralytics dọn optimizer trong final_eval. Cho nó dùng bản sao
            # cục bộ để last.pt trên Drive luôn còn đủ trạng thái tiếp tục.
            last = self.last
            if not last.is_file():
                return super().final_eval()
            with TemporaryDirectory(dir=LOCAL.parent) as temp:
                self.last = Path(temp) / "last.pt"
                try:
                    shutil.copyfile(last, self.last)
                    return super().final_eval()
                finally:
                    self.last = last

    if not torch.cuda.is_available():
        raise RuntimeError("Huấn luyện cần GPU CUDA. Chọn Colab T4 GPU trước khi chạy.")
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(resume)
    stage_local(root / "data/yolo")
    project = root / "models/yolo"
    project.mkdir(parents=True, exist_ok=True)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log = logs / f"yolo_{'smoke' if trial else 'train'}_{stamp}.jsonl"

    def record(event, **details):
        payload = {"event": event, **details}
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        print(payload, flush=True)

    with TemporaryDirectory(dir=LOCAL.parent) as temp:
        data = trial_data(Path(temp)) if trial else LOCAL / "data.yaml"

        def load_model(checkpoint):
            net = YOLO(str(checkpoint) if checkpoint else "yolov8s.pt")
            if checkpoint:
                state = net.ckpt or {}
                if state.get("epoch", -1) < 0 or state.get("optimizer") is None:
                    raise ValueError(f"{checkpoint} không có trạng thái để resume. Dùng last.pt của lượt chưa hoàn tất.")
            return net

        model = load_model(resume)
        saved_size = (model.ckpt or {}).get("train_args", {}).get("imgsz", 960)
        size = imgsz or (int(saved_size) if resume else 960)
        name = f"{'smoke' if trial else 'train'}_{stamp}_{size}"
        timings = {}

        def attach_callbacks(net):
            for callback, key in (("on_train_epoch_start", "start"), ("on_train_epoch_end", "train_end"),
                                  ("on_fit_epoch_end", "fit_end")):
                net.add_callback(callback, lambda trainer, key=key: timings.setdefault(key, perf_counter()))

        for attempt in range(2):
            attach_callbacks(model)
            record("start", imgsz=size, resume=str(resume) if resume else None, project=str(project), name=name,
                   gpu=torch.cuda.get_device_name(0), epochs=1 if trial else 100, data=str(data))
            started = perf_counter()
            try:
                model.train(trainer=ResumableTrainer, data=str(data), epochs=1 if trial else 100,
                            patience=20, imgsz=size, batch=-1,
                            seed=SEED, fliplr=0.0, project=str(project), name=name, device=0,
                            save=True, save_period=-1, resume=resume is not None, cache=False)
            except RuntimeError as exc:
                if attempt or size != 960 or not is_cuda_oom(exc):
                    raise
                traceback.print_exc()
                # Lấy checkpoint vừa ghi nếu lỗi xảy ra sau một epoch hoàn tất.
                trainer = getattr(model, "trainer", None)
                last = getattr(trainer, "last", None)
                checkpoint = Path(last) if last else resume
                resume = checkpoint if checkpoint and checkpoint.is_file() else None
                record("fallback_oom", old_imgsz=960, imgsz=640, error=str(exc), resume=str(resume) if resume else None)
                del trainer
            else:
                best = Path(model.trainer.best)
                last = Path(model.trainer.last)
                elapsed = perf_counter() - started
                record("complete", imgsz=size, elapsed_seconds=round(elapsed, 1), best=str(best), last=str(last))
                if trial:
                    fit_end = timings.get("fit_end", perf_counter())
                    epoch_time = fit_end - timings.get("start", started)
                    train_time = timings.get("train_end", fit_end) - timings.get("start", started)
                    train_count = len(image_files(LOCAL / "images/train"))
                    val_count = len(image_files(LOCAL / "images/val"))
                    estimate = train_time * train_count / 20 + max(0, epoch_time - train_time) * val_count / min(20, val_count)
                    print(f"BAO CAO | 20 ảnh train, 1 epoch, imgsz={size}. "
                          f"Thời gian epoch thử {epoch_time:.1f}s. Ước tính epoch đầy đủ {estimate:.1f}s (xấp xỉ).")
                elif best.is_file():
                    print(f"Checkpoint tốt nhất trên val: {best}")
                    canonical = project / "best.pt"
                    try:
                        write_new(canonical, best.read_bytes())
                    except FileExistsError:
                        print(f"Đã có {canonical}. Checkpoint mới để chọn vẫn ở {best}.")
                print(f"Nhật ký: {log}")
                return
            del model
            gc.collect()
            torch.cuda.empty_cache()
            timings.clear()
            size = 640
            name = f"{'smoke' if trial else 'train'}_{stamp}_{size}"
            model = load_model(resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--resume", type=Path, metavar="CHECKPOINT")
    parser.add_argument("--imgsz", type=int, choices=(960, 640))
    args = parser.parse_args()
    train(args.drive_root, trial=args.smoke, resume=args.resume, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
