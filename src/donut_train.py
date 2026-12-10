"""Huấn luyện Donut với checkpoint last có thể tiếp tục và best theo val."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback
from uuid import uuid4

from PIL import Image

from .config import DRIVE_ROOT, FIELDS, SEED
from .donut_checkpoint import WRITE_MARKER, drive_space, readable_weights, require_space, write_with_watchdog
from .donut_prepare import ensure_donut_base, load_base_model, parse_sequence
from .evaluate import evaluate, load_jsonl, make_run_dir, write_csv

IMAGE_SIZES = ((1280, 960), (960, 720))
DRIVE_DROP_WARNING_BYTES = 2_000_000_000
VAL_INTERVAL = 2
PATIENCE = 3
V2_MIN_FREE = 6_000_000_000
DONUT_DIRECTORIES = {"legacy": "donut", "v2": "donut_v2"}


def encoded_labels(tokenizer, rows):
    labels = {key: tokenizer(row["target"], add_special_tokens=False, verbose=False)["input_ids"]
              + [tokenizer.eos_token_id] for key, row in rows.items()}
    return labels, max(map(len, labels.values()))


def collate_labels(torch, items):
    labels = torch.full((len(items), max(map(len, items))), -100, dtype=torch.long)
    for index, ids in enumerate(items):
        labels[index, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return labels


def pixel_values(processor, directory, keys, size):
    images = []
    for key in keys:
        with Image.open(directory / key) as source:
            images.append(source.convert("RGB"))
    height, width = size
    return processor.image_processor(images, size={"height": height, "width": width},
                                     return_tensors="pt").pixel_values.to("cuda")


def train_epoch(torch, model, processor, optimizer, scaler, directory, labels, size, batch, accum, epoch):
    keys = list(labels)
    random.Random(SEED + epoch).shuffle(keys)
    torch.manual_seed(SEED + epoch)
    groups = [keys[start:start + batch] for start in range(0, len(keys), batch)]
    losses = []
    model.train()
    for start in range(0, len(groups), accum):
        window = groups[start:start + accum]
        examples = sum(map(len, window))
        optimizer.zero_grad(set_to_none=True)
        for chunk in window:
            pixels = pixel_values(processor, directory, chunk, size)
            target = collate_labels(torch, [labels[key] for key in chunk]).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(pixel_values=pixels, labels=target, use_cache=False).loss
            value = loss.detach().item()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Loss không hữu hạn tại epoch {epoch + 1}: {value}")
            losses.extend([value] * len(chunk))
            scaler.scale(loss * (len(chunk) / examples)).backward()
        scaler.step(optimizer)
        scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return mean(losses)


def is_oom(error):
    message = str(error).lower()
    return type(error).__name__ == "OutOfMemoryError" or ("out of memory" in message and "cuda" in message)


def predict_fields(torch, model, processor, directory, key, size, max_length, *, observe=None):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        # Ghi đè max_length cũ trong checkpoint sau khi Transformers nạp mặc định.
        ids = model.generate(pixel_values=pixel_values(processor, directory, [key], size),
                             max_length=None, max_new_tokens=max_length, do_sample=False, num_beams=1)
    tokens = ids[0, 1:].tolist()
    sequence = processor.tokenizer.decode(tokens, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
    if observe is not None:
        eos = processor.tokenizer.eos_token_id
        observe({"raw_sequence": sequence, "generated_tokens": len(tokens),
                 "hit_token_limit": len(tokens) >= max_length and tokens[-1] != eos})
    # token2json của dự án dùng bốn cặp thẻ và chịu được chuỗi sinh thiếu thẻ.
    return parse_sequence(sequence)


def score_val(torch, model, processor, directory, gt, size, max_length, *, generations=None):
    model.eval()

    def predict(key, observe=None):
        return predict_fields(torch, model, processor, directory, key, size, max_length, observe=observe)

    for key in list(gt)[:10]:
        try:
            predict(key)
        except Exception as error:
            if is_oom(error):
                raise
            print(f"Lỗi làm nóng Donut val: {key}")
            traceback.print_exc()
    predictions = {}
    for key in gt:
        torch.cuda.synchronize()
        start = perf_counter()
        failure = None
        generated = {"raw_sequence": None, "generated_tokens": None, "hit_token_limit": None}
        try:
            fields, parsed = predict(key, generated.update if generations is not None else None)
            if not parsed:
                fields = dict.fromkeys(FIELDS)
                failure = "parse_fail"
        except Exception as error:
            if is_oom(error):
                raise
            print(f"Lỗi Donut val: {key}")
            traceback.print_exc()
            fields, failure = dict.fromkeys(FIELDS), f"{type(error).__name__}: {error}"
        torch.cuda.synchronize()
        predictions[key] = {"method": "C", "fields": fields, "boxes": [], "error": failure,
                            "latency_ms": (perf_counter() - start) * 1000}
        if generations is not None:
            generations[key] = {"image_id": key, **generated}
    return evaluate(gt, predictions), predictions


def write_val(root, result, pred, *, variant="legacy"):
    output = make_run_dir(root / "results/runs", "C_v2_val" if variant == "v2" else "C_val")
    for name, rows in result.items():
        write_csv(output / f"C_val_{name}.csv", [rows] if name == "summary" else rows)
    with (output / "C_val.jsonl").open("x", encoding="utf-8") as stream:
        for key, row in pred.items():
            stream.write(json.dumps(dict(row, image_id=key), ensure_ascii=False, allow_nan=False) + "\n")
    return output


def rank_score(summary):
    return [summary["macro_f1"], -summary["cer"] if summary["cer"] is not None else float("-inf")]


def update_selection(best, stale, candidate):
    improved_f1 = best is None or candidate["macro_f1"] > best["macro_f1"]
    if best is None or rank_score(candidate) > rank_score(best):
        best = candidate
    return best, 0 if improved_f1 else stale + 1


def previous_epoch_row(log, epoch):
    if not log.is_file():
        return None
    for line in reversed(log.read_text(encoding="utf-8").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # Tiến trình cũ có thể bị ngắt khi đang ghi dòng cuối.
        if isinstance(row, dict) and row.get("event") == "epoch" and row.get("epoch") == epoch:
            return row
    return None


def previous_epoch_free(log, epoch):
    free = (previous_epoch_row(log, epoch) or {}).get("drive_free_bytes")
    return free if type(free) is int and free >= 0 else None


def drive_epoch_metrics(previous, free):
    drop = previous - free if previous is not None else None
    warning = None
    if drop is not None and drop > DRIVE_DROP_WARNING_BYTES:
        warning = (f"CẢNH BÁO: Drive giảm {drop / 1e9:.2f} GB so với epoch trước. "
                   "Kiểm tra Thùng rác Drive và các tệp mới.")
    return {"drive_free_bytes": free, "drive_free_drop_bytes": drop, "drive_warning": warning}


def storage_inventory(root, *, variant="legacy"):
    print(f"Drive còn {drive_space(root) / 1e9:.2f} GB.", flush=True)
    smoke_dirs = sorted((root / "models" / DONUT_DIRECTORIES[variant]).glob("smoke_*"))
    smoke_total = 0
    for path in smoke_dirs:
        if path.is_dir() and not path.is_symlink():
            size = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
            smoke_total += size
            print(f"Donut smoke: {size / 1e9:.2f} GB | {path}")
    yolo_size = 0
    yolo_count = 0
    for path in sorted((root / "models/yolo").glob("*/weights")):
        files = [file for file in path.glob("epoch*.pt")
                 if file.is_file() and re.fullmatch(r"epoch\d+\.pt", file.name)]
        if files:
            size = sum(file.stat().st_size for file in files)
            yolo_size += size
            yolo_count += len(files)
            print(f"YOLO checkpoint cũ: {len(files)} tệp, {size / 1e9:.2f} GB | {path}")
    print(f"BAO CAO | Donut smoke tổng {smoke_total / 1e9:.2f} GB; "
          f"YOLO {yolo_count} tệp epoch cũ, tổng {yolo_size / 1e9:.2f} GB.")
    if smoke_total or yolo_count:
        print("CẦN XÁC NHẬN – G3 trước khi xóa các bản cũ.")


def stage_data(root, directory, smoke, *, variant="legacy"):
    metadata = root / "data" / DONUT_DIRECTORIES[variant]
    full_train = load_jsonl(metadata / "metadata_train.jsonl")
    if not full_train:
        raise ValueError("Thiếu metadata train. Chạy bước 5.1 trước.")
    train = full_train
    if smoke:
        train = dict(random.Random(SEED).sample(list(train.items()), 20))
        val = {}
    else:
        val = load_jsonl(root / "data/gt/gt_val.jsonl")
        val_metadata = load_jsonl(metadata / "metadata_val.jsonl")
        if not val or val.keys() != val_metadata.keys():
            raise ValueError("GT val và metadata val phải có cùng danh sách ID.")
    if train.keys() & val.keys():
        raise ValueError("Train và val trùng ảnh.")
    for key in (*train, *val):
        if Path(key).name != key:
            raise ValueError(f"ID ảnh không hợp lệ: {key}")
        shutil.copyfile(root / "data/images_pre" / key, directory / key)
    signature = hashlib.sha256(json.dumps([train, val], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return train, val, full_train, signature


def resolve_resume(project, resume):
    if not resume:
        return None
    project = project.resolve()
    if resume is True:
        runs = sorted(project.glob("train_*"), reverse=True)
        candidates = [run / "last" for run in runs
                      if (run / "last").is_dir() or (run / ".last.previous").is_dir()]
        if not candidates:
            raise FileNotFoundError(f"Không thấy checkpoint last/ của lượt train trong {project}.")
        resume = candidates[0]
    else:
        resume = resume.resolve()
    if (resume.name not in {"last", ".last.previous"} or resume.parent.parent != project
            or not resume.parent.name.startswith("train_")):
        raise ValueError(f"--resume cần {project}/train_.../last hoặc bản .last.previous hợp lệ.")
    if resume.name == "last" and not resume.exists():
        previous = resume.with_name(".last.previous")
        if previous.is_dir():
            print(f"Đọc bản dự phòng từ cơ chế cũ: {previous}", flush=True)
            resume = previous
    if not (resume / "state.json").is_file():
        raise FileNotFoundError(f"Checkpoint thiếu state.json: {resume}")
    return resume


def inspect_resume(project, last, log):
    state = json.loads((last / "state.json").read_text(encoding="utf-8"))
    epoch = state["epoch"]
    last_score = state.get("val_macro_f1", (previous_epoch_row(log, epoch) or {}).get("val_macro_f1"))
    recorded_best = state.get("best") or {}
    if last_score is None and recorded_best.get("epoch") == epoch:
        last_score = recorded_best["macro_f1"]
    best = read_best_score(project / "best")
    print(f"last/ | epoch {epoch} | val macro F1 = {last_score if last_score is not None else 'chưa chấm'} | {last}",
          flush=True)
    if best is not None:
        print(f"best/ | epoch {best.get('epoch', '?')} | val macro F1 = {best['macro_f1']}", flush=True)
    else:
        print("best/ | chưa có checkpoint hợp lệ.", flush=True)
    weights = readable_weights(last)
    print(f"BAO CAO | safe_open đọc được {len(weights)} tệp trọng số của last/ epoch {epoch}.", flush=True)
    if (last / "training.pt").is_file():
        print("CẦN XÁC NHẬN – G3 nếu muốn xóa training.pt cũ trên Drive. Lượt mới bỏ qua tệp này.", flush=True)
    return state


def save_local_training(torch, training_file, optimizer, scheduler, scaler, state):
    training_file.parent.mkdir(parents=True, exist_ok=True)
    staged = training_file.with_suffix(".next")
    try:
        torch.save({"checkpoint_id": state["checkpoint_id"], "epoch": state["epoch"],
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict()}, staged)
        staged.replace(training_file)
    finally:
        staged.unlink(missing_ok=True)


def matching_training(torch, training_file, state):
    if not state.get("checkpoint_id") or not training_file.is_file():
        return None
    payload = torch.load(training_file, map_location="cpu", weights_only=True)
    if (payload.get("checkpoint_id"), payload.get("epoch")) != (state["checkpoint_id"], state["epoch"]):
        return None
    return payload


def read_best_score(path):
    metadata = path / "state.json"
    if (path / WRITE_MARKER).exists() or not metadata.is_file():
        return None
    try:
        state = json.loads(metadata.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    # state.json của bản cũ chứa điểm trong khóa best.
    score = state.get("best", state)
    if not isinstance(score, dict) or "cer" not in score:
        return None
    f1, cer = score.get("macro_f1"), score["cer"]
    if type(f1) not in (int, float) or not 0 <= f1 <= 1:
        return None
    if cer is not None and (type(cer) not in (int, float) or cer < 0 or not math.isfinite(cer)):
        return None
    size, max_length = state.get("size"), state.get("max_length")
    if (not isinstance(size, list) or len(size) != 2 or any(type(side) is not int or side <= 0 for side in size)
            or type(max_length) is not int or max_length <= 0):
        return None
    return score


def publish_best(project, source, state, *, resuming=False, root=None, run_name=None):
    best = state["best"]
    if best is None or (not resuming and best["epoch"] != state["epoch"]):
        return
    path = project / "best"
    old = read_best_score(path)
    if old is not None and rank_score(best) <= rank_score(old):
        return
    if best["epoch"] != state["epoch"]:
        print(f"CẢNH BÁO: Không thể khôi phục best epoch {best['epoch']} từ last epoch {state['epoch']}.",
              flush=True)
        return

    info = {**best, "size": state["size"], "max_length": state["max_length"], "run": run_name or source.parent.name}
    if state.get("variant") == "v2":
        info["variant"] = "v2"
    write_with_watchdog(root or project, source, path, info)
    if resuming:
        print(f"Đã khôi phục best epoch {best['epoch']} từ {source}.", flush=True)


def training_log(root, run_dir, smoke=False, *, variant="legacy"):
    name = DONUT_DIRECTORIES[variant]
    return root / "logs" / (f"{name}_{run_dir.name}.jsonl" if smoke else f"{name}_train_{run_dir.name}.jsonl")


def training_space(root, variant):
    free = drive_space(root)
    if variant == "v2":
        print(f"Drive còn {free / 1e9:.2f} GB. Donut v2 cần ít nhất 6 GB trước khi chạy.", flush=True)
        if free < V2_MIN_FREE:
            raise OSError("Drive còn dưới 6 GB. Giải phóng dung lượng trước khi chạy Donut v2.")
    else:
        print(f"Drive còn {free / 1e9:.2f} GB. Cần ít nhất 3 GB trước mỗi lần ghi.", flush=True)
        require_space(free)


def smoke_spaces(torch, model, processor, directory, train, size, max_length, record):
    """So khoảng trắng ở các trường có cùng nội dung ký tự với đích."""
    model.eval()
    checked = matches = 0
    samples = sorted(train, key=lambda key: train[key]["target"].count(" "), reverse=True)[:3]
    for key in samples:
        target = train[key]["target"]
        ids = processor.tokenizer(target, add_special_tokens=False, verbose=False)["input_ids"]
        recovered = processor.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        generated = {}
        fields, _ = predict_fields(torch, model, processor, directory, key, size, max_length,
                                   observe=generated.update)
        expected, _ = parse_sequence(target)
        aligned = [field for field in FIELDS if expected[field] and fields[field]
                   and any(char.isspace() for char in expected[field])
                   and "".join(expected[field].split()) == "".join(fields[field].split())]
        exact = sum(expected[field] == fields[field] for field in aligned)
        checked += len(aligned)
        matches += exact
        record(event="v2_smoke_spaces", image_id=key, target=target, raw_sequence=generated["raw_sequence"],
               target_round_trip_exact=recovered == target, comparable_fields=aligned, matching_spaces=exact)
    print(f"BAO CAO | Khoảng trắng chuỗi sinh khớp {matches}/{checked} trường có cùng ký tự với đích."
          if checked else "BAO CAO | Chưa thể xác minh khoảng trắng của chuỗi sinh vì nội dung ký tự còn khác đích.",
          flush=True)


def run(root, *, smoke, resume, epochs, batch, accum, local, variant="legacy"):
    if local.resolve().is_relative_to(Path("/content/drive")):
        raise ValueError("--local phải nằm trên đĩa runtime, ví dụ /content.")
    name = DONUT_DIRECTORIES[variant]
    project = (root / "models" / name).resolve()
    if smoke and resume:
        raise ValueError("--smoke dùng lượt riêng và bắt đầu từ Donut-base.")
    resume = resolve_resume(project, resume)
    training_space(root, variant)

    import torch
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    if not torch.cuda.is_available():
        raise RuntimeError("Donut cần GPU CUDA để chạy fp16.")
    run_dir = resume.parent if resume else make_run_dir(project, "smoke" if smoke else "train")
    log = training_log(root, run_dir, smoke, variant=variant)
    log.parent.mkdir(parents=True, exist_ok=True)
    state = inspect_resume(project, resume, log) if resume else {}
    local_state = local / ".nhom5-donut-state"
    if variant == "v2":
        local_state = local_state / name
    training_file = local_state / run_dir.name / "training.pt"

    def record(**row):
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(row, flush=True)

    local.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="donut_", dir=local) as folder:
        local_data = Path(folder)
        train, val, full_train, signature = stage_data(root, local_data, smoke, variant=variant)
        if resume and (state["signature"] != signature or state["smoke"] or state.get("variant", "legacy") != variant
                       or (batch, accum) != (state["batch"], state["accum"])):
            raise ValueError("Checkpoint khác dữ liệu hoặc cấu hình batch/accum của lượt hiện tại.")
        last = resume
        start = state.get("epoch", 0)
        end = 1 if smoke else epochs
        stale = state.get("val_without_f1_improvement", 0)
        previous_free = previous_epoch_free(log, start) if resume else None
        if resume:
            publish_best(project, resume, state, resuming=True, root=root)
        if stale >= PATIENCE:
            print(f"BAO CAO | Donut đã dừng sớm ở epoch {start} | {resume} | log={log}")
            return
        if start >= end:
            raise ValueError(f"Checkpoint đã ở epoch {start}; cần số epoch đích lớn hơn.")
        processor = DonutProcessor.from_pretrained(resume or root / "data" / name / "processor", local_files_only=True)
        labels, max_length = encoded_labels(processor.tokenizer, full_train)
        labels = {key: labels[key] for key in train}
        size = tuple(state.get("size", IMAGE_SIZES[0]))
        best = state.get("best")
        model = optimizer = scheduler = scaler = None
        base_dir = None
        for epoch in range(start + 1, end + 1):
            begun = perf_counter()
            while True:
                try:
                    if model is None:
                        if last:
                            model = VisionEncoderDecoderModel.from_pretrained(last, use_safetensors=True, local_files_only=True)
                        else:
                            base_dir = base_dir or ensure_donut_base(root)
                            model = load_base_model(root, processor.tokenizer, directory=base_dir)
                        model = model.to("cuda")
                        if max_length > model.decoder.config.max_position_embeddings:
                            raise ValueError(f"Đích dài {max_length} token vượt ngữ cảnh decoder.")
                        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, foreach=False)
                        # ConstantLR giữ nguyên 3e-5. Đặt bộ đếm ở epoch đã hoàn thành dù mất optimizer.
                        for group in optimizer.param_groups:
                            group["initial_lr"] = group["lr"]
                        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0,
                                                                        last_epoch=epoch - 2)
                        scaler = torch.amp.GradScaler("cuda")
                        if last:
                            training = matching_training(torch, training_file, state)
                            if training is None:
                                warning = ("CẢNH BÁO: thiếu training.pt cục bộ khớp checkpoint. "
                                           "Khởi tạo lại optimizer/scheduler/scaler, tiếp tục từ trọng số.")
                                record(event="resume_optimizer_reset", checkpoint_epoch=state["epoch"],
                                       next_epoch=epoch, warning=warning)
                            else:
                                optimizer.load_state_dict(training["optimizer"])
                                scheduler.load_state_dict(training["scheduler"])
                                scaler.load_state_dict(training["scaler"])
                            del training
                    torch.cuda.synchronize()
                    epoch_start = perf_counter()
                    loss = train_epoch(torch, model, processor, optimizer, scaler, local_data, labels, size, batch, accum, epoch - 1)
                    torch.cuda.synchronize()
                    train_seconds = perf_counter() - epoch_start
                    validation = score_val(torch, model, processor, local_data, val, size, max_length) if (
                        val and epoch % VAL_INTERVAL == 0) else None
                    scheduler.step()
                    break
                except RuntimeError as error:
                    if size != IMAGE_SIZES[0] or not is_oom(error):
                        raise
                    traceback.print_exc()
                    record(event="fallback_oom", epoch=epoch, old_size=size, size=IMAGE_SIZES[1], error=str(error))
                model = optimizer = scheduler = scaler = None
                gc.collect()
                torch.cuda.empty_cache()
                size = IMAGE_SIZES[1]
            checkpoint = run_dir / "last"
            summary = em_by_field = results = None
            if validation:
                scores, predictions = validation
                summary = scores["summary"]
                require_space(drive_space(root))
                results = write_val(root, scores, predictions, variant=variant)
                em_by_field = {row["field"]: row["exact_match"] for row in scores["per_field"]}
                best, stale = update_selection(best, stale, {"epoch": epoch, "macro_f1": summary["macro_f1"],
                                                              "cer": summary["cer"], "results": str(results)})
            height, width = size
            processor.image_processor.size = {"height": height, "width": width}
            state = {"epoch": epoch, "size": size, "max_length": max_length, "best": best, "signature": signature,
                     "batch": batch, "accum": accum, "smoke": smoke, "val_without_f1_improvement": stale,
                     "checkpoint_id": uuid4().hex, "val_macro_f1": summary["macro_f1"] if summary else None,
                     "variant": variant}
            with TemporaryDirectory(prefix="donut_checkpoint_", dir=local) as staged:
                source = Path(staged)
                model.save_pretrained(source)  # Transformers ghi trọng số safetensors.
                processor.save_pretrained(source)
                save_local_training(torch, training_file, optimizer, scheduler, scaler, state)
                write_with_watchdog(root, source, checkpoint, state)
                publish_best(project, source, state, root=root, run_name=run_dir.name)
            last = checkpoint
            estimated_full = train_seconds * len(full_train) / len(train) if smoke else None
            free = drive_space(root)
            record(event="epoch", epoch=epoch, loss=loss, size=size, max_length=max_length, train_images=len(train),
                   train_seconds=round(train_seconds, 2),
                   estimated_full_epoch_seconds=round(estimated_full, 2) if estimated_full is not None else None,
                   elapsed_seconds=round(perf_counter() - begun, 2), checkpoint=str(checkpoint),
                   checkpoint_bytes=sum(path.stat().st_size for path in checkpoint.iterdir()
                                        if path.is_file() and path.name != "training.pt"),
                   val_macro_f1=state["val_macro_f1"], val_cer=summary["cer"] if summary else None,
                   val_exact_match_by_field=em_by_field, val_results=str(results) if results else None,
                   val_without_f1_improvement=stale, **drive_epoch_metrics(previous_free, free))
            previous_free = free
            if stale >= PATIENCE:
                record(event="early_stop", epoch=epoch, val_without_f1_improvement=stale)
                break
        if best:
            print(f"Checkpoint tốt nhất lượt này: {best}")
        print(f"BAO CAO | Donut: {len(train)} ảnh train; epoch {epoch}; cỡ {size}; loss={loss:.5f}; log={log}")
        if smoke:
            print(f"Ước tính một epoch đầy đủ ({len(full_train)} ảnh): {estimated_full / 60:.1f} phút. "
                  "Dựa trên thời gian huấn luyện thử, chưa gồm chấm val và ghi checkpoint.")
            if variant == "v2":
                smoke_spaces(torch, model, processor, local_data, train, size, max_length, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--local", type=Path, default=Path("/content"))
    parser.add_argument("--variant", choices=DONUT_DIRECTORIES, default="legacy")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--resume", nargs="?", const=True, type=Path, metavar="LAST_DIR",
                      help="Tiếp tục từ last/ đã chỉ định hoặc lượt train gần nhất.")
    mode.add_argument("--inventory", action="store_true", help="In dung lượng Drive và checkpoint cũ, chỉ đọc.")
    mode.add_argument("--check-resume", action="store_true", help="Kiểm tra last/ gần nhất bằng safe_open, chỉ đọc.")
    parser.add_argument("--epochs", type=int, choices=range(1, 31), default=30, metavar="1–30")
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--accum", type=int, choices=range(4, 9), default=8)
    args = parser.parse_args()
    if args.inventory:
        storage_inventory(args.drive_root, variant=args.variant)
        if args.variant == "v2":
            training_space(args.drive_root, args.variant)
        return
    if args.check_resume:
        project = args.drive_root / "models" / DONUT_DIRECTORIES[args.variant]
        last = resolve_resume(project, True)
        inspect_resume(project, last, training_log(args.drive_root, last.parent, variant=args.variant))
        return
    run(args.drive_root, smoke=args.smoke, resume=args.resume, epochs=args.epochs, batch=args.batch,
        accum=args.accum, local=args.local, variant=args.variant)


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        print(error, file=sys.stderr, flush=True)
        raise SystemExit(1) from None
