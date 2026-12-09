"""Huấn luyện Donut với checkpoint theo epoch và chọn theo macro F1 val."""

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

from PIL import Image

from .config import DRIVE_ROOT, FIELDS, SEED
from .donut_prepare import ensure_donut_base, load_base_model, parse_sequence
from .evaluate import evaluate, load_jsonl, make_run_dir, write_csv

IMAGE_SIZES = ((1280, 960), (960, 720))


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


def predict_fields(torch, model, processor, directory, key, size, max_length):
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        ids = model.generate(pixel_values=pixel_values(processor, directory, [key], size),
                             max_new_tokens=max_length, do_sample=False, num_beams=1)
    sequence = processor.tokenizer.decode(ids[0, 1:].tolist(), skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
    return parse_sequence(sequence)


def score_val(torch, model, processor, directory, gt, size, max_length):
    model.eval()

    def predict(key):
        return predict_fields(torch, model, processor, directory, key, size, max_length)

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
        try:
            fields, parsed = predict(key)
            if not parsed:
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
    return evaluate(gt, predictions), predictions


def write_val(root, result, pred):
    output = make_run_dir(root / "results/runs", "C_val")
    for name, rows in result.items():
        write_csv(output / f"C_val_{name}.csv", [rows] if name == "summary" else rows)
    with (output / "C_val.jsonl").open("x", encoding="utf-8") as stream:
        for key, row in pred.items():
            stream.write(json.dumps(dict(row, image_id=key), ensure_ascii=False, allow_nan=False) + "\n")
    return output


def rank_score(summary):
    return [summary["macro_f1"], -summary["cer"] if summary["cer"] is not None else float("-inf")]


def stage_data(root, directory, smoke):
    metadata = root / "data/donut"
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


def save_epoch(torch, path, model, processor, optimizer, scaler, state):
    with TemporaryDirectory(prefix=".epoch-", dir=path.parent) as temp:
        directory = Path(temp) / "checkpoint"
        model.save_pretrained(directory)  # Transformers 5 ghi trọng số safetensors mặc định.
        processor.save_pretrained(directory)
        torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict()}, directory / "training.pt")
        (directory / "state.json").write_text(json.dumps(state, allow_nan=False, indent=2), encoding="utf-8")
        if path.exists():
            raise FileExistsError(path)
        directory.rename(path)


def run(root, *, smoke, resume, epochs, batch, accum, local):
    import torch
    from transformers import DonutProcessor, VisionEncoderDecoderModel

    if not torch.cuda.is_available():
        raise RuntimeError("Donut cần GPU CUDA để chạy fp16.")
    if smoke and resume:
        raise ValueError("--smoke dùng lượt riêng và bắt đầu từ Donut-base.")
    project = root / "models/donut"
    if resume:
        resume = resume.resolve()
        if not resume.is_relative_to(project.resolve()):
            raise ValueError("--resume cần thư mục checkpoint dưới models/donut trên Drive.")
    run_dir = resume.parent if resume else make_run_dir(project, "smoke" if smoke else "train")
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"donut_{run_dir.name}.jsonl"

    def record(**row):
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(row, flush=True)

    local.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="donut_", dir=local) as folder:
        local_data = Path(folder)
        train, val, full_train, signature = stage_data(root, local_data, smoke)
        state = json.loads((resume / "state.json").read_text(encoding="utf-8")) if resume else {}
        if resume and (state["signature"] != signature or state["smoke"] or (batch, accum) != (state["batch"], state["accum"])):
            raise ValueError("Checkpoint khác dữ liệu hoặc cấu hình batch/accum của lượt hiện tại.")
        processor = DonutProcessor.from_pretrained(resume or root / "data/donut/processor", local_files_only=True)
        labels, max_length = encoded_labels(processor.tokenizer, full_train)
        labels = {key: labels[key] for key in train}
        last = resume
        start = state.get("epoch", 0)
        end = 1 if smoke else epochs
        if start >= end:
            raise ValueError(f"Checkpoint đã ở epoch {start}; cần số epoch đích lớn hơn.")
        size = tuple(state.get("size", IMAGE_SIZES[0]))
        best = state.get("best")
        model = optimizer = scaler = None
        base_dir = None
        for epoch in range(start + 1, end + 1):
            while True:
                begun = perf_counter()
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
                        scaler = torch.amp.GradScaler("cuda")
                        if last:
                            training = torch.load(last / "training.pt", map_location="cpu", weights_only=True)
                            optimizer.load_state_dict(training["optimizer"])
                            scaler.load_state_dict(training["scaler"])
                            del training
                    torch.cuda.synchronize()
                    epoch_start = perf_counter()
                    loss = train_epoch(torch, model, processor, optimizer, scaler, local_data, labels, size, batch, accum, epoch - 1)
                    torch.cuda.synchronize()
                    train_seconds = perf_counter() - epoch_start
                    validation = score_val(torch, model, processor, local_data, val, size, max_length) if (
                        val and (epoch % 2 == 0 or epoch == end)) else None
                    break
                except RuntimeError as error:
                    if size != IMAGE_SIZES[0] or not is_oom(error):
                        raise
                    traceback.print_exc()
                    record(event="fallback_oom", epoch=epoch, old_size=size, size=IMAGE_SIZES[1], error=str(error))
                model = optimizer = scaler = None
                gc.collect()
                torch.cuda.empty_cache()
                size = IMAGE_SIZES[1]
            checkpoint = run_dir / f"epoch_{epoch:03d}"
            summary = None
            if validation:
                scores, predictions = validation
                summary = scores["summary"]
                results = write_val(root, scores, predictions)
                rank = rank_score(summary)
                if best is None or rank > rank_score(best):
                    best = {"macro_f1": summary["macro_f1"], "cer": summary["cer"], "checkpoint": str(checkpoint),
                            "results": str(results)}
            height, width = size
            processor.image_processor.size = {"height": height, "width": width}
            state = {"epoch": epoch, "size": size, "max_length": max_length, "best": best, "signature": signature,
                     "batch": batch, "accum": accum, "smoke": smoke}
            save_epoch(torch, checkpoint, model, processor, optimizer, scaler, state)
            last = checkpoint
            estimated_full = train_seconds * len(full_train) / len(train) if smoke else None
            record(event="epoch", epoch=epoch, loss=loss, size=size, max_length=max_length, train_images=len(train),
                   train_seconds=round(train_seconds, 2),
                   estimated_full_epoch_seconds=round(estimated_full, 2) if estimated_full is not None else None,
                   elapsed_seconds=round(perf_counter() - begun, 2), checkpoint=str(checkpoint),
                   checkpoint_bytes=sum(path.stat().st_size for path in checkpoint.iterdir() if path.is_file()),
                   val_macro_f1=summary["macro_f1"] if summary else None, val_cer=summary["cer"] if summary else None)
        if best:
            output = project / "best"
            if not output.exists():
                with TemporaryDirectory(prefix=".best-", dir=project) as temp:
                    staged = Path(temp) / "checkpoint"
                    shutil.copytree(best["checkpoint"], staged, ignore=shutil.ignore_patterns("training.pt"))
                    staged.rename(output)
            else:
                print(f"Đã có thư mục {output}. Checkpoint tốt nhất của lượt mới ở {best['checkpoint']}.")
            print(f"Checkpoint tốt nhất lượt này: {best}")
        print(f"BAO CAO | Donut: {len(train)} ảnh train; epoch {end}; cỡ {size}; loss={loss:.5f}; log={log}")
        if smoke:
            print(f"Ước tính một epoch đầy đủ ({len(full_train)} ảnh): {estimated_full / 60:.1f} phút. "
                  "Dựa trên thời gian huấn luyện thử, chưa gồm chấm val và ghi checkpoint.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--local", type=Path, default=Path("/content"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--resume", type=Path, metavar="CHECKPOINT_DIR")
    parser.add_argument("--epochs", type=int, choices=range(1, 31), default=30, metavar="1–30")
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--accum", type=int, choices=range(4, 9), default=8)
    args = parser.parse_args()
    run(args.drive_root, smoke=args.smoke, resume=args.resume, epochs=args.epochs, batch=args.batch,
        accum=args.accum, local=args.local)


if __name__ == "__main__":
    main()
