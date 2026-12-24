"""10.6b — Donut v2.3, chỉ huấn luyện và đánh giá trên hai tập val."""
import argparse
import csv
import gc
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from PIL import Image

from .augment_v23 import augment, examples
from .build_dot2 import LOG, TRAIN, AUDIT
from .build_gt_moi import json_bytes, verify
from .config import DRIVE_ROOT, SEED
from .donut_checkpoint import readable_weights
from .donut_prepare import target_sequence
from .donut_train import collate_labels, encoded_labels, is_oom, matching_training, score_val
from .donut_v21_train import BATCH, checkpoint, check_training, completed, require_space, token_check
from .drive_trash import account_space as drive_space, remove_checkpoint
from .evaluate import load_jsonl
from .method_c_donut import load_checkpoint
from .prepare_data import write_new
from .review_dot2 import full_rows
from .test_v21 import LOCK, EXCLUDE, digest, publish

SIZES = ((1920, 1440), (1600, 1200))
EPOCHS = 5
CHOICE = "logs/donut_v23_resolution.json"
PROJECT = "models/donut_v23"
ARCHIVE = "results/donut_v23_states"
CSV = "results/donut_v23_val_epochs.csv"
# Vòng 7 v2.1 có đủ trạng thái tối ưu, theo kiểm kê ở mục 13.2.
FULL_CHECKPOINT_BYTES = 2_431_818_302


def datasets(root, lock, *, full=False):
    for name, expected in lock["sha256"].items():
        if name.startswith("models/") or name in ("logs/gt_moi.json", "data/splits/val.txt"):
            if digest(root/name) != expected:
                raise ValueError(f"Sai bản v2.1 đã khóa {name}")
    verify(root, "train")
    verify(root, "val")
    report = json.loads((root/LOG).read_bytes())
    if digest(root/TRAIN) != report["train_sha256"] or digest(root/AUDIT) != report["audit_sha256"]:
        raise ValueError("Dữ liệu đợt 2 khác bản chốt.")
    mc = load_jsonl(root/"data/gt/gt_train.jsonl")
    new = load_jsonl(root/"data/gt/gt_moi_train.jsonl")
    del new[EXCLUDE]
    extra = load_jsonl(root/TRAIN)
    val = {"mc": load_jsonl(root/"data/gt/gt_val_v1.jsonl"), "moi": load_jsonl(root/"data/gt/gt_moi_val.jsonl")}
    groups = [mc, new, extra, *val.values()]
    ids = [k for group in groups for k in group]
    original_count = report.get("train_before_review", report["train"])
    if (list(map(len, groups)) != [924, 134, original_count, 116, 25] or not extra
            or len(ids) != len(set(ids)) or EXCLUDE in ids or any(Path(k).name != k for k in ids)):
        raise ValueError("Sai số lượng hoặc giao tập.")
    for name, rows in (("train", mc), ("val", val["mc"])):
        if set((root/f"data/splits/{name}.txt").read_text(encoding="utf-8-sig").split()) != rows.keys():
            raise ValueError(f"Sai danh sách MC-OCR {name}.")
    # Lượt thử đo thời gian trên bản gốc. Mỗi bản lưu huấn luyện gắn với tập thực sự học.
    probe_signature = signature = sha256(json_bytes([groups, digest(LOCK), report["sheet_sha256"]])).hexdigest()
    if full:
        extra = full_rows(extra, report)
        signature = sha256(json_bytes([probe_signature, report["review"]["full_sha256"]])).hexdigest()
    return (mc, new | extra, val, signature), probe_signature


def samples(mc, new, smoke):
    if smoke:
        rng = random.Random(SEED)
        return rng.sample(sorted(mc), 12) + rng.sample(sorted(new), 8)
    return sorted(mc) + sorted(new)*2


def choose(trials):
    for size in SIZES:
        for trial in trials:
            if tuple(trial["size"]) == size and not trial["oom"] and trial["minutes"] <= 35:
                return trial
    return None


def update_metrics(root, history):
    ref = json.loads(LOCK.read_bytes())["metrics"]
    fields = ["version", "epoch", "mc_macro_f1", "moi_macro_f1", "mean_macro_f1",
              "mc_cer", "moi_cer", "loss", "train_seconds", "val_seconds"]
    rows = [dict(version="v2.1", **{k: round(ref[k], 4) for k in fields[1:5]})]
    rows.extend(dict(version="v2.3", **s["metrics"]) for _, s in history)
    path = root/CSV
    saved = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            saved = list(csv.DictReader(stream))
        if saved != [{k: str(row.get(k, "")) for k in fields} for row in rows[:len(saved)]]:
            raise ValueError("CSV khác lịch sử, không ghi đè.")
    if len(saved) < len(rows):
        with path.open("a" if saved else "x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not saved:
                writer.writeheader()
            writer.writerows(rows[len(saved):])


def train_epoch(torch, model, processor, optimizer, scheduler, scaler, keys, labels, folder, epoch, size):
    rng = random.Random(SEED+epoch)
    order = list(keys)
    rng.shuffle(order)
    torch.manual_seed(SEED+epoch)
    model.train()
    losses = []
    for start in range(0, len(order), BATCH):
        window = order[start:start+BATCH]
        optimizer.zero_grad(set_to_none=True)
        for key in window:
            with Image.open(folder/key) as image:
                augmented = augment(image, rng)
            pixels = processor.image_processor([augmented], size=dict(height=size[0], width=size[1]),
                                               return_tensors="pt").pixel_values.to("cuda")
            sample = labels[key]
            kwargs = {}
            if isinstance(sample, tuple):
                # v2.5: đầu vào đầy đủ đã dịch phải, nhãn mất mát che hai trường đầu.
                decoder, sample = sample
                kwargs["decoder_input_ids"] = torch.tensor([decoder], dtype=torch.long, device="cuda")
            target = collate_labels(torch, [sample]).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(pixel_values=pixels, labels=target, use_cache=False, **kwargs).loss
            value = loss.detach().item()
            if not math.isfinite(value):
                raise FloatingPointError(f"Loss lỗi tại {key}.")
            losses.append(value)
            scaler.scale(loss / len(window)).backward()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        if (start//BATCH+1) % 25 == 0:
            print(epoch, start+len(window), len(keys), "loss", mean(losses), flush=True)
    optimizer.zero_grad(set_to_none=True)
    return mean(losses)


def rotate(torch, root, history, *, just_checked=False):
    """Lưu lịch sử trước khi thu hồi, kể cả khi tiếp tục từ bản chưa xoay vòng."""
    if not history:
        return
    project = root/PROJECT
    if project.resolve() != root.resolve()/PROJECT:
        raise ValueError("Không xoay vòng qua liên kết thư mục.")
    archive = root/ARCHIVE
    latest, state = history[-1]
    best, _ = max(history, key=lambda pair: pair[1]["metrics"]["mean_macro_f1"])
    for folder, info in history:
        expected = project / f"epoch_{info['epoch']:02}_{info['checkpoint_id']}"
        if (folder != expected or folder.resolve().parent != project.resolve() or folder.is_symlink()
                or info["smoke"] or not math.isfinite(info["metrics"]["mean_macro_f1"])):
            raise ValueError(f"Thư mục không hợp lệ: {folder}")
        allowed = {"state.json", "training.pt", "config.json", "generation_config.json",
                   "model.safetensors", "processor_config.json", "tokenizer_config.json", "tokenizer.json",
                   "preprocessor_config.json", "special_tokens_map.json", "added_tokens.json"}
        if folder.exists() and any(p.is_symlink() or not p.is_file() or p.name not in allowed
                                   for p in folder.iterdir()):
            raise ValueError(f"Cấu trúc checkpoint lạ: {folder}")
        marker = folder/"state.json"
        if folder in (latest, best) or (folder.exists() and any(folder.iterdir())):
            if marker.read_bytes() != json_bytes(info):
                raise ValueError(f"Không xác minh được {marker}")
    if not just_checked:
        check_training(torch, latest, state)
    if best != latest:
        readable_weights(best)
    for folder, info in history:
        dest = archive/(folder.name+".json")
        write_new(dest, json_bytes(info))
        if dest.read_bytes() != json_bytes(info):
            raise IOError(f"Lỗi lưu lịch sử {dest}")
    update_metrics(root, history)
    for _, info in history:
        publish(root/f"logs/donut_v23_epoch_{info['epoch']:02}.json", json_bytes(info["metrics"]))
    for folder, _ in history[:-1]:
        if folder == best:
            if (folder/"training.pt").is_file():
                remove_checkpoint(root, folder/"training.pt", strict=True)
        elif folder.exists() and any(folder.iterdir()):
            remove_checkpoint(root, folder, strict=True)


def fit(torch, root, lock, data, size, use_gc, smoke, history, *,
        epochs=EPOCHS, project=PROJECT, after_epoch=rotate, teacher=None):
    mc, new, val, signature = data
    keys = samples(mc, new, smoke)
    if teacher:
        if smoke:
            keys = keys[:8] + keys[12:18] + sorted(teacher)[:6]
        else:
            keys += sorted(teacher)
    model, processor, _, length = load_checkpoint(history[-1][0] if history else root/lock["checkpoint"])
    if use_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = {k: {"target": target_sequence(r["fields"])} for k, r in (mc | new | (teacher or {})).items()}
    labels, longest = encoded_labels(processor.tokenizer, targets)
    if teacher:
        from .donut_v25_train import masked_example
        for k in teacher:
            labels[k] = masked_example(processor.tokenizer, labels[k], model.config.decoder_start_token_id,
                                       teacher[k].get("mask_fields", ("SELLER", "ADDRESS")))
        for k, row in mc.items():
            if row.get("mask_fields"):
                labels[k] = masked_example(processor.tokenizer, labels[k], model.config.decoder_start_token_id,
                                           row["mask_fields"])
    length = max(191, length, longest)
    if length > model.decoder.config.max_position_embeddings:
        raise ValueError("Đích vượt ngữ cảnh, không tự cắt.")
    model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-5, foreach=False)
    warmup = math.ceil(.05*math.ceil(len(keys)/BATCH)*(1 if smoke else epochs))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step+1)/warmup))
    scaler = torch.amp.GradScaler("cuda")
    if history:
        path, state = history[-1]
        payload = matching_training(torch, path/"training.pt", state)
        if not payload:
            raise ValueError("Không khôi phục được trạng thái huấn luyện.")
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        del payload
        print(f"Đã nạp trọng số và trạng thái tối ưu vòng {state['epoch']}. Tiếp tục vòng {state['epoch']+1}.",
              flush=True)
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for key in sorted(set(keys)):
            source = "data/moi/images_pre" if key in new else "data/images_pre"
            if teacher and key in teacher:
                source = "data/v25/images_pre"
            shutil.copyfile(root/source/key, folder/key)
        if smoke and project == PROJECT:
            examples(root, folder, keys)
        for epoch in range(len(history)+1, 2 if smoke else epochs+1):
            if not smoke:
                require_space(drive_space(root), history[-1][0] if history else None)
            torch.cuda.synchronize()
            start = perf_counter()
            loss = train_epoch(torch, model, processor, optimizer, scheduler, scaler, keys, labels, folder, epoch, size)
            torch.cuda.synchronize()
            seconds = perf_counter()-start
            metrics = dict(epoch=epoch, loss=loss, train_seconds=seconds)
            start = perf_counter()
            for name, truth in val.items():
                source = root/("data/images_pre" if name == "mc" else "data/moi/images_pre")
                scores, pred = score_val(torch, model, processor, source, truth, size, length)
                if any(r["error"] not in (None, "parse_fail") for r in pred.values()):
                    raise RuntimeError(f"Lỗi suy luận val {name}.")
                metrics[name+"_macro_f1"] = scores["summary"]["macro_f1"]
                metrics[name+"_cer"] = scores["summary"]["cer"]
            torch.cuda.synchronize()
            elapsed = perf_counter()-start
            if smoke:
                seconds_per_sample = seconds/len(keys)
                minutes = (seconds_per_sample*(len(samples(mc, new, False))+len(teacher or {}))+elapsed)/60
                return dict(seconds_per_sample=seconds_per_sample, val_seconds=elapsed, minutes=minutes)
            metrics["val_seconds"] = elapsed
            metrics["mean_macro_f1"] = mean([metrics["mc_macro_f1"], metrics["moi_macro_f1"]])
            state = dict(epoch=epoch, checkpoint_id=uuid4().hex, size=list(size), max_length=length,
                         signature=signature, metrics=metrics, smoke=False, gradient_checkpointing=use_gc)
            path = checkpoint(torch, root/project, model, processor, optimizer, scheduler, scaler, state,
                              space_available=lambda: drive_space(root))
            history.append((path, state))
            print("BAO CAO", path, metrics, flush=True)
            after_epoch(torch, root, history, just_checked=True)


def probe(torch, root, lock, data):
    trials = []
    for size in SIZES:
        for use_gc in (False, True):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            result = dict(size=size, gradient_checkpointing=use_gc, oom=False)
            try:
                result.update(fit(torch, root, lock, data, size, use_gc, True, []))
            except RuntimeError as exc:
                if not is_oom(exc):
                    raise
                result["oom"] = True
            result["peak_GB"] = torch.cuda.max_memory_allocated()/1e9
            trials.append(result)
            print("Thử 20 ảnh", result, flush=True)
            if not result["oom"]:
                break
    choice = choose(trials)
    report = dict(signature=data[-1], trials=trials, choice=choice,
                  reason="Cao nhất đủ bộ nhớ T4 và ≤35 phút huấn luyện + hai val, không tính ghi tệp."
                  if choice else "Không mức nào đạt, dừng trước huấn luyện.")
    publish(root/(CHOICE if choice else f"logs/v23_fail_{uuid4().hex}.json"), json_bytes(report))
    return report


def check_space(root):
    free = drive_space(root)
    needed = math.ceil(1.2 * FULL_CHECKPOINT_BYTES) + 1_000_000_000
    print(f"Drive còn {free/1e9:.2f} GB, lượt đầu cần {needed/1e9:.2f} GB (gồm 1 GB dự phòng).")
    if free < needed:
        raise OSError(f"Thiếu {needed-free:,} byte trước lượt đầu.")


def run(root, full=False, resume=False):
    import torch
    from tokenizers import Tokenizer
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Chọn GPU T4.")
    lock = json.loads(LOCK.read_bytes())
    data, probe_signature = datasets(root, lock, full=full)
    mc, new, val, signature = data
    print("Huấn luyện" if full else "Bản chốt dùng đo thời gian", len(mc), "+", len(new), "× 2 =",
          len(samples(mc, new, False)), "val", *map(len, val.values()))
    if not (root/CHOICE).exists():
        if full:
            raise ValueError("Cần chạy thử và duyệt G2 trước.")
        check_space(root)
        stats = token_check(Tokenizer.from_file(str(root/lock["checkpoint"]/"tokenizer.json")), new)
        print("Tokenizer v2", stats)
        publish(root/"logs/v23_tokenizer.json", json_bytes(stats))
        report = probe(torch, root, lock, data)
    else:
        report = json.loads((root/CHOICE).read_bytes())
    selected = report["choice"]
    print("BAO CAO", report)
    if not selected:
        raise RuntimeError("Không đủ điều kiện huấn luyện.")
    if report["signature"] != probe_signature or choose(report["trials"]) != selected:
        raise ValueError("Kết quả thử không khớp dữ liệu hoặc tiêu chí.")
    if not full:
        print("CẦN XÁC NHẬN – G2")
        return
    size, use_gc = tuple(selected["size"]), selected["gradient_checkpointing"]
    project = root/PROJECT
    project.mkdir(parents=True, exist_ok=True)
    history = completed(project, root/ARCHIVE)
    if history and not resume:
        raise FileExistsError("Đã có vòng hoàn tất, bật RESUME.")
    if resume and not history:
        raise FileNotFoundError("Không tìm thấy vòng đã lưu. Không bắt đầu lại khi dùng --resume.")
    if not history:
        check_space(root)
    for _, state in history:
        if (state["signature"] != signature or tuple(state["size"]) != size
                or state["gradient_checkpointing"] != use_gc):
            raise ValueError("Dữ liệu hoặc cấu hình khác lượt đang học.")
    rotate(torch, root, history)
    if len(history) < EPOCHS:
        fit(torch, root, lock, data, size, use_gc, False, history)
    path, best = max(history, key=lambda item: item[1]["metrics"]["mean_macro_f1"])
    publish(project/"best.json", json_bytes(dict(path=path.relative_to(root).as_posix(), metrics=best["metrics"])))
    print("BAO CAO tốt nhất", path, best["metrics"], "Chờ xác nhận khóa v2.3.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--space", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.resume and not args.full:
        parser.error("--resume cần --full")
    if args.space:
        check_space(args.root)
    else:
        run(args.root, args.full, args.resume)


if __name__ == "__main__":
    main()
