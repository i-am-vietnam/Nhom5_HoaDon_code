"""Tiếp tục tinh chỉnh C v1.0. Mặc định chỉ thử 20 ảnh, không có chế độ test."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

from .build_gt_moi import verify, json_bytes
from .config import DRIVE_ROOT, SEED
from .demo import checked, load_lock
from .donut_checkpoint import readable_weights, drive_space
from .drive_trash import remove_checkpoint
from .donut_prepare import target_sequence
from .donut_train import collate_labels, encoded_labels, matching_training, save_local_training, score_val
from .donut_v2_val import CHECKPOINT, check_best
from .evaluate import load_jsonl
from .method_c_donut import load_checkpoint
from .prepare_data import write_new

SIZE = (1280, 960)
EPOCHS = 8
BATCH = 8


def augment(image, rng):
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    offsets = np.float32([[rng.uniform(-.025, .025)*w, rng.uniform(-.025, .025)*h] for _ in corners])
    rotation = cv2.getRotationMatrix2D((w/2, h/2), rng.uniform(-5, 5), 1)
    dest = cv2.transform((corners+offsets)[None], rotation)[0]
    # Đưa đủ bốn góc vào khung, tránh cắt chữ sát mép.
    scale = min(1., (w-1)/np.ptp(dest[:, 0]), (h-1)/np.ptp(dest[:, 1]))
    dest = ((dest-(dest.min(0)+dest.max(0))/2)*scale + [w/2, h/2]).astype(np.float32)
    rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(corners, dest), (w, h),
                              borderValue=(255, 255, 255))
    rgb = np.clip(((rgb.astype(np.float32)-128)*rng.uniform(.8, 1.2)+128)*rng.uniform(.8, 1.2),
                  0, 255).astype("uint8")
    if rng.random() < .2:
        rgb = cv2.GaussianBlur(rgb, (3, 3), .8)
    if rng.random() < .3:
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, rng.randint(50, 90)])
        if not ok:
            raise ValueError("Lỗi nén JPEG.")
        rgb = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def token_check(tokenizer, new):
    unknown = tokenizer.token_to_id("<unk>")
    if unknown is None:
        raise ValueError("Tokenizer thiếu mã <unk>.")
    missing, count, longest = [], 0, 0
    for row in new.values():
        text = target_sequence(row["fields"])
        encoded = tokenizer.encode(text, add_special_tokens=False)
        count += len(encoded.ids)
        longest = max(longest, len(encoded.ids)+1)
        missing.extend(text[a:b] for code, (a, b) in zip(encoded.ids, encoded.offsets) if code == unknown)
    if not count:
        raise ValueError("Thiếu train mới.")
    return dict(unk=len(missing), tokens=count, rate=len(missing)/count,
                symbols=sorted(set(missing)), max_length=longest)


def samples(mc, new, large, smoke):
    if smoke:
        rng = random.Random(SEED)
        if not set(large) <= set(new):
            raise ValueError("Ảnh thử ngoài train mới.")
        return rng.sample(sorted(mc), 15) + rng.sample(sorted(large), 5)
    return sorted(mc) + sorted(new)*3


def train_epoch(torch, model, processor, optimizer, scheduler, scaler, keys, labels, folder, epoch):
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
            pixels = processor.image_processor([augmented], size=dict(height=SIZE[0], width=SIZE[1]),
                                               return_tensors="pt").pixel_values.to("cuda")
            target = collate_labels(torch, [labels[key]]).to("cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(pixel_values=pixels, labels=target, use_cache=False).loss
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


def completed(project, archive=None):
    # Bản lưu lịch sử và bản cạnh trọng số phải trùng nhau.
    records = {}
    for path in project.glob("epoch_*_*/state.json"):
        records[path.parent] = json.loads(path.read_bytes())
    if archive:
        for path in archive.glob("epoch_*_*.json"):
            folder = project/path.stem
            state = json.loads(path.read_bytes())
            if records.setdefault(folder, state) != state:
                raise ValueError(f"Lịch sử khác checkpoint {folder}.")
    history = sorted(records.items(), key=lambda pair: pair[1]["epoch"])
    if [s["epoch"] for _, s in history] != list(range(1, len(history)+1)):
        raise ValueError("Chuỗi checkpoint bị thiếu hoặc trùng epoch.")
    return history


def require_space(free, previous=None):
    needed = 3_000_000_000
    if previous:
        size = sum(p.stat().st_size for p in previous.iterdir() if p.is_file())
        needed = math.ceil(size*1.2)
    if free < needed:
        raise OSError(f"Drive còn {free/1e9:.2f} GB, cần {needed/1e9:.2f} GB. Chạy don_drive --dry-run.")


def check_training(torch, folder, state):
    readable_weights(folder)
    payload = matching_training(torch, folder/"training.pt", state)
    if not payload or not {"optimizer", "scheduler", "scaler"} <= payload.keys():
        raise ValueError(f"Không đọc được trạng thái để chạy tiếp ở {folder}.")


def rotate(torch, root, history, *, just_checked=False):
    """Lưu lịch sử trước khi thu hồi, kể cả khi tiếp tục từ bản chưa xoay vòng."""
    if not history:
        return
    project = root/"models/donut_v21"
    if project.resolve() != root.resolve()/"models/donut_v21":
        raise ValueError("Không xoay vòng qua liên kết thư mục.")
    archive = root/"results/donut_v21_states"
    latest, state = history[-1]
    best, _ = max(history, key=lambda pair: pair[1]["metrics"]["mean_macro_f1"])
    for folder, info in history:
        expected = project / f"epoch_{info['epoch']:02}_{info['checkpoint_id']}"
        if (folder != expected or folder.resolve().parent != project.resolve() or folder.is_symlink()
                or info["smoke"] or not math.isfinite(info["metrics"]["mean_macro_f1"])):
            raise ValueError(f"Thư mục không hợp lệ: {folder}")
        if folder.exists() and any(p.is_symlink() or not p.is_file() for p in folder.iterdir()):
            raise ValueError(f"Cấu trúc checkpoint lạ: {folder}")
        marker = folder/"state.json"
        if folder in (latest, best) or marker.exists():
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
    for folder, _ in history[:-1]:
        if folder == best:
            if (folder/"training.pt").is_file():
                remove_checkpoint(root, folder/"training.pt")
        elif folder.exists():
            remove_checkpoint(root, folder)


def checkpoint(torch, project, model, processor, optimizer, scheduler, scaler, state, *, space_available=None):
    path = project / f"epoch_{state['epoch']:02}_{state['checkpoint_id']}"
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        model.save_pretrained(stage)
        processor.save_pretrained(stage)
        save_local_training(torch, stage/"training.pt", optimizer, scheduler, scaler, state)
        require_space(space_available() if space_available else drive_space(project), stage)
        path.mkdir()
        for src in stage.iterdir():
            if src.is_file():
                with src.open("rb") as inp, (path/src.name).open("xb") as out:
                    shutil.copyfileobj(inp, out, length=8*1024**2)
                if src.stat().st_size != (path/src.name).stat().st_size:
                    raise IOError(f"Ghi dở {src.name}. Dùng --resume.")
    check_training(torch, path, state)
    write_new(path/"state.json", json_bytes(state))
    return path


def update_metrics(root, history):
    """Ghi nối tiếp sau mỗi epoch, khôi phục dòng thiếu khi phiên trước ngắt sau khi lưu."""
    path = root/"results/donut_v21_val_epochs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as f:
            saved = list(csv.DictReader(f))
    rows = [state["metrics"] for _, state in history]
    if saved != [{k: str(v) for k, v in r.items()} for r in rows[:len(saved)]]:
        raise ValueError("CSV val khác lịch sử checkpoint, dừng để tránh ghi lẫn.")
    if len(rows) > len(saved):
        with path.open("a" if saved else "x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted(rows[0]))
            if not saved:
                writer.writeheader()
            writer.writerows(rows[len(saved):])


def publish(root, history):
    best_path, best = max(history, key=lambda pair: pair[1]["metrics"]["mean_macro_f1"])
    write_new(root/"models/donut_v21/best.json",
              json_bytes(dict(path=str(best_path.relative_to(root)), metrics=best["metrics"])))
    print("BAO CAO checkpoint tốt nhất", best_path, best["metrics"])


def run(root, full=False, resume=False, trial=None):
    from tokenizers import Tokenizer
    import torch
    if trial and full:
        raise ValueError("Không huấn luyện đầy đủ từ dữ liệu tạm.")
    smoke = not full
    base = trial or root/"data/moi"
    if not trial:
        verify(root, "train")
    new = load_jsonl(base/"train_preview.jsonl" if trial else root/"data/gt/gt_moi_train.jsonl")
    large = json.loads((base/"large_train.json").read_text(encoding="utf8"))
    mc = load_jsonl(root/"data/gt/gt_train.jsonl")
    if len(mc) != 924 or set(mc) & set(new):
        raise ValueError("Train MC-OCR thiếu hoặc trùng mã với ảnh mới.")
    check_best(root, 8)
    lock = load_lock(root)
    tokenizer_path = checked(root, lock, (CHECKPOINT/"tokenizer.json").as_posix())
    stats = token_check(Tokenizer.from_file(str(tokenizer_path)), new)
    print("BAO CAO tokenizer train mới", stats, flush=True)
    report_dir = trial or root/"logs"
    write_new(report_dir/"v21_tokenizer.json", json_bytes(stats))
    if stats["rate"] > .005:
        raise ValueError(f"DỪNG: <unk> vượt 0,5%. Ký tự bị thiếu {stats['symbols']}")
    if not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU T4.")
    for name in lock["sha256"]:
        if name.startswith(CHECKPOINT.as_posix()+"/"):
            checked(root, lock, name)
    keys = samples(mc, new, large, smoke)
    source = root/"data/images_pre"
    newer = root/"data/moi/images_pre"
    val = {}
    if full:
        verify(root, "val")
        val = {"mc": load_jsonl(root/"data/gt/gt_val_v1.jsonl"), "moi": load_jsonl(root/"data/gt/gt_moi_val.jsonl")}
        if len(val["mc"]) != 116 or not val["moi"] or set(keys) & (val["mc"].keys() | val["moi"].keys()):
            raise ValueError("Tập val không hợp lệ.")
    signature = hashlib.sha256(json_bytes([keys, new, val, lock["C"]])).hexdigest()
    if full:
        project = root/"models/donut_v21"
    else:
        project = base/"thu_nghiem" if not trial else trial
        project = project/("smoke_"+uuid4().hex[:12])
    project.mkdir(parents=True, exist_ok=True)
    history = completed(project, root/"results/donut_v21_states" if full else None)
    if history and not resume:
        raise FileExistsError("Đã có checkpoint v2.1, thêm --resume.")
    if any(state["signature"] != signature for _, state in history):
        raise ValueError("Không thể tiếp tục vì dữ liệu đã thay đổi.")
    if full:
        rotate(torch, root, history)
    if len(history) == EPOCHS:
        return publish(root, history)
    model, processor, size, length = load_checkpoint(history[-1][0] if history else root/CHECKPOINT)
    if size != SIZE:
        raise ValueError(f"Sai kích thước checkpoint: {size}")
    train = {k: {"target": target_sequence((new if k in new else mc)[k]["fields"])} for k in set(keys)}
    labels, longest = encoded_labels(processor.tokenizer, train)
    length = max(longest, length)
    if length > model.decoder.config.max_position_embeddings:
        raise ValueError("Đích dài hơn ngữ cảnh. Không tự cắt nhãn.")
    model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, foreach=False)
    warmup = math.ceil(.05*math.ceil(len(keys)/BATCH)*(1 if smoke else EPOCHS))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step+1)/warmup))
    scaler = torch.amp.GradScaler("cuda")
    if history:
        path, state = history[-1]
        payload = matching_training(torch, path/"training.pt", state)
        if not payload:
            raise ValueError("Trạng thái tối ưu không khớp checkpoint.")
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        del payload
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for k in set(keys):
            if Path(k).name != k:
                raise ValueError("Mã ảnh không hợp lệ.")
            shutil.copyfile((newer if k in new else source)/k, folder/k)
        for epoch in range(len(history)+1, 2 if smoke else EPOCHS+1):
            require_space(drive_space(project), history[-1][0] if history else None)
            start = perf_counter()
            loss = train_epoch(torch, model, processor, optimizer, scheduler, scaler, keys, labels, folder, epoch)
            torch.cuda.synchronize()
            seconds = perf_counter()-start
            metrics = dict(epoch=epoch, loss=loss, train_seconds=seconds)
            for name, truth in val.items():
                scores, pred = score_val(torch, model, processor, source if name=="mc" else newer, truth, SIZE, length)
                if any(r["error"] not in (None, "parse_fail") for r in pred.values()):
                    raise RuntimeError(f"Lỗi suy luận val {name}.")
                metrics[name+"_macro_f1"] = scores["summary"]["macro_f1"]
                metrics[name+"_cer"] = scores["summary"]["cer"]
            if full:
                metrics["mean_macro_f1"] = (metrics["mc_macro_f1"]+metrics["moi_macro_f1"])/2
            state = dict(epoch=epoch, checkpoint_id=uuid4().hex, size=SIZE, max_length=length,
                         signature=signature, metrics=metrics, smoke=smoke)
            path = checkpoint(torch, project, model, processor, optimizer, scheduler, scaler, state)
            history.append((path, state))
            print("BAO CAO", path, metrics, flush=True)
            if smoke:
                estimate = seconds/20*(924+3*len(new))/60
                info = dict(images=20, mc=15, new=5, train_minutes_estimate=estimate, **metrics)
                write_new(project/"smoke.json", json_bytes(info))
                print("BAO CAO ước tính phút/epoch chưa gồm val và lưu", estimate)
            else:
                rotate(torch, root, history, just_checked=True)
                write_new(root/f"logs/donut_v21_epoch_{epoch:02}.json", json_bytes(metrics))
    if full:
        publish(root, history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trial", type=Path, help="Thư mục tạm do build_gt_moi --trial tạo")
    args = parser.parse_args()
    run(args.root, args.full, args.resume, args.trial)


if __name__ == "__main__":
    main()
