"""10.4. Một lượt C21 theo thẻ v2.1, lưu từng ảnh để tiếp tục sau ngắt."""
import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import subprocess
import unicodedata
from uuid import uuid4

from . import eval_e4
from .apply_kiem_tra_test import verified_gt
from .build_gt_moi import json_bytes, source_gt, verify
from .config import DRIVE_ROOT, FIELDS
from .donut_train import predict_fields
from .evaluate import cleaned_fields, load_jsonl, paired_images, validate_method
from .method_c_donut import load_checkpoint
from .prepare_data import write_new
from .run_test import measured_rows, warm_model

CODE = Path(__file__).resolve().parents[1]
LOCK = CODE/"logs/test_lock_v2.1.json"
EXCLUDE = "00004583.jpg"
FOLDERS = {"test": "data/images_pre", "e4": "data/e4/images_pre",
           "moi_test_seen": "data/moi/images_pre", "moi_test_unseen": "data/moi/images_pre"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_lock(root):
    def git(*args):
        return subprocess.run(["git", *args], cwd=CODE, capture_output=True, text=True, check=True).stdout.strip()

    commit = git("rev-parse", "refs/tags/v2.1^{commit}")
    if git("rev-parse", "HEAD") != commit or git("status", "--porcelain", "--", "src", "logs/test_lock_v2.1.json",
                                                "requirements.txt", "requirements-nodeps.txt"):
        raise RuntimeError("Cần mã sạch đúng thẻ v2.1.")
    lock = json.loads(LOCK.read_bytes())
    for package, expected in lock["versions"].items():
        if version(package) != expected:
            raise RuntimeError(f"Cần {package}=={expected}, đang có {version(package)}.")
    folder = root/lock["checkpoint"]
    if {p.name for p in folder.iterdir()} != {Path(p).name for p in lock["sha256"] if p.startswith("models/")}:
        raise ValueError("Danh sách tệp checkpoint đã thay đổi.")
    for name, expected in lock["sha256"].items():
        if digest(root/name) != expected:
            raise ValueError(f"Sai SHA-256 {name}.")
    state = json.loads((folder/"state.json").read_bytes())
    if any(state[k] != lock[k] for k in ("epoch", "metrics", "max_length", "size")):
        raise ValueError("Trạng thái khác bản khóa.")
    return lock, commit


def shop_counts(train):
    def compact(s):
        s = unicodedata.normalize("NFD", (s or "").casefold().replace("đ", "d"))
        return "".join(c for c in s if c.isalnum())
    names = [compact(row["fields"]["SELLER"]) for row in train.values()]
    return {shop: sum(compact(shop) in n for n in names)
            for shop in ("Nhà sách Bạch Đằng", "Điện máy Nội thất Chợ Lớn", "Long Châu", "Kohnan", "Tocotoco", "YaMe")}


def clean_splits(root, reviewed):
    # Không ghi đè lịch sử đã băm của lần huấn luyện và lần duyệt nhãn.
    groups = {}
    for split in ("train", "val", "test_seen", "test_unseen"):
        verify(root, split)
        rows = reviewed[split] if split in reviewed else load_jsonl(root/source_gt(split))
        ids = (root/f"data/moi/splits/{split}.txt").read_text(encoding="utf8").splitlines()
        if ids != list(rows):
            raise ValueError(f"Khác danh sách ảnh {split}")
        groups[split] = rows
    origin = [s for s, rows in groups.items() if EXCLUDE in rows]
    print(EXCLUDE, "tập gốc", origin)
    if origin != ["train"]:
        raise ValueError("Khác hồ sơ đã xác minh. Không thay đổi test của notebook 18.")
    del groups["train"][EXCLUDE]
    keys = [k for rows in groups.values() for k in rows]
    if len(set(keys)) != len(keys) or list(map(len, groups.values())) != [134, 25, 41, 39]:
        raise ValueError("Tập mới sai số lượng hoặc trùng ảnh.")
    dest = root/"data/moi/loc_104"
    for split, rows in groups.items():
        write_new(dest/f"splits/{split}.txt", ("\n".join(rows)+"\n").encode())
        write_new(dest/f"gt/gt_moi_{split}.jsonl", b"".join(json_bytes(r) for r in rows.values()))
    counts = shop_counts(groups["train"])
    print("Số ảnh train mới theo SELLER", counts)
    write_new(dest/"kiem_tra.json", json_bytes(dict(excluded=EXCLUDE, original=origin, e4=counts)))
    return counts


def inputs(root):
    reviewed = verified_gt(root)
    clean_splits(root, reviewed)
    mc = load_jsonl(root/"data/gt/gt_test_v1.jsonl")
    if len(mc) != 115 or set(mc) != set((root/"data/splits/test.txt").read_text(encoding="utf-8-sig").split()):
        raise ValueError("Sai tập MC-OCR.")
    with redirect_stdout(StringIO()):
        e4 = eval_e4.labels((root/"data/e4/raw/test_image.xlsx").read_bytes())
    groups = {"test": mc, "e4": e4, **{"moi_"+k: v for k, v in reviewed.items()}}
    for name, rows in groups.items():
        if any(Path(k).name != k or not (root/FOLDERS[name]/k).is_file() for k in rows):
            raise ValueError(f"Thiếu ảnh đã tiền xử lý trong {name}.")
    print("Đã kiểm gt_moi_v1 và ảnh", {k: len(v) for k, v in groups.items()})
    return groups


def publish(path, data):
    """Chỉ công bố tệp đã ghi đủ. Không thay tệp đã có."""
    if path.exists():
        return write_new(path, data)
    tmp = path.with_name(path.name+"."+uuid4().hex+".part")
    write_new(tmp, data)
    if tmp.read_bytes() != data or path.exists():
        raise IOError(f"Không thể công bố {path}.")
    tmp.rename(path)


def collect(root, name, truth, infer):
    path = root/f"preds/C21_{name}.jsonl"
    if not path.exists():
        directory = root/"preds/C21_progress"/name
        rows = {}
        for key in truth:
            item = directory/(key+".json")
            if item.exists():
                row = json.loads(item.read_bytes())
            else:
                # Cứu cả bản đã ghi trọn nhưng ngắt trước thao tác đổi tên.
                row = None
                for tmp in directory.glob(item.name+".*.part"):
                    try:
                        row = json.loads(tmp.read_bytes())
                    except (ValueError, UnicodeError):
                        continue
                    break
                if row is None:
                    row = infer(root/FOLDERS[name], key)
            if row["image_id"] != key or row["method"] != "C21":
                raise ValueError(f"Sai dự đoán đã lưu {key}.")
            cleaned_fields(row, key)
            if row["boxes"] or not isinstance(row["latency_ms"], (int, float)) or "error" not in row:
                raise ValueError(f"Dự đoán chưa đủ dữ liệu {key}.")
            if not item.exists():
                publish(item, json_bytes(row))
            rows[key] = row
            if len(rows) % 20 == 0:
                print(name, len(rows), "/", len(truth), flush=True)
        publish(path, b"".join(json_bytes(r) for r in rows.values()))
    pred = load_jsonl(path)
    validate_method(pred, "C21")
    paired_images(truth, pred)
    return pred


def predictor(root, lock, torch):
    model, processor, size, length = load_checkpoint(root/lock["checkpoint"])
    model.eval().to("cuda")
    sync = torch.cuda.synchronize

    def predict(folder, key):
        fields, parsed = predict_fields(torch, model, processor, folder, key, size, length)
        return fields if parsed else dict.fromkeys(FIELDS), [], None if parsed else "parse_fail"

    warm = (root/"data/splits/val.txt").read_text(encoding="utf-8-sig").split()
    warm_model(warm, "C21", lambda k: predict(root/"data/images_pre", k), sync)
    return lambda folder, key: next(measured_rows([key], "C21", lambda k: predict(folder, k), sync))


def run(root, execute=False):
    import torch
    from .report_v21 import report

    if not (root/"logs/gt_moi_v1.json").exists():
        raise RuntimeError("DỪNG. Chưa có gt_moi_v1 từ notebook 18.")
    lock, commit = check_lock(root)
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != lock["gpu"]:
        raise RuntimeError("Cần đúng Tesla T4.")
    groups = inputs(root)
    if not execute:
        return
    receipt = root/"logs/test_v2.1_started.json"
    if not receipt.exists() and any((root/"preds").glob("C21_*")):
        raise ValueError("Đã có dự đoán C21 thiếu biên bản. Không chạy lại.")
    publish(receipt, json_bytes(dict(commit=commit, lock=lock)))
    done = root/"logs/test_v2.1_done.json"
    if done.exists():
        if json.loads(done.read_bytes()) != {name: digest(root/f"preds/C21_{name}.jsonl") for name in groups}:
            raise ValueError("Dự đoán không khớp biên bản đã hoàn tất. Không chạy lại.")
        print("Đã chấm xong. Không chạy lại.")
        return
    predict = None

    def infer(folder, key):
        nonlocal predict
        if predict is None:
            predict = predictor(root, lock, torch)
        return predict(folder, key)

    preds = {name: collect(root, name, truth, infer) for name, truth in groups.items()}
    report(root, groups, preds, publish)
    publish(done, json_bytes({name: digest(root/f"preds/C21_{name}.jsonl") for name in groups}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--run", action="store_true", help="Chạy một lượt hoặc tiếp tục lượt đang dở")
    args = parser.parse_args()
    run(args.root, args.run)


if __name__ == "__main__":
    main()
