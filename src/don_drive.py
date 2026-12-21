"""Kiểm kê dung lượng. Chỉ dọn các bản thử và checkpoint cũ đã xác nhận."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil

from .config import DRIVE_ROOT
from .donut_checkpoint import drive_space

C = "models/donut_v2/best"
B = "models/yolo/best.pt"


def protected(root):
    keep = {C, B, "models/donut/best", "models/donut_v21"}
    found = False
    for name in ("test_lock_v1.0.json", "test_v1.0_started.json"):
        path = root/"logs"/name
        if not path.exists():
            continue
        lock = json.loads(path.read_bytes())
        hashes = lock["sha256"]
        if (lock["tag"] != "v1.0" or lock["C"]["checkpoint"] != C or B not in hashes
                or C+"/state.json" not in hashes):
            raise ValueError(f"Khóa không khớp v1.0 ở {path}.")
        keep.update(hashes)
        found = True
    log = root/"logs/run_log.md"
    if log.is_file():
        keep.update(re.findall(r"(?:models|data/moi/thu_nghiem)/[\w./-]+", log.read_text(encoding="utf8")))
    return keep, found


def candidate(name):
    # Không đụng bản công bố, trọng số v2.1 hoặc nhật ký huấn luyện.
    return re.fullmatch(
        r"data/moi/thu_nghiem/(?:[a-f0-9]{16}/)?smoke_[\w-]+"
        r"|models/donut(?:_v2)?/(?:smoke_[\w-]+|train_[\w-]+/(?:last|best))"
        r"|models/yolo/[^/]+/weights/(?:epoch\d+|last|best)\.pt", name)


def snapshot(path):
    files = []
    for item in [path, *sorted(path.rglob("*"))] if path.is_dir() else [path]:
        if item.is_symlink() or item.resolve() != item:
            return None
        if item.is_dir():
            continue
        if not item.is_file() or item.suffix not in {".pt", ".safetensors", ".json", ".model", ".bin"}:
            return None
        stat = item.stat()
        files.append((item.as_posix(), stat.st_size, stat.st_mtime_ns))
    if not any(f.endswith((".pt", ".safetensors", ".bin")) for f, _, _ in files):
        return None
    return files


def inventory(root, top=15):
    root = root.resolve(strict=True)
    sizes, options = {}, set()
    def fail(exc):
        raise exc
    for base, dirs, files in os.walk(root, topdown=False, onerror=fail):
        folder = Path(base)
        total = sum(sizes.get(folder/d, 0) for d in dirs)
        for name in files:
            path = folder/name
            if path.is_symlink():
                continue
            total += path.stat().st_size
            if candidate(path.relative_to(root).as_posix()) and name.endswith(".pt"):
                options.add(path)
        sizes[folder] = total
        if candidate(folder.relative_to(root).as_posix()) and folder.suffix != ".pt":
            options.add(folder)
    print(f"Drive còn {drive_space(root)/1e9:.2f} GB. Các thư mục lớn nhất (du, gồm thư mục con)")
    for path in sorted(sizes, key=sizes.get, reverse=True)[:top]:
        print(f"{sizes[path]/1e9:8.3f} GB  {path.relative_to(root)}")
    keep, found = protected(root)
    print("GIỮ", C, B, "và toàn bộ models/donut_v21")
    if not found:
        print("Thiếu khóa v1.0. Không đề xuất xóa checkpoint mô hình.")
    plan = {}
    for path in sorted(options):
        key = path.relative_to(root).as_posix()
        if not found and key.startswith("models/"):
            continue
        if any(key == k or k.startswith(key+"/") or key.startswith(k+"/") for k in keep):
            continue
        files = snapshot(path)
        if files:
            plan[key] = files
    return plan


def code(plan):
    return sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Chỉ liệt kê (mặc định)")
    mode.add_argument("--xoa", action="store_true")
    parser.add_argument("--xac-nhan", help="Mã danh sách vừa duyệt khi chạy --dry-run")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    plan = inventory(root)
    total = 0
    for name, files in plan.items():
        size = sum(f[1] for f in files)
        total += size
        print(f"AN TOÀN khi đã dừng lượt cũ  {size/1e9:.3f} GB  {name}")
    print(f"Tổng có thể giải phóng {total/1e9:.3f} GB. Dung lượng có thể chưa tăng ngay do Thùng rác Drive.")
    if not plan:
        return
    if not args.xoa:
        print("Chưa xóa gì. Chỉ khi đã duyệt toàn bộ danh sách, dùng --xoa --xac-nhan", code(plan))
        return
    if args.xac_nhan != code(plan):
        parser.error("Thiếu mã xác nhận hoặc danh sách đã thay đổi. Chạy lại --dry-run.")
    for name, files in plan.items():
        path = root/name
        if snapshot(path) != files:
            raise RuntimeError(f"Dữ liệu đã thay đổi ở {name}. Dừng.")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        print("Đã xóa", name)


if __name__ == "__main__":
    main()
