"""Kiểm kê và đưa bản dữ liệu G4 đã duyệt vào các đường dẫn chính."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .config import DRIVE_ROOT
from .evaluate import load_jsonl

REVISION = "g4_20261208T125634046377Z"
SPLIT_SIZES = {"train": 924, "val": 116, "test": 115}


def regular_files(directory):
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Không hỗ trợ liên kết: {path}")
        if path.is_file():
            yield path.relative_to(directory).as_posix(), path


def digests(directory):
    files = {}
    for name, path in regular_files(directory):
        with path.open("rb") as stream:
            files[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def stage_revision(root, stage):
    revision = root / "revisions" / REVISION
    ids = set()
    grouped = {}
    for split, size in SPLIT_SIZES.items():
        relative = f"data/gt/gt_{split}.jsonl"
        truth = load_jsonl(revision / relative)
        if len(truth) != size or ids.intersection(truth) or any(Path(key).name != key for key in truth):
            raise ValueError(f"Danh sách GT {split} phải có {size} ID riêng biệt và đúng tên file.")
        ids.update(truth)
        grouped[split] = list(truth)
        (stage / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(revision / relative, stage / relative)
    for split, keys in grouped.items():
        relative = Path(f"data/splits/{split}.txt")
        original = revision / relative if (revision / relative).is_file() else root / relative
        if original.read_text(encoding="utf-8-sig").split() != keys:
            raise ValueError(f"{original} khác thứ tự/danh sách GT {split} đã duyệt.")
        (stage / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, stage / relative)
    for path, expected in (("data/images_pre", ids), ("data/transforms", {key + ".json" for key in ids})):
        origin = revision / path
        if {name for name, _ in regular_files(origin)} != expected:
            raise ValueError(f"{origin} phải chứa đúng {len(expected)} tệp theo GT.")
        shutil.copytree(origin, stage / path)
    sheets = stage / "sheets"
    sheets.mkdir()
    shutil.copyfile(revision / "sheets/kiem_tra_nhan.xlsx", sheets / "kiem_tra_nhan.xlsx")


def run(root, *, apply=False):
    targets = ("data/images_pre", "data/transforms", "data/splits", "data/gt", "sheets")
    logs = root / "logs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    logs.mkdir(parents=True, exist_ok=True)
    prefix = logs / f"promote_gt_v0_{stamp}"
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        stage_revision(root, stage)
        before = {path: digests(root / path) for path in targets}
        expected = {path: digests(stage / path) for path in targets}
        for path in targets:
            existing = before[path]
            changes = [name for name in existing if name in expected[path] and existing[name] != expected[path][name]]
            print(f"{path}: {len(existing)} tệp hiện có, {len(changes)} sẽ thay nội dung, "
                  f"{len(expected[path].keys() - existing.keys())} tệp mới.", flush=True)
        inventory = Path(str(prefix) + "_before.json")
        inventory.write_text(json.dumps({"revision": REVISION, "existing": before, "source": expected}, indent=2),
                             encoding="utf-8")
        print(f"Danh mục trước khi chép (tên và SHA-256 từng tệp): {inventory}", flush=True)
        if not apply:
            return
        version_path = logs / "gt_version.json"
        version = {"version": "gt_v0", "revision": REVISION, "reviewed_by_h1": False}
        if version_path.exists() and json.loads(version_path.read_text(encoding="utf-8")) != version:
            raise ValueError(f"{version_path} có phiên bản khác. Dừng trước khi thay dữ liệu.")
        for path in targets:
            if path != "sheets" and before[path].keys() - expected[path].keys():
                raise ValueError(f"{path} có tệp ngoài bản duyệt, xem {inventory} trước khi tiếp tục.")
        for path in targets:
            for name, checksum in expected[path].items():
                if before[path].get(name) == checksum:
                    continue
                dest = root / path / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                temporary = dest.with_name(f".{dest.name}.{stamp}.tmp")
                try:
                    shutil.copyfile(stage / path / name, temporary)
                    with temporary.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                            raise OSError(f"Sai SHA-256 khi chép {dest}")
                    temporary.replace(dest)
                finally:
                    temporary.unlink(missing_ok=True)
        after = {path: digests(root / path) for path in targets}
        for path in targets:
            if after[path] != (before[path] | expected[path]):
                raise ValueError(f"Danh mục hoặc SHA-256 đích sai tại {path}.")
            print(f"Đã xác minh {path}: {len(after[path])} tệp.")
        certificate = Path(str(prefix) + "_after.json")
        certificate.write_text(json.dumps({"revision": REVISION, "file_counts": {p: len(v) for p, v in after.items()},
                                          "sha256": after}, indent=2), encoding="utf-8")
        version_path.write_text(json.dumps(version, indent=2) + "\n", encoding="utf-8")
        print(f"GT: gt_v0. Báo cáo sau khi chép: {certificate}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--apply", action="store_true", help="Chép sau khi đã ghi danh mục kiểm kê.")
    args = parser.parse_args()
    run(args.drive_root, apply=args.apply)


if __name__ == "__main__":
    main()
