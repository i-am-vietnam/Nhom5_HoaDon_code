"""Ghi từng tệp checkpoint Donut qua Drive trong một tiến trình có giới hạn thời gian."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryFile

MIN_DRIVE_BYTES = 3_000_000_000
WRITE_TIMEOUT_SECONDS = 600
WRITE_MARKER = ".checkpoint-writing"
RESUME_HELP = "Dọn các checkpoint cũ trong Thùng rác Drive, rồi bật RESUME_LATEST."
INTERRUPTED_HELP = ("Dọn Thùng rác Drive rồi chạy --check-resume. "
                    "Nếu last/ báo ghi dở, cần bản checkpoint hợp lệ trước khi tiếp tục.")


def drive_space(root):
    mount = Path("/content/drive")
    return shutil.disk_usage(mount if root.resolve().is_relative_to(mount) else root).free


def require_space(free):
    if free < MIN_DRIVE_BYTES:
        raise OSError(f"Drive chỉ còn {free / 1e9:.2f} GB, dưới 3 GB. Dừng ghi checkpoint. {RESUME_HELP}")


def readable_weights(directory, *, allow_writing=False):
    from safetensors import safe_open

    if not allow_writing and (directory / WRITE_MARKER).exists():
        raise ValueError(f"Checkpoint ghi dở ở {directory}. Cần kiểm tra bản sao trước khi tiếp tục.")
    weights = sorted(directory.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"Thiếu tệp .safetensors trong {directory}.")
    index = directory / "model.safetensors.index.json"
    expected = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()) if index.is_file() else {
        "model.safetensors"}
    if {path.name for path in weights} != expected:
        raise ValueError(f"Danh sách tệp .safetensors không khớp trong {directory}.")
    for path in weights:
        with safe_open(str(path), framework="np") as checkpoint:
            if not checkpoint.keys():
                raise ValueError(f"Trọng số rỗng: {path}")
    return weights


def overwrite_file(source, destination):
    try:
        target = destination.open("r+b")
    except FileNotFoundError:
        target = destination.open("xb")
    with target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        target.truncate(target.tell())
        target.flush()
        os.fsync(target.fileno())


def write_checkpoint(root, source, target, state, *, free_bytes=None):
    require_space(drive_space(root) if free_bytes is None else free_bytes)
    readable_weights(source)
    target.mkdir(parents=True, exist_ok=True)
    marker = target / WRITE_MARKER
    marker.touch()
    for path in sorted(source.iterdir()):
        if path.is_file() and not path.name.startswith(".") and path.name not in {"training.pt", "state.json"}:
            with path.open("rb") as stream:
                overwrite_file(stream, target / path.name)
    readable_weights(target, allow_writing=True)
    metadata = (json.dumps(state, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    overwrite_file(BytesIO(metadata), target / "state.json")
    marker.unlink()


def write_with_watchdog(root, source, target, state, *, timeout=WRITE_TIMEOUT_SECONDS):
    command = [sys.executable, "-m", "src.donut_checkpoint", "--drive-root", str(root), "--source", str(source),
               "--target", str(target), "--state", json.dumps(state, ensure_ascii=True, allow_nan=False)]
    # Dùng đĩa tạm cục bộ để tiến trình bị kẹt FUSE không giữ ống stdout của notebook.
    with TemporaryFile() as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            exit_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            # Không đợi tiến trình I/O bị kẹt sau kill, cũng không ghi thêm gì lên Drive.
            raise OSError(f"CẢNH BÁO: Ghi checkpoint vượt {timeout:g} giây ở {target}. "
                          f"Đã dừng huấn luyện. {INTERRUPTED_HELP}") from None
        if exit_code:
            output.seek(0)
            detail = output.read().decode("utf-8", errors="replace").strip()
            raise OSError(f"Ghi checkpoint thất bại tại {target}. {detail}\n{INTERRUPTED_HELP}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--state", type=json.loads, required=True)
    args = parser.parse_args()
    write_checkpoint(args.drive_root, args.source, args.target, args.state)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr, flush=True)
        raise SystemExit(1) from None
