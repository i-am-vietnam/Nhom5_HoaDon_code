"""Install the Colab environment recorded in the two requirements files."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def matches(line):
    name, expected = line.split("==", 1)
    try:
        return version(name) == expected
    except PackageNotFoundError:
        return False


def base_versions():
    """Phiên bản PyTorch và NumPy có sẵn trên Colab, giữ nguyên khi chạy demo."""
    return [f"{name}=={version(name)}" for name in ("torch", "torchvision", "numpy")]


def install(directory, filename, no_deps=False, only=None, keep_base=False):
    path = directory / filename
    pins = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    if only:
        pins = [line for line in pins if line.split("==", 1)[0].lower() in only]
    if keep_base:
        base = base_versions()
        for line in pins:
            if line.startswith(("torch==", "torchvision==")) and line not in base:
                print(f"Demo dùng bản có sẵn trên Colab thay cho {line}.", flush=True)
        print("Gói nền giữ nguyên:", ", ".join(base), flush=True)
        pins = [line for line in pins if not line.startswith(("torch==", "torchvision=="))] + base
    missing = [line for line in pins if not matches(line)]
    if not missing:
        print(f"{filename}: các phiên bản yêu cầu đã có sẵn.", flush=True)
        return

    command = [sys.executable, "-m", "pip", "install", *(pins if only or keep_base else ["-r", str(path)])]
    env = os.environ.copy()
    env.pop("PIP_CONSTRAINT", None)
    if no_deps:
        command.append("--no-deps")
    with TemporaryDirectory() as temp:
        report = Path(temp) / "pip-plan.json"
        subprocess.run([*command, "--dry-run", "--report", str(report)],
                       env=env, check=True, timeout=120)
        plan = json.loads(report.read_text(encoding="utf-8"))["install"]
        names = {item["metadata"]["name"].lower().replace("_", "-") for item in plan}
        protected = {"numpy", "torch", "torchvision", "torchaudio", "triton"}
        changes = sorted(name for name in names if name in protected or name.startswith("nvidia-")
                         and name != "nvidia-ml-py")
        if changes:
            raise RuntimeError(f"pip muốn thay đổi gói nền {changes}. Hãy dùng runtime Colab đã chốt.")
    subprocess.run(command, env=env, check=True, timeout=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--rapidocr-cpu", action="store_true", help="Chỉ cài các gói cho notebook A trên server CPU.")
    parser.add_argument("--val-cache", action="store_true", help="Chỉ cài các gói cần để chấm cache và đọc bảng H1.")
    parser.add_argument("--donut-tokcheck", action="store_true", help="Cài processor Donut và bộ chấm trên CPU.")
    parser.add_argument("--demo", action="store_true", help="Giữ PyTorch có sẵn trên Colab. Không dùng khi chấm chính thức.")
    args = parser.parse_args()
    if args.rapidocr_cpu:
        install(args.repo, "requirements.txt", only={"rapidocr", "onnxruntime", "opencv-python-headless", "pillow", "rapidfuzz"})
        return
    if args.val_cache:
        install(args.repo, "requirements.txt", only={"opencv-python-headless", "pillow", "rapidfuzz", "openpyxl"})
        return
    if args.donut_tokcheck:
        install(args.repo, "requirements.txt", only={"transformers", "tokenizers", "sentencepiece", "huggingface-hub",
                                                     "safetensors", "opencv-python-headless", "pillow", "rapidfuzz", "openpyxl"})
        return
    install(args.repo, "requirements.txt", keep_base=args.demo)
    install(args.repo, "requirements-nodeps.txt", no_deps=True)


if __name__ == "__main__":
    main()
