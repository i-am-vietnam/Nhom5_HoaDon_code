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


def install(directory, filename, no_deps=False):
    path = directory / filename
    pins = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    missing = [line for line in pins if not matches(line)]
    if not missing:
        print(f"{filename}: các phiên bản yêu cầu đã có sẵn.", flush=True)
        return

    command = [sys.executable, "-m", "pip", "install", "-r", str(path)]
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
    args = parser.parse_args()
    install(args.repo, "requirements.txt")
    install(args.repo, "requirements-nodeps.txt", no_deps=True)


if __name__ == "__main__":
    main()
