"""10.13 G1–G3. Chỉ đối chiếu tập giữ lại để loại trùng, không dùng để chọn tham số."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from .apply_gt_v2 import revised
from .build_dot2 import LOG, TRAIN
from .build_gt_moi import json_bytes
from .compare_val_108 import truths
from .config import DRIVE_ROOT
from .demo import load_policy
from .evaluate import load_jsonl
from .moi_filter import fingerprint, store_name
from .normalize_business import csv_content
from .preprocess import preprocess, read_image
from .review_dot2 import full_rows
from .supplement_v24 import labels as group_labels, sources
from .test_v21 import CODE, digest, publish
from .thay_data import extract, labels, match, read_records, sale_key, source
from .thay_test import checkout, verify_lock

ARCHIVES = ("Train/train.rar", "train.csv", "test.csv", "Test/test.rar", "Reality/reality.rar")
BASE = Path("data/v25")
IMAGE = BASE/"images_pre"
READY = "logs/v25_ready.json"
REPORT = "logs/v25_g3.json"


def group_data(root):
    mc = load_jsonl(root/"data/gt/gt_train.jsonl")
    first = load_jsonl(root/"data/gt/gt_moi_train.jsonl")
    extra = load_jsonl(root/TRAIN)
    report = json.loads((root/LOG).read_bytes())
    if digest(root/TRAIN) != report["train_sha256"]:
        raise ValueError("Nhãn đợt 2 đã thay đổi")
    full = full_rows(extra, report)
    if (len(mc), len(first), len(full)) != (924, 135, 304) or "00004583.jpg" not in first:
        raise ValueError("Sai tập train nhóm")
    return mc, first, full


def reference_sets(root, test_csv):
    checked, _ = sources(root)
    mc, first, full = group_data(root)
    val, val2, _ = truths(root)
    mc_test = load_jsonl(checked("data/gt/gt_test_v2.jsonl"))
    old_test = load_jsonl(checked("data/gt/gt_test_v1.jsonl"))
    group = first | full | val["moi"]
    for split in ("test_seen", "test_unseen"):
        group.update(group_labels(checked, split)[0])
    if len(group) != 544 or len(mc_test) != 115 or old_test.keys() != mc_test.keys():
        raise ValueError("Thiếu ảnh tham chiếu nhóm")
    refs = {}
    for key, part in (("mc", mc | val["mc"] | old_test), ("moi", group)):
        refs[key] = [(k, sale_key(r)) for k, r in part.items()]
        refs[key] += [(k, sale_key(r)) for k, r in revised(part, {}).items()]
    refs["mc"] += [(k, sale_key(r)) for k, r in (mc_test | val2["mc"]).items()]
    refs["test_thay"] = [(r["filename"], r["sale"]) for r in labels(test_csv, True)]
    refs["reality"] = []
    for method in ("C24", "R3"):
        rows = json.loads((root/f"exports/thay_reality_{method}.json").read_bytes())
        if len(rows) != 86:
            raise ValueError("Thiếu Reality")
        refs["reality"] += [(r["image_id"], (r["date"], r["total_cost_vnd"], (r["seller"] or "").casefold()))
                            for r in rows]
    _, e4 = group_labels(checked, "e4")
    refs["e4"] = [(k, (r["TIMESTAMP"], r["TOTAL_COST"], r["SELLER"].casefold())) for k, r in e4.items()]
    return refs


def select(rows, refs):
    if len(rows) != 2500 or any(Path(r["filename"]).suffix.lower() not in (".jpg", ".jpeg") for r in rows):
        raise ValueError("Cần 2.500 ảnh JPEG train")
    kept = list(rows)
    history = []
    def stage(name):
        history.append(dict(step=name, n=len(kept), bucket=dict(Counter(r["bucket"] for r in kept)),
                            tier=dict(Counter(r["header_consensus_tier"] for r in kept)),
                            seller=dict(Counter(store_name(r["seller"]) or "(trống)" for r in kept))))
    stage("goc")
    kept = [r for r in kept if r["era"] != "<=2021"]
    stage("nam_2022_hoac_chua_ro")
    kept = [r for r in kept if r["header_consensus_tier"] in ("GOLD_3OF3", "SILVER_2OF3")]
    stage("bo_NEEDS_REVIEW")
    for key, items in refs.items():
        names = {name.casefold() for name, _ in items}
        sales = defaultdict(set)
        for _, sale in items:
            sales[sale[:2]].add(sale)
        kept = [r for r in kept if r["filename"].casefold() not in names]
        stage("ten_"+key)
        kept = [r for r in kept if not match(r["sale"], sales)]
        stage("noi_dung_"+key)
    return kept, history


def encode(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        image.thumbnail((2000, 2000), Image.Resampling.LANCZOS)
        data = BytesIO()
        image.save(data, "JPEG", quality=90)
        return data.getvalue()


def prepare_image(path, dest, policy, *, original_test=False):
    image, meta = preprocess(read_image(path), **policy)
    if meta["rotation"] or meta["status"] == "warped":
        if original_test:
            import cv2
            ok, encoded = cv2.imencode(path.suffix, image)
            if not ok:
                raise IOError(path)
            content = encoded.tobytes()
        else:
            buf = BytesIO()
            Image.fromarray(image[:, :, ::-1]).save(buf, "JPEG", quality=90)
            content = buf.getvalue()
    else:
        content = path.read_bytes()
    publish(dest, content)
    return fingerprint(read_image(dest))


def archive_files(folder):
    paths = {}
    for p in folder.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg") and "__MACOSX" not in p.parts and not p.name.startswith("._"):
            if p.name in paths or p.is_symlink():
                raise ValueError(f"Trùng tên hoặc liên kết {p.name}")
            paths[p.name] = p
    return paths


def breakdown(history):
    return csv_content([dict(step=s["step"], dimension=d, value=k, n=n) for s in history
                        for d in ("bucket", "tier", "seller") for k, n in s[d].items()])


def stage(root, work, folder):
    metadata = json.loads((root/"logs/thay_data.json").read_bytes())
    hashes = {}
    for rel in ARCHIVES:
        local = work/Path(rel).name
        shutil.copyfile(folder/rel, local)
        hashes[rel] = digest(local)
        if rel != "Train/train.rar" and hashes[rel] != metadata["sha256"][rel]:
            raise ValueError(f"Khác bản kiểm kê 10.11a ở {rel}")
        if rel.endswith(".rar"):
            extract(local, work/local.stem)
    publish(root/"logs/v25_archives.json", json_bytes(hashes))
    refs = reference_sets(root, work/"test.csv")
    publish(root/BASE/"exclusions.json", json_bytes([sale for items in refs.values() for _, sale in items]))
    if any(r["split"] != "train" for r in read_records(work/"train.csv")):
        raise ValueError("Có dòng ngoài train")
    kept, history = select(labels(work/"train.csv"), refs)
    train = archive_files(work/"train")
    if any(r["filename"] not in train for r in kept):
        raise ValueError("Thiếu ảnh train trong RAR")
    paths = {}
    for name, sub in (("mc", "data/images_pre"), ("moi", "data/moi/images_pre"), ("e4", "data/e4/images_pre")):
        for k, _ in refs[name]:
            paths[name, k] = root/sub/k
    for name, sub, expected in (("test_thay", "test", 636), ("reality", "reality", 86)):
        members = metadata[sub]["paths"]
        keys = {k for k, _ in refs[name]}
        if len(keys) != expected or not keys <= members.keys():
            raise ValueError(f"Sai danh sách đối chiếu {sub}")
        for k in keys:
            paths[name, k] = work/sub/members[k]
    hashes_pre = []
    exact = set()
    for (name, k), p in paths.items():
        hashes_pre.append((name, k, fingerprint(read_image(p))))
        exact.add(digest(p))
        if name == "mc":
            original = root/"data/raw/train_images/train_images"/k
            if original.is_file():
                exact.add(digest(original))
    # SHA-256 phát hiện bản sao nguyên tệp. dHash chỉ gợi ý, không dùng để loại.
    kept[:] = [r for r in kept if digest(train[r["filename"]]) not in exact]
    history.append(dict(step="sha256", n=len(kept),
                        bucket=dict(Counter(r["bucket"] for r in kept)),
                        tier=dict(Counter(r["header_consensus_tier"] for r in kept)),
                        seller=dict(Counter(store_name(r["seller"]) or "(trống)" for r in kept))))
    policy = load_policy(root)
    suspects, image_hashes = [], {}
    for r in kept:
        k = r["filename"]
        resized = root/BASE/"jpeg"/k
        publish(resized, encode(train[k]))
        code = prepare_image(resized, root/IMAGE/k, policy)
        image_hashes[k] = digest(root/IMAGE/k)
        raw = fingerprint(read_image(resized))
        for group, ref, h in hashes_pre:
            distance = min((code ^ h).bit_count(), (raw ^ h).bit_count())
            if distance <= 6:
                suspects.append(dict(image_id=k, group=group, ref=ref, distance=distance))
    publish(root/BASE/"suspects.json", json_bytes(suspects))
    publish(root/BASE/"candidates.json", json_bytes(kept))
    publish(root/"logs/v25_filter.json", json_bytes(history))
    publish(root/"results/v25_filter.csv", breakdown(history))
    info = dict(archives=hashes, images=image_hashes, candidates=digest(root/BASE/"candidates.json"),
                steps={s["step"]: s["n"] for s in history}, suspects=len({r["image_id"] for r in suspects}),
                unknown=sum(r["era"] == "unknown" for r in kept))
    publish(root/READY, json_bytes(info))
    return info


def predict(root, work, keys):
    dest = checkout(work, "v2.4")
    lock = verify_lock(root, dest, "v2.4")
    jobs = [(str(root/IMAGE), k) for k in keys]
    jobs += [(str(root/"data/images_pre"), k) for k in sorted(load_jsonl(root/"data/gt/gt_train.jsonl"))]
    if len({k for _, k in jobs}) != len(jobs):
        raise ValueError("Tên ảnh trùng")
    plan = work/"v25.json"
    plan.write_bytes(json_bytes(dict(root=str(root), jobs=jobs, lock=lock, slots=list(range(len(jobs))))))
    publish(root/"logs/v25_jobs.json", plan.read_bytes())
    subprocess.run([sys.executable, str(CODE/"src/thay_worker.py"), str(plan), "C24", "--v25-labels"],
                   cwd=dest, check=True)
    files = root/"preds/v25_labels/C24"
    for name, subset in (("thay", range(len(keys))), ("mc", range(len(keys), len(jobs)))):
        rows = []
        for i in subset:
            row = json.loads((files/f"{i}.json").read_bytes())
            if row["image_id"] != jobs[i][1] or row["method"] != "C24":
                raise ValueError("Sai ảnh trong bộ nhớ đệm")
            rows.append(json_bytes(row))
        publish(root/f"preds/v25_{name}_C24.jsonl", b"".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--mount", type=Path, default=Path("/content/drive"))
    parser.add_argument("--mode", choices=("prepare", "predict", "review"), required=True)
    args = parser.parse_args()
    from .drive_project import project_root
    from .drive_trash import drive_service
    service = drive_service()
    root = project_root(service, args.mount)
    if args.root != Path(DRIVE_ROOT) and args.root.resolve() != root.resolve():
        parser.error("--root khác thư mục chung đã xác minh.")
    for rel in ("data", BASE, "logs", "results", "preds", "sheets"):
        if not (root/rel).resolve().is_relative_to(root.resolve()):
            parser.error(f"{rel} trỏ ra ngoài thư mục chung.")
    with TemporaryDirectory(dir="/content", prefix="v25_") as temp:
        work = Path(temp)
        if args.mode == "prepare" and not (root/READY).exists():
            stage(root, work, source(args.mount, ARCHIVES))
        info = json.loads((root/READY).read_bytes())
        if digest(root/BASE/"candidates.json") != info["candidates"]:
            raise ValueError("Sai danh sách ảnh thầy")
        print("BAO CAO G1", info["steps"], "nghi trùng", info["suspects"], "chưa rõ năm", info["unknown"])
        if args.mode == "predict":
            if all((root/f"preds/v25_{kind}_C24.jsonl").is_file() for kind in ("thay", "mc")):
                print("Đã có cả hai tệp dự đoán C24. Chuyển sang review.")
                return
            import torch
            if not torch.cuda.is_available() or torch.cuda.get_device_name() != "Tesla T4":
                raise ValueError("Chọn T4")
            for k, h in info["images"].items():
                if digest(root/IMAGE/k) != h:
                    raise ValueError(f"Sai ảnh {k}")
            predict(root, work, sorted(info["images"]))
        if args.mode == "review":
            from .v25_review import review
            review(root, service, info["images"])


if __name__ == "__main__":
    main()
