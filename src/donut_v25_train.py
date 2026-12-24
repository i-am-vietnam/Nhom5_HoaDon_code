"""G4. Chỉ sau khi duyệt G3 và kiểm đủ hai phiếu. Không tự khóa, không đọc kết quả test."""
import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
from uuid import uuid4

from . import donut_v23_train as base
from .apply_gt_v2 import revised
from .build_gt_moi import json_bytes
from .compare_val_108 import truths, SIGNATURE
from .config import DRIVE_ROOT, FIELDS
from .donut_prepare import STRUCTURAL_TOKENS
from .donut_v24_train import SIZE, EPOCHS, LOCK as LOCK23
from .evaluate import load_jsonl
from .normalize_business import csv_content
from .test_v21 import CODE, digest, publish
from .thay_data import match, sale_key
from .v25_data import BASE, READY, REPORT, IMAGE, group_data
from .v25_review import PLAN
from .v25_forms import distribute, internal_matches, reconcile, snapshot

LOCK = CODE/"logs/test_lock_v2.4.json"
PROJECT = "models/donut_v25"
THRESHOLD = 0.6684
PROBE = "logs/donut_v25_smoke.json"
REVIEW = BASE/"review_g3_10_13f.json"
TRAIN_TEACHER = BASE/"train_teacher_10_13f.jsonl"
TRAIN_MC = BASE/"train_mc_10_13f.jsonl"


def masked_example(tokenizer, ids, start, fields=("SELLER", "ADDRESS")):
    """Giữ đầu vào decoder, che đúng thẻ và nội dung các trường được chỉ định."""
    tags = [tokenizer.convert_tokens_to_ids(t) for t in STRUCTURAL_TOKENS]
    if start is None or len(set(tags)) != 8 or any(ids.count(t) != 1 for t in tags):
        raise ValueError("Thiếu token mở đầu hoặc sai thẻ Donut")
    positions = [ids.index(t) for t in tags]
    if positions != sorted(positions) or positions[0] != 0 or ids[-1] != tokenizer.eos_token_id:
        raise ValueError("Thứ tự thẻ hoặc EOS không hợp lệ")
    labels = ids.copy()
    for field in fields:
        j = FIELDS.index(field)*2
        a, b = positions[j], positions[j+1]+1
        labels[a:b] = [-100]*(b-a)
    return [start]+ids[:-1], labels


def teacher_records(plan, raw, payload):
    # TU_DONG tiếp tục dùng quy ước đã chốt. Phiếu đã kiểm giữ nguyên chuỗi C24.
    teacher = revised({k: raw[k] for k in plan["auto"]}, {})
    for k, hidden in payload["accepted"].items():
        row = dict(image_id=k, fields=dict(raw[k]["fields"]), mask_fields=hidden)
        if k in payload["thay_sua"]:
            row["verified_values"] = payload["thay_sua"][k]
        teacher[k] = row
    return teacher


def report_forms(root, payload):
    for warning in payload["canh_bao"][:10]:
        print("CẢNH BÁO", warning)
    if payload["canh_bao"]:
        print("Toàn bộ cảnh báo trong", REVIEW)
    for kind in ("mc", "thay"):
        errors = payload[f"{kind}_sai_kieu"]
        if errors:
            path = root/f"results/v25_{kind}_sai_kieu_10_13f.csv"
            publish(path, csv_content(errors))
            print(kind, len(errors), "ô sai kiểu, danh sách ở", path)
    print(payload["quyet_dinh"])
    print("Phiên bản phiếu", payload["revisions"])
    print("BAO CAO G3", payload["summary"])


def prepare(root, service=None):
    report = json.loads((root/REPORT).read_bytes())
    for name, expected in report["sha256"].items():
        if digest(root/name) != expected:
            raise ValueError(f"Sai biên bản G3 ở {name}")
    plan = json.loads((root/PLAN).read_bytes())
    candidates = {r["filename"]: r for r in json.loads((root/BASE/"candidates.json").read_bytes())}
    raw = load_jsonl(root/"preds/v25_thay_C24.jsonl")
    suspects = json.loads((root/BASE/"suspects.json").read_bytes())
    plan, skip = distribute(plan, suspects, raw)
    if (len(skip), len(plan["auto"]), len(plan["thay"]), len(plan["mc"])) != (214, 741, 415, 908):
        raise ValueError("Sai số lượng sau duyệt G3")
    frozen = root/REVIEW
    if service is not None and not frozen.exists():
        books, revisions, read_time = snapshot(service)
        accepted, edits, masks, summary, audit = reconcile(plan, books)
        from .moi_filter import fingerprint
        from .preprocess import read_image
        codes = ((k, (fingerprint(read_image(root/BASE/"jpeg"/k)),
                      fingerprint(read_image(root/IMAGE/k)))) for k in candidates)
        summary["dhash_noi_bo"] = internal_matches(codes, {r["image_id"] for r in suspects})
        decision = (f"Lùi giờ chốt phiếu huấn luyện v2.5 từ 14:00 sang {read_time.isoformat()} "
                    "vì nhóm hoàn thành phiếu MC sau 14:00; quyết định trước khi huấn luyện, "
                    "không liên quan nhãn test.")
        payload = dict(version="10.13f", **audit, accepted=accepted, edits=[[k, f, v] for (k, f), v in edits.items()],
                       masks=masks, summary=summary, revisions=revisions, thoi_diem_doc=read_time.isoformat(),
                       quyet_dinh=decision, excluded=sorted(skip))
        publish(frozen, json_bytes(payload))
    if not frozen.exists():
        raise ValueError("Chạy ô đọc phiếu G3 trước khi huấn luyện")
    payload = json.loads(frozen.read_bytes())
    if payload.get("version") != "10.13f":
        raise ValueError("Bản chốt G3 cũ. Không ghi đè hoặc huấn luyện bằng quy tắc cũ.")
    publish(root/"logs/v25_chot_phieu_10_13f.json", json_bytes(dict(
        thoi_diem_doc=payload["thoi_diem_doc"], quyet_dinh=payload["quyet_dinh"],
        revisions=payload["revisions"], summary=payload["summary"])))
    report_forms(root, payload)
    edits = {(k, f): v for k, f, v in payload["edits"]}
    teacher = teacher_records(plan, raw, payload)
    if payload["excluded"] != sorted(skip) or skip.intersection(teacher):
        raise ValueError("Tập loại G3 thay đổi")
    mc, first, full = group_data(root)
    del first["00004583.jpg"]
    new = revised(first | full, {})
    _, val, _ = truths(root)
    previous = ["v2.4", sha256(LOCK23.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                EPOCHS, SIZE, revised(mc, {}), new, val]
    if sha256(json_bytes(previous)).hexdigest() != SIGNATURE or len(new) != 438:
        raise ValueError("Sai dữ liệu nền v2.4")
    mc = revised(mc, edits)
    for k, fields in payload["masks"].items():
        mc[k]["mask_fields"] = sorted(fields)
    # Đối chiếu lại sau khi người kiểm bổ sung ngày/tiền thiếu.
    sales = defaultdict(set)
    for sale in json.loads((root/BASE/"exclusions.json").read_bytes()):
        sales[tuple(sale[:2])].add(tuple(sale))
    excluded = []
    hashes = json.loads((root/READY).read_bytes())["images"]
    for k, row in list(teacher.items()):
        values = row.get("verified_values")
        pair = (values["date"], values["total_cost_vnd"]) if values else sale_key(row)[:2]
        if match((*pair, candidates[k]["sale"][2]), sales):
            excluded.append(k)
            del teacher[k]
        elif digest(root/IMAGE/k) != hashes[k]:
            raise ValueError(f"Sai ảnh {k}")
    if not teacher or set(teacher) & (mc.keys() | new.keys()):
        raise ValueError("Trùng hoặc thiếu dữ liệu thầy")
    counts = dict(TU_DONG=sum(k in plan["auto"] for k in excluded),
                  NHAN_DUNG=sum(k in payload["accepted"] for k in excluded))
    publish(root/BASE/"excluded_after_review_10_13f.json", json_bytes(excluded))
    publish(root/TRAIN_TEACHER, b"".join(json_bytes(teacher[k]) for k in sorted(teacher)))
    publish(root/TRAIN_MC, b"".join(json_bytes(mc[k]) for k in sorted(mc)))
    signature = sha256(json_bytes(["v2.5", digest(LOCK), mc, new, teacher, val, SIZE, EPOCHS, THRESHOLD])).hexdigest()
    print("MC", len(mc), "mới", len(new), "× 2, thầy", len(teacher),
          "loại sau đối chiếu lại nội dung", len(excluded), counts)
    print("Loại nếu ngày và tiền C24 trùng tập tham chiếu, tên cửa hàng thỏa điều kiện khi có.")
    return (mc, new, val, signature), teacher


def save_history(torch, root, history, *, just_checked=False):
    if not just_checked:
        base.check_training(torch, *history[-1])
    for i, (path, state) in enumerate(history, 1):
        publish(root/f"logs/donut_v25_epoch_{i:02}.json", json_bytes(state))
        publish(root/f"results/donut_v25_val_epoch_{i:02}.csv",
                csv_content([dict(sorted(s["metrics"].items())) for _, s in history[:i]]))
        best, _ = max(history[:i], key=lambda t: t[1]["metrics"]["mean_macro_f1"])
        publish(root/PROJECT/f"rotation_{i:02}.json", json_bytes(dict(last=path.name, best=best.name)))


def check_checkpoint_directory(project):
    trial = project/f"write_test_{uuid4().hex}"
    try:
        project.mkdir(parents=True, exist_ok=True)
        trial.mkdir()
        trial.rmdir()
    except OSError as error:
        raise OSError(f"Không tạo hoặc xóa được thư mục thử {trial}. Kiểm tra Drive trước khi huấn luyện.") from error


def train(torch, root, full, resume):
    project = root/PROJECT
    check_checkpoint_directory(project)
    lock = json.loads(LOCK.read_bytes())
    for name, expected in lock["versions"].items():
        if version(name) != expected:
            raise RuntimeError(f"Cần {name}=={expected}")
    if lock["epoch"] != 3 or lock["tag"] != "v2.4":
        raise ValueError("Cần v2.4 vòng 3")
    for name, expected in lock["sha256"].items():
        if name.startswith(lock["checkpoint"]+"/") and digest(root/name) != expected:
            raise ValueError(f"Sai nguồn v2.4 {name}")
    data, teacher = prepare(root)
    history = base.completed(project)
    for path, state in history:
        if (state["signature"] != data[-1] or state["smoke"] or tuple(state["size"]) != SIZE
                or state["epoch"] > EPOCHS or not math.isfinite(state["metrics"]["mean_macro_f1"])
                or path.name != f"epoch_{state['epoch']:02}_{state['checkpoint_id']}"):
            raise ValueError("Bản lưu khác cấu hình v2.5")
    probe = root/PROBE
    kwargs = dict(teacher=teacher, project=PROJECT, epochs=EPOCHS, after_epoch=save_history)
    torch.manual_seed(42)
    if not probe.exists():
        if full or history:
            raise ValueError("Chạy thử trước G2")
        stats = base.fit(torch, root, lock, data, SIZE, lock["gradient_checkpointing"], True, [], **kwargs)
        publish(probe, json_bytes(dict(signature=data[-1], **stats)))
    if json.loads(probe.read_bytes())["signature"] != data[-1]:
        raise ValueError("Phiếu khác lượt thử")
    if not full:
        print("BAO CAO", probe.read_text(encoding="utf8"), "CẦN XÁC NHẬN – G2")
        return
    if bool(history) != resume:
        raise ValueError("Bật RESUME khi đã có vòng hoàn tất, tắt khi bắt đầu")
    print("Đã tạo và xóa thư mục thử trong", project, "• chữ ký G2 khớp • số vòng đã lưu", len(history), flush=True)
    if history:
        save_history(torch, root, history)
    if len(history) < EPOCHS:
        base.fit(torch, root, lock, data, SIZE, lock["gradient_checkpointing"], False, history, **kwargs)
    if len(history) != EPOCHS:
        raise ValueError("Chưa đủ ba vòng")
    path, state = max(history, key=lambda t: t[1]["metrics"]["mean_macro_f1"])
    base.readable_weights(path)
    passed = state["metrics"]["mean_macro_f1"] >= THRESHOLD
    summary = dict(checkpoint=path.relative_to(root).as_posix(), threshold=THRESHOLD, eligible=passed,
                   versions=lock["versions"], tag="v2.5", rule="R3", batch_size=1, warmup=10,
                   sha256={p.name: digest(p) for p in path.iterdir() if p.is_file()},
                   teacher=digest(root/TRAIN_TEACHER), **state)
    publish(project/"best.json", json_bytes(summary))
    print("BAO CAO", state["metrics"], "Chờ khóa v2.5" if passed else "Kết quả âm. Không chạy test.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(DRIVE_ROOT))
    parser.add_argument("--confirm-g3", required=True, action="store_true")
    parser.add_argument("--read-only-forms", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    from .drive_trash import drive_service
    from .drive_project import project_root
    service = drive_service()
    root = project_root(service)
    if args.root != Path(DRIVE_ROOT) and args.root.resolve() != root.resolve():
        parser.error("Sai thư mục Drive chung")
    if args.read_only_forms:
        prepare(root, service)
        return
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("Chọn GPU T4")
    train(torch, root, args.full, args.resume)


if __name__ == "__main__":
    main()
