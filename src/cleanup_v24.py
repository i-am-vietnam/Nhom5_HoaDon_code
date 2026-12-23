"""G4 10.9 – chỉ chuyển hai thư mục vòng 1 và 2 đã xác minh vào thùng rác."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .drive_trash import MOUNT, FOLDER, project_cache, identify, service_files

CODE = Path(__file__).resolve().parents[1]
LOCK = CODE/"logs/test_lock_v2.4.json"
MANIFEST = CODE/"logs/cleanup_v24.json"


def children(api, folder):
    page = api.list(q=f"'{folder}' in parents and trashed=false", pageSize=100,
                    fields="nextPageToken,files(id,name,mimeType,sha256Checksum,ownedByMe)").execute()
    rows = page["files"]
    if page.get("nextPageToken") or len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Không xác minh được toàn bộ tệp.")
    return {r["name"]:r for r in rows}


def cleanup(api, parent, apply=False):
    lock = json.loads(LOCK.read_bytes())
    plan = json.loads(MANIFEST.read_bytes())
    if sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != plan["lock"]:
        raise ValueError("Sai biên bản v2.4.")
    targets = {f"epoch_0{i}_"+lock["validation"]["checkpoints"][f"v24_0{i}"] for i in (1, 2)}
    if targets != set(plan["folders"]) or lock["epoch"] != 3:
        raise ValueError("Sai phạm vi G4.")
    current = children(api, parent)
    keep = current[Path(lock["checkpoint"]).name]
    weights = children(api, keep["id"])["model.safetensors"]
    if weights["sha256Checksum"] != lock["sha256"][lock["checkpoint"]+"/model.safetensors"]:
        raise ValueError("Vòng 3 chưa được xác minh.")
    pending = []
    for name in sorted(targets):
        if name not in current:
            print("Không có trong thư mục đang dùng", name)
            continue
        item = current[name]
        expected = plan["folders"][name]
        if (item["mimeType"] != FOLDER or sha256(item["id"].encode()).hexdigest() != expected["id_hash"]
                or not item.get("ownedByMe")):
            raise PermissionError(f"Kiểm tra chủ sở hữu và thư mục {name}.")
        files = children(api, item["id"])
        if ({k:v.get("sha256Checksum") for k,v in files.items()} != expected["files"]
                or not all(v.get("ownedByMe") for v in files.values())):
            raise ValueError(f"Khác nội dung hoặc chủ sở hữu {name}.")
        pending.append(item)
    for folder in pending:
        print("Đã kiểm tra", folder["name"])
        if apply:
            result = api.update(fileId=folder["id"], body={"trashed": True}, fields="id,trashed").execute()
            if result["id"] != folder["id"] or not result["trashed"]:
                raise RuntimeError("Drive chưa xác nhận chuyển vào thùng rác.")
    print("BAO CAO", len(pending) if apply else 0, "thư mục đã chuyển vào thùng rác. Giữ vòng 3 và v2.3.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    api = service_files()
    root = MOUNT.resolve()
    parent = identify(api, root/"models/donut_v24", project_cache(api, root))
    cleanup(api, parent, args.apply)


if __name__ == "__main__":
    main()
