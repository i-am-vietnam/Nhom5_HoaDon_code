"""Kiểm kê chỉ đọc từ dòng lệnh. Hàm dọn riêng chỉ dùng cho lượt đã duyệt."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from time import sleep

WARNING = "Hãy dọn Thùng rác Drive"
MOUNT = Path("/content/drive/MyDrive/Nhom5_HoaDon")
SHORTCUTS = Path("/content/drive/.shortcut-targets-by-id")
# Kho mã công khai chỉ lưu mã băm ID thư mục được duyệt.
PROJECT_ID_SHA256 = "075a41f4cc254421267e78ce4cd9e850825166a14bbc9c24b54986a3fc8e24f6"
FOLDER = "application/vnd.google-apps.folder"


def drive_service():
    import google.auth
    from googleapiclient.discovery import build

    return build("drive", "v3", credentials=google.auth.default()[0], cache_discovery=False)


def service_files():
    return drive_service().files()


def project_cache(api, root):
    """Ràng buộc đường dẫn đã phân giải với chính thư mục gốc của nhóm."""
    if root == MOUNT:
        from .config import DRIVE_FOLDER_ID
        from .drive_project import children
        folders = [f for f in children(api, "root", f"mimeType='{FOLDER}'", "id,name")
                   if f["name"] == root.name]
        if len(folders) != 1 or folders[0]["id"] != DRIVE_FOLDER_ID:
            raise ValueError("Đường dẫn gắn Drive không xác nhận được ID dự án.")
        folder_id = DRIVE_FOLDER_ID
    elif root.is_relative_to(SHORTCUTS):
        parts = root.relative_to(SHORTCUTS).parts
        if not parts or parts[1:] not in ((), (MOUNT.name,)):
            raise ValueError("Sai đường dẫn lối tắt.")
        folder_id = parts[0]
    else:
        raise ValueError("Sai đường dẫn dự án trên Drive.")
    if hashlib.sha256(folder_id.encode()).hexdigest() != PROJECT_ID_SHA256:
        raise ValueError("Sai mã thư mục dự án.")
    item = api.get(fileId=folder_id, fields="id,name,mimeType,trashed").execute()
    if (item["id"] != folder_id or item["name"] != MOUNT.name
            or item["mimeType"] != FOLDER or item.get("trashed") is not False):
        raise ValueError("Drive không xác nhận đúng thư mục dự án.")
    return {root: folder_id}


def account_space(root):
    root = root.resolve()
    if root.is_relative_to("/kaggle/working"):
        return shutil.disk_usage(root).free
    service = drive_service()
    project_cache(service.files(), root)
    quota = service.about().get(fields="storageQuota(limit,usage)").execute()["storageQuota"]
    if "limit" not in quota:
        print("Drive không đặt giới hạn dung lượng.", flush=True)
        return float("inf")
    free = max(0, int(quota["limit"]) - int(quota["usage"]))
    print(f"Hạn mức tài khoản Drive đang chạy còn {free/1e9:.2f} GB.", flush=True)
    return free


def identify(api, path, cache):
    if path in cache:
        return cache[path]
    parent = identify(api, path.parent, cache)
    name = path.name.replace("\\", "\\\\").replace("'", "\\'")
    page = api.list(q=f"'{parent}' in parents and name='{name}' and trashed=false",
                    fields="nextPageToken,files(id,mimeType,sha256Checksum)", pageSize=2).execute()
    if page.get("nextPageToken") or len(page.get("files", [])) != 1:
        raise ValueError("Đường dẫn Drive không duy nhất.")
    item = page["files"][0]
    if path.is_dir():
        if item["mimeType"] != "application/vnd.google-apps.folder":
            raise ValueError("Không phải thư mục.")
        cache[path] = item["id"]
        return item["id"]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if item.get("sha256Checksum") != digest:
        raise ValueError("Tệp trên Drive chưa đồng bộ.")
    return item["id"], digest


class OwnershipChanged(ValueError):
    """Không còn quyền sở hữu khi kiểm tra lại trước khi xóa."""


def purge(api, records):
    for file_id, digest in records:
        for delay in (0, 1, 3):
            if delay:
                sleep(delay)
            item = api.get(fileId=file_id, fields="id,trashed,sha256Checksum,mimeType,ownedByMe").execute()
            if (item["id"] != file_id or item.get("sha256Checksum") != digest
                    or item["mimeType"] == "application/vnd.google-apps.folder"):
                raise ValueError("Tệp Drive đã thay đổi.")
            if item.get("ownedByMe") is not True:
                raise OwnershipChanged("Không xác nhận được quyền sở hữu trước khi xóa vĩnh viễn.")
            if item.get("trashed") is True:
                api.delete(fileId=file_id).execute()
                break
        else:
            raise ValueError("Chưa xác nhận được tệp trong Thùng rác.")


def rotate_drive_files(root, path):
    """Chỉ thao tác trên mã tệp đã đối chiếu. Không xóa thư mục dùng chung."""
    from .prepare_data import write_new

    api = service_files()
    cache = project_cache(api, root)
    done = json.loads((root/"logs/test_v2.1_done.json").read_bytes())
    if set(done) != {"test", "e4", "moi_test_seen", "moi_test_unseen"}:
        raise ValueError("Chưa đủ kết quả v2.1.")
    folder = path if path.is_dir() else path.parent
    if (folder.parent != root/"models/donut_v23" or not folder.name.startswith("epoch_")
            or (path != folder and path.name != "training.pt")):
        raise ValueError("Ngoài phạm vi xoay vòng v2.3.")
    folder_id = identify(api, folder, cache)
    targets = set(folder.iterdir()) if path == folder else {path}
    skipped, owned, seen = [], [], set()
    fields = "id,name,parents,trashed,mimeType,ownedByMe,sha256Checksum"
    token = None
    while True:
        page = api.list(q=f"'{folder_id}' in parents and trashed=false", pageToken=token,
                        fields=f"nextPageToken,files({fields})").execute()
        for item in page.get("files", []):
            p = folder/item["name"]
            if p not in targets:
                continue
            if p in seen:
                raise ValueError(f"Đường dẫn Drive không duy nhất: {p.name}")
            seen.add(p)
            if p.name != item["name"] or p.is_symlink() or not p.is_file() or item["mimeType"] == FOLDER:
                raise ValueError("Tệp xoay vòng không hợp lệ.")
            if item.get("ownedByMe") is not True:
                skipped.append(dict(path=p.relative_to(root).as_posix(), id=item["id"]))
                continue
            with p.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != item.get("sha256Checksum"):
                raise ValueError(f"Tệp trên Drive chưa đồng bộ: {p.name}")
            owned.append((p, item["id"], digest))
        token = page.get("nextPageToken")
        if not token:
            break
    for p, file_id, digest in sorted(owned, key=lambda row: row[0].name == "state.json"):
        if skipped and p.name == "state.json":
            continue  # Giữ dấu nhận diện nếu thư mục còn tệp của người khác.
        current = api.get(fileId=file_id, fields=fields).execute()
        if current.get("ownedByMe") is not True:
            skipped.append(dict(path=p.relative_to(root).as_posix(), id=file_id))
            continue
        if (current["id"] != file_id or current["name"] != p.name or current["parents"] != [folder_id]
                or current.get("trashed") is not False or current.get("sha256Checksum") != digest
                or current["mimeType"] == FOLDER):
            raise ValueError(f"Tệp Drive đã thay đổi trước khi xoay vòng: {p.name}")
        api.update(fileId=file_id, body={"trashed": True}).execute()
        try:
            purge(api, [(file_id, digest)])
        except OwnershipChanged:
            skipped.append(dict(path=p.relative_to(root).as_posix(), id=file_id))
    if skipped:
        content = json.dumps(sorted(skipped, key=lambda r: r["id"]), ensure_ascii=False, indent=2).encode()
        log = root/"logs"/f"donut_v23_owner_{folder.name}_{hashlib.sha256(content).hexdigest()[:12]}.json"
        write_new(log, content)
        print(f"CẢNH BÁO: giữ {len(skipped)} tệp chưa xác nhận thuộc tài khoản này. Chủ sở hữu xem {log}",
              flush=True)


def remove_checkpoint(root, path, *, strict=False):
    """Chỉ gọi từ danh sách đã duyệt hoặc cơ chế xoay vòng, không xóa thư mục bằng API."""
    root = root.resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Đường dẫn không hợp lệ.")
    if root.is_relative_to(SHORTCUTS) or (strict and not root.is_relative_to("/kaggle/working")):
        return rotate_drive_files(root, path.resolve())
    records = []
    if root == MOUNT and (root/"logs/test_v2.1_done.json").is_file():
        try:
            done = json.loads((root/"logs/test_v2.1_done.json").read_bytes())
            if set(done) != {"test", "e4", "moi_test_seen", "moi_test_unseen"}:
                raise ValueError("Chưa đủ kết quả.")
            api = service_files()
            cache = {MOUNT.parent: "root"}
            paths = list(path.rglob("*")) if path.is_dir() else [path]
            records = [identify(api, p, cache) for p in paths if p.is_file() and not p.is_symlink()]
        except Exception:
            print(WARNING, flush=True)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    if records:
        try:
            purge(api, records)
        except Exception:
            print(WARNING, flush=True)


def children(api, parent):
    token = None
    while True:
        page = api.list(q=f"'{parent}' in parents", pageToken=token, pageSize=1000,
                        fields="nextPageToken,files(id,name,trashed,mimeType,size)").execute()
        yield from page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            return


def dry_run(api, root):
    """Chỉ đọc. Không gọi purge, không dùng tên tệp để quyết định xóa."""
    lock = json.loads((Path(__file__).resolve().parents[1]/"logs/test_lock_v2.1.json").read_bytes())
    keep = ("models/donut_v2/best", lock["checkpoint"], "models/yolo/best.pt")
    for path in keep:
        if not (root/path).exists():
            raise ValueError(f"Không thấy bản phải giữ {path}.")
        print("GIỮ", path)
    cache = {root.parent: "root"}
    totals = {}

    def visit(parent, prefix, group=None, trashed=False):
        for item in children(api, parent):
            name = item["name"]
            if "/" in name or name in (".", ".."):
                continue
            path = prefix+"/"+name
            if path in keep:
                continue
            gone = trashed or item["trashed"]
            bucket = group
            if not group and (gone or name.startswith("epoch_08_") or prefix == "data/moi/thu_nghiem"):
                bucket = path
            if item["mimeType"] == "application/vnd.google-apps.folder":
                visit(item["id"], path, bucket, gone)
            elif bucket:
                key = ("Thùng rác" if gone else "Chờ duyệt", bucket)
                count, size = totals.get(key, (0, 0))
                totals[key] = count+1, size+int(item.get("size", 0))

    for folder in ("models/donut_v21", "data/moi/thu_nghiem", "models/donut", "models/donut_v2", "models/yolo"):
        if (root/folder).is_dir():
            visit(identify(api, root/folder, cache), folder)
    for (status, name), (count, size) in sorted(totals.items()):
        print(status, name, count, "tệp", size, "byte")
    print("Chỉ liệt kê. Không xóa tệp. Không thấy đường dẫn gốc thì không quy tệp rác cho dự án.")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Chỉ liệt kê, cũng là mặc định")
    parser.parse_args()
    dry_run(service_files(), MOUNT)


if __name__ == "__main__":
    main()
