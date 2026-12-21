"""Dọn đúng tệp checkpoint vừa chuyển vào Thùng rác qua Drive gắn trên Colab."""
import hashlib
import json
from pathlib import Path
import shutil
from time import sleep

WARNING = "Hãy dọn Thùng rác Drive"
MOUNT = Path("/content/drive/MyDrive/Nhom5_HoaDon")


def service_files():
    import google.auth
    from googleapiclient.discovery import build

    return build("drive", "v3", credentials=google.auth.default()[0], cache_discovery=False).files()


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


def purge(api, records):
    for file_id, digest in records:
        for delay in (0, 1, 3):
            if delay:
                sleep(delay)
            item = api.get(fileId=file_id, fields="id,trashed,sha256Checksum,mimeType").execute()
            if (item["id"] != file_id or item.get("sha256Checksum") != digest
                    or item["mimeType"] == "application/vnd.google-apps.folder"):
                raise ValueError("Tệp Drive đã thay đổi.")
            if item.get("trashed") is True:
                api.delete(fileId=file_id).execute()
                break
        else:
            raise ValueError("Chưa xác nhận được tệp trong Thùng rác.")


def remove_checkpoint(root, path):
    """Chỉ gọi từ danh sách đã duyệt hoặc cơ chế xoay vòng, không xóa thư mục bằng API."""
    root = root.resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Đường dẫn không hợp lệ.")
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
