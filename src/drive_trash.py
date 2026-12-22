"""Kiểm kê chỉ đọc từ dòng lệnh. Hàm dọn riêng chỉ dùng cho lượt đã duyệt."""
import argparse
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


def remove_checkpoint(root, path, *, strict=False):
    """Chỉ gọi từ danh sách đã duyệt hoặc cơ chế xoay vòng, không xóa thư mục bằng API."""
    root = root.resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Đường dẫn không hợp lệ.")
    records = []
    if strict and root != MOUNT and not root.is_relative_to("/kaggle/working"):
        raise ValueError("Chỉ xoay vòng trên Drive hoặc bản làm việc Kaggle.")
    if root == MOUNT and (strict or (root/"logs/test_v2.1_done.json").is_file()):
        try:
            done = json.loads((root/"logs/test_v2.1_done.json").read_bytes())
            if set(done) != {"test", "e4", "moi_test_seen", "moi_test_unseen"}:
                raise ValueError("Chưa đủ kết quả.")
            api = service_files()
            cache = {MOUNT.parent: "root"}
            paths = list(path.rglob("*")) if path.is_dir() else [path]
            records = [identify(api, p, cache) for p in paths if p.is_file() and not p.is_symlink()]
        except Exception:
            if strict:
                raise
            print(WARNING, flush=True)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    if records:
        try:
            purge(api, records)
        except Exception:
            if strict:
                raise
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
