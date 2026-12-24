"""Nhận diện dự án qua ID Drive trước khi dùng đường dẫn Colab."""
from pathlib import Path

from .config import DRIVE_FOLDER_ID

FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"


def children(api, parent, query, fields):
    token = None
    seen = set()
    while True:
        page = api.list(q=f"'{parent}' in parents and trashed=false and ({query})",
                        fields=f"nextPageToken,files({fields})", pageSize=1000, pageToken=token,
                        supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
        yield from page.get("files", [])
        token = page.get("nextPageToken")
        if not token:
            break
        if not isinstance(token, str) or token in seen:
            raise ValueError("Mã phân trang Drive không hợp lệ hoặc bị lặp.")
        seen.add(token)


def project_root(service, mount=Path("/content/drive")):
    api = service.files()
    project = api.get(fileId=DRIVE_FOLDER_ID, fields="id,name,mimeType,trashed",
                      supportsAllDrives=True).execute()
    if (project["id"] != DRIVE_FOLDER_ID or project["mimeType"] != FOLDER or project["trashed"]):
        raise ValueError("Không xác nhận được ID thư mục chung.")
    # Kiểm kê MyDrive chỉ để cảnh báo và đối chiếu đường dẫn gắn trên Colab.
    entries = list(children(api, "root", f"mimeType='{FOLDER}' or mimeType='{SHORTCUT}'",
                            "id,name,mimeType,shortcutDetails(targetId)"))
    for item in entries:
        if (item["name"] == "Nhom5_HoaDon" and item["mimeType"] == FOLDER
                and item["id"] != DRIVE_FOLDER_ID):
            user = service.about().get(fields="user(displayName,emailAddress)").execute()["user"]
            print("CẢNH BÁO", user.get("displayName"), user.get("emailAddress"),
                  "bỏ qua thư mục riêng Nhom5_HoaDon, ID", item["id"], flush=True)

    hidden = mount/".shortcut-targets-by-id"/DRIVE_FOLDER_ID
    for path in (hidden/project["name"], hidden):
        if (path/"data").is_dir():
            return path
    for item in entries:
        if item.get("shortcutDetails", {}).get("targetId", item["id"]) != DRIVE_FOLDER_ID:
            continue
        path = mount/"MyDrive"/item["name"]
        if path.parent != mount/"MyDrive" or path.name in (".", ".."):
            continue
        resolved = path.resolve()
        if resolved in (hidden, hidden/project["name"]) and resolved.is_dir():
            return resolved
        if (resolved == path and path.is_dir()
                and sum(e["name"] == item["name"] for e in entries) == 1):
            return path
    raise ValueError(f"Thêm lối tắt MyDrive tên riêng tới ID {DRIVE_FOLDER_ID} rồi gắn lại Drive.")
