"""Giả lập Drive và bản gắn Colab, không cần xác thực."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from src.drive_project import DRIVE_FOLDER_ID, FOLDER, SHORTCUT, project_root
from src.gan_nhan_moi import drive_links


class TestProject(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.mount = Path(temp.name).resolve()
        self.service = Mock()
        self.api = self.service.files.return_value
        self.project = dict(id=DRIVE_FOLDER_ID, name="Nhom5_HoaDon", mimeType=FOLDER, trashed=False)
        self.api.get.return_value.execute.return_value = self.project
        self.entries = [dict(self.project, id="private")]
        self.api.list.return_value.execute.return_value = {"files": self.entries}
        self.service.about.return_value.get.return_value.execute.return_value = {
            "user": {"displayName": "Tester", "emailAddress": "test@example.org"}}
        self.private = self.mount/"MyDrive"/"Nhom5_HoaDon"
        self.private.mkdir(parents=True)

    def test_private_and_shortcut(self):
        self.entries.append(dict(id="shortcut", name="team", mimeType=SHORTCUT,
                                 shortcutDetails={"targetId": DRIVE_FOLDER_ID}))
        team = self.private.parent/"team"
        team.mkdir()
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(project_root(self.service, self.mount), team)
        self.assertIn("Tester test@example.org", out.getvalue())
        self.assertIn("private", out.getvalue())
        self.assertEqual(list(self.private.iterdir()), [])

    def test_wrong_target(self):
        self.entries.append(dict(id="shortcut", name="team", mimeType=SHORTCUT,
                                 shortcutDetails={"targetId": "private"}))
        (self.private.parent/"team").mkdir()
        with self.assertRaises(ValueError), redirect_stdout(StringIO()):
            project_root(self.service, self.mount)

    def test_hidden_target_with_duplicate_names(self):
        self.entries.append(self.project)
        target = self.mount/".shortcut-targets-by-id"/DRIVE_FOLDER_ID/"Nhom5_HoaDon"
        (target/"data").mkdir(parents=True)
        with redirect_stdout(StringIO()):
            self.assertEqual(project_root(self.service, self.mount), target)

    def test_jpeg_pages(self):
        photos = [dict(name=f"{i}.jpg", webViewLink=str(i)) for i in range(1370)]
        pages = [{"files": [{"id": id_}]} for id_ in ("data", "v25", "jpeg")]
        pages.extend([{"files": photos[:1000], "nextPageToken": "next"}, {"files": photos[1000:]}])
        self.api.list.return_value.execute.side_effect = pages
        path = ("data", "v25", "jpeg")
        keys = {p["name"] for p in photos}
        self.assertEqual(drive_links(self.service, keys, folders_path=path)["1369.jpg"], "1369")
        for call, parent in zip(self.api.list.call_args_list, (DRIVE_FOLDER_ID, *path, "jpeg")):
            self.assertIn(f"'{parent}' in parents", call.kwargs["q"])
        self.assertEqual(self.api.list.call_args.kwargs["pageToken"], "next")
        self.api.list.return_value.execute.side_effect = pages
        photos[-1]["name"] = "other.jpg"
        with self.assertRaisesRegex(ValueError, "1369/1370.*thiếu 1.*danh sách 1"):
            drive_links(self.service, keys, folders_path=path)

    def test_repeated_page(self):
        self.api.list.return_value.execute.return_value = {"files": [], "nextPageToken": "again"}
        with self.assertRaisesRegex(ValueError, "phân trang"):
            project_root(self.service, self.mount)

    def test_review_only(self):
        import json
        from src import v25_data as data
        root = self.private.parent/"team"
        (root/data.BASE).mkdir(parents=True)
        (root/"logs").mkdir()
        candidates = root/data.BASE/"candidates.json"
        candidates.write_bytes(b"[]")
        info = dict(images={}, candidates=data.digest(candidates), steps={}, suspects=0, unknown=0)
        (root/data.READY).write_text(json.dumps(info))
        with (patch("sys.argv", ["v25_data", "--mode", "review"]),
              patch("src.drive_project.project_root", return_value=root),
              patch("src.drive_trash.drive_service", return_value=self.service),
              patch.object(data, "TemporaryDirectory", return_value=TemporaryDirectory()),
              patch.object(data, "stage") as stage, patch.object(data, "predict") as predict,
              patch("src.v25_review.review") as review):
            data.main()
        stage.assert_not_called()
        predict.assert_not_called()
        review.assert_called_once_with(root, self.service, {})

    def test_mc_subset(self):
        self.api.list.return_value.execute.side_effect = [
            {"files": [{"id": "data"}]}, {"files": [{"id": "images_pre"}]},
            {"files": [{"name": "a.jpg", "webViewLink": "a"}, {"name": "b.jpg"}]}]
        self.assertEqual(drive_links(self.service, ["a.jpg"], mcocr=True), {"a.jpg": "a"})
