"""Trang Gradio cho demo. Chạy ở tiến trình riêng để không lẫn phiên bản Pillow của Colab."""
import argparse
import os
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .config import DRIVE_ROOT
from .demo import VIEWS, labeled, load_labeled, load_models, load_policy, process, required

NAMES = {"v2.5": "Nhóm đề xuất v2.5", "final": "So sánh A/B/C + v2.5", "all": "Tất cả",
         "legacy": "A/B/C v1.0", "C21": "C v2.1", "v2.2": "v2.2 (kết hợp + cờ)"}


def build(root, main_view, images):
    import gradio as gr

    # Chỉ nạp mô hình của phiên bản đang chọn, chỉ cho xem các ảnh minh họa.
    versions = {NAMES[v]: v for v in VIEWS if set(required(v)) <= set(required(main_view))
                and set(VIEWS[v]) <= set(VIEWS[main_view])}
    dataset = load_labeled(root, main_view)
    missing = [key for key in images if key not in dataset[0]]
    if missing:
        raise ValueError(f"Ảnh ngoài danh sách test: {missing}")
    print("Đang nạp mô hình từ Drive, có thể mất vài phút.", flush=True)
    session = load_models(root, main_view), load_policy(root)

    def recognize(mode, upload, key, name):
        if mode == "labeled":
            if key not in images:
                raise gr.Error("Chọn một ảnh trong danh sách.")
            return labeled(root, key, dataset, versions[name])
        if not upload:
            raise gr.Error("Hãy tải lên một ảnh hóa đơn.")
        return process(Path(upload), *session, view=versions[name])

    def switch(mode):
        return gr.update(visible=mode == "new"), gr.update(visible=mode == "labeled"), None, None

    with gr.Blocks(title="Nhóm 5 · Hóa đơn tiếng Việt") as app:
        gr.Markdown("## Hóa đơn tiếng Việt · Nhóm đề xuất: Donut cải tiến v2.5 + bỏ phiếu đa số ngày, tiền")
        version = gr.Dropdown(list(versions), value=NAMES[main_view], label="Phiên bản")
        choice = gr.Radio([("Ảnh mới", "new"), ("Ảnh có nhãn", "labeled")], value="new", label="Chế độ")
        upload = gr.Image(type="filepath", sources=["upload"], label="Ảnh mới")
        key = gr.Dropdown(images, value=images[0], visible=False, label="Ảnh đã chấm")
        submit = gr.Button("Xem kết quả", variant="primary")
        panel = gr.Image(label="Kết quả trên ảnh", format="png", interactive=False)
        data = gr.JSON(label="JSON nghiệp vụ, chuỗi gốc và cờ cảnh báo")
        choice.change(switch, choice, [upload, key, panel, data], queue=False)
        version.change(switch, choice, [upload, key, panel, data], queue=False)
        submit.click(recognize, [choice, upload, key, version], [panel, data], concurrency_limit=1,
                     api_name="recognize")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", choices=VIEWS, default="v2.5")
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--no-share", action="store_true", help="Chỉ mở trên máy đang chạy.")
    args = parser.parse_args()
    password = os.environ.pop("DEMO_PASSWORD", "").strip()
    if not password:
        parser.error("Cần mật khẩu trong biến môi trường DEMO_PASSWORD.")
    app = build(Path(DRIVE_ROOT), args.view, args.images)
    app.launch(share=not args.no_share, auth=("demo", password))


if __name__ == "__main__":
    main()
