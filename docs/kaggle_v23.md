# Chạy Donut v2.3 trên Kaggle T4 khi Colab hết GPU

## 1. Chốt trên Colab CPU

Mở notebook 23, chạy ô cài đặt và ô chốt phiếu sau giờ chốt. Xem 10 cặp sát ngưỡng. Dùng ô sau trên Colab để đóng gói dữ liệu cần thiết vào ổ tạm. Không đưa phiếu, tập kiểm thử, khóa truy cập hoặc tệp ảnh lên GitHub.

```python
from zipfile import ZipFile
from src.evaluate import load_jsonl
from src.config import DRIVE_ROOT
from pathlib import Path
import json

root = Path(DRIVE_ROOT)
lock = json.loads((CODE/"logs/test_lock_v2.1.json").read_bytes())
files = {p for p in lock["sha256"] if p.startswith("models/")}
files.update(["logs/gt_moi.json", "logs/gt_dot2.json", "data/moi/loai_tru_dot2_lan2.csv"])
for split in ("train", "val"):
    files.update([f"data/splits/{split}.txt", f"data/moi/splits/{split}.txt"])
for name in ("train", "val_v1", "moi_train", "moi_val", "moi_train_dot2"):
    gt = f"data/gt/gt_{name}.jsonl"
    files.add(gt)
    directory = "data/moi/images_pre" if name.startswith("moi") else "data/images_pre"
    for key in load_jsonl(root/gt):
        assert Path(key).name == key
        if key != "00004583.jpg":
            files.add(f"{directory}/{key}")
with ZipFile("/content/v23.zip", "x") as z:
    for name in sorted(files):
        z.write(root/name, name)
```

Tải v23.zip về máy. Dùng bộ dữ liệu riêng tư (Private Dataset) và notebook riêng tư trên Kaggle, chọn T4. Tắt các tính năng trợ lý AI khi thao tác với dữ liệu. Không chia sẻ liên kết công khai. Thêm bộ dữ liệu vào notebook. Nếu đã chạy trên Colab và muốn tiếp tục, mang theo các tệp v2.3 ở mục 3 trong cùng cấu trúc thư mục.

## 2. Cài mã và chạy thử

Bật mạng để lấy mã và thư viện. Ô đầu chỉ lấy mã nguồn công khai, giữ PyTorch và NumPy có sẵn.

```python
!git -c gc.auto=0 -c maintenance.auto=false clone https://github.com/i-am-vietnam/Nhom5_HoaDon_code.git /kaggle/working/code
%cd /kaggle/working/code
!python src/install_requirements.py --donut-tokcheck
!nvidia-smi
```

Sau khi cài xong, dùng các tệp cục bộ. Ô sau yêu cầu đúng một gói v23.zip. Chỉ giải nén một lần mỗi phiên mới.

```python
from pathlib import Path
from zipfile import ZipFile
import os
root = Path("/kaggle/working/Nhom5_HoaDon")
root.mkdir(exist_ok=False)
archive, = Path("/kaggle/input").rglob("v23.zip")
with ZipFile(archive) as z:
    z.extractall(root)
os.environ["NHOM5_DRIVE_ROOT"] = str(root)
!python -m src.donut_v23_train --space
!python -m src.donut_v23_train --smoke
```

Đọc ước tính của hai kích thước và xem 12 ảnh ở results/aug_v23. Dừng G2. Nếu không đạt, không chạy tiếp. Khi mở lại phiên đã có dữ liệu, đặt lại biến môi trường và thư mục làm việc trước khi chạy mã.

## 3. Chỉ chạy sau khi duyệt G2

Dùng `!python -m src.donut_v23_train --full` cho lần đầu. Dùng `!python -m src.donut_v23_train --full --resume` khi đã có vòng hoàn tất. Chương trình chỉ dùng GPU đầu tiên. Khi tiếp tục, dung lượng trống được kiểm tra theo bản lưu trước.

Ổ làm việc Kaggle không đồng bộ tự động với Drive. Lưu riêng tư và tải về các thư mục models/donut_v23, results/donut_v23_states, results/aug_v23, bảng results/donut_v23_val_epochs.csv và các nhật ký logs/donut_v23*, logs/v23_tokenizer.json. Giữ nguyên đường dẫn khi chuyển về Drive hoặc phiên sau. Không ghi đè bản khác trên Drive. Nếu mất phiên trước khi sao lưu, chỉ khôi phục được đến bản đã tải về. Kaggle chỉ xoay vòng tệp trong ổ làm việc, không gọi Thùng rác Drive.

Chờ xác nhận khóa v2.3 sau khi chọn vòng tốt nhất trên hai tập val. Không chạy kiểm thử cuối ở bước này.
