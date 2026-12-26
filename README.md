# Nhận diện, trích xuất thông tin hóa đơn tiếng Việt phục vụ tự động hóa quản lý thu chi

Mã nguồn đồ án học phần **Thị giác máy tính và nhận dạng mẫu**, Trường Đại học Công Thương TP. HCM.

- Giảng viên hướng dẫn: TS. Phùng Thế Bảo
- Nhóm 5: Võ Minh Thành (1001260024), Huỳnh Ngô Phúc Hậu (1001260007), Võ Thị Bích Ly (1001260013), Dương Ngọc Hương Trà (1001260027)

## 1. Bài toán

Đầu vào là ảnh hóa đơn bán lẻ tiếng Việt chụp bằng điện thoại. Hệ thống trích xuất bốn trường:

| Trường | Ý nghĩa |
|---|---|
| `SELLER` | Tên cửa hàng |
| `ADDRESS` | Địa chỉ |
| `TIMESTAMP` | Ngày giờ giao dịch |
| `TOTAL_COST` | Tổng tiền thanh toán |

Kết quả được chuẩn hóa (ngày `dd/mm/yyyy`, tiền là số nguyên VND), gắn cờ cảnh báo và xuất ra JSON/CSV để ghi sổ thu chi.

## 2. Các phương pháp

| Phương pháp | Thành phần |
|---|---|
| A | PP-OCRv5 (RapidOCR, CPU) + luật, biểu thức chính quy |
| B | YOLOv8s khoanh vùng 4 trường + VietOCR (`vgg_transformer`) đọc chữ |
| C | Donut (Swin Transformer + bộ giải mã BART), đọc trực tiếp từ ảnh |
| **Phương án nhóm đề xuất** | Donut cải tiến (v2.5) cho tên và địa chỉ; ngày và tổng tiền chọn bằng **bỏ phiếu đa số** giữa C, A, B (luật R3); chuẩn hóa ngày/tiền; 7 cờ cảnh báo |

Các cải tiến cho Donut: thêm hóa đơn 2022–2026 đã kiểm tra nhãn, ảnh 1920 × 1440 và tăng cường dữ liệu mô phỏng điều kiện chụp, thống nhất quy ước nhãn, che mất mát ở các trường nhãn chưa chắc chắn.

## 3. Kết quả chính

Tập kiểm thử MC-OCR (115 ảnh, nhãn hiệu chỉnh). "Ngày + tiền" là tỷ lệ hóa đơn đúng đồng thời ngày và tổng tiền (trên 104 hóa đơn có đủ nhãn).

| Phương pháp | Macro-F1 (chấm nguyên văn) | CER | Macro-F1 (chấm theo giá trị) | Ngày + tiền (%) |
|---|---:|---:|---:|---:|
| A. PP-OCRv5 + luật | 0,195 | 0,445 | 0,558 | 64,4 |
| B. YOLOv8s + VietOCR | 0,283 | 0,218 | 0,591 | 78,8 |
| C. Donut gốc (v1.0) | 0,588 | 0,202 | 0,768 | 82,7 |
| Donut cải tiến (v2.5) | 0,657 | 0,146 | 0,798 | 87,5 |
| **Nhóm đề xuất (v2.5 + bỏ phiếu đa số)** | 0,657 | 0,146 | **0,806** | **91,3** |

Tỷ lệ hóa đơn đúng cả ngày và tổng tiền trên hóa đơn 2022–2026:

| Phương pháp | Cửa hàng đã học (41) | Cửa hàng mới (39) | Ảnh tự chụp (30) | Bộ bổ sung (173) |
|---|---:|---:|---:|---:|
| A | 78,9 | 56,8 | 13,3 | 54,8 |
| B | 2,6 | 18,9 | 0,0 | 10,1 |
| C. Donut gốc | 10,5 | 0,0 | 0,0 | 6,5 |
| **Nhóm đề xuất** | **100,0** | **73,0** | **26,7** | **76,8** |

Khoanh vùng của YOLOv8s trên tập test: mAP@0,5 = 0,883, mAP@0,5:0,95 = 0,595.

Chi tiết xem báo cáo đồ án và các tệp kết quả trong thư mục `results/` trên Drive của nhóm.

## 4. Cấu trúc thư mục

```
├── AGENTS.md                  # kế hoạch thực hiện và nhật ký tiến độ (mục 13)
├── requirements.txt           # thư viện chính (Colab, Python 3.13, PyTorch 2.11 + CUDA 13.0)
├── requirements-nodeps.txt    # VietOCR cài với --no-deps
├── src/                       # mã nguồn Python, mỗi tệp có main() + argparse
│   ├── config.py              # đường dẫn Drive, seed, tên 4 trường
│   ├── prepare_data.py, preprocess.py          # kiểm kê, chia tập, tiền xử lý OpenCV
│   ├── method_a_ppocr.py, rules_a.py           # phương pháp A
│   ├── method_b_yolo_vietocr.py                # phương pháp B
│   ├── donut_*.py, method_c_donut.py           # phương pháp C và các phiên bản Donut
│   ├── evaluate.py, eval_detection.py, prf_levels.py   # bộ chấm (CER, P, R, F1, IoU, mAP)
│   ├── normalize_business.py, normalize_v25.py # chuẩn hóa ngày, tiền
│   ├── test_v22.py, rescore_v25.py             # bỏ phiếu đa số R3, chấm bổ sung
│   └── demo.py                                 # demo trên ảnh mới
├── notebooks/                 # notebook chạy trên Google Colab, đánh số theo thứ tự thực hiện
├── tests/                     # kiểm thử CPU (bộ chấm, chuẩn hóa, luật kết hợp...)
├── logs/                      # biên bản khóa phiên bản test_lock_v2.*.json
└── docs/                      # ghi chú kiểm kê, hướng dẫn dự phòng Kaggle
```

## 5. Dữ liệu

Dữ liệu, trọng số mô hình và kết quả **không lưu trong repo** mà lưu trên Google Drive của nhóm (`data/`, `models/`, `preds/`, `results/`, `logs/`, `exports/`). Link Drive được gửi riêng cho giảng viên khi nộp bài, không công khai vì có dữ liệu chưa công bố.

- Bộ dữ liệu công khai MC-OCR 2021: https://rivf2021-mc-ocr.vietnlp.com/

| Bộ dữ liệu | Số ảnh | Dùng để |
|---|---|---|
| MC-OCR 2021 | 924 / 116 / 115 (train / val / test) | Huấn luyện, chọn mô hình, đánh giá chính |
| Hóa đơn 2022–2026 của nhóm | 438 / 25 / 41 / 39 (train / val / cửa hàng đã học / cửa hàng mới) | Huấn luyện thêm, đánh giá trên hóa đơn mới |
| Bộ hóa đơn bổ sung | 953 ảnh huấn luyện, 173 ảnh kiểm thử | Huấn luyện thêm (ngày, tiền), kiểm thử độc lập |
| Ảnh tự chụp | 30 (6 hóa đơn × 5 điều kiện) | Kiểm thử ở điều kiện chụp khó |

Ảnh có thông tin cá nhân của khách hàng không được đưa vào repo, báo cáo hay slide.

## 6. Cài đặt và chạy

Môi trường đã dùng: Google Colab, GPU Tesla T4, Python 3.13, PyTorch 2.11 + CUDA 13.0.

```python
# Ô đầu notebook trên Colab
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/i-am-vietnam/Nhom5_HoaDon_code.git /content/Nhom5_HoaDon_code
%cd /content/Nhom5_HoaDon_code
!python src/install_requirements.py   # requirements.txt + requirements-nodeps.txt
```

Đường dẫn gốc mặc định là `/content/drive/MyDrive/Nhom5_HoaDon` (đổi bằng biến môi trường `NHOM5_DRIVE_ROOT`). Sau đó chạy các notebook theo thứ tự:

| Notebook | Nội dung |
|---|---|
| `00_*` | Kiểm tra môi trường, thư viện |
| `01_*` | Kiểm kê MC-OCR, chia tập, tiền xử lý, tạo nhãn |
| `02_A_val` | Phương pháp A trên val |
| `03_B_*` | Huấn luyện YOLOv8s, phương pháp B trên val |
| `04_C_*` | Chuẩn bị, kiểm tra tokenizer, huấn luyện và chấm Donut gốc |
| `05_val_official`, `06_test` | Chấm val chính thức, khóa v1.0 và chạy test một lần |
| `07`–`13` | Nhãn hiệu chỉnh, xuất JSON/CSV, phân tích lỗi, E2, E3 |
| `14_demo` | Demo phương án nhóm đề xuất trên ảnh mới và ảnh có nhãn |
| `16`, `23a` | Gán nhãn hóa đơn 2022–2026 |
| `17`–`19` | Donut v2.1 và test |
| `20`–`21` | Chọn và chấm luật bỏ phiếu đa số (v2.2) |
| `23`–`27` | Donut v2.3, v2.4 và test |
| `28` | Kiểm thử trên bộ hóa đơn bổ sung |
| `29`–`31` | Chọn dữ liệu, huấn luyện Donut v2.5 và test |

Kiểm thử CPU:

```bash
python -m pytest -q tests
```

## 7. Các phiên bản đã khóa

Mỗi cấu hình được chọn trên tập val, khóa bằng thẻ Git và biên bản trong `logs/` (kèm SHA-256 checkpoint), sau đó chạy test đúng một lần.

| Thẻ | Nội dung |
|---|---|
| `v1.0` | A (luật vòng 2), B (conf 0,40, lề 3/2 px), C Donut gốc vòng 8 |
| `v2.1` | Donut + 135 hóa đơn mới, ảnh 1280 × 960 |
| `v2.2` | Luật bỏ phiếu đa số R3 và 7 cờ cảnh báo |
| `v2.3` | Donut + 438 hóa đơn mới, ảnh 1920 × 1440, tăng cường mô phỏng |
| `v2.4` | Donut huấn luyện với nhãn theo quy ước thống nhất |
| `v2.5` | Donut + 953 ảnh bộ bổ sung, làm sạch và che nhãn (phương án nhóm đề xuất) |

## 8. Ghi chú

- Đánh giá tự động bằng chương trình: chấm nguyên văn (so nguyên chuỗi sau chuẩn hóa Unicode NFC và gộp khoảng trắng) là cách chấm chính; chấm theo giá trị (ngày, tiền đã chuẩn hóa) được bổ sung sau khi xem kết quả test của các phiên bản đầu nên luôn báo song song.
- Repo không chứa ảnh, nhãn, checkpoint, khóa hay token.
