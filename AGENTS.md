# KẾ HOẠCH THỰC HIỆN ĐỒ ÁN — NHÓM 5
## Nhận diện, trích xuất thông tin hóa đơn tiếng Việt phục vụ tự động hóa quản lý thu chi

> **File này là "bản giao việc" (handoff) của dự án**, đồng thời là file **`AGENTS.md`** đặt ở thư mục gốc của repo để Codex tự đọc.
> - Làm việc với **Codex trong VS Code**: file nằm sẵn ở gốc repo → chỉ cần nói *"Làm bước X.Y theo AGENTS.md."*
> - Làm việc với **chat AI thường**: đính kèm file và nói *"Đọc kỹ toàn bộ file kế hoạch. Tôi đang ở bước X.Y. Hãy làm tiếp bước đó."*
> - Sau mỗi buổi làm, **cập nhật mục 13 (Nhật ký tiến độ)** rồi commit, để lần sau AI biết đã xong gì.

---

## 0. HƯỚNG DẪN CHO AI / AGENT ĐỌC FILE NÀY

1. Đọc hết file trước khi làm. Kiến trúc ở **mục 2 đã được giảng viên chốt, KHÔNG được thay đổi** (không đổi mô hình, không thêm/bớt bước, không đổi thứ tự).
2. **Cách làm việc (mục 4):** người làm chính dùng **VS Code + Codex** trên máy cá nhân; code chạy trên **Colab runtime (GPU T4)** qua *Google Colab Extension for VS Code*. Repo code nằm trên máy (có Git); **dữ liệu, checkpoint, kết quả nằm trên Google Drive** (`/content/drive/MyDrive/Nhom5_HoaDon/`) vì runtime Colab là máy ảo từ xa, không thấy file trên máy cá nhân.
3. **Phân loại việc theo thời gian chạy:**
   - Việc **ngắn (< 15 phút)** — kiểm kê dữ liệu, bộ chấm, suy luận trên val, sửa lỗi: agent được chạy trực tiếp, đọc lỗi và tự sửa.
   - Việc **dài** — huấn luyện YOLOv8, Donut, suy luận toàn bộ test: agent **chỉ viết script** (có lưu checkpoint mỗi epoch lên Drive, chạy tiếp được khi bị ngắt — `resume`), **người làm chính tự bấm chạy**. Không để agent giữ một ô chạy nhiều giờ.
4. Mọi đầu ra của các phương pháp phải đúng **định dạng chung ở mục 6** để bộ chấm dùng được.
5. **Không bao giờ** dùng tập test để chọn tham số, sửa luật hay chọn checkpoint. Test chỉ chạy **một lần** sau khi khóa cấu hình (bước 6.1). Agent **không tự chạy** bước 6.2 khi người làm chính chưa xác nhận đã khóa `v1.0`.
6. Viết code thành file `.py` nhỏ trong `src/` theo mục 5, có hàm `main()` và `argparse`; đường dẫn gốc Drive lấy từ `src/config.py`. Notebook chỉ gọi các file này (`!python src/xxx.py ...` hoặc `%run`). Ghi phiên bản thư viện vào `requirements.txt`.
7. Code được viết trên máy nhưng chạy trên Colab → **trước khi chạy trên runtime phải đồng bộ `src/` lên runtime** (xem 4.3). Không giả định runtime có sẵn file trên máy cá nhân.
8. Nếu một chi tiết dữ liệu chưa chắc (ví dụ định dạng cột của MC-OCR), **kiểm tra bằng code trước** rồi mới viết tiếp, và ghi kết quả vào mục 13.
9. Mỗi bước xong: chạy thử trên vài ảnh, báo kết quả, đề xuất nội dung cập nhật mục 13, rồi `git commit` với thông điệp `buoc X.Y: ...`. Không xóa hay ghi đè dữ liệu trên Drive khi chưa hỏi.
10. Trả lời bằng **tiếng Việt**, thuật ngữ tiếng Anh để trong ngoặc; giải thích ngắn gọn từng lệnh cần người làm chính tự chạy. Người làm chính đọc tiếng Anh chậm.
11. **CHẾ ĐỘ TỰ CHẠY** — khi người làm chính nói "Tiếp tục theo AGENTS.md":

    a. Đọc mục 13 để biết bước đang dở; làm tiếp các bước theo thứ tự mục 7, không cần hỏi từng bước.

    b. Mỗi bước: viết/sửa code trong `src/` (có `main()` + `argparse`) và notebook mỏng; tự kiểm tra cú pháp và test cục bộ nếu được; commit "buoc X.Y: ..." và push.

    c. Bước cần chạy trên Colab: viết notebook để tôi chỉ cần bấm Run All. Ô đầu là ô khởi động chuẩn + ô cài đặt chuẩn (`requirements.txt` + `requirements-nodeps.txt`). Ô cuối in khối "BAO CAO" ngắn (kết quả chính, số liệu, lỗi nếu có) để tôi dán lại. Kết quả quan trọng ghi thêm ra `DRIVE_ROOT/logs/`. Không giả định kết quả khi chưa có output thật.

    d. Mọi lệnh `subprocess.run` trong notebook dùng `capture_output=True` và `text=True`. Luôn in tối đa 4.000 ký tự cuối của từng luồng stdout và stderr, kể cả khi thành công. Khi lỗi, in hai luồng và các giá trị liên quan trước khi phát sinh ngoại lệ. Ô chẩn đoán có thể bắt ngoại lệ sau đó để thử phương án dự phòng.

    e. Mỗi khi đã sửa một notebook, nhắc tôi: "Đóng tab hoặc Revert File (Ctrl+Shift+P) trước khi chạy, KHÔNG bấm Save bản cũ."

    f. DỪNG và ghi rõ "CẦN XÁC NHẬN – Gx" chỉ khi gặp một trong các cổng:

       - G1 Kết quả D1–D4 ở bước 1.2 — chờ leader duyệt trước khi làm 1.3 trở đi.
       - G2 Trước huấn luyện dài (YOLO, Donut): chạy thử nhỏ xong thì đưa lệnh/notebook bản đầy đủ, tôi tự chạy.
       - G3 Trước khi xóa hoặc ghi đè bất cứ gì trên Drive.
       - G4 Khi cần người hỗ trợ (H1/H2) điền sheet: xuất file, báo tôi gửi.
       - G5 Khóa v1.0 (6.1) và chạy test (6.2): luôn chờ tôi xác nhận.
       - G6 Muốn đổi bất cứ thứ gì ở mục 2 (kiến trúc), mục 8 (định nghĩa chỉ số), hoặc thấy kế hoạch mâu thuẫn.
       - G7 Lỗi đã thử sửa 3 lần không qua.
       - G8 Kết quả val của A, B, C lần đầu — gửi leader xem trước khi chỉnh luật/tham số.

    g. Không bao giờ: dùng tập test để chọn tham số/luật/checkpoint; commit token, dữ liệu, ảnh, checkpoint; hạ cấp torch/numpy của Colab.

    h. Cuối mỗi lượt: cập nhật mục 13 và tóm tắt 3–5 dòng bằng tiếng Việt: đã xong gì, tôi cần bấm/chạy gì tiếp, đang chờ cổng nào.

---

## 1. BỐI CẢNH ĐỀ TÀI

| Mục | Nội dung |
|---|---|
| Tên đề tài | Nghiên cứu và xây dựng hệ thống nhận diện, trích xuất thông tin hóa đơn tiếng Việt phục vụ tự động hóa quản lý thu chi |
| Loại | Đồ án môn học (cao học CNTT), môn Thị giác máy tính |
| Giảng viên | TS. Phùng Thế Bảo |
| Nhóm 5 | Võ Minh Thành (1001260024), Huỳnh Ngô Phúc Hậu (1001260007), Võ Thị Bích Ly (1001260013), Dương Ngọc Hương Trà (1001260027) |
| Hạn hoàn thành | **31/12/2026** (bắt đầu 07/12/2026) |
| Dữ liệu | MC-OCR 2021, link nhóm: https://drive.google.com/file/d/1LDUktQgnWdq-tAYOdlWRCuB21qeqBrji/view |
| Đầu ra | 4 trường: `SELLER`, `ADDRESS`, `TIMESTAMP`, `TOTAL_COST` → JSON/CSV |

### 1.1. Yêu cầu của giảng viên (bắt buộc tuân theo)
- Chỉ dùng **một** mô hình khoanh vùng: **YOLOv8**. Không so sánh YOLOv5/v8/v11, không Faster R-CNN.
- Khoanh vùng + phân loại trường + cắt vùng là **một mô-đun** (YOLOv8).
- Phải giải thích rõ **kiến trúc nền của VietOCR** (CNN VGG19-bn + Transformer encoder–decoder) và **Regex là gì** (biểu thức chính quy, không phải mô hình học máy).
- Phải có **baseline** (PP-OCR + luật) và **mô hình tiên tiến đối chứng** (Donut).
- Đánh giá **tự động bằng chương trình**, không chấm bằng mắt. Khoanh vùng: IoU, mAP. Trích xuất: CER, Precision, Recall, F1, Exact Match, độ trễ.
- **Không bắt buộc tính mới thuật toán.** Mục tiêu là xây dựng, thực nghiệm, so sánh, chọn phương pháp phù hợp. Không tuyên bố "SOTA" hay "cải tiến".
- Thu gọn phạm vi để kịp cuối tháng.

### 1.2. Ngoài phạm vi (KHÔNG làm)
Cải tiến kiến trúc YOLO, attention module, knowledge distillation, quantization, app Android, so sánh nhiều cấu hình VietOCR (chỉ làm nếu dư thời gian), đọc bảng hàng hóa, chữ viết tay.

---

## 2. KIẾN TRÚC ĐÃ CHỐT (Hình 1 — giảng viên duyệt)

```
Ảnh hóa đơn tiếng Việt (cùng tập kiểm thử cho 3 phương pháp)
        │
Tiền xử lý ảnh — OpenCV: hiệu chỉnh chiều ảnh và phối cảnh
        │
 ┌──────────────────────┬───────────────────────────┬──────────────────────────────┐
 │ A. Baseline          │ B. Phương pháp chính      │ C. Mô hình đối chứng         │
 │ PP-OCR: phát hiện +  │ YOLOv8 đã tinh chỉnh:     │ Donut đã tinh chỉnh:         │
 │ nhận dạng dòng chữ   │ khoanh vùng, phân loại    │ Swin Transformer mã hóa ảnh, │
 │        ↓             │ 4 trường, cắt vùng        │ mBART giải mã chuỗi          │
 │ Gán trường: từ khóa, │        ↓                  │        ↓                     │
 │ vị trí, Regex        │ VietOCR: nhận dạng dòng   │ Phân tích chuỗi có cấu trúc  │
 │        ↓             │ (CNN VGG19 + Transformer) │ → tách 4 trường              │
 │ Ghép dòng cùng trường│        ↓                  │        ↓                     │
 │                      │ Ghép dòng cùng trường     │ Ghép đoạn cùng trường nếu có │
 └──────────────────────┴───────────────────────────┴──────────────────────────────┘
        │
Kết quả trích xuất 4 trường TRƯỚC chuẩn hóa
        │
ĐÁNH GIÁ TỰ ĐỘNG trên tập kiểm thử
  - Khoanh vùng (chỉ B): IoU, mAP
  - Trích xuất (A, B, C): CER, Precision, Recall, F1, Exact Match
  - Độ trễ; đối chiếu nhãn chuẩn. Chấm giá trị TRƯỚC chuẩn hóa nghiệp vụ.
        │
Chuẩn hóa giá trị và thống nhất đầu ra: văn bản, ngày giao dịch, số tiền
        │
Kết quả trích xuất: SELLER, ADDRESS, TIMESTAMP, TOTAL_COST → JSON / CSV
(Các mô hình và tham số được cố định trước khi kiểm thử.)
```

### 2.1. Các quy tắc quan trọng rút ra từ kiến trúc
- **R1 — Chấm trước chuẩn hóa nghiệp vụ:** bộ chấm so chuỗi thô của từng trường với nhãn chuẩn. Chỉ làm sạch văn bản tối thiểu (mục 8.1), **không** đổi ngày sang ISO, **không** đổi tiền sang số nguyên trước khi chấm.
- **R2 — Chuẩn hóa nghiệp vụ là bước sau cùng**, chỉ để tạo JSON/CSV dùng cho thu chi. Có thể báo cáo thêm tỷ lệ chuẩn hóa thành công, nhưng không đưa vào bảng so sánh chính.
- **R3 — Cùng đầu vào:** cả A, B, C nhận cùng ảnh đã qua tiền xử lý, cùng danh sách ảnh test.
- **R4 — Cố định trước khi kiểm thử:** checkpoint, ngưỡng, luật, tham số được khóa (tag `v1.0`) trước khi chạy test.
- **R5 — Ghép dòng:** A và B luôn ghép các dòng cùng trường; C chỉ ghép nếu Donut sinh nhiều đoạn cho một trường.
- **R6 — Donut không có hộp bao** → không tính IoU/mAP cho Donut. So sánh A/B/C chỉ bằng CER, P, R, F1, EM, độ trễ.

---

## 3. DỮ LIỆU

### 3.1. MC-OCR 2021 (cần kiểm tra lại bằng code ở bước 1.2)
- Tập huấn luyện công khai khoảng **1.155 ảnh** có nhãn. Nhãn test riêng của cuộc thi **không công bố** → nhóm tự chia.
- Với ZIP của nhóm, các bước sau kiểm kê chỉ dùng ảnh gốc trong `data/raw/train_images/train_images/` ghép được với `data/raw/mcocr_train_df.csv`. Các thư mục ảnh còn lại chỉ xuất hiện trong thống kê D1.
- File nhãn dự kiến dạng CSV (ví dụ `mcocr_train_df.csv`), các cột thường gặp: `img_id`, `anno_polygons`, `anno_texts`, `anno_labels`, `anno_num`, `anno_image_quality`.
  - `anno_texts` và `anno_labels`: nhiều giá trị nối bằng `|||`, thứ tự tương ứng nhau.
  - `anno_polygons`: danh sách đối tượng có `category_id`, `segmentation` (đa giác), `bbox`.
  - Mã lớp thường là 15 = SELLER, 16 = ADDRESS, 17 = TIMESTAMP, 18 = TOTAL_COST.
  - Có thể gặp nhãn `TIMESTAMPS` → đổi thành `TIMESTAMP`.
- **Việc cần kiểm tra (ghi kết quả vào mục 13):**
  - D1: tên file, tên cột, số ảnh thực tế, ảnh hỏng/thiếu nhãn.
  - D2: thứ tự polygon/texts/labels có khớp nhau không.
  - D3: nhãn TOTAL_COST có gồm cả dòng từ khóa ("Tổng tiền") lẫn dòng số tiền không; TIMESTAMP có kèm giờ không. **Định dạng này quyết định cách ghép trường của A, B, C.**
  - D4: ảnh có cần xoay theo EXIF không.

### 3.2. Chia tập (bước 1.3)
| Tập | Số ảnh (dự kiến) | Dùng để |
|---|---|---|
| train | ~922 (80%) | Huấn luyện YOLOv8, Donut; viết luật cho A |
| val | ~115 (10%) | Chọn checkpoint, ngưỡng, chỉnh luật |
| test | ~116 (10%) | Chấm cuối, chỉ chạy 1 lần |

- Seed cố định `42`; ghi danh sách ra `splits/train.txt`, `val.txt`, `test.txt`.
- Ảnh trùng (cùng hóa đơn chụp lại) phải nằm chung một tập (kiểm tra bằng hash ảnh và trùng nội dung SELLER + TIMESTAMP + TOTAL_COST).
- Phân tầng (stratify) theo `anno_image_quality` nếu có.

### 3.3. Nhãn chuẩn của một trường (ground truth)
- Hai hộp cùng hàng khi phần chồng lấn dọc đạt ít nhất **50% chiều cao của hộp thấp hơn**. Nhóm hàng, sắp hàng theo y, sắp hộp trong từng hàng theo x rồi nối bằng **một dấu cách**. Dùng chung `src/text_utils.py: join_lines(items, quad=..., image_center=...)` cho nhãn chuẩn (GT), phương pháp A và B.
- Leader chốt bù nghiêng (b) cho GT và A, trục ngang (a) cho B. GT dùng polygon nhãn đã biến đổi và A dùng tứ giác RapidOCR của chính dự đoán. Lấy trung vị góc cạnh trên đã chuẩn hóa vào [-45°, 45°] rồi xoay tâm hộp ngược góc đó quanh tâm ảnh. B dùng hộp YOLO với góc 0. Áp dụng cùng quy tắc cho mọi ảnh.
- Nếu trường không có dòng nào → giá trị `null` (trường vắng mặt).

---

## 4. MÔI TRƯỜNG VÀ CÁCH LÀM VIỆC (VS Code + Codex + Google Colab)

### 4.1. Công cụ
| Công cụ | Vai trò |
|---|---|
| VS Code (máy cá nhân) | Soạn code, quản lý repo bằng Git |
| Codex (extension trong VS Code) | AI agent viết code, chạy lệnh ngắn, đọc lỗi, sửa lỗi; tự đọc `AGENTS.md` |
| Google Colab Extension for VS Code (của Google) | Chọn kernel **Colab → New Colab Server → GPU T4** cho notebook `.ipynb` trong VS Code |
| Google Drive | Lưu dữ liệu, checkpoint, dự đoán, kết quả (`MyDrive/Nhom5_HoaDon/`) |
| Colab trên trình duyệt | Dự phòng; dùng cho huấn luyện dài nếu VS Code hay bị ngắt |
| Colab MCP Server | **Tùy chọn**, chỉ dùng nếu muốn agent điều khiển notebook đang mở trên trình duyệt; không bắt buộc |

### 4.2. Quy tắc dùng GPU miễn phí
- GPU Colab miễn phí có thể không được cấp vào giờ cao điểm của Mỹ (khoảng **0h–9h sáng giờ Việt Nam**). → **Huấn luyện vào chiều/tối sớm giờ Việt Nam.**
- Runtime miễn phí bị ngắt khi để không lâu hoặc chạy quá lâu → script huấn luyện **bắt buộc** lưu checkpoint mỗi epoch lên Drive và có tùy chọn `--resume`.
- Khi huấn luyện: cắm sạc, tắt chế độ ngủ của máy, không đóng VS Code.
- Dự phòng GPU: Kaggle Notebooks (GPU miễn phí theo hạn mức tuần).

### 4.3. Đồng bộ code lên runtime
- **Cách 1 (đã chọn): GitHub công khai (public).** Trên máy, dùng `git push`. Trên Colab, dùng `git clone` từ `https://github.com/i-am-vietnam/Nhom5_HoaDon_code.git` vào `/content/Nhom5_HoaDon_code` nếu chưa có bản sao, hoặc dùng `git pull` để cập nhật. Clone không cần token. Tuyệt đối không commit token, khóa hay dữ liệu.
- **Cách 2: Drive for Desktop.** Đặt repo trong thư mục Google Drive đồng bộ trên máy → runtime thấy code ở `/content/drive/MyDrive/...` sau khi mount (có độ trễ đồng bộ vài giây đến vài phút).
- Bước 0.3 phải thử: `from google.colab import drive; drive.mount('/content/drive')` chạy được qua VS Code hay không. Nếu không, mount bằng một notebook mở trên trình duyệt cho cùng runtime, hoặc dùng Colab trình duyệt cho các bước cần Drive.

### 4.4. Ô khởi động chuẩn (đầu mọi notebook)
```python
from google.colab import drive; drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/Nhom5_HoaDon'
CODE  = '/content/Nhom5_HoaDon_code'      # repo đã clone/pull
import sys, subprocess; sys.path.insert(0, CODE)

def run_logged(command, **kwargs):
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    print(f'[stdout]\n{(result.stdout or "(trống)")[-4000:]}', flush=True)
    print(f'[stderr]\n{(result.stderr or "(trống)")[-4000:]}', file=sys.stderr, flush=True)
    result.check_returncode()
    return result

run_logged(['nvidia-smi'])                 # kiểm tra có GPU T4
# Trình cài đặt chạy lần lượt:
# pip install -r requirements.txt
# pip install --no-deps -r requirements-nodeps.txt
run_logged([sys.executable, f'{CODE}/src/install_requirements.py'])
```

### 4.5. Thư viện
- Python 3.10+ (theo runtime Colab).
- Thư viện chính (ghi phiên bản thực tế vào `requirements.txt`):
  - `opencv-python`, `numpy`, `pandas`, `Pillow`
  - `ultralytics` (YOLOv8)
  - `vietocr` (cấu hình `vgg_transformer`, trọng số công bố sẵn)
  - `paddleocr` + `paddlepaddle-gpu` (PP-OCRv5, tiếng Việt). Trên Python 3.13, nếu bản GPU không chạy được, thử gói kế nhiệm `rapidocr` + `onnxruntime` (PP-OCRv5 Latin, CPU) vì `rapidocr_onnxruntime` yêu cầu Python < 3.13. **Chọn một và giữ nguyên**, ghi phiên bản, lý do và thiết bị vào mục 13.
  - `transformers`, `sentencepiece`, `torch` (Donut, checkpoint `naver-clova-ix/donut-base`)
  - `rapidfuzz` hoặc `editdistance` (CER), `scikit-learn` (tùy chọn)
- Thời gian đo độ trễ: **cùng một loại GPU**, batch 1, làm nóng 10 ảnh trước khi đo.

---

## 5. CẤU TRÚC THƯ MỤC

### 5.1. Repo code trên máy (Git) — `Nhom5_HoaDon_code/`
```
Nhom5_HoaDon_code/
├── AGENTS.md                 # chính là file kế hoạch này
├── requirements.txt
├── .gitignore                # bỏ qua data/, models/, *.pt, ảnh, token, .env
├── src/
│   ├── config.py             # DRIVE_ROOT = '/content/drive/MyDrive/Nhom5_HoaDon', SEED = 42, tên 4 trường
│   ├── prepare_data.py       # đọc CSV, kiểm kê, tạo gt/*.jsonl, chia tập
│   ├── preprocess.py         # tiền xử lý OpenCV + lưu ma trận
│   ├── text_utils.py         # làm sạch văn bản, ghép dòng (dùng chung A/B/C)
│   ├── method_a_ppocr.py     # Baseline A
│   ├── rules_a.py            # luật gán trường của A (từ khóa, vị trí, Regex)
│   ├── yolo_convert.py       # polygon → nhãn YOLO
│   ├── yolo_train.py         # huấn luyện YOLOv8 (có --resume)
│   ├── method_b_yolo_vietocr.py
│   ├── donut_prepare.py      # tạo chuỗi đích cho Donut
│   ├── donut_train.py        # huấn luyện Donut (có --resume)
│   ├── method_c_donut.py
│   ├── evaluate.py           # BỘ CHẤM (mục 8)
│   ├── eval_detection.py     # IoU, mAP cho B
│   ├── export_sheets.py      # xuất file Excel cho người hỗ trợ
│   └── normalize_business.py # chuẩn hóa nghiệp vụ → JSON/CSV (sau chấm)
├── tests/
│   └── test_evaluate.py      # E0
└── notebooks/                # 00_setup, 01_data, 02_A, 03_B, 04_C, 05_eval (.ipynb, mỏng)
```
**Không commit dữ liệu, ảnh, checkpoint hay token lên Git.**

### 5.2. Dữ liệu và kết quả trên Google Drive — `MyDrive/Nhom5_HoaDon/`
```
MyDrive/Nhom5_HoaDon/
├── data/
│   ├── raw/                  # dữ liệu MC-OCR giải nén nguyên gốc
│   ├── images_pre/           # ảnh đã tiền xử lý (cùng tên file)
│   ├── transforms/           # ma trận biến đổi từng ảnh (.json)
│   ├── splits/               # train.txt, val.txt, test.txt
│   ├── gt/                   # gt_train.jsonl, gt_val.jsonl, gt_test.jsonl
│   ├── yolo/                 # images/{train,val}, labels/{train,val}, data.yaml
│   └── donut/                # metadata_{train,val}.jsonl
├── cache/                    # ppocr_{split}.jsonl, vietocr_gtcrops_{split}.jsonl
├── models/                   # yolo/best.pt, donut/best/
├── preds/                    # {A,B,C}_{val,test}.jsonl
├── results/                  # bảng kết quả .csv, hình
├── exports/                  # JSON/CSV cuối cùng sau chuẩn hóa
├── sheets/                   # file Excel/Sheets trao đổi với người hỗ trợ
└── logs/run_log.md           # nhật ký từng lần chạy
```

---

## 6. ĐỊNH DẠNG DỮ LIỆU CHUNG (HỢP ĐỒNG GIỮA CÁC MÔ-ĐUN)

### 6.1. Nhãn chuẩn — `data/gt/gt_{split}.jsonl` (mỗi dòng một ảnh)
```json
{"image_id": "mcocr_public_145013aaprl.jpg",
 "fields": {"SELLER": "...", "ADDRESS": "...", "TIMESTAMP": "...", "TOTAL_COST": "..."},
 "boxes": [{"label": "SELLER", "bbox": [x1, y1, x2, y2], "text": "...", "polygon": [[x,y], ...]}],
 "quality": 0.73}
```
`bbox` tính trên **ảnh đã tiền xử lý** (đã nhân ma trận biến đổi).

### 6.2. Dự đoán — `preds/{method}_{split}.jsonl`
```json
{"image_id": "...", "method": "B",
 "fields": {"SELLER": "...", "ADDRESS": null, "TIMESTAMP": "...", "TOTAL_COST": "..."},
 "boxes": [{"label": "TOTAL_COST", "bbox": [..], "conf": 0.91, "text": "..."}],
 "latency_ms": 412.5, "error": null}
```
- `fields` là giá trị **thô trước chuẩn hóa nghiệp vụ**.
- `latency_ms` có thể là `null` ở lượt val dùng cache không đo độ trễ. Lượt test ghi số đo thực tế.
- `boxes`: A ghi hộp của các dòng đã gán trường; B ghi hộp YOLO; C để `[]`.
- Ảnh lỗi: `fields` toàn `null`, `error` ghi lý do. **Không được bỏ ảnh khỏi file.**

### 6.3. Đầu ra nghiệp vụ — `exports/{method}_test.json` và `.csv`
```json
{"image_id": "...", "seller": "...", "address": "...",
 "date": "2020-07-20", "time": "19:39", "total_cost_vnd": 180000,
 "raw": {"SELLER": "...", "ADDRESS": "...", "TIMESTAMP": "...", "TOTAL_COST": "..."},
 "flags": ["date_ambiguous"]}
```
CSV: UTF-8 có BOM (để Excel đọc đúng tiếng Việt).

---

## 7. QUY TRÌNH THỰC HIỆN TỪNG GIAI ĐOẠN

Ký hiệu người làm: **[C]** = người làm chính (code), **[H1]**, **[H2]** = người hỗ trợ (xem mục 10).

### Giai đoạn 0 — Chuẩn bị môi trường (07–08/12)
- 0.1 [C] Cài VS Code, extension **Codex**, extension **Google Colab** (của Google, kèm extension Jupyter), Git. Dùng GitHub repo **công khai (public)** `Nhom5_HoaDon_code`. Clone không cần token. Tuyệt đối không commit token, khóa hay dữ liệu.
- 0.2 [C] Tạo repo theo mục 5.1 (thư mục rỗng + `.gitignore` + `src/config.py`), đặt file này vào gốc với tên **`AGENTS.md`**, commit đầu tiên.
- 0.3 [C] Tạo thư mục Drive theo mục 5.2. Tạo `notebooks/00_setup.ipynb` với ô khởi động (mục 4.4), chọn kernel **Colab → New Colab Server → T4 GPU**. Kiểm tra: `nvidia-smi` thấy T4; `drive.mount` chạy được; clone/pull repo lên runtime được (mục 4.3). Ghi cách đồng bộ đã chọn vào mục 13.
- 0.4 [C] Cài thư viện, chạy thử trên runtime: VietOCR đọc 1 ảnh dòng, YOLOv8 suy luận 1 ảnh, PP-OCR đọc 1 ảnh, tải `donut-base`. Ghi phiên bản vào `requirements.txt` và mục 13.
- 0.5 [H1, H2] Đọc mục 1, 2, 10 của file này; nhận việc; tạo Google Sheets theo mẫu mục 10.3; H2 tạo khung báo cáo Word.
- **Xong khi:** từ VS Code chạy được một ô trên GPU T4 đọc được file trên Drive; 4 thư viện chạy được; Codex đọc được `AGENTS.md`.

### Giai đoạn 1 — Dữ liệu (08–10/12)
- 1.1 [C] Tải và giải nén dữ liệu vào `data/raw/`.
- 1.2 [C] `prepare_data.py --inspect`: kiểm tra D1–D4 (mục 3.1), in thống kê số ảnh, số dòng mỗi trường, ảnh lỗi, 5 ví dụ nhãn mỗi trường. Ghi kết luận vào mục 13.
- 1.3 [C] Chia tập (mục 3.2), xuất `splits/*.txt`.
- 1.4 [C] `preprocess.py`: hiệu chỉnh chiều bằng tín hiệu ảnh theo chính sách đã chốt từ train. Tìm mép giấy bằng Canny, rồi thử mặt nạ HSV nếu cần. Nắn tứ giác thỏa điều kiện hình học ở mục 13.2 hoặc giữ ảnh sau hiệu chỉnh chiều. Lưu ảnh, ma trận hợp thành và tỷ lệ nắn. Polygon nhãn chỉ dùng chẩn đoán trên train sau khi xử lý.
- 1.5 [C] Tạo `gt_{split}.jsonl` (bbox đã biến đổi theo ma trận, giá trị trường ghép theo mục 3.3).
- 1.6 [C] Xuất sheet kiểm tra nhãn cho val + test (cột: image_id, link ảnh, 4 trường GT) → `sheets/kiem_tra_nhan.xlsx`.
- 1.7 [H1] Kiểm tra nhãn val + test (mục 10.1), đánh dấu lỗi. [C] sửa lỗi rõ ràng, ghi phiên bản nhãn `gt_v1`. **Sau mốc này không sửa nhãn test nữa** (nếu buộc phải sửa thì chấm lại cả A, B, C).
- 1.8 [H1] Gắn nhãn điều kiện ảnh cho 116 ảnh test (mục 10.1).
- **Xong khi:** có `gt_*.jsonl`, splits, ảnh đã tiền xử lý, báo cáo kiểm kê.

### Giai đoạn 2 — Bộ chấm tự động (09–10/12) — làm TRƯỚC các phương pháp
- 2.1 [C] `evaluate.py` theo đúng định nghĩa mục 8: đọc GT + pred → bảng tổng, bảng từng trường, file chi tiết từng ảnh (`results/{method}_{split}_detail.csv`).
- 2.2 [C] `eval_detection.py`: IoU, Precision/Recall@0.5, mAP@0.5, mAP@0.5:0.95 cho B (dùng công cụ val của ultralytics cho mAP; tự tính IoU trung bình trên cặp ghép).
- 2.3 [C] **E0 — kiểm thử bộ chấm**: `tests/test_evaluate.py` với ca biết trước kết quả: dự đoán đúng hết (CER=0, F1=1); sai 1 ký tự "250.000"/"230.000" (CER=1/7, EM=0); trường bỏ trống; trường thừa; ảnh lỗi.
- **Xong khi:** E0 qua hết; chạy được trên một file dự đoán giả.

### Giai đoạn 3 — Phương pháp A: PP-OCR + luật (10–13/12)
- 3.1 [C] Chạy PP-OCR trên ảnh đã tiền xử lý của train/val → lưu cache dòng chữ (text, box, score) ra `cache/ppocr_{split}.jsonl` để chỉnh luật không phải chạy lại OCR.
- 3.2 [C] `rules_a.py` — luật viết dựa trên **train**:
  - TIMESTAMP: dòng khớp Regex ngày `\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}` hoặc từ khóa `ngày|thời gian|time`.
  - TOTAL_COST: dòng có từ khóa `tổng (tiền|cộng|thanh toán)|thanh toán|total|cộng` và số tiền `\d{1,3}([.,]\d{3})+`; loại `tiền (khách|thừa|thối|mặt)|giảm giá|chiết khấu`; ưu tiên dòng ở nửa dưới. Lấy dòng theo đúng định dạng nhãn (kết luận D3).
  - ADDRESS: dòng ở phần đầu có `đ/c|địa chỉ|đc|số|đường|phường|p\.|quận|q\.|tp|tỉnh|huyện`.
  - SELLER: 1–2 dòng đầu không phải địa chỉ/điện thoại/mã số thuế, ưu tiên chữ in hoa.
  - Ghép dòng cùng trường bằng hàm chung `text_utils.join_lines()`.
- 3.3 [C] Chạy val → chấm → chỉnh luật (tối đa 3–4 vòng) → khóa `rules_a.py`.
- **Xong khi:** có `preds/A_val.jsonl` và bảng chấm val.

### Giai đoạn 4 — Phương pháp B: YOLOv8 + VietOCR (11–16/12)
- 4.1 [C] `yolo_convert.py`: bbox GT → nhãn YOLO (`class cx cy w h` chuẩn hóa 0–1). Lớp: 0 SELLER, 1 ADDRESS, 2 TIMESTAMP, 3 TOTAL_COST. Vẽ 10 ảnh kiểm tra trực quan.
- 4.2 [C] Agent viết `yolo_train.py` (lưu `project` trên Drive, có `--resume`); **người làm chính tự chạy** vào chiều/tối (mục 4.2). Huấn luyện `yolov8s.pt`: `epochs=100, patience=20, imgsz=960` (thử 640 nếu thiếu bộ nhớ; chọn trên val), `batch=-1`, `seed=42`. Tắt lật ngang (`fliplr=0`) vì chữ không đối xứng. Chọn `best.pt` theo mAP@0.5:0.95 val.
- 4.3 [C] `method_b_yolo_vietocr.py`: suy luận YOLO (ngưỡng `conf` chọn trên val, mặc định 0.25; NMS mặc định) → cắt vùng (nới lề 2–4 px, trong biên ảnh) → VietOCR `vgg_transformer` đọc từng vùng (batch theo ảnh) → ghép dòng cùng lớp (mục 3.3) → ghi pred.
- 4.4 [C] Chọn trên val: `conf`, độ nới lề. Khóa.
- 4.5 [C] Chuẩn bị E2: chạy VietOCR trên vùng **nhãn chuẩn** của val/test (để tách lỗi đọc chữ và lỗi khoanh vùng).
- **Xong khi:** `models/yolo/best.pt`, `preds/B_val.jsonl`, chỉ số IoU/mAP val.

### Giai đoạn 5 — Phương pháp C: Donut (12–18/12) — BẮT ĐẦU SỚM, dễ trễ nhất
- 5.1 [C] `donut_prepare.py`: mỗi ảnh → chuỗi đích JSON 4 trường (giá trị thô như GT), trường vắng để chuỗi rỗng. Định dạng kiểu Donut:
  `<s_seller>...</s_seller><s_address>...</s_address><s_timestamp>...</s_timestamp><s_total_cost>...</s_total_cost>`
- 5.2 [C] **Kiểm tra tokenizer** với tiếng Việt: tỷ lệ token `<unk>` trên toàn bộ chuỗi đích train. Nếu > 1% → thêm ký tự/từ thiếu vào tokenizer (`add_tokens`) và `resize_token_embeddings`. Ghi kết quả vào mục 13.
- 5.3 [C] Agent viết `donut_train.py` (có `--resume`, ghi log loss ra Drive); chạy thử 20 ảnh × 1 epoch để kiểm tra trước; **người làm chính tự chạy** bản đầy đủ, chia nhiều phiên nếu bị ngắt. Huấn luyện `naver-clova-ix/donut-base`: ảnh đầu vào khởi đầu `[1280, 960]` (giảm `[960, 720]` nếu hết bộ nhớ), `lr=3e-5`, tối đa 30 epoch, batch 1–2 + gradient accumulation 4–8, fp16, `max_length` đủ dài cho chuỗi dài nhất train. Lưu checkpoint mỗi epoch lên Drive (Colab có thể ngắt).
- 5.4 [C] Đánh giá val mỗi 2–3 epoch bằng **cùng bộ chấm**; chọn checkpoint theo macro F1 val (hòa thì xét CER).
- 5.5 [C] `method_c_donut.py`: suy luận greedy decoding, parse chuỗi → 4 trường (`token2json`); chuỗi sai cấu trúc → trường thiếu là `null`, ghi `error="parse_fail"` nếu không parse được gì.
- **Nếu Donut kém:** vẫn báo cáo đầy đủ, phân tích nguyên nhân (không được pretrain tiếng Việt, ít dữ liệu, ảnh dài). Không thay bằng số liệu bài báo.
- **Xong khi:** `models/donut/best/`, `preds/C_val.jsonl`.

### Giai đoạn 6 — Khóa cấu hình và chạy test (19–21/12)
- 6.1 [C] **Khóa `v1.0`**: ghi vào `logs/run_log.md` checkpoint, ngưỡng, phiên bản luật, phiên bản thư viện, loại GPU. Sao lưu `src/` thành `src_v1.0.zip`.
- 6.2 [C] (Chỉ sau khi người làm chính xác nhận đã khóa `v1.0`.) Chạy A, B, C trên **test** (1 lần) → `preds/{A,B,C}_test.jsonl`, đo độ trễ (mục 8.5).
- 6.3 [C] Chấm → `results/bang_chinh.csv`, `results/bang_tung_truong.csv`, `results/bang_detection.csv`.
- **Xong khi:** đủ 3 bảng kết quả.

### Giai đoạn 7 — Chuẩn hóa nghiệp vụ và xuất JSON/CSV (21–22/12)
- 7.1 [C] `normalize_business.py` (dùng Regex):
  - Văn bản: NFC, gộp khoảng trắng, bỏ ký tự rác đầu/cuối.
  - Ngày: tìm `dd/mm/yyyy`, `dd-mm-yy`...; kiểm tra hợp lệ; ra `YYYY-MM-DD`; năm 2 chữ số → 20yy; mơ hồ → `null` + cờ `date_ambiguous`.
  - Giờ: `hh:mm(:ss)?` → `hh:mm`.
  - Tiền: lấy số tiền cuối cùng trong chuỗi TOTAL_COST, bỏ dấu `.`/`,` phân cách nghìn, bỏ `đ|vnd|VNĐ` → số nguyên; không chắc → `null` + cờ.
- 7.2 [C] Xuất `exports/{method}_test.json` và `.csv` (mục 6.3). Báo cáo phụ: tỷ lệ chuẩn hóa thành công từng trường.

### Giai đoạn 8 — Phân tích (22–24/12)
- 8.1 [C] **E2**: so CER của VietOCR trên vùng nhãn chuẩn và trên vùng YOLO dự đoán → bảng chẩn đoán.
- 8.2 [C] **E3**: tách kết quả test theo điều kiện ảnh (nhãn do H1 gắn ở 1.8) → CER/F1/EM từng nhóm.
- 8.3 [C] Xuất `sheets/phan_tich_loi.xlsx`: các trường sai của A, B, C (image_id, link ảnh, trường, GT, dự đoán, CER).
- 8.4 [H1] Phân loại lỗi trong sheet (mục 10.1). [C] tổng hợp tần suất lỗi thành bảng + chọn 4–6 ví dụ minh họa.
- 8.5 [H2] Làm hình minh họa: ảnh hóa đơn có hộp YOLO, ví dụ đúng/sai, biểu đồ cột so sánh A/B/C (từ file CSV kết quả, có thể dùng Excel).

### Giai đoạn 9 — Báo cáo và thuyết trình (24–31/12)
- 9.1 Báo cáo theo dàn ý mục 11; phân người viết ở mục 10.
- 9.2 [H2] Slide (15–20 trang), [C] chuẩn bị demo: chạy phương pháp được chọn trên vài ảnh → xuất JSON/CSV.
- 9.3 Cả nhóm đọc chéo, đối chiếu mọi số liệu trong báo cáo với file `results/*.csv`.
- 9.4 Nộp **trước 31/12**.

### Giai đoạn 10 — Báo cáo buổi 2 (khoảng 26/12)
- 10.1 [C] Giữ nguyên thẻ và đầu ra v1.0. Chỉ thử suy luận Donut trên 116 ảnh val gt_v1 với ảnh đầy đủ hoặc cắt theo YOLO, 1/3/5 chùm, chặn lặp 0/4 và phạt lặp 1,0/1,2. Nếu ước tính vượt 60 phút, dừng sau 12 cấu hình phạt 1,0. Xếp theo macro F1 giảm, CER tăng rồi độ trễ trung bình tăng. Chờ duyệt.
- 10.1 [C] Chỉ sau câu “khóa v1.1” mới ghi biên bản, tạo thẻ v1.1 và chạy C11 một lần trên 115 ảnh test để so với C đã lưu. Tách riêng mọi đầu ra.
- 10.1 [C] E4 dùng chung ảnh tiền xử lý cho A/B/C và C11 sau khóa. Chấm ngày, tiền sau chuẩn hóa, CER và khớp mềm tên/địa chỉ, loại từng trường không đọc được. Không dùng E4 để chọn cấu hình.
- 10.1 [C, H1] Chạy E0, minh họa 5 cặp từ dự đoán đã lưu, kiểm chéo 30 cặp bằng bảng tính riêng.
- 10.2 [C] Lập bảng E4 từ dự đoán cũ. Chuẩn bị 722 ảnh mới, lọc trùng nội bộ bằng A và dHash, sau đó đối chiếu một chiều với 1.155 ảnh MC-OCR chỉ để loại trùng. Không suy luận hay chấm lại test. Xuất gợi ý A/B/C v1.0 và bảng gán nhãn theo cụm cửa hàng. Dừng G4, chưa chia tập.
- 10.3 [C] Trước 17h ngày 21/12 chỉ thử trong data/moi/thu_nghiem. Sau chốt, chia theo cửa hàng và dHash, xuất phiếu kiểm độc lập. Chỉ đo v1.0 một lần bằng dự đoán đã lưu sau khi có gt_moi_v1. Thử 20 ảnh rồi dừng G2. Chỉ người làm chính chạy Donut v2.1 đầy đủ. Chọn theo trung bình macro F1 hai tập val. Chưa chạy test v2.1.
- 10.4 [C] Đã xác nhận khóa v2.1 vòng 6. Notebook 19 dùng T4 cho một lượt MC-OCR, E4, test_seen và test_unseen. Chỉ dùng lại các bảng v1.0. Tiếp tục từ từng ảnh đã lưu khi ngắt.
- 10.5 [C] Phân tích C và C21 từ dự đoán đã lưu. Chỉ so sánh luật ngày, tiền và cờ ở bước nghiệp vụ trên hai tập val. Dừng sau 2c trước khi khóa v2.2.

---

## 8. ĐỊNH NGHĨA CHỈ SỐ (BỘ CHẤM PHẢI LÀM ĐÚNG NHƯ SAU)

### 8.1. Làm sạch văn bản trước khi chấm (chung cho GT và dự đoán)
`clean(s)`: `None` giữ `None`; chuẩn Unicode **NFC**; thay mọi khoảng trắng liên tiếp bằng 1 dấu cách; `strip()`. Chuỗi rỗng → `None`.
**Không** đổi chữ hoa/thường, **không** bỏ dấu câu, **không** đổi ngày/tiền (theo R1).

### 8.2. CER
- CER(trường) = khoảng cách Levenshtein(pred, gt) / len(gt).
- Pred `None`, GT có giá trị → toàn bộ là lỗi xóa (= len(gt)).
- **CER tổng** = Σ khoảng cách / Σ len(gt) trên mọi (ảnh, trường) có GT. Pred có giá trị khi GT `None` → cộng len(pred) vào tử số (lỗi chèn). Báo cáo cả CER tổng và CER từng trường.

### 8.3. Exact Match, Precision, Recall, F1 (theo từng trường, rồi trung bình)
Đơn vị: cặp (ảnh, trường). "Khớp" = `clean(pred) == clean(gt)`.

| GT | Pred | Đếm |
|---|---|---|
| có | khớp | TP |
| có | sai | FP + FN |
| có | None | FN |
| None | có | FP |
| None | None | không đếm |

- Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN).
- Báo cáo F1 từng trường, **macro F1** (trung bình 4 trường), **micro F1** (cộng dồn TP/FP/FN).
- **Exact Match (trường)** = số trường khớp / số trường có GT.
- **Receipt Accuracy** = tỷ lệ ảnh đúng cả 4 trường (trên ảnh có đủ GT).
- (Phụ) Khớp mềm: coi là đúng nếu CER trường ≤ 0,1 — chỉ báo cáo bổ sung cho SELLER/ADDRESS.

### 8.4. Khoanh vùng (chỉ B)
- IoU = diện tích giao / diện tích hợp. Ghép một-một cùng lớp theo IoU lớn nhất (thuật toán tham lam theo độ tin cậy); khớp khi IoU ≥ 0,5.
- Báo cáo: IoU trung bình trên cặp khớp (kèm Recall), Precision/Recall@0.5, mAP@0.5, mAP@0.5:0.95 (chuẩn COCO, dùng ultralytics val), theo từng lớp.

### 8.5. Độ trễ
Batch 1, cùng GPU, làm nóng 10 ảnh; tính từ đọc ảnh đã tiền xử lý → có `fields` thô (gồm OCR, cắt vùng, ghép dòng, parse). Dùng `torch.cuda.synchronize()` trước/sau. Báo cáo trung bình và trung vị (ms/ảnh). Thời gian tiền xử lý đo riêng.

---

## 9. LỊCH TỔNG THỂ

| Ngày | Người làm chính [C] | Hỗ trợ [H1] | Hỗ trợ [H2] |
|---|---|---|---|
| 07–08/12 | GĐ0: VS Code + Codex + Colab, repo, Drive | Nhận việc, tạo Sheets | Nhận việc, tạo khung báo cáo Word |
| 08–10/12 | GĐ1: kiểm kê, chia tập, tiền xử lý, GT | — | Viết Ch.2: OCR, YOLOv8 |
| 09–10/12 | Xuất sheet kiểm tra nhãn | Kiểm tra nhãn val+test (1.7) | Viết Ch.2: VietOCR, PP-OCR |
| 10–11/12 | GĐ2: bộ chấm + E0 | Gắn nhãn điều kiện ảnh test (1.8) | Viết Ch.2: Donut, Regex |
| 10–13/12 | GĐ3: A trên val | — | Viết Ch.2: chỉ số đánh giá; TLTK |
| 11–16/12 | GĐ4: B (train YOLO, VietOCR) | Trông máy khi train (nếu cần) | Viết Ch.1 |
| 12–18/12 | GĐ5: Donut (song song GĐ4) | — | Viết Ch.3 phần dữ liệu (số liệu do C cung cấp) |
| 19/12 | **Khóa v1.0** | — | — |
| 20–21/12 | GĐ6: chạy test, chấm | — | Vẽ lại Hình 1, sơ đồ cho báo cáo |
| 21–22/12 | GĐ7: chuẩn hóa, xuất JSON/CSV | — | — |
| 22–24/12 | GĐ8: E2, E3, xuất sheet lỗi | Phân loại lỗi (8.4) | Biểu đồ, hình minh họa (8.5) |
| 24–28/12 | Viết Ch.3 phương pháp, Ch.4 kết quả, Ch.5 | Soát số liệu báo cáo với CSV | Ghép báo cáo, định dạng, mục lục |
| 28–30/12 | Demo, sửa báo cáo | Đọc chéo chính tả | Slide thuyết trình |
| 31/12 | **Nộp** | | |

**Mốc kiểm tra:** 08/12 (môi trường chạy được), 11/12 (dữ liệu + bộ chấm xong), 16/12 (A, B có kết quả val), 19/12 (Donut có val + khóa), 21/12 (có bảng test), 28/12 (bản báo cáo đầy đủ).

---

## 10. PHÂN VIỆC CHO 2 NGƯỜI HỖ TRỢ (KHÔNG CẦN BIẾT CODE)

Nguyên tắc: người hỗ trợ làm việc trên **Google Sheets / Word / ảnh**, không chạm vào code. Người làm chính xuất file cho họ và nhận lại file đã điền.

### 10.1. [H1] — Dữ liệu và kiểm tra chất lượng
| Việc | Khi nào | Cách làm | Nộp lại |
|---|---|---|---|
| Kiểm tra nhãn val + test (~231 ảnh) | 09/12 | Mở sheet `kiem_tra_nhan`, xem ảnh, so 4 trường với ảnh. Cột `loi_nhan`: `OK` / `SAI_CHU` / `THIEU_DONG` / `SAI_TRUONG` / `ANH_HONG`; cột `ghi_chu`: giá trị đúng | Sheet đã điền |
| Gắn nhãn điều kiện ảnh test (116 ảnh) | 10/12 | Cột `dieu_kien` chọn 1: `RO` / `MO_NGHIENG` / `LOA_BONG` / `PHAI_MUC` / `NHAU_GAP`; nếu nhiều thì chọn cái nặng nhất | Sheet đã điền |
| Trông máy khi huấn luyện | 11–18/12 (khi được nhờ) | Nếu dùng máy của nhóm/Colab trình duyệt: giữ máy không ngủ, tab mở; báo ngay khi bị ngắt | — |
| Phân loại lỗi | 22–24/12 | Sheet `phan_tich_loi`: xem ảnh + GT + dự đoán, cột `loai_loi` chọn: `BO_SOT_VUNG` / `SAI_LOP` / `CAT_MAT_CHU` / `DOC_SAI_KY_TU` / `GHEP_SAI_DONG` / `CHON_SAI_TONG_TIEN` / `SAI_NGAY` / `DONUT_SINH_SAI` / `KHAC` | Sheet đã điền |
| Soát số liệu báo cáo | 25–27/12 | Đối chiếu từng con số trong báo cáo với file `results/*.csv` | Danh sách chỗ lệch |
| Đọc chéo chính tả | 28–29/12 | Đọc toàn bộ báo cáo, đánh dấu (Comment) lỗi | File có comment |

### 10.2. [H2] — Lý thuyết, báo cáo và trình bày
| Việc | Khi nào | Nội dung | Nộp lại |
|---|---|---|---|
| Khung báo cáo Word | 07/12 | Trang bìa, mục lục tự động, heading theo dàn ý mục 11, định dạng (Times New Roman 13, giãn dòng 1.3) | File Word khung |
| Chương 2 — Cơ sở lý thuyết | 07–13/12 | Viết từng mục ở 11.2; mỗi mô hình: mục đích, kiến trúc, đầu vào/đầu ra, vai trò trong đề tài; có hình | Ch.2 (≈8–12 trang) |
| Tài liệu tham khảo | 13/12 | Danh sách chuẩn IEEE (mục 12) + kiểm tra lại tác giả, năm trên Google Scholar | Danh mục TLTK |
| Chương 1 — Giới thiệu | 14–16/12 | Đặt vấn đề, mục tiêu, phạm vi, bố cục báo cáo | Ch.1 (≈3–4 trang) |
| Phần dữ liệu Ch.3 | 17–18/12 | Mô tả MC-OCR, chia tập, 4 trường (số liệu do C gửi) | Mục 3.1 |
| Hình vẽ | 20–24/12 | Vẽ lại Hình 1 cho đẹp (draw.io/PowerPoint), biểu đồ cột A/B/C từ CSV, ảnh minh họa đúng/sai | File hình |
| Ghép và định dạng | 26–28/12 | Ghép các chương, đánh số hình/bảng, cập nhật mục lục | Báo cáo hoàn chỉnh |
| Slide | 28–30/12 | 15–20 slide theo mục 11.3 | File slide |

**Lưu ý khi viết lý thuyết (H2 được dùng AI hỗ trợ):** dán mục 2 và mục 11 của file này cho AI, yêu cầu viết bằng tiếng Việt, có trích dẫn nguồn [số]. **Kiểm tra lại mọi con số và tên tác giả**; không viết rằng đề tài "cải tiến" hay "SOTA".

### 10.3. Mẫu Google Sheets
- `kiem_tra_nhan`: image_id | duong_dan_drive | split | SELLER | ADDRESS | TIMESTAMP | TOTAL_COST | loi_nhan | ghi_chu | anh_xem
- `dieu_kien_anh`: image_id | duong_dan_drive | dieu_kien | ghi_chu | anh_xem
- `phan_tich_loi`: image_id | link_anh | phuong_phap | truong | gt | du_doan | cer | loai_loi | ghi_chu
(Dùng Data validation để cột phân loại là danh sách chọn, tránh gõ sai.)

---

## 11. DÀN Ý BÁO CÁO VÀ SLIDE

### 11.1. Báo cáo (≈35–50 trang)
- **Chương 1. Giới thiệu** [H2]: đặt vấn đề; mục tiêu ứng dụng và mục tiêu nghiên cứu; phạm vi; câu hỏi nghiên cứu; bố cục.
- **Chương 2. Cơ sở lý thuyết và công trình liên quan** [H2, C duyệt]: (xem 11.2)
- **Chương 3. Dữ liệu và phương pháp** [C, H2 phần 3.1]: 3.1 Dữ liệu MC-OCR, chia tập, nhãn; 3.2 Kiến trúc tổng thể (Hình 1, giải thích từng khối); 3.3 Tiền xử lý; 3.4 Phương pháp A; 3.5 Phương pháp B; 3.6 Phương pháp C; 3.7 Ghép dòng; 3.8 Chuẩn hóa nghiệp vụ và xuất JSON/CSV; 3.9 Giao thức đánh giá (mục 8).
- **Chương 4. Thực nghiệm và đánh giá** [C]: môi trường, cấu hình; 4.1 Khoanh vùng của YOLOv8 (IoU, mAP); 4.2 So sánh A/B/C (bảng chính, bảng từng trường, độ trễ); 4.3 Chẩn đoán E2; 4.4 Theo điều kiện ảnh E3; 4.5 Phân tích lỗi; 4.6 Lựa chọn phương pháp phù hợp và lý do.
- **Chương 5. Kết luận và hướng phát triển** [C]: kết quả đạt được, hạn chế (test nội bộ 116 ảnh, không so trực tiếp được với bảng xếp hạng MC-OCR, Donut chưa pretrain tiếng Việt...), hướng phát triển (tăng cường dữ liệu suy thoái giấy in nhiệt, ứng dụng di động...).
- Tài liệu tham khảo; Phụ lục (cấu hình, ví dụ JSON, phân công).

### 11.2. Nội dung Chương 2
2.1 Bài toán OCR và trích xuất thông tin hóa đơn (KIE); 2.2 Biểu thức chính quy (Regex) — định nghĩa, ví dụ, vì sao không phải mô hình học máy; 2.3 PP-OCR (phát hiện DBNet + nhận dạng); 2.4 YOLOv8 (backbone, neck, head; bounding box, lớp, độ tin cậy); 2.5 VietOCR (VGG19-bn → chuỗi đặc trưng → Transformer encoder–decoder; cấu hình vgg_transformer và vgg_seq2seq); 2.6 Donut (OCR-free; Swin Transformer encoder; decoder dựa trên mBART; sinh chuỗi có cấu trúc); 2.7 Chỉ số đánh giá: IoU, mAP, CER, Precision, Recall, F1, Exact Match; 2.8 Công trình liên quan: cuộc thi MC-OCR 2021; bài GTSD 2022 (U2-Net + CRAFT + TransformerOCR + GNN, CER 25% trên private test — chỉ tham khảo, khác tập test).

### 11.3. Slide (15–20 trang)
Đặt vấn đề → mục tiêu → dữ liệu → kiến trúc (Hình 1) → A/B/C (mỗi cái 1 slide) → VietOCR & Regex (thầy hỏi) → cách đánh giá → kết quả khoanh vùng → bảng so sánh → phân tích lỗi + ví dụ → chọn phương pháp → demo JSON/CSV → kết luận.

---

## 12. TÀI LIỆU THAM KHẢO (cần kiểm tra lại tác giả/năm)
1. Y. Du et al., "PP-OCR: A Practical Ultra Lightweight OCR System," arXiv:2009.09941, 2020.
2. G. Jocher, A. Chaurasia, J. Qiu, "Ultralytics YOLOv8," 2023. github.com/ultralytics/ultralytics
3. Q. Pham, "VietOCR," github.com/pbcquoc/vietocr
4. G. Kim et al., "OCR-free Document Understanding Transformer," ECCV 2022.
5. X.-S. Vu et al., "MC-OCR Challenge: Mobile-Captured Image Document Recognition for Vietnamese Receipts," RIVF 2021, DOI 10.1109/RIVF51545.2021.9642077.
6. "Key Information Extraction from Mobile-Captured Vietnamese Receipt Images using Graph Neural Networks Approach," GTSD 2022, DOI 10.1109/GTSD54989.2022.9989111.
7. A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
8. K. Simonyan, A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition," ICLR 2015.
9. Z. Liu et al., "Swin Transformer," ICCV 2021.
10. Y. Liu et al., "Multilingual Denoising Pre-training for Neural Machine Translation (mBART)," TACL 2020.
11. M. Liao et al., "Real-time Scene Text Detection with Differentiable Binarization (DBNet)," AAAI 2020.

---

## 13. NHẬT KÝ TIẾN ĐỘ (CẬP NHẬT SAU MỖI BUỔI LÀM)

### 13.1. Trạng thái
| Bước | Trạng thái | Ngày | Ghi chú / kết quả |
|---|---|---|---|
| 0.1–0.4 Môi trường | Đã xong | 08/12/2026 | VS Code + Colab T4, Drive gắn được, đồng bộ GitHub công khai. Cả bốn phép thử đạt với Python 3.13.16, PyTorch 2.11.0+cu130, RapidOCR CPU, OpenCV headless, VietOCR cài riêng và Donut safetensors. Đã lưu phiên bản vào hai tệp requirements. |
| 1.1 Tải MC-OCR | Đã xong | 08/12/2026 | ZIP nhóm đã giải nén trên Drive; danh mục ZIP xác nhận 54.402 ảnh trong 13 thư mục. |
| 1.2 Kiểm kê D1–D4 | G1 đã duyệt | 08/12/2026 | Ghép 1.155/1.155 ảnh train. Quyết định Q1–Q5 ở mục 13.2. |
| 1.3 Chia tập | Đã xong | 08/12/2026 | Train/val/test: 924/116/115 ảnh. Cả 31 nhóm trùng nằm trọn trong từng tập. |
| 1.4 Tiền xử lý | Leader duyệt | 08/12/2026 | Chốt T=5%, m=6% từ lượt `g4_20261208T125634046377Z`. |
| 1.5 GT jsonl | Đã xong | 11/12/2026 | Giữ `gt_v0` để đối chiếu với `gt_v1` đã chốt. |
| 1.6 Xuất bảng kiểm tra nhãn | G4 đã duyệt | 08/12/2026 | Workbook ảnh nhúng đã gửi H1. |
| 1.7–1.8 Kiểm tra nhãn, điều kiện ảnh | Đã chốt G3 | 11/12/2026 | `gt_v1` chốt 08:13 với 68 trường sửa. Đủ 115 nhãn điều kiện ảnh cho E3. |
| 2.1–2.3 Bộ chấm + E0 | Đã xong cục bộ | 08/12/2026 | Bộ chấm trích xuất và khoanh vùng đã qua kiểm thử. Gọi Ultralytics val khi có checkpoint và YAML tương ứng. |
| 3 Phương pháp A (val) | Đã khóa | 11/12/2026 | Luật vòng 2 lấy từ biên bản `logs/val_official.json`. |
| 4.1–4.2 Dữ liệu và huấn luyện YOLO | Đã xong | 09/12/2026 | `models/yolo/best.pt`. Dừng sớm khoảng 53 epoch, imgsz=960, không OOM. Leader đã xem hình kết quả và ma trận nhầm lẫn. |
| 4.3–4.5 Suy luận YOLO + VietOCR | G8 đã duyệt | 09/12/2026 | Đã chạy E2 và quét lề từ hộp YOLO lưu đệm. |
| 4 Phương pháp B (val) | Đã khóa | 11/12/2026 | `models/yolo/best.pt`, imgsz 960, conf 0,40, lề ngang 3 px và dọc 2 px. |
| 5.1–5.4 Chuẩn bị, huấn luyện và chọn checkpoint Donut | Huấn luyện xong | 11/12/2026 | Donut v2 dừng sớm epoch 14, chọn epoch 8 trên val v0. C cũ epoch 12 lưu làm bằng chứng. |
| 5.5 Dự đoán C chính thức trên val | G8 v2 và G3 đã duyệt | 11/12/2026 | Người làm chính công bố C v2 bằng `CONFIRM_G3_C=True`. |
| 6.1 Khóa v1.0 | Leader đã duyệt | 11/12/2026 | Tag Git `v1.0` cho commit khóa. Biên bản checksum và bản mã nguồn trên Drive ghi ở chế độ `RECORD_LOCK_ONLY=True`. |
| 6.2–6.3 Chạy test | Đã xong | 11/12/2026 | Test `v1.0` chạy đúng một lượt (13:05–13:18, gt_v1, 115 ảnh, 0 lỗi mỗi phương pháp). |
| 7 Chuẩn hóa, xuất JSON/CSV | Đã xong | 11/12/2026 | Đã xuất từ 345 dự đoán đã lưu, có bảng tỷ lệ chuẩn hóa và chỉ số nghiệp vụ riêng. |
| 8 Phân tích E2/E3/lỗi | Hoàn tất | 12/12/2026 | H1 đã duyệt 500/500 dòng v2. Đã hậu kiểm 34/34 dòng và chốt tần suất lỗi cuối tại `results/tan_suat_loi.csv`. |
| 9 Báo cáo, slide | Chưa làm | | |
| 10.1 Donut v1.1 | Kết quả âm (negative result), không khóa | 21/12/2026 | 24 cấu hình val, tốt nhất trùng v1.0. Hủy Phần 2, không tạo thẻ hoặc chạy test mới. |
| 10.2 Chuẩn bị gán nhãn | Đã xong đợt 1 | 21/12/2026 | Phiếu có 664 ảnh, đã xử lý 300 dòng đầu theo đợt. |
| 10.3 Dữ liệu mới và Donut v2.1 | Chờ chốt 17h và thử T4 | 21/12/2026 | `17_v21.ipynb` xuất phiếu rồi thử huấn luyện. Chạy riêng notebook 18 sau khi kiểm đủ hai tập. |
| 10.4 Khóa v2.1 | Đã xong | 21/12/2026 | Đã kiểm tra biên bản hoàn tất và bảng kết quả notebook 19. |

### 13.2. Quyết định và phát hiện quan trọng (ghi nối tiếp)
- 06/12/2026: Giảng viên chốt kiến trúc Hình 1 (mục 2). Chấm trước chuẩn hóa nghiệp vụ.
- 07/12/2026: Chọn cách làm VS Code + Codex + Google Colab Extension (GPU T4); dữ liệu trên Drive; file này dùng làm `AGENTS.md`.
- 07/12/2026: Nhóm chọn đồng bộ code qua GitHub công khai (public). Colab clone repo mà không cần token. Tuyệt đối không commit token, khóa hay dữ liệu.
- 07/12/2026: Bước 0.4 dùng runtime Python 3.13, PyTorch 2.11+cu130, Tesla T4. Thử PaddleOCR GPU trong 10 phút. Nếu cần, thử RapidOCR với ONNX Runtime trên CPU. Ghi thiết bị thực tế vào bảng độ trễ ở mục 8.5.
- 07/12/2026: Ở bước 0.4, người làm chính ghi nhận ô cài đặt ghim NumPy 1.26.4 trong khi runtime import được 2.1.3. Notebook kiểm kê metadata và xác minh bản import bằng tiến trình Python mới. Ô cài đặt dùng một lệnh pip chỉ cài wheel cho các gói còn thiếu và giữ PyTorch, CUDA, NumPy hiện có. Phiên bản NumPy chỉ ghi để tham khảo. Chờ kết quả bốn phép thử trên Colab để chốt phiên bản.
- 08/12/2026: Chốt OCR của phương pháp A là RapidOCR 3.10.1, PP-OCRv5 Latin mobile (phát hiện `ch_PP-OCRv5_det_mobile`), chạy bằng ONNX Runtime trên CPU. Phép thử trên Colab Python 3.13 đã đạt. Ghi CPU khi báo cáo độ trễ. Mô hình Latin nhận dạng mẫu `Tổng tiền thanh toán: 250.000đ` thành `Töng tiên thanh toán: 250.000d`, sai dấu ở ổ→ö, ề→ê và đ→d.
- 08/12/2026: Donut-base tải thành công trên Colab. Ba câu mẫu có 4/54 token `<unk>` (khoảng 7,4%). Bước 5.2 sẽ đo lại trên toàn bộ chuỗi đích train trước khi quyết định bổ sung token.
- 08/12/2026: YOLOv8s và VietOCR cần thử lại. Runtime có nhiều gói cùng cung cấp `cv2`. Notebook đưa OpenCV về một bản headless và in chẩn đoán YOLO. VietOCR lấy trọng số từ GitHub Release chính thức v0.3.2 vì máy chủ vocr.vn báo lỗi chứng chỉ TLS.
- 08/12/2026: Lần chạy lại đạt PP-OCR, YOLOv8s và VietOCR với `ultralytics-opencv-headless==8.4.230` và `opencv-python-headless==5.0.0.93`. Với cùng ảnh mẫu, VietOCR đọc `Tổng tiền thanh toán: 250.000` (mất chữ `đ` cuối), còn RapidOCR đọc `Töng tiên thanh toán: 250.000d`.
- 08/12/2026: Lần chạy lại Donut-base bị `IndexError` khi đọc checkpoint `.bin` từ bộ nhớ đệm. Notebook chuyển sang `model.safetensors` ở commit chuyển đổi của PR #7 trong kho Hugging Face gốc và đối chiếu kích thước với Hub. Kiểm tra tokenizer cục bộ trên ba câu mẫu cho thấy bốn ký tự tạo token `<unk>` là `ề`, `ử`, `ậ` và `ị`.
- 08/12/2026: Người làm chính xác nhận cả bốn phép thử bước 0.4 đạt. Đã đối chiếu danh sách phiên bản xuất từ Drive và tách VietOCR vào `requirements-nodeps.txt`.
- 08/12/2026: Đã chuẩn bị bước 1.1–1.2 và kiểm thử cục bộ bằng ZIP, CSV và ảnh mẫu. Notebook ghi D1–D4, chất lượng và cặp trùng SHA-256. Cần chạy dữ liệu nhóm trên Colab và gửi kết quả cho leader duyệt ở G1.
- 08/12/2026: Chạy lại G1 trên ZIP thật. Mã cũ gặp 9–10 ảnh cùng basename cho mỗi ID do các bản dẫn xuất. Sau khi giới hạn theo thư mục train gốc, ghép 1.155/1.155 ảnh, còn 53.247 ảnh ngoài tập train. Ghi nhận 1 lệch lớp `TOTAL_TOTAL_COST`, 0 ảnh train có EXIF Orientation khác 1, 31 nhóm trùng SHA-256 và 13 nhóm trùng nội dung. TOTAL_COST có 880 ảnh tách dòng, 12 cùng dòng, 17 chỉ số và 246 ảnh nhóm khác. Chờ G1 duyệt trước khi chia tập.
- 08/12/2026: Leader duyệt G1 với Q1–Q5.
  - Q1. Chỉ dùng `train_images/train_images` và `mcocr_train_df.csv`. Cấm dùng các thư mục sản phẩm của lời giải đội khác trong raw, gồm `data0.7`, `data0_or_180`, `rotation_corrector*`, `text_detector`, `kie_data`, `preprocessor`, `text_recognition_mcocr_data`. 391 ảnh `val_images` không nhãn chỉ dùng để demo.
  - Q2. Leader duyệt mục 3.3 với ngưỡng chồng lấn dọc 50%, nhóm hàng rồi sắp y và x. Dùng chung `join_lines` cho GT/A/B. Leader xác nhận giữ 50% khi đo, không tạo ngoại lệ theo ảnh. Ca `crgek` kiểm tra tính ổn định; `blbqm` và `aqosh` kiểm tra chuỗi đúng.
  - Q3. Chuẩn hóa `TOTAL_TOTAL_COST` và `TIMESTAMPS` theo lớp của `category_id`.
  - Q4. Gộp nhóm liên thông theo SHA-256 và nội dung SELLER + TIMESTAMP + TOTAL_COST sau `clean` mục 8.1. Mỗi nhóm nằm trọn trong một tập.
  - Q5. Phân tầng theo quality ở bốn khoảng `<0.5`, `[0.5,0.7)`, `[0.7,0.8)`, `≥0.8`.
- 08/12/2026: Đo bổ sung Q2 theo chỉ đạo của leader. Có 152/1.155 ảnh train (13,16%) có ít nhất một cặp hộp cùng trường chồng lấn dọc từ 20% đến 50%. Ba kiểm tra ghép dòng đạt theo yêu cầu cập nhật. **CẦN XÁC NHẬN – G6** vì vượt 3%, dừng trước bước 1.3 và chờ leader quyết định. Báo cáo năm ví dụ ở `logs/overlap_audit_g6_20261208.md`.
- 08/12/2026: Leader duyệt G6 và thay phép đo trên bằng tỷ lệ ảnh có ít nhất một trường đổi chuỗi khi so sánh trục ngang với bù nghiêng trên tọa độ sau bước 1.4. Phép đo trên train có 42/924 ảnh (4,55%), vượt ngưỡng 3%, nên chốt bù nghiêng cho GT và A, góc 0 cho B theo mục 3.3. GT dùng polygon nhãn, A dùng tứ giác RapidOCR và B dùng hộp YOLO của dự đoán. Sau khi chốt theo train, phép đo mô tả trên đủ 1.155 ảnh có 50 ảnh đổi chuỗi (4,33%). `crgek` theo phương án b cho chuỗi `Ngày: 06.04.2019 12.16 Giờ vào: 12.16 Giờ ra:`. Giữ quy tắc chung cho mọi ảnh. Năm ví dụ và chính sách đã chốt lưu trong `logs/join_compare_train.md` và `logs/join_policy.json`.
- 08/12/2026: Với bốn khoảng quality ở Q5, train có 116/347/313/148 ảnh, val có 15/43/39/19 và test có 15/43/39/18. Kiểm tra không có nhóm trùng bị tách. Ảnh kiểm tra trực quan gồm 12 ảnh train theo seed 42, trong đó 4 ảnh nắn thành công và 2 ảnh bị chặn. **CẦN XÁC NHẬN – G4** để gửi bảng kiểm tra cho H1 và chờ leader xem ảnh ghép.
- 08/12/2026: Leader chưa duyệt G4. Điều kiện giữ ≥95% đỉnh nhãn đã làm rò rỉ nhãn vào quyết định nắn và được bỏ. Quyết định cho từng ảnh chỉ dùng pixel và hình học ảnh. Tứ giác phải lồi, chiếm 30%–98% diện tích ảnh, có góc trong 60°–120° và tỷ lệ cạnh hợp lý. Thử Canny trước, dùng HSV và hình thái học khi Canny thất bại. Polygon nhãn chỉ dùng trên train để đếm ảnh bị cắt chữ sau nắn và để chẩn đoán chiều gốc.
- 08/12/2026: Chẩn đoán chiều trên train dùng trục cạnh dài của polygon và hướng bố cục SELLER→TOTAL_COST để phân biệt 0°/180° và 90°/270°. Báo riêng ca mơ hồ. Nếu tỷ lệ lệch chiều đạt 1%, thuật toán ảnh dùng thành phần chữ sau nhị phân hóa để nhận trục dọc, xoay 90° theo chiều đã chọn trên train rồi mới nắn. Thống kê 180° để leader xem. Chính sách dùng chung được lưu tại `logs/preprocess_policy.json` của lượt chạy.
- 08/12/2026: Thay tiêu chí G6 cũ bằng số chuỗi bắt đầu bằng chữ số trên train ở các ảnh TOTAL_COST có dòng từ khóa và dòng số riêng. Chọn bù nghiêng khi giảm số chuỗi bắt đầu bằng số ít nhất 1 điểm phần trăm, còn lại dùng trục ngang. Ghi hai số đếm, năm ví dụ và kết quả `aqosh`, `crgek`, `dnwxv` vào `logs/join_compare_train.md`. Chính sách của lần chạy mới lưu tại `logs/join_policy.json`. Chờ kết quả Colab để ghi con số chính thức vào mục 13.2.
- 08/12/2026: `01_prepare.ipynb` tính lại trên Colab vào thư mục mới `DRIVE_ROOT/revisions/g4_<thời điểm>/`, giữ các tệp cũ và danh sách chia tập đã duyệt. Workbook xuất sau hai ảnh ghép. **CẦN XÁC NHẬN – G4** sau khi có `BAO CAO` và leader xem hai ảnh ghép mới.
- 08/12/2026: Sau khi xem `revisions/g4_20261208T123055733394Z`, leader duyệt chia tập, chính sách chiều ảnh và giữ ảnh `no_paper` ở bước nắn. `uagtj`, `ahfqj`, `aisfu` xoay đúng. Hạn chế đã chấp nhận: giữ nguyên một ảnh ngược 180° (`ckynq`). Ghép dòng đã chốt (b) cho GT/A, (a) cho B. G4 vẫn chờ duyệt do chọn sai mép ở `tffpu`, `blbqm` và cắt sát ở `aisfu`, `ufyxi`, `kfxqd`.
- 08/12/2026: Bổ sung kiểm tra tỷ lệ pixel mực chữ ngoài tứ giác sau nới lề. Nếu quá T, bỏ nắn phối cảnh với trạng thái `ink_outside` và giữ hiệu chỉnh chiều đã áp dụng. Đo phần diện tích polygon còn trong khung ở các ngưỡng dưới 99%, 90%, 50%. Lưới train gồm T 2/5/10% và lề mỗi phía 0/2/4/6% kích thước giấy. Ưu tiên tỷ lệ nắn cao nhất khi số hộp còn dưới 90% không vượt 0,5%. Nếu không cấu hình nào đạt, chọn ít hộp còn dưới 50% nhất và báo leader. Cố định cấu hình cho val/test. Chờ số đo Colab.
- 08/12/2026: Drive mount qua VS Code trả ID nội bộ dạng `local-...`, nên workbook bỏ link sinh từ `xattr`. Nhúng JPEG cạnh dài 600 px, chất lượng 80 và giữ đường dẫn văn bản. Lượt mới lưu trong `revisions/` cùng báo cáo và hai ảnh ghép. **CẦN XÁC NHẬN – G4** và chờ xem ảnh. Giữ bản trong `data/` đến khi được duyệt G3.
- 08/12/2026: Hoàn tất 2.1–2.3 cục bộ khi chờ G4. Bộ chấm xuất ba bảng chính cùng `*_supplemental.csv` cho CER bỏ dấu và khớp mềm SELLER/ADDRESS. Khi mẫu số bằng 0, CER, Exact Match và Receipt Accuracy để trống. Precision, Recall và F1 dùng 0 khi mẫu số bằng 0 để macro F1 vẫn trung bình đủ bốn trường. Kiểm thử bộ chấm và ghép hộp bằng dữ liệu tạo trong thư mục tạm. Đã kiểm tra cách đọc mAP bằng kết quả Ultralytics giả lập. Chưa chạy mAP trên dữ liệu thật.
- 08/12/2026: Leader duyệt G4, cấu hình T=5%, m=6% và xác nhận bộ chấm đúng mục 8. Workbook đã gửi H1, hạn 10/12/2026. Leader cho phép G3 chỉ với `data/images_pre/`, `data/transforms/`, `data/splits/`, `data/gt/` và `sheets/` từ `revisions/g4_20261208T125634046377Z`. Bản duyệt dùng lại các split gốc nên đối chiếu từng danh sách với thứ tự GT trước khi chép. Nhãn là `gt_v0` cho đến khi H1 kiểm tra. Chứng nhận số tệp và SHA-256 nằm trong `logs/` sau khi chép thành công.
- 08/12/2026: Kết quả mỗi lần chấm ghi dưới `results/runs/{method}_{split}_{thời_gian}/`. Dành kết quả tổng hợp cuối ở gốc `results/` cho bước 6.3. Đã chuẩn bị luật A dùng nguyên dòng và ghép bù nghiêng bằng quad RapidOCR. Chờ YOLO huấn luyện xong rồi mới chạy val A. **CẦN XÁC NHẬN – G2** cho ô YOLO đầy đủ sau phép thử 20 ảnh. YAML cục bộ trỏ vào `/content/yolo_local`, còn checkpoint và báo cáo ghi lên Drive.
- 09/12/2026: Người làm chính đã bấm G2 và đang huấn luyện YOLO đầy đủ. Không thao tác trên runtime đang chạy. Bước 4.3 đã có mã suy luận B, lấy lề mặc định 3 px và gọi VietOCR một batch vùng mỗi ảnh. Chờ `best.pt` để đo val theo mục 8.5.
- 09/12/2026: Đã viết 5.1–5.2 để tạo đích có thẻ theo đúng thứ tự bốn trường, đo `<unk>` chỉ trên train và lưu thống kê trước/sau vào `logs/donut_tokenizer_train.json`. Tái sử dụng revision safetensors đã kiểm tra ở 0.4. Bước 5.3 có chế độ 20 ảnh × 1 epoch, sao chép ảnh train/val sang `/content`, ghi checkpoint và log mỗi epoch, chấm val mỗi 2 epoch và ở epoch cuối. Xếp checkpoint theo macro F1 rồi CER khi hòa. Các checkpoint từng epoch được giữ để tiếp tục huấn luyện. **CẦN XÁC NHẬN – G2** sau lượt chạy thử Donut. Không chạy Colab hoặc tập test trong lượt này.
- 09/12/2026: Thử cục bộ với tokenizer gốc trên một chuỗi tiếng Việt minh họa. Thêm cả từ chứa `<unk>` giúp giảm từ 5 xuống 0 và giữ khoảng trắng khi giải mã mẫu. Số liệu chính thức vẫn lấy từ toàn bộ train trên Colab. Log huấn luyện có `checkpoint_bytes` để theo dõi dung lượng Drive.
- 09/12/2026: Leader xác nhận YOLOv8s đã huấn luyện xong, dừng sớm khoảng 53 epoch với `imgsz=960`, không OOM. Checkpoint ở `models/yolo/best.pt`. Theo hình `results.png` và ma trận nhầm lẫn, mAP50 val khoảng 0,87–0,88 và mAP50–95 khoảng 0,60. Khoảng 36% trường hợp phát hiện thừa trên nền bị gán `TOTAL_COST`, gồm các dòng như “Tiền khách trả” và “Tiền mặt”.
- 09/12/2026: `03_B_val.ipynb` đo IoU, P/R và AP theo lớp. Quét 12 cấu hình ngưỡng chung từ hộp YOLO ở conf 0,10 với một batch VietOCR cho mỗi lề mỗi ảnh. So ngưỡng theo lớp nếu lỗi `TOTAL_COST` chỉ do thừa dòng dẫn đầu ở baseline. `02_A_val.ipynb` dùng Colab CPU riêng để cache train/val, chấm val và in 5 ví dụ sai mỗi trường. Cả hai notebook dừng ở **CẦN XÁC NHẬN – G8**. `04_C_prepare.ipynb` đo tokenizer trên toàn train, chạy thử 20 ảnh × 1 epoch, in ước tính thời gian train một epoch đầy đủ rồi dừng ở **CẦN XÁC NHẬN – G2**. Chưa chạy các notebook trong lượt này.
- 09/12/2026: Leader chưa duyệt G8. B có 82 lỗi `TOTAL_COST` thuộc `sai_khac` và 6 lỗi chỉ do thừa dòng. Làm E2 bằng cùng ảnh `images_pre`, lề 3 px, chuyển BGR→RGB và ghép (a) cho hộp YOLO lẫn hộp GT. Giữ conf 0,25. A vòng 1/4 chỉ dùng train để lập danh sách ưu tiên và loại trừ, dùng lại cache val để chấm và đối chiếu với dự đoán ban đầu. GT chỉ gán bốn lớp nên các dòng âm không có nhãn, như “tiền khách trả”, được thống kê bổ sung từ cache OCR train ở ngoài hộp `TOTAL_COST`. Chờ hai báo cáo mới tại G8.
- 09/12/2026: EM rất nhạy với khoảng trắng ngay cạnh dấu câu, ví dụ `Ngày bán:15/...` và `Ngày bán: 15/...`. Giữ R1 và định nghĩa các chỉ số ở mục 8. Ưu tiên CER khi diễn giải khoảng cách văn bản. Tiếp tục báo cáo EM theo tiêu chuẩn hiện hành.
- 09/12/2026: Sau lỗi `header too large` ở `04_C_prepare.ipynb`, chuyển Donut-base sang tệp thật tại `models/donut_base` bằng `snapshot_download(local_dir=...)` với revision safetensors đã chốt. So kích thước với metadata Hub, kiểm tra bằng `safe_open` và cho phép tối đa hai lần tải lại khi tệp lỗi. Các notebook đều in đuôi stdout và stderr trước khi báo lỗi. Chờ `Run All` lại bước 5.1–5.3 trên Colab và dừng ở G2.
- 09/12/2026: Smoke Donut đạt G2 ở 1280×960, ước tính 6,6 phút/epoch train và 2,43 GB/checkpoint. Bản đầy đủ giữ `models/donut/<run>/last/` với trạng thái optimizer, scheduler, scaler và epoch, cập nhật bằng thư mục tạm cùng Drive. `models/donut/best/` giữ tệp suy luận và JSON cấu hình, ưu tiên macro F1 val rồi CER khi hòa. Chấm greedy trên val mỗi 2 epoch và dừng sau 3 lượt val liên tiếp không tăng macro F1 hoặc tối đa 30 epoch. Nhật ký từng epoch nằm tại `logs/donut_train_<run>.jsonl`. `--resume` tự tìm `last/` của lượt đầy đủ gần nhất.
- 09/12/2026: Notebook kiểm kê thư mục Donut `smoke_*` và các tệp YOLO `epochN.pt` cũ theo dung lượng. Dừng Donut trước huấn luyện khi Drive còn dưới 6 GB. Leader ghi nhận 52 tệp YOLO cũ khoảng 112 MB/tệp. Đã đặt `save_period=-1` để YOLO chỉ giữ `best.pt` và `last.pt` trong lượt huấn luyện. Cần G3 trước khi xóa các tệp cũ khỏi Drive.
- 09/12/2026: Sau epoch 2, Donut lưu `last/` nhưng lỗi khi đọc `state.json` trong `best/` rỗng do bước 0.3 tạo. Đã bỏ việc tạo trước `best/`, chấp nhận thư mục thiếu metadata hợp lệ và khôi phục bản tốt hơn khi tiếp tục nếu trọng số trong `last/` đúng epoch đạt điểm đó. Suy luận greedy đặt rõ `max_length=None`, giữ giới hạn `max_new_tokens`. Nhật ký cảnh báo khi Drive giảm hơn 2 GB so với epoch trước, kể cả khi tiếp tục từ log cũ. Tệp trong Thùng rác vẫn tính vào dung lượng Google Drive. Chỉ kiểm thử cục bộ, không chạy lại quá trình huấn luyện đang chạy trên Colab.
- 09/12/2026: Leader báo Donut treo sau log epoch 4 khi ghi epoch 5, với dung lượng Drive còn 8,71 → 8,08 → 5,65 GB. Thay chính sách lưu: cập nhật từng tệp trọng số, processor và `state.json` ngay trong `last/` và `best/`. Trạng thái optimizer, scheduler và scaler chỉ lưu dưới `/content/.nhom5-donut-state/`. Khi mất ổ cục bộ, tiếp tục từ trọng số và số epoch trên Drive, khởi tạo lại trạng thái huấn luyện và ghi cảnh báo. Chốt dung lượng 3 GB trước mỗi lần ghi và tiến trình ghi riêng có giới hạn 10 phút. Nếu gián đoạn giữa lúc ghi, dấu `.checkpoint-writing` chặn đọc bản dở. Tệp `training.pt` từ phiên bản cũ vẫn chờ G3 nếu cần xóa.
- 09/12/2026: Trước khi tiếp tục Donut, dùng `--check-resume` hoặc bật `CHECK_RESUME_ONLY` để in epoch và macro F1 val của `last/`, `best/` và kiểm tra trọng số `last/` bằng `safe_open`. Sau khi dọn Thùng rác, bật `RUN_FULL` và `RESUME_LATEST`. Agent không chạy lại huấn luyện.
- 09/12/2026: Đã đối chiếu metadata thực trên Drive của `last/` và `best/`. Cả hai ở epoch 4, macro F1 val 0,2955 và CER 0,3872. Bản sao tạm của trọng số `last/` có 810.086.552 byte, mở được bằng `safe_open` với 483 tensor. Chưa tiếp tục huấn luyện.
- 10/12/2026: Leader báo Donut dừng sớm ở epoch 18. Chọn checkpoint epoch 12 tại `models/donut/best/` theo mục 5.4, macro F1 val 0,3353 và CER 0,2780. Epoch 10 đạt CER thấp nhất 0,2299. Giữ tiêu chí macro F1. Optimizer khởi tạo lại ở epoch 5 khi tiếp tục giữa hai phiên Colab.
- 10/12/2026: `04_C_val.ipynb` chuẩn bị G8. Dự đoán chính thức C và chuỗi sinh thô được ghi riêng. Bảng so sánh chấm tất cả phương pháp trên cùng `gt_val.jsonl`. Báo cáo đếm parse_fail, lưu tối đa 5 ví dụ sai mỗi trường và phân loại lỗi ADDRESS/TOTAL_COST. Các ca nghi ảo giác được đánh dấu để đối chiếu trực tiếp trên ảnh vì OCR có thể bỏ sót. Chưa chạy notebook G8 hay tập test.
- 10/12/2026: Đối chiếu chỉ đọc trên Drive. Giá trị trong `preds/A_val.jsonl` khác A vòng 2 ở 114/116 ảnh, còn `preds/B_val.jsonl` khác B cấu hình 3 px ngang, 2 px dọc, conf 0,40 ở 96/116 ảnh. Chờ G3 để sao lưu và công bố lại hai tệp trước khi lập bảng A/B/C. Notebook G8 vẫn có thể chấm và phân tích C riêng.
- 10/12/2026: Leader duyệt G3 công bố A/B val qua `04_C_val.ipynb` với `CONFIRM_G3_AB=True`. Đã thấy biên bản A/B và dự đoán C chính thức trên Drive. Giữ nguyên cấu hình đã khóa của A, B và C.
- 10/12/2026: Leader chốt `gt_v1` bằng v0 cộng đúng các sửa đổi được người duyệt chọn. Thay toàn bộ giá trị văn bản của trường theo từng ký tự trên hóa đơn, giữ nguyên bbox/polygon và train. ANH_HONG là thông tin phụ, giữ tất cả ảnh. Các suy đoán từ ghi chú H1 chỉ là đề xuất. Xuất `gt_val_v1.jsonl`, `gt_test_v1.jsonl` và changelog riêng, giữ v0. Chỉ cập nhật `logs/gt_version.json` sau G3. Chấm lại A/B/C val trên hai bản nhãn từ dự đoán đã có. Bước 6.2 sau G5 dùng tệp `gt_test_v1.jsonl`. Chưa chạy mô hình trên test.
- 10/12/2026: Đã xuất `sheets/gt_v1_de_xuat.xlsx` trên Drive từ bảng H1 trong bản g4 đã duyệt. Có 62 đề xuất, 2 ca test cần làm rõ (`rqund`, `wdhcw`), 22 ca ANH_HONG và 86 ảnh nhúng cạnh dài 600 px. Bảng H1 hiện ghi OK cho `kbzqa` và `lmarv`, không còn dòng trống mã loi_nhan. Đã lưu `data/gt/dieu_kien_test.csv` với đủ 115 ảnh. E3 gồm RO 56, MO_NGHIENG 29, LOA_BONG 16 và PHAI_MUC+NHAU_GAP 14. Dùng `07_gt_v1.ipynb` trên Colab CPU. Chờ G4 trước khi áp dụng và G3 trước khi cập nhật phiên bản.
- 10/12/2026: G8-C chưa duyệt. Kiểm tra processor của epoch 12 trên bản sao train/val bằng Transformers 5.20.2. Train khớp 4/924 (0,43%), CER vòng 0,0373, mất 4.107 khoảng trắng. Val khớp 0/116, CER vòng 0,0397, mất 528 khoảng trắng. Có 164 chuỗi train và 23 chuỗi val mà bỏ một khoảng trắng vẫn thu đúng cùng token ID. Đây là trường hợp (i), lỗi mất thông tin ngay ở mã hóa. Báo cáo `logs/C_tokenizer_check_20261210T075528458932Z.md` có ví dụ và dãy token. CER/EM phụ khi bỏ khoảng trắng lần lượt A 0,4814/0,2668, B 0,2881/0,3596, C 0,2422/0,5406. Giữ chỉ số chính theo mục 8.
- 10/12/2026: Hai ứng viên tokenizer v2 đạt 924/924 trên train và 0% `<unk>`. Metaspace không chèn dấu đầu có max_length 191 tính cả EOS, so với 255 của từ vựng dấu cách tường minh. Chọn Metaspace chỉ theo train. Giữ các ID cũ, bổ sung ký tự thiếu trong từ vựng Unigram và nạp tokenizer bằng backend chung vì lớp XLMRoberta khôi phục quy tắc ngắt từ của nó khi nạp. Processor đã lưu rồi nạp lại đạt 924/924 train và 116/116 val, không có `<unk>`. `donut_prepare` chặn nếu train khớp dưới 99,5% hoặc `<unk>` trên 1%.
- 10/12/2026: `04_C_tokcheck.ipynb` tái lập chẩn đoán CPU và dừng G8. `04_C_v2_train.ipynb` chuẩn bị dữ liệu riêng, kiểm tra Drive còn ít nhất 6 GB rồi chạy thử 20 ảnh × 1 epoch, in chuỗi sinh thật và dừng G2. V2 dùng thư mục `models/donut_v2/`, giữ lịch chấm val, tiêu chí checkpoint và dừng sớm như trước. Chưa chạy thử trên GPU, huấn luyện dài hoặc dùng tập test. Giữ nguyên checkpoint và dự đoán chính thức của C cũ.
- 09/12/2026: G8 vòng duyệt 2. E2 val có CER VietOCR 0,1705 với hộp GT và 0,3063 với hộp YOLO. Leader xác nhận đúng hệ tọa độ, đúng chuyển BGR→RGB và lỗi chỉ do thứ tự xấp xỉ 0. Donut train giảm `<unk>` từ 8,31% xuống 0% sau khi thêm 240 token, `max_length=164`. Nhãn MC-OCR có từ lặp như `Tổng cộng cộng`, `MINIMART ANANAN`, `Phú Thị Thị`. Chờ H1 và bản `gt_v1`.
- 09/12/2026: A vòng 2/4 dùng từ điển SELLER có tần suất từ 3 trong GT train và RapidFuzz ratio từ 80 sau bỏ dấu. Chỉ dùng cache để chấm A và so vòng 0/1/2. B dùng hộp YOLO đã lưu từ E2 để quét 16 cấu hình lề ngang/dọc và confidence trên val. Xếp theo macro F1 rồi CER, lưu đề xuất và chưa gắn tag. Chạy A trên CPU và B trên GPU sau Donut smoke. Cả hai chờ G8.
- 09/12/2026: Leader duyệt G8 cho A và B. A khóa luật vòng 2 (macro F1 0,1672, CER 0,4896). RapidOCR Latin thường mất dấu và khoảng trắng nên dừng vòng 3–4 để tránh khớp quá mức với val. B khóa lề ngang 3 px, dọc 2 px, confidence 0,40 (macro F1 0,2277, CER 0,2951). Nới thêm lề ngang làm kết quả giảm. Leader quy lỗi cắt hụt cho hộp YOLO.
- 09/12/2026: `05_val_official.ipynb` dùng luật A vòng 2 và đầu ra lưu đệm của B đúng cấu hình, đối chiếu hai chỉ số G8 và chấm vào `results/runs/`. Nếu tệp chính thức đã có bản khác, chờ G3 để sao lưu và công bố. Độ trễ của hai lượt cache để trống. Chưa chạy trên Drive.
- 09/12/2026: `src.review_gt` đọc bảng H1, đếm theo mã lỗi và chỉ áp dụng sửa giá trị đầy đủ trong `ghi_chu` cho dòng có `loi_nhan` khác OK. Ghi mỗi trường trên một dòng, ví dụ `SELLER: Cửa hàng ABC`, và dùng `null` để xóa giá trị trường. Với ANH_HONG, ghi `GIU_NGUYEN` nếu đã xác minh cần giữ nhãn. Sửa nhãn văn bản, giữ hình học hộp. Chờ bảng H1 rồi tạo ứng viên trong `revisions/`, chấm lại A/B val và dừng ở G3. Chỉ sau khi leader duyệt, dùng `python -m src.review_gt --promote <thư_mục_ứng_viên> --confirm-g3` để sao lưu GT cũ và đưa bản duyệt vào `data/gt/`.
- 09/12/2026: `06_test.ipynb` chờ cả tag `v1.0` và xác nhận G5. B và C dùng GPU T4, A dùng ONNX Runtime CPU. Ba phương pháp ưu tiên cùng 10 ảnh val đầu để làm nóng, có thể lấy ảnh val tiếp theo khi gặp ảnh lỗi. Lượt đo xử lý từng ảnh test một lần. Phép tính mAP của bộ chấm chạy riêng qua Ultralytics. Biên bản khóa và `src_v1.0.zip` lưu ở `logs/` khi thực hiện 6.1. Chưa gắn tag vì còn chờ C và `gt_v1`.
- 09/12/2026: 7.1 dùng ngày trước tháng, kiểm tra ngày hợp lệ và giữ nguyên chuỗi thô khi xuất. `36,490.00` thành 36.490 VND. `6.500.00` trả `null` với cờ `amount_uncertain` vì dùng cùng dấu cho hai vai trò.
- 08/12/2026: Thêm chế độ tự chạy ở mục 0, điều 11. Chế độ áp dụng khi người làm chính nói "Tiếp tục theo AGENTS.md" và có tám cổng xác nhận G1–G8.
- …

- 11/12/2026: Leader xác nhận gt_v1 đã chốt qua G3 với 68 trường sửa tại `logs/gt_version.json`. Giá trị `-11.000đ` của `yjpdv` đúng vì có dòng trả hàng. Nhãn test khóa từ 11/12.
- 11/12/2026: Leader duyệt nhánh (i) ở G8 tokenizer và G2 Donut v2 với `metaspace_never`. Chọn epoch theo macro F1 trên val gt_v0 như A/B, hòa thì xét CER. Báo cáo cuối chấm cả v0 và v1. Lượt `train_20261211T011644651847Z` có best hiện tại epoch 8, macro F1 0,5221, CER 0,2236, khoảng 8 phút/epoch theo leader. Giữ checkpoint và lượt val của C cũ epoch 12 làm bằng chứng.
- 11/12/2026: `04_C_v2_val.ipynb` kiểm tra run, epoch và tokenizer trước suy luận val. Lưu chuỗi sinh, biên bản `logs/C_v2_val_g8.json`, bảng A/B/C/C cũ trên v0 và v1, cùng phân tích lỗi. Mặc định dừng ở G8 và G3. Chỉ thay dự đoán C sau khi bật `CONFIRM_G3_C`, có sao lưu. Bước 6 đã chuẩn bị khóa Donut v2 và lấy đường dẫn gt_test_v1 từ biên bản nhãn. Chưa gắn tag hay chạy test.

- 11/12/2026: Leader duyệt G8-C v2 tại `models/donut_v2/best`, tokenizer `metaspace_never`, lượt `train_20261211T011644651847Z` epoch 8, dừng sớm epoch 14. Val gt_v0 macro F1 0,5221 và CER 0,2236. Val gt_v1 macro F1 0,5408 và CER 0,1836. Có 0 parse_fail, 0 hit_token_limit, 5/116 chuỗi dính từ trên v0 do lỗi đọc theo đối chiếu của leader. Khoảng 8 phút/epoch trên T4. Giữ C cũ làm bằng chứng lỗi tokenizer. Leader duyệt G3 công bố C v2, người làm chính chạy với `CONFIRM_G3_C=True`. Nhãn gt_v1 chốt 08:13 ngày 11/12 với 68 trường sửa qua H1 và đối chiếu ảnh của leader.
- 11/12/2026: Leader duyệt G5 bước 6.1. Khóa luật A vòng 2, B lề 3 px ngang và 2 px dọc, conf 0,40 với `best.pt`, C Donut v2 epoch 8, nhãn theo đường dẫn `gt_test_v1.jsonl` trong biên bản. Đo từng ảnh, làm nóng 10 ảnh val mỗi phương pháp và đồng bộ CUDA trước/sau khi đo. Chưa chạy `06_test.ipynb`.
- 11/12/2026: Người làm chính hoàn thành 6.2–6.3 lúc 13:05–13:18 trên 115 ảnh test gt_v1. Mỗi phương pháp có 0 ảnh lỗi thực thi. Giữ tag và cấu hình `v1.0`. Từ bước 7 chỉ sử dụng dự đoán và tệp đã lưu. Không chạy lại mô hình trên test.
- 11/12/2026: `08_export.ipynb` (CPU) tái lập xuất JSON/CSV UTF-8 BOM và bảng `results/chuan_hoa.csv`. Chuẩn hóa nghiệp vụ xử lý số tiền trả hàng âm như `-11.000đ`. Tỷ lệ đúng ngày, giờ và số tiền dùng số ảnh có GT chuẩn hóa được làm mẫu số và ghi riêng theo R2.
- 11/12/2026: `09_phan_tich_test.ipynb` (CPU) tổng hợp E3, lỗi TOTAL_COST và các bảng báo cáo từ tệp đã lưu. Nhóm E3 PHAI_MUC+NHAU_GAP có 14 ảnh và chỉ mang tính tham khảo. Phân loại nghi ảo giác cần người duyệt đối chiếu ảnh. E2 thiếu kết quả VietOCR hộp GT test đã lưu. Khi có tệp này, đối chiếu với dự đoán B đã lưu ở cấu hình khóa. **CẦN XÁC NHẬN – G4** để giao workbook phân tích lỗi cho H1.
- 11/12/2026: Workbook H1 có 923 trường sai trên 115 ảnh (A 372, B 341, C 210). TOTAL_COST của C có CER test 0,3205, val v0 0,2087, val v1 0,1374. B đạt CER test 0,2360 ở trường này. Năm ảnh có số phép sửa lớn nhất chiếm 402/823 phép sửa của C. Các bảng chi tiết được xuất vào `results/`.
- 11/12/2026: Leader cho phép E2 đọc riêng hộp GT test bằng VietOCR. `10_e2_test.ipynb` dùng GPU T4, đối chiếu trọng số và cấu hình VietOCR với SHA-256 đã khóa, dùng lề ngang 3 px và dọc 2 px, chuyển BGR sang RGB, ghép dòng theo trục ngang (a). Chấm CER theo trường trên gt_v1 và so với B từ `preds/B_test.jsonl` đã lưu. Notebook tạo `cache/vietocr_gtcrops_test.jsonl`, `results/e2_test.csv` và cập nhật mục E2 trong báo cáo sau khi sao lưu. Chưa chạy lượt VietOCR trên Colab trong phiên chuẩn bị này.
- 11/12/2026: Đối chiếu dự đoán C đã lưu, Donut giải mã tham lam (greedy) lặp “tiền hàng” ở `bxoir` và `wbfza`, lặp “cộng” và “T.Quảng” ở `vwnco`. Năm ảnh chiếm 402/823 phép sửa TOTAL_COST. Nhãn test có thể lặp cụm từ (ví dụ “Cộng tiền hàng tiền hàng” ở `bxoir`) và giữ nguyên vì đã khóa. Thử `no_repeat_ngram_size`, `repetition_penalty` và làm sạch nhãn lặp từ trên train là hướng phát triển sau v1.0. Bổ sung bảng đúng giá trị nghiệp vụ ngày, giờ và tiền vào báo cáo dưới dạng chỉ số phụ theo R2.
- 11/12/2026: Xác nhận E2 test đã lưu đủ 115 ảnh. CER chung VietOCR hộp GT là 0,2059, hộp YOLO là 0,2389. Riêng TOTAL_COST lần lượt là 0,3314 và 0,2360. Dùng cache từng ảnh của E2 để phân loại lỗi B.
- 11/12/2026: Bước 8.3 dùng bằng chứng từ tệp đã lưu, với 9 mã lỗi mục 10.1. Drive chưa có cache RapidOCR toàn ảnh test. Các dòng OCR đã gán trong dự đoán A chỉ xác nhận nội dung hiện diện, các ca thiếu bằng chứng được hạ độ tin cậy. Workbook `sheets/phan_tich_loi_tu_dong.xlsx` có 923 dòng ở `tat_ca`, 562 dòng ở `can_duyet` (A 264, B 121, C 177), gồm 472 dòng THAP và 90 mẫu CAO chọn 20% theo phương pháp, seed 42. Giữ bản gốc cho đến khi có G3. **CẦN XÁC NHẬN – G4** để gửi H1. Sau khi H1 duyệt, bật `TONG_HOP` trong `11_phan_loai_loi.ipynb` để xuất tần suất lỗi, tỷ lệ đồng ý, Cohen’s kappa và ví dụ minh họa.
- 11/12/2026: Đối chiếu changelog đã chốt (68 dòng val + test) với hai tệp GT theo checksum. Cả hai nguồn cho 28 cặp test đổi chữ, gồm SELLER 5, ADDRESS 3, TIMESTAMP 4 và TOTAL_COST 16. Hộp v0 giữ nguyên nên loại cùng 28 cặp ở cả hai cột E2. Trên 432 cặp còn lại, CER chung hộp GT/YOLO là 0,1448/0,2274 và TOTAL_COST là 0,1315/0,2390. Bảng cũ lưu tại `results/e2_test_unfiltered.csv` và phụ lục báo cáo. Luật cắt chữ của B không dùng E2 ở các cặp đã loại và gắn THAP để H1 duyệt.
- 11/12/2026: RapidOCR toàn ảnh test dùng PP-OCRv5 Latin mobile, ONNX Runtime CPU, phiên bản gói và SHA-256 hai trọng số khớp biên bản v1.0. Đã ghi cache dòng `cache/ppocr_test.jsonl` cho 115 ảnh, 0 lỗi. Lượt này chỉ nhằm chẩn đoán, không chạy luật gán A, không cập nhật dự đoán hay độ trễ chính thức. `sheets/phan_tich_loi_tu_dong_v2.xlsx` giữ đủ 923 lỗi và có 500 dòng cần duyệt theo thứ tự C 179, B 131, A 190. Các workbook trước được giữ nguyên. `12_e2_va_loi_v2.ipynb` tái lập trên Colab CPU và dừng G4.
- 12/12/2026: H1 đã điền 500/500 dòng trong workbook v2. Hậu kiểm có 34 dòng duy nhất (A 9, B 12, C 13). Có 18 vi phạm mã (A 4 và B 6 ca DONUT_SINH_SAI, C 8 ca CAT_MAT_CHU), 19 ca nghi nhãn sai có mã khác KHAC và một ca kiểu dấu cần xem. Một dòng có thể có nhiều lý do. Mẫu kiểm gốc 73/107 khớp máy, Cohen’s kappa 0,5121. Giữ nguyên số này khi tổng hợp mã hậu kiểm.
- 12/12/2026: Thống nhất kiểu đặt dấu thanh oa, oe, uy cuối âm tiết để tính chỉ số phụ. Có 1/923 lỗi chỉ khác kiểu dấu (C, ADDRESS). CER/EM/macro F1 sau quy đổi là A 0,4620/0,1678/0,1679, B 0,2383/0,2345/0,2356, C 0,2107/0,5310/0,5506. Giữ chỉ số chính và dự đoán v1.0. Đã xuất `results/kieu_dau.csv`, bổ sung báo cáo và tạo `sheets/phan_tich_loi_hau_kiem.xlsx`. Dừng G4, sau khi duyệt bật `TONG_HOP` trong `13_hau_kiem_loi.ipynb` trên CPU để ghi tần suất cuối theo mã mới.
- 12/12/2026: Hoàn tất GĐ8 sau khi hậu kiểm đủ 34/34 dòng. Chốt `results/tan_suat_loi.csv` theo mã hậu kiểm. Độ đồng ý vẫn tính trên mẫu kiểm gốc, với 73/107 mã khớp và Cohen’s kappa 0,5121.

- 20/12/2026: Báo cáo buổi 1. Thầy hỏi: (1) bộ chấm kiểm chứng đúng/sai ký tự thế nào; (2) vì sao macro F1 Donut 0,548 còn thấp; (3) gán mã vùng / form mẫu để đọc đúng trường trên hóa đơn mới; (4) chỉ rõ đã tinh chỉnh gì ở C. Nhóm làm Giai đoạn 10 cho buổi 2, không đổi kiến trúc Hình 1.
- 20/12/2026: 10.1 đã chạy E0 đạt 12/12. Đọc lại 345 dự đoán v1.0, khớp macro F1 và CER mục 13.3. Đã tạo 5 ví dụ và bảng kiểm chéo trên máy trong data/report10 (10 cặp mỗi phương pháp, seed 42). Lỗi một ký tự tiền là dấu phân cách. Chờ G4 gửi bảng cho nhóm.
- 20/12/2026: E4 bản ZIP cục bộ có 30 dòng, các cột file_name, receipt_id, condition, seller, address, timestamp (ngày Excel), total_cost (số nguyên), status. Có 26 ok, 2 unreadable_seller và 2 unreadable_address. Tiền xử lý cục bộ theo chính sách 90°, T=5%, m=6% cho 7 ảnh nắn, 4 ảnh xoay. Chưa có điểm E4 hoặc lưới val T4. Chưa khóa v1.1, chưa chạy test mới.

- 21/12/2026: Lưới Donut v1.1 (24 cấu hình, val): không cải thiện; cấu hình tốt nhất trùng v1.0 (macro F1 0,5408). Cắt theo YOLO giảm F1 (0,46) do Donut được huấn luyện trên ảnh đầy đủ và TOTAL bị cắt/khác phân phối; repetition_penalty 1,2 với greedy giảm F1 (0,444). Kết luận: đổi cách giải mã không đủ, phải huấn luyện lại (v2.1). Không khóa v1.1. E4 (30 ảnh hóa đơn mới): cả A/B/C kém; % đúng ngày A/B/C 33/0/0, % đúng tiền 16,7/6,7/6,7; trên ảnh rõ (ro) A đúng ngày 4/6, C 0/6 → mô hình học từ MC-OCR không tổng quát sang bố cục hóa đơn mới. Kiểm chéo bộ chấm 30 trường: người–bộ chấm đồng ý 25/30; 5 ca lệch đều do nhãn sai; 14/30 trường nhóm đánh dấu nhãn sai (5 sai chữ, 6 dấu câu/khoảng trắng, 2 thứ tự ghép dòng, 1 thiếu chữ).
- 21/12/2026: 10.2 đã đọc 90 dự đoán E4 và 924 nhãn train. C sinh năm 2020 ở 3/30 ảnh (cùng hd5), trùng nguyên SELLER train sau clean ở 0/30. CSV có đủ 30 ảnh, Markdown bỏ hd3. ZIP đúng tại data/anh_moi_nho.zip (318/318/86 ảnh). Tiền xử lý cục bộ 722/722, 254 nắn, 12 xoay. Riêng dHash kiểm kê ≤2 có 39 cặp thuộc 10 nhóm, tạm giữ 700. Chưa có kết quả lọc bằng A và đối chiếu MC-OCR hay số ảnh phân công thật.
- 21/12/2026: Dùng nhóm liên thông, giữ ảnh có phương sai Laplacian cao nhất. CER khi so hai tên dự đoán lấy độ dài lớn hơn làm mẫu số để đối xứng, không đổi bộ chấm mục 8. Không ghép tên trống. Lọc với MC-OCR dùng dHash tính lại trên cả hai phía đã tiền xử lý hoặc ngày và tiền đều có và trùng. Chỉ dùng nhãn train cho 20 ví dụ hướng dẫn. G4 sau khi xuất sheets/gan_nhan_moi.xlsx.

- 21/12/2026: 10.2a thay luật lọc 10.2. Nội bộ chỉ nối khi cùng MD5, dHash cách 0 hoặc cùng ngày, tiền và CER tên ≤0,3. Khoảng cách 1–2 đơn thuần chỉ đánh dấu để kiểm tra. Với MC-OCR, loại khi cùng ngày và (dHash cách ≤6 hoặc cùng tiền và CER tên so với GT ≤0,5). Ghi tối đa ba mã gần nhất mỗi ảnh. Giữ một người mỗi cụm, 75 ảnh đầu mỗi người thuộc đợt 1.
- 21/12/2026: Thử cục bộ chỉ bằng mã băm trên 722 ảnh. Bốn cặp dHash cách 0 đều khác MD5 và khác byte, theo quy tắc vẫn loại 3 ảnh, còn 719. Có 35 cặp cách 1–2 trước gộp, còn 23 cặp đại diện liên quan 28 ảnh cần kiểm tra. Hai ảnh Hako Food đều giữ. Chờ notebook 16 để có số cuối sau A và đối chiếu MC-OCR.

- 21/12/2026: 10.2b thay luật 10.2a sau khi xác nhận ba ảnh AEON và Circle K khác hóa đơn dù dHash cách 0. Chỉ loại khi MD5 trùng (nội bộ dùng kiểm kê, đối chiếu MC-OCR dùng tệp đã tiền xử lý hai phía) hoặc cùng ngày, cùng tiền và CER tên ≤0,3 nội bộ / ≤0,5 so với GT. dHash từ 0 đến 2 nội bộ hoặc 0 đến 6 với MC-OCR chỉ gợi ý kiểm tra nếu thiếu căn cứ loại. Kiểm kê 722 ảnh có 722 MD5 khác nhau, loại 0, giữ 722, nghi trùng 32 ảnh thuộc 39 cặp (14/9/9 theo anh_test_1, anh_test_2, Tien_suu_tam). Chưa xét OCR hoặc chạy đối chiếu MC-OCR. test_moi.py đạt 13/13.

- 21/12/2026: Nhóm gán nhãn đợt 1 xong 300/300 (186 OK, 54 CO_THONG_TIN_CA_NHAN, 51 KHONG_DOC_DUOC, 9 TRUNG). Claude kiểm tra ngẫu nhiên 5 ảnh OK: nhãn khớp ảnh. KHONG_DOC_DUOC tập trung ở anh_test (ảnh bị che sọc dọc).
- 21/12/2026: 10.3 xem trước 240 dòng đủ điều kiện. G57 lưu kiểu ngày Excel, đọc theo định dạng tiếng Việt của ô. So tỷ số RapidFuzz trên 12 ký tự đầu đã làm sạch. Khối dHash ≤2 nối chuỗi lớn với cửa hàng khác được đưa vào train cùng toàn bộ cửa hàng nhỏ liên quan. Đếm tạm train/val/test_seen/test_unseen = 135/25/41/39, số cụm tương ứng 30/11/4/33. Không ghi tập chính thức hoặc chấm v1.0 trước 17h.
- 21/12/2026: Trên 135 ảnh train tạm, tokenizer v2 có 4/8.455 token chưa biết (0,0473%). Đã kiểm tra tăng cường và mã hóa thật trên 15 ảnh MC-OCR train + 5 ảnh mới chuỗi lớn. Chưa chạy cập nhật trọng số trên T4 vì không kết nối được Colab. Sau 17h chạy lại notebook 17 từ đầu với mốc 17:00 giờ Việt Nam. Lượt đầy đủ lưu riêng từng epoch và trạng thái tối ưu, cần dự trù khoảng 2,43 GB/epoch. Không ghi đè v1.0.

- 21/12/2026: Quy ước cho bước 10.3, đang chờ chốt và kiểm phiếu. Nhãn ảnh mới: AI đọc ảnh tạo nhãn sơ bộ; tập test mới được người kiểm 100% bằng mắt (gt_moi_v1).
- Mỗi ảnh giao người khác người gán. Không dùng AI khi kiểm. Notebook 17 lưu nhãn kiểm thử sơ bộ ở `data/gt/so_bo/`. Notebook 18 xác minh phiếu, tạo nhãn đã kiểm và báo tỷ lệ đúng của nhãn sơ bộ sau lần xem lại ban đầu, rồi mới chấm v1.0. Huấn luyện chỉ dùng train và val, độc lập với phiếu.

- Xem trước trong bộ nhớ với phiếu đợt 1 có 80 ảnh kiểm thử, mỗi người nhận 20 ảnh, không ai kiểm ảnh mình đã gán. Số chính thức phụ thuộc phiếu chốt lúc 17h.

- 10.3a: Drive còn 1,62 GB theo người chạy. Notebook 17 ô 3 chỉ kiểm kê bằng `python -m src.don_drive --dry-run`. G3 chỉ dọn danh sách đã duyệt với `--xoa --xac-nhan <mã>`. Luôn giữ C v1.0, YOLO best.pt và không dọn v2.1 bằng công cụ này.
- Khi tiếp tục v2.1, xác minh checkpoint mới nhất trước khi xoay vòng. Giữ trọng số tốt nhất theo mean_macro_f1 trên hai tập val và trọng số mới nhất, chỉ giữ training.pt mới nhất. Lịch sử ở `results/donut_v21_states/` và CSV val. Cần trống 1,2 lần kích thước một checkpoint đầy đủ, mặc định 3 GB trước lần lưu đầu. Chưa dọn Drive hoặc chạy lại huấn luyện.

- 21/12/2026: Huấn luyện Donut v2.1 (tiếp tục từ C v1.0; MC-OCR train 924 + 134–135 ảnh mới ×3; augmentation; lr 2e-5; 8 epoch, mỗi epoch ~9 phút trên T4). Val theo epoch: macro F1 MC-OCR 0,547 → 0,566 (ep6), val mới 0,401 → 0,735 (ep6). Chọn epoch 6 theo trung bình hai val. Sự cố: Drive đầy vì checkpoint đã xóa vẫn nằm trong Thùng rác; xử lý bằng dọn thùng rác thủ công và chạy --resume.
- 21/12/2026: Người làm chính khóa `models/donut_v21/epoch_06_dc2e35907de14383982a10a0ddf22c66`, chiều dài 191, giải mã tham lam (greedy). Bản khóa trong repo ghi SHA-256 từ Drive và môi trường bắt buộc. Notebook 19 đối chiếu lại trước khi chạy. Không thay đổi v1.0.
- Đã kiểm chứng gt_moi_v1 đủ 320 trường (41 ảnh đã thấy, 39 chưa thấy). 00004583.jpg nằm trong 135 ảnh train lúc học, không có trong val hay test. Notebook 19 lưu bản lọc riêng ở data/moi/loc_104 (134/25/41/39), giữ hồ sơ gốc để xác minh. Ảnh đã ảnh hưởng quá trình học và không thể gỡ khỏi trọng số. Theo SELLER train mới, chỉ Long Châu có 1 ảnh, năm cửa hàng E4 khác không xuất hiện. Sau khi có biên bản hoàn tất 10.4, dọn checkpoint chỉ gọi Drive API trên mã tệp đã đối chiếu trước và sau khi chuyển vào Thùng rác.

#### 10.5a — Kết quả kiểm thử v2.1 ngày 21/12/2026

Ảnh 00004583.jpg lỡ nằm trong train v2.1, không huấn luyện lại. hd3 E4 (Long Châu) cùng chuỗi với một ảnh train nhưng khác hóa đơn (25/08/2026, 54.000 so với 29/11/2026, 507.250), không rò rỉ hóa đơn này. Theo nhóm, trong 240 ảnh mới chỉ có một cặp trùng ngày-giờ và tiền.

Nguồn kết quả từ `results/bang_tong_hop_buoi2.md`.
A, B, C dùng v1.0. C21 dùng Donut v2.1 vòng 6. F1 và CER chấm trước chuẩn hóa.

| Tập | Mô hình | Macro F1 | CER | Đúng ngày (%) | Đúng tiền (%) | Đúng cả phiếu | ms/ảnh |
|---|---|---:|---:|---:|---:|---:|---:|
| MC-OCR (115) | A | 0,1679 | 0,4621 | 64,1 | 68,2 | 0/101 | 3426 |
| MC-OCR (115) | B | 0,2356 | 0,2389 | 58,3 | 88,8 | 0/101 | 1658 |
| MC-OCR (115) | C | 0,5482 | 0,2115 | 84,5 | 85,0 | 9/101 | 986 |
| MC-OCR (115) | C21 | 0,5742 | 0,1718 | 87,4 | 88,8 | 8/101 | 908 |
| Đã thấy (41) | A | 0,0488 | 0,7851 | 97,4 | 73,2 | — | — |
| Đã thấy (41) | B | 0,0586 | 0,7515 | 13,2 | 41,5 | — | — |
| Đã thấy (41) | C | 0,1009 | 0,8288 | 10,5 | 34,1 | — | — |
| Đã thấy (41) | C21 | 0,9634 | 0,0043 | 100,0 | 97,6 | — | — |
| Chưa thấy (39) | A | 0,0816 | 0,6761 | 84,2 | 71,1 | — | — |
| Chưa thấy (39) | B | 0,0901 | 0,7290 | 44,7 | 23,7 | — | — |
| Chưa thấy (39) | C | 0,0457 | 0,7984 | 0,0 | 55,3 | — | — |
| Chưa thấy (39) | C21 | 0,2009 | 0,5230 | 55,3 | 65,8 | — | — |

A chạy CPU, B và hai bản Donut chạy T4. Ngày và tiền tính trên nhãn chuẩn hóa được.

**E4 · 6 hóa đơn × 5 điều kiện**

| Mô hình | CER cửa hàng | CER địa chỉ | Đúng ngày (%) | Đúng tiền (%) |
|---|---:|---:|---:|---:|
| A | 0,6490 | 0,9185 | 33,3 | 16,7 |
| B | 0,8587 | 0,7576 | 0,0 | 6,7 |
| C | 0,8565 | 0,9773 | 0,0 | 6,7 |
| C21 | 0,8720 | 0,8788 | 6,7 | 20,0 |

C21 đúng ngày / tiền (%) theo điều kiện E4

rõ 16,7/33,3 · nghiêng 16,7/33,3 · bóng 0,0/16,7 · lóa 0,0/0,0 · nhàu 0,0/16,7

E4 loại trường không đọc được. Chỉ Long Châu có tên trong train mới. V2.1 đã học cả một ảnh báo cáo két tiền, ảnh này không có trong val hoặc test.

Phân tích từ dự đoán đã lưu. C21 có 23 trường đúng ngày và 48 trường đúng tiền nhưng sai chuỗi. C có 5 ảnh lặp với 407 phép sửa ký tự, C21 không còn ảnh lặp theo ngưỡng bốn từ giống nhau liên tiếp. Khớp mềm của ngày và tiền là phân tích phụ, không đổi cách chấm mục 8.

- 10.5b: Đã xuất bảng cấu hình từ hai thẻ Git, khóa và nhật ký. Tổng thời gian chỉ tính train_seconds là 86,6 phút của C và 69,9 phút của C21. Notebook 20 ô 3 chỉ chạy C21 trên val MC-OCR và val mới, lưu từng ảnh.

- 10.5c: R0–R4 chỉ chọn bằng trung bình bốn tỷ lệ đúng trên hai tập val, mỗi tỷ lệ cùng trọng số. Nếu bằng điểm, ưu tiên luật đứng trước. Cờ chỉ đánh giá ngày và tiền cuối cùng. Ngày thiếu mà nguồn được luật xét có chuỗi không chuẩn hóa được thì báo thêm ngày không hợp lệ. Tỷ lệ ảnh lấy trên toàn tập. Độ chính xác và độ bao phủ lấy trên các trường chuẩn hóa được của nhãn, gộp cờ đếm mỗi cặp ảnh và trường một lần. Cột trống là mẫu số bằng không. Dừng sau 2c.

- 21/12/2026: Notebook 20 đã xuất đủ kết quả 10.5a–c trên Drive. Tính lại từ dự đoán val đã lưu khớp hai CSV. Điểm R0/R1/R2/R3/R4 lần lượt là 84,27 / 92,44 / 93,91 / 94,14 / 94,14%. Đề xuất R3 theo thứ tự khi hòa, chưa khóa. R3 đúng ngày và tiền MC-OCR 97/102 và 100/107, val mới 19/19 và 22/25. Cờ gộp báo 45/141 ảnh, trúng 11/33 trường được báo có nhãn chuẩn hóa được, phát hiện 11/15 trường sai. Riêng val mới bỏ sót cả 3 trường tiền sai. Chưa chạy luật trên test.

- 21/12/2026: Người làm chính xác nhận khóa v2.2 với R3 đã chọn trên val. Giữ nguyên bảy cờ và bốn chuỗi thô của C21. Notebook 21 kiểm tra mã băm đầu vào rồi chỉ chấm một lần bằng các dự đoán đã lưu. Ghi biên bản trước khi chấm và giữ bản kết quả trung gian để khôi phục khi ngắt lúc xuất tệp.

- 21/12/2026: Thẻ v2.2 tại af982b0. Đã chạy notebook 21 đúng một lượt trên 225 ảnh. Đối chiếu SHA-256 đủ 10 tệp với biên bản. Tỷ lệ đúng ngày/tiền MC-OCR 92,23/92,52%, đã thấy 100/97,56%, chưa thấy 86,84/73,68%, E4 30/30%. Cờ báo 86/225 ảnh, trúng 52/91 trường được báo và phát hiện 52/74 trường sai. Không thay đổi luật sau test.
- 10.5e: Notebook 14 và demo có lựa chọn C v2.1, v2.2 và so sánh chung. Ảnh có nhãn chỉ dùng kết quả đã lưu. Ảnh mới dùng R3 sau chuẩn hóa, vẫn hiển thị bốn chuỗi của C21. Mặc định tắt Gradio. Đã sửa kiểm thử luồng in của notebook.

- 10.5f: Notebook 22 gọi `src.drive_trash --dry-run`, chỉ đọc danh sách trong phạm vi dự án. Giữ C v1.0, vòng 6 v2.1 và YOLO best.pt. Vòng 8 còn chứa trạng thái để chạy tiếp. Chờ G3 trước mọi thao tác xóa.

- 21/12/2026: Đối chiếu JSON xuất v2.2 với C21 cho 225/225 ảnh, không khác bốn chuỗi thô. Notebook 14 chạy 4 ảnh có nhãn (20 kết quả từ tệp có sẵn) và 2 ảnh mẫu mới (10 kết quả), không lỗi. Không mở Gradio. Kiểm thử cục bộ qua 161/161.
- Kiểm kê chỉ đọc bằng notebook 22 trên Colab có 8 tệp vòng 7 trong Thùng rác (2.431.818.302 byte), 8 tệp vòng 8 còn trên Drive (2.431.818.301 byte), 4 tệp thử trong data/moi/thu_nghiem/e793bc96f59448d4 (43.689 byte). Chưa xóa gì. Nếu xóa vòng 8 sẽ mất training.pt mới nhất và không thể tiếp tục huấn luyện từ vòng đó.

- 22/12/2026 – 10.5d. Đã xuất `sheets/kiem_tra_nhan_e4.xlsx` trên Drive. Mỗi hóa đơn có cùng bốn nhãn ở cả năm điều kiện. Phiếu dùng sáu ảnh gốc `_ro`, có 24 ô kết luận và ghi chú đối chiếu hd2, hd4. Giữ nguyên `test_image.xlsx`. Chờ G4 kiểm bằng mắt trước khi lập nhãn E4 v2 và chấm lại A, B, C, C21, v2.2 từ kết quả đã lưu.

- 22/12/2026 – 10.5d đính chính sau G4. Bản E4 v2 đầu tiên được tạo từ phiếu chưa kiểm đúng (24/24 DUNG). Nhóm đã sửa phiếu thành 22 DUNG và 2 SAI ở SELLER của hd2 và hd4. Theo xác nhận của nhóm, đã ghi đè `data/e4/test_image_v2.xlsx` và ba bảng `results/e4_{tong,dieu_kien,chenh_lech}_v2labels.csv` trên Drive. Giữ nguyên nhãn gốc và trạng thái từng ảnh. Chấm lại 30 ảnh từ dự đoán đã lưu và giá trị nghiệp vụ v2.2, không suy luận hoặc chọn luật trên E4.
- Khớp mềm SELLER trên 28 ảnh đủ điều kiện thay đổi từ 17,86% xuống 10,71% với A và từ 17,86% lên 21,43% với B. C, C21 và v2.2 giữ mức 3,57%. CER của SELLER lần lượt là 0,6921 / 0,8341 / 0,8690 / 0,8755 / 0,8755. Các chỉ số địa chỉ, ngày và tiền không đổi ở cả năm điều kiện ảnh.

| Nhãn E4 gốc → v2 | Giữ nguyên (hóa đơn) | Sửa (hóa đơn) | Ảnh đổi nhãn |
|---|---:|---:|---:|
| SELLER | 4 | 2 | 10 |
| ADDRESS | 6 | 0 | 0 |
| TIMESTAMP | 6 | 0 | 0 |
| TOTAL_COST | 6 | 0 | 0 |

- 22/12/2026: Bắt đầu v2.3 (đợt 2 + độ phân giải cao hơn + augmentation mạnh hơn), tiếp tục từ v2.1 epoch 6. Đây là lần thứ ba dùng cùng các tập test (sau v2.1, v2.2); mọi lựa chọn trên val, báo cáo đủ mọi phiên bản.
- 10.6a: Đối chiếu SHA-256 bản phiếu cục bộ với logs/gt_moi.json đã khóa. Đợt 2 đủ 364 mã trong kiểm kê ZIP, 364 liên kết, Thành/Hậu/Trà/Ly mỗi người 91 ảnh trước loại trừ. Thử xuất trong bộ nhớ với C21 giả lập. Notebook 23a chạy C21 vòng 6 trên T4 và lưu từng ảnh. Chỉ dùng nhãn đã chốt để lọc, không suy luận trên val/test. So toàn bộ tên SELLER đã làm sạch bằng RapidFuzz ratio ≥ 85, dùng gợi ý C21 rồi A theo từng ô và dHash gốc như 10.3. Một ảnh có thể mang nhiều lý do, tổng loại chỉ đếm một lần. Chờ BAO CAO và G4 trước 10.6b. Mốc mặc định 12:30 giờ Việt Nam ngày 22/12/2026.

- 22/12/2026 – 10.6b: Người làm chính duyệt G4. Chốt bản Drive của phiếu đợt 2 lúc 12:30 giờ Việt Nam (đổi bằng `--cutoff`). Giữ loại lần 1, chỉ xét dòng OK hoặc CO_THONG_TIN_CA_NHAN. Lần 2 dùng nhãn người gán, làm sạch NFC, chữ thường và dấu câu rồi so toàn chuỗi bằng RapidFuzz ratio. Loại nếu SELLER hoặc ADDRESS ≥ 85 với test_unseen đã kiểm hoặc E4 v2. Giữ ngoại lệ hd3 Long Châu về tên và địa chỉ vì là cửa hàng đã thấy. Vẫn loại trùng ngày và tiền với mọi val/test MC-OCR, val/test mới, cả 6 hóa đơn E4. Ghi từng cặp khớp ở `data/moi/loai_tru_dot2_lan2.csv`, tổng theo ảnh duy nhất, đếm Long Châu theo SELLER sau lọc và xem 10 cặp dưới 85 còn trong train. Chỉ chẩn đoán, không dùng để chọn tham số.
- 10.6b: Kiểm tra cục bộ nhãn E4 v2 có 30 ảnh nhất quán theo từng hóa đơn. Thử riêng với hd3, cùng ngày và tiền bị loại, cùng cửa hàng khác một đồng được giữ. Notebook 23 dùng C21 vòng 6, loại 00004583 khỏi lần học tiếp, 924 ảnh MC-OCR và (134 + đợt 2) × 2. Thử 20 ảnh mỗi mức, nếu tràn bộ nhớ thử lại với lưu điểm kiểm tra gradient (gradient checkpointing). Chọn mức cao nhất ≤ 35 phút gồm hai val, không tính ghi tệp. Lưu 12 ảnh minh họa và biên bản lựa chọn trên Drive. Tối đa 5 vòng, xoay vòng riêng v2.3 và xóa vĩnh viễn đúng tệp cũ đã xác minh. Hướng dẫn dự phòng tại docs/kaggle_v23.md. Chưa chốt phiếu thật hoặc chạy T4 trong phiên viết mã. Chờ kết quả notebook 23 và G2 trước huấn luyện đầy đủ. Chưa khóa hoặc chạy test v2.3.

- 22/12/2026 – 10.6b: Đã tái hiện lỗi “Tệp trên Drive chưa đồng bộ” khi bản phiếu gắn vào Colab bị trễ. Tra mã theo đường dẫn duy nhất Nhom5_HoaDon/sheets/gan_nhan_dot2.xlsx qua Drive API. Giữ mốc 12:30 và ghi SHA-256 của nội dung phiên bản tải về vào logs/gt_dot2.json. Kiểm thử cục bộ bằng API giả lập, chưa chốt lại trên Colab. Giữ nguyên xác minh SHA-256 khi xóa checkpoint.

- 22/12/2026 – 10.6b: Ngưỡng lượt đầu v2.3 dùng kích thước bản lưu đầy đủ v2.1 vòng 7 đã kiểm kê (2.431.818.302 byte), nhân 1,2 làm tròn lên rồi cộng 1 GB dự phòng. Cần 3.918.181.963 byte (khoảng 3,92 GB). Giữ kiểm tra theo kích thước thực tế khi lưu và tiếp tục. Không xóa thêm dữ liệu.

- 22/12/2026 – 10.6b rà nhãn trước huấn luyện: Xác minh SHA-256 bản chốt 312 ảnh và CSV lần 2 trên Drive. Cả 8 cảnh báo TIMESTAMP và 5 TOTAL_COST đều là trường trống (1 ảnh trống cả hai). Không có trường khác rỗng thiếu chữ số, nên `data/moi/loai_tru_dot2_nhan_hong.csv` chỉ có tiêu đề. Trong 66 dòng trùng cả bốn gợi ý C21, giữ Phúc Long 29, Co.op 20, Hako 9, Circle K 0. Tạm loại 6 dòng thiếu SELLER và 2 cửa hàng khác mỗi nơi 1 dòng, ghi `data/moi/kiem_lai_dot2_c21.csv` để nhóm kiểm sau. Đã cập nhật `logs/gt_dot2.json` và xác minh mã băm cả ba tệp trên Drive.
- Giữ JSONL 312 ảnh và mã băm đầu vào cho lượt thử đang chạy. `src.review_dot2` kiểm tra lại danh sách khi chạy đầy đủ hoặc tiếp tục. Còn 304 ảnh đợt 2, trong đó 2 Long Châu. Tổng 924 + 134 + 304 = 1.362 ảnh riêng biệt, 1.800 lượt mỗi vòng khi lấy mẫu ảnh mới ×2. Sau khi thử xong, chạy lại ô đồng bộ notebook 23 trước khi học. Chờ G2, không đổi val/test.

- 22/12/2026 – 10.6b: Người chạy báo v2.3 đã lưu vòng 2, trung bình macro F1 hai val 0,6584. Đổi tài khoản và truy cập qua lối tắt khiến bước xoay vòng dừng sau khi lưu. Đã xem danh sách Drive ở chế độ chỉ đọc, cả hai vòng có 8 tệp gồm trọng số, training.pt và state.json. Chưa nạp trọng số thật trong phiên sửa lỗi.
- Xác minh thư mục đích lối tắt bằng mã băm ID đã duyệt và Drive API. V2.3 kiểm tra hạn mức tài khoản đang chạy bằng about.storageQuota trước lượt đầu, mỗi vòng và khi ghi. Chỉ đưa tệp đã xác minh thuộc tài khoản này vào Thùng rác, đối chiếu lại quyền sở hữu và SHA-256 trước khi xóa vĩnh viễn. Giữ tệp của chủ khác, ghi danh sách tại `logs/donut_v23_owner_*.json`. Không xóa thư mục chung. Không tự dọn các tệp này bằng tài khoản khác.
- Kiểm thử CPU mô phỏng `--full --resume` khôi phục nhật ký và xoay vòng còn dở trước khi nạp trạng thái vòng 2 rồi bắt đầu vòng 3. Không chạy GPU, không thay đổi dữ liệu Drive. Người chạy đồng bộ lại mã notebook 23, bật cả `TIEP_TUC=True` và `RESUME=True` khi tiếp tục. Chưa chạy test v2.3.

- 22/12/2026 – 10.6c: Người làm chính xác nhận khóa v2.3 vòng 4 theo trung bình macro F1 hai val. Đối chiếu bảng 5 vòng, best.json, state.json, SHA-256 trên Drive và tokenizer v2. Vòng 1 dùng tài khoản Google thanhthanh23k, vòng 2–5 dùng tài khoản Google thứ hai, cùng GPU T4. Danh sách tám tệp vòng 1 do chủ sở hữu tự dọn sau nằm trong logs/donut_v23_owner_epoch_01.md.
- Notebook 24 dùng thẻ v2.3, 1920 × 1440 (cao × rộng), giải mã tham lam, max_length 191. Một lượt C23 trên 115/41/39/30 ảnh, E4 dùng nhãn v2. Dùng lại dự đoán A/B cho R3 và giá trị nghiệp vụ v2.2 đã lưu. Cờ theo ngày bắt đầu lượt. Chưa có kết quả T4 của C23 tại thời điểm khóa. Người làm chính chạy notebook 24.

#### 10.7a — Phân loại lỗi khớp tuyệt đối ngày 23/12/2026

- Chạy CPU bằng `python -m src.phan_loai_loi_khop --root data/report107` trên 115 ảnh, 435 trường có nhãn gt_v1. Đã đối chiếu SHA-256 của C23 với logs/C23_predictions.json. Chỉ đọc dự đoán đã lưu. Không đổi bộ chấm.
- Theo thứ tự đảo dòng / dấu câu và khoảng trắng / hoa thường và thanh / chứa nguyên chuỗi / nội dung / bỏ trống, C23 có 2/61/15/10/78/24, C21 có 1/64/14/8/77/27, C v1.0 có 3/65/12/11/80/34. Macro F1 chính thức → trần giả định nhóm 1–3 đúng lần lượt là 0,574693 → 0,756270, 0,574194 → 0,759700 và 0,548158 → 0,737109.
- Sáu lượt đảo thứ tự thuộc bốn ảnh TOTAL_COST. Bản trích CSV gốc cục bộ chỉ gồm bốn ảnh liên quan. Một lượt C v1.0 có giao dọc 69,19% nhưng tâm y không đảo thứ tự trái phải. Không lượt nào đồng thời đạt 50% và đảo theo tâm y.
- Hai tệp phan_loai_loi_khop.csv và .md trong results/ cục bộ, chưa tải lên Drive. Kiểm tra 586 dòng duy nhất, đối chiếu F1 trần bằng bộ chấm trong bộ nhớ, E0 12/12 và hai kiểm thử mới đều đạt.

#### 10.7b — 23/12/2026, dừng G4 sau phần 1–2

- Đối chiếu trường nhãn với Drive cho 924/116/115 ảnh. Train dùng gt_train.jsonl, val/test dùng gt_*_v1.jsonl. Chạy CPU `python -m src.gt_v2_rules --root data/gtv2`. R-a giữ giờ 12:30 và dấu phân cách số. R-b dùng lại review_audit.tone_style ngày 12/12. Số trường đổi R-a / R-b / hợp lần lượt là train 172/71/242, val 21/8/29, test 19/9/27. Không sửa clean, nhãn hay dự đoán đã lưu.
- Phiếu chính thức trên máy là `sheets/kiem_tra_gt_v2_test.xlsx` tại gốc repo. Dùng src.export_gt_v2, ánh xạ links.json từ data/report10. Đã xác minh 115 liên kết ảnh. Xét 460 cặp kể cả nhãn vắng, lấy 233 cặp khác ít nhất một bản C/C21/C23 sau quy ước và 30 đối chứng ngẫu nhiên seed 42. 263 dòng thuộc 112 ảnh. Dự đoán gốc F–J ẩn. Kiểm chéo độc lập trên trang kiem_cheo, ghép bằng image_id và truong. Thành, Hậu, Ly mỗi người 66 chính + 13 chéo, Trà 65 + 14. Tổng 53 dòng chéo. Đã kiểm tra đọc lại phiếu và 3 kiểm thử mới.
- Chờ nhóm điền cả hai trang. Sau G4 mới làm phần 3, kiểm tra giá trị bắt buộc, dừng khi bất đồng, xuất nhãn song song, chấm dự đoán đã lưu của cả 7 phương pháp trên hai bản nhãn. Sau đó chuẩn bị phần 4 theo yêu cầu, chưa chạy huấn luyện v2.4.

- G4, đường dẫn nhận phiếu sau khi nhóm điền trên Drive bằng Office và tải về là `sheets/kiem_tra_gt_v2_test.xlsx` tính từ gốc repo. Khi viết `src/apply_gt_v2.py` ở phần 3, mặc định đọc đúng đường dẫn này trên máy, độc lập với thư mục dữ liệu cục bộ `data/gtv2`. Bản nháp có phân công kiểm chéo khác đã đổi tên thành `data/gtv2/sheets/kiem_tra_gt_v2_test_khong_dung.xlsx`. Không dùng bản nháp.

#### 10.7b — 23/12/2026, hoàn tất G4, chấm song song và chuẩn bị v2.4

- Sau khi người làm chính xác nhận đã điền, bản cục bộ vẫn trống. Đã lấy phiếu Office trên Drive về `sheets/kiem_tra_gt_v2_test.xlsx`, giữ bản trống với hậu tố `_trong_khong_dung`. Đủ 263/263 dòng chính, 53/53 dòng chéo đồng ý cả kết luận và giá trị sau quy ước (100%). Không có bất đồng. Mẫu gồm 233 dòng khác dự đoán và 30 đối chứng, trong đó 2 đối chứng được sửa. Không suy rộng tỷ lệ sai ra toàn bộ tập.
- Chạy CPU `python -m src.apply_gt_v2 --root data/gtv2`. Dùng bản val đầy đủ có polygon. Đầu ra cục bộ trong data/gtv2, kèm logs/gt_v2.json ghi mã băm và thống kê. Sao chép nhãn và bảng ra data/gt/gt_{train,val,test}_v2.jsonl và results/{bang_gt_v2,loai_sua_gt_v2,chi_tiet_sua_gt_v2}.csv tại gốc repo. Giữ nguyên box, polygon và văn bản hộp gốc. Không thay gt_v1 hay dự đoán, không suy luận lại.
- Người kiểm sửa 115 trường trên 80 ảnh, theo SELLER/ADDRESS/TIMESTAMP/TOTAL_COST lần lượt 13/47/19/36. Phân loại theo chênh lệch chuỗi với nhãn sau quy ước bằng luật 10.7a, thêm 4 trường thiếu nhãn. Có 61 nội dung, 29 dấu câu/khoảng trắng, 11 hoa thường/dấu thanh, 6 chứa nguyên chuỗi, 4 đảo thứ tự. Sau cả hai bước, 130 trường khác v1, 439 trường có nhãn, 104 ảnh đủ bốn trường.
- Bộ chấm gốc so dự đoán thô với từng phiên bản nhãn. R3 của v2.2 và bản kết hợp v2.3 trùng lần lượt C21 và C23 ở cả 115/115 bản ghi thô đã xuất. Đã đối chiếu độc lập cả 14 macro F1.

| Bản | Macro F1 v1 | Macro F1 v2 | CER v1 | CER v2 | EM v2 | Đúng cả phiếu v2 |
|---|---:|---:|---:|---:|---:|---:|
| A | 0,1679 | 0,1946 | 0,4621 | 0,4449 | 0,1936 | 0/104 |
| B | 0,2356 | 0,2827 | 0,2389 | 0,2181 | 0,2802 | 0/104 |
| C | 0,5482 | 0,5885 | 0,2115 | 0,2022 | 0,5649 | 7/104 |
| C21 | 0,5742 | 0,6184 | 0,1718 | 0,1566 | 0,6014 | 10/104 |
| C23 | 0,5747 | 0,6490 | 0,1682 | 0,1471 | 0,6333 | 15/104 |
| v2.2 | 0,5742 | 0,6184 | 0,1718 | 0,1566 | 0,6014 | 10/104 |
| v2.3 kết hợp | 0,5747 | 0,6490 | 0,1682 | 0,1471 | 0,6333 | 15/104 |

- Chuẩn bị notebook 25_v24.ipynb, chưa chạy GPU. Xác minh chữ ký dữ liệu v2.3. Khởi tạo bằng trọng số vòng 4, tối ưu mới, 1920 × 1440, cùng tăng cường ảnh. 924 ảnh MC-OCR và (134 + 304) ảnh mới lấy hai lần. Áp dụng R-a/R-b cho cả hai tập học và hai val (116, 25). Tự tạo train/val v2 trên Drive nếu thiếu. Chọn vòng có trung bình macro F1 hai val cao nhất trong 3 vòng, giữ mọi bản lưu v2.4. Đã qua 46 kiểm thử CPU, gồm mô phỏng ngắt và tiếp tục. Mặc định TIEP_TUC=False, RESUME=False chỉ thử 20 ảnh. Chờ kết quả thử và duyệt G2 trước khi học đầy đủ.

#### 10.8 — G2, luật G4 chốt trước khi chấm lại val

- So sánh v2.4 vòng 3 với v2.3 vòng 4 trên đúng hai bộ nhãn val của v2.4 (116 ảnh MC-OCR và 25 ảnh mới). Mỗi bản có TB = (macro F1 MC-OCR + macro F1 mới) / 2, dùng số chưa làm tròn. Khóa v2.4 vòng 3 khi và chỉ khi TB v2.4 vòng 3 trừ TB v2.3 vòng 4 đạt ít nhất 0,005. Không đổi vòng, không dùng CER làm tiêu chí phụ.
- Đối chiếu kết quả tái chấm với nhật ký cả ba vòng v2.4 và mốc v2.3 trên nhãn cũ trước khi kết luận. Nếu đạt, chuẩn bị notebook test rồi chờ xác nhận. Nếu không đạt, ghi kết quả âm trên val, không khóa. Bước 10.8 không chạy test. Giữ v2.3 và vòng 3 v2.4, chỉ xem xét dọn vòng 1–2 v2.4 sau quyết định G4 và theo cổng xóa Drive.

- G1 đã kiểm chứng ngày 23/12/2026. Mã băm SHA-256 của các tệp trong data/gt/ và nhãn mới được tạo trong bộ nhớ như sau.
  - MC cũ gt_val_v1.jsonl `721bb82caad5b9af8896ef9a9ea06c4daf3c04cdee7a9e386ec84860824c091c`.
  - MC mới gt_val_v2.jsonl `63f4a800faa8cd6894b2d0498c0fb263d2cbd25c24d5682b31209efb6977f43a`. Đổi SELLER/ADDRESS/TIMESTAMP/TOTAL_COST lần lượt 0/12/10/7.
  - Tập mới gt_moi_val.jsonl `6f9ade7124df244c324c7636a82dd472ba8bb1af2b6d3a5bf17949ccaf777124`. Sau revised(..., {}) trong bộ nhớ, băm theo labels_bytes được `74c343bcd4635232a3f0dab6452889d8ecb219339adebfa37651ff169cef8e3f`. Đổi 0/7/3/0.
  - Tái tạo đúng chữ ký dữ liệu v2.4 của cả ba vòng `c38c8ee867e8c7663046ad8357499dfce575418ce8739434b694ffff4e239bdc`.
- G2 đã commit luật ở 1fa2f41. G3 chưa có dự đoán val từng ảnh của bốn bản, chỉ có điểm trong logs/donut_v23_epoch_04.json và logs/donut_v24_epoch_0{1,2,3}.json. Tất cả checkpoint còn trên Drive. Notebook 26_val_v24.ipynb cần chạy T4, giải mã tham lam 1920 × 1440, giới hạn v2.3 là 191, v2.4 là 193 theo state. Tái dùng từng tập đã lưu dưới preds/val_10_8/. Ghi results/val_10_8.csv và logs/val_10_8.json sau khi đối chiếu đủ nhật ký. Nếu đã có dự đoán, chạy CPU bằng python -m src.compare_val_108 --root <thư mục dữ liệu>. Đã qua 21 kiểm thử CPU. Chờ BAO CAO thật để hoàn tất G4. Chưa kết luận, chưa khóa, chưa chạy test hay dọn bản lưu.

#### 10.8 G4 và 10.9 — khóa v2.4 ngày 23/12/2026

Nguồn logs/val_10_8.json trên Drive. Chấm lại khớp cả bốn nhật ký. TB trên nhãn v2 tăng 0,0390544675079998, đạt ngưỡng 0,005 đã commit ở 1fa2f41.

| Phiên bản | Nhãn val | MC F1 | Mới F1 | TB | MC CER | Mới CER |
|---|---|---:|---:|---:|---:|---:|
| v2.3 vòng 4 | v1 | 0,589180 | 0,738782 | 0,663981 | 0,169279 | 0,208378 |
| v2.3 vòng 4 | v2 | 0,584518 | 0,664263 | 0,624390 | 0,169360 | 0,212527 |
| v2.4 vòng 1 | v2 | 0,571027 | 0,754494 | 0,662760 | 0,147784 | 0,173425 |
| v2.4 vòng 2 | v2 | 0,587750 | 0,733654 | 0,660702 | 0,156291 | 0,186821 |
| v2.4 vòng 3 | v2 | 0,601334 | 0,725556 | 0,663445 | 0,159384 | 0,195510 |

- Người làm chính xác nhận khóa v2.4 vòng 3. Biên bản `logs/test_lock_v2.4.json`, trọng số `models/donut_v24/epoch_03_d4d5de36bd3047f4962e3f3ea55e0603`. T4, FP16, 1920 × 1440, giải mã tham lam, giới hạn 193, mỗi lượt một ảnh, làm nóng 10 ảnh val.
- Notebook 27_test_v24.ipynb kiểm tra thẻ, dữ liệu, mã băm và môi trường. Khi thiếu gt_test_v2 trên Drive, tái tạo từ phiếu G4 và chỉ ghi nếu khớp SHA-256 của 10.7b. Đã kiểm tra tái tạo cục bộ. Một lượt trên 115/41/39/30 ảnh. Dùng hai bộ nhãn MC-OCR cho cùng dự đoán, kể cả E3 và hai bảng cờ R3 riêng trên 225 ảnh. E4 dùng nhãn v2. Xuất results/bang_tong_hop_buoi2_v24.md. Sau khi có logs/C24_predictions.json, có thể bật CHI_CHAM_LAI để chấm CPU. Không chạy thêm lượt suy luận khi đã hoàn tất.
- 52 kiểm thử CPU đạt, gồm mô phỏng 225 ảnh, phục hồi, chặn chạy lại và từ chối mã băm sai. Chưa chạy notebook 27 trên GPU. Chỉ dọn vòng 1 và 2 v2.4 sau khi xác minh thẻ trên GitHub.

- G4 sau khóa. Đã xác minh thẻ v2.4 trên GitHub tại c04ac64. Trình kết nối Drive không hỗ trợ URL thư mục khi chuyển vào thùng rác và trả insufficientFilePermissions với training.pt của cả hai vòng. Chưa xóa tệp nào. Mỗi thư mục vẫn đủ tám tệp. Notebook CPU 27a_don_v24.ipynb trên main dành cho tài khoản sở hữu, đối chiếu mã băm ID, toàn bộ tệp, quyền sở hữu và trọng số vòng 3 trước khi chuyển hai thư mục vào thùng rác. Đã thử bằng API giả lập. Bước này độc lập với notebook 27.

#### 10.10 — Chấm bổ sung sau khi xem test, 23/12/2026

- CPU `python -m src.supplement_v24 --root data/diag110`. Đối chiếu SHA-256 với hai bản khóa và nhật ký hoàn tất. Chỉ dùng dự đoán và giá trị kết hợp đã lưu, giữ nguyên bảng chính gt_moi_v1, E4 v2, bộ chấm và chuẩn hóa. Bảng bổ sung trên máy trong results/BAO_CAO_10_10.md và results/10_10_*.csv. Nhãn song song trong data/gt/gt_moi_test_{seen,unseen}_v2.jsonl và data/e4/gt_e4_v2q.jsonl.
- R-a/R-b đổi 0/15/3/0 trường SELLER/ADDRESS/TIMESTAMP/TOTAL_COST trên 41 ảnh đã thấy, 0/0/14/1 trên 39 ảnh chưa thấy. E4 không đổi. Đã thấy, macro F1 C23/C24 trên nhãn cũ 0,9878/0,8902, chấm bổ sung 0,8841/0,9939. C24 khớp thêm 14 địa chỉ và 3 thời điểm, C23 mất 14 và 3. Chưa thấy, macro F1 bổ sung C23/C24 0,1971/0,2548.
- MC gt_v2, C23 → C24 khớp TIMESTAMP 72 → 75 trên 110 nhãn nhưng đúng ngày 89 → 85 trên 99 nhãn. Ba mẫu có gạch nối sát giờ sau năm bị DATE từ chối. Tiền 99 → 94 trên 109 nhãn, mất 5 ca chỉ còn từ khóa và 2 ca sai số, thêm 2 ca gồm một ca khớp 0 do chỉ lấy cụm 000 cuối. Chi tiết 15 ảnh trong results/10_10_ngay_tien.csv.
- T4 FP16, batch 1, làm nóng 10 ảnh val, cùng cách đo, giới hạn 191/193 token. TB MC tăng 1619,9 → 1979,3 ms/ảnh. 35/37 ảnh trùng bốn chuỗi chậm hơn. Không có đo lặp cùng phiên hoặc số token thực sinh để quy nguyên nhân. Đã qua 56 kiểm thử CPU.

#### 10.11 — 23/12/2026, đã chuẩn bị đánh giá trên dữ liệu thầy, chờ chạy T4

- Notebook `28_thay_test.ipynb` dùng lối tắt MyDrive/Du_lieu_thay, xác minh mã thư mục bằng SHA-256. Chỉ chép hai CSV, test.rar và reality.rar về /content. Không giải nén train.rar, không huấn luyện, không thay kết quả cũ.
- Đã tái tạo đúng chữ ký dữ liệu v2.4 từ bản cục bộ. Lọc tên theo 135 ảnh đợt 1 (kể cả 00004583), 25 val và 304 ảnh học đợt 2, kiểm thêm mẫu chạy thử. Đối chiếu nội dung cả nhãn cũ và v2. Khi đủ hai tên cửa hàng dùng CER ≤ 0,5 của moi_filter, khi thiếu tên dùng ngày và tiền. dHash cách ≤ 6 chỉ cảnh báo. Không loại vì nằm trong test nhóm. Bảng mở rộng v1.0 chỉ loại trùng nội dung MC train/val.
- Một phiên T4, Run All. Cố định thẻ v1.0, v2.3, v2.4 và kiểm SHA-256 trước suy luận. A chạy CPU, B và C chạy T4. R3 ghép A/B/C24, tính thời gian bằng tổng ba bản. Nếu ngắt phải dừng phiên cũ trước khi tiếp tục cùng mã. Giữ lỗi ảnh đã cấp lượt nhưng chưa lưu. Nhật ký logs/thay_data.json, thay_started.json, thay_done.json.
- Đã thử CPU với ảnh giả và mô phỏng giải nén, cả hai nhánh Reality. Chưa mở RAR thật, chưa chạy GPU. Chờ người chạy gửi BAO CAO. Notebook tự xuất results/BAO_CAO_10_11.md, results/thay_test_*.csv và exports/thay_reality_* trên Drive. Không công bố ảnh hay thông tin cá nhân.

#### 10.11a — 23/12/2026, sửa cách đọc ngày giờ dữ liệu thầy

- Dùng `parse_thay_timestamp` cho nhãn, đối chiếu trùng và chấm chuỗi thô. Lấy mốc đầu, không đổi SA/CH, năm hai chữ số cộng 2000. Kiểm ngày và giờ độc lập. R3 giữ ngày ISO đã chọn, giờ theo C24. Không đổi normalize_business, tiền, trọng số hay kết quả đã khóa.
- Notebook 28 ghi số lượng và tối đa 20 ví dụ thiếu từng phần cho mỗi CSV vào `logs/thay_timestamp.json` và báo cáo. Chỉ đọc cột timestamp của train để kiểm kê. Nếu đã có bảng lọc cũ, kết quả mới vào `thay_10_11a/results/`. Khôi phục chỉ số ảnh theo lịch cũ đã xác minh để không suy luận lặp dù tập sạch thay đổi.
- 52 kiểm thử CPU đạt, gồm 00001048, khoảng thời gian, ngày sai, mẫu số và lịch đổi thứ tự. Chưa chạy T4 hay kiểm kê CSV thật. Chờ người chạy lại notebook 28 và gửi BAO CAO 10.11a.

#### 10.12 — 23/12/2026, chấm hai cấp trên nhãn hiệu chỉnh

- Chạy CPU `python -m src.prf_levels --root data/prf12 --out results`. Dùng dự đoán và nhật ký cũ, không suy luận. Đã đối chiếu SHA-256 nguồn nội bộ, test.csv của thầy và chỉ số 10.11a. Kết quả cục bộ gồm bang_prf_cap1.csv (90 dòng), bang_prf_cap2.csv (168 dòng), bang_hoa_don.csv (35 dòng), BAO_CAO_10_12.md. Chưa tải lên Drive. 58 kiểm thử đạt.
- Cấp 1 dùng bộ chấm mục 8. Cấp 2 bổ sung sau khi xem test, so nguyên chuỗi tên và địa chỉ, ngày, tiền. Giờ tách riêng. Trên MC-OCR gt_v2, macro-F1 cấp 1/cấp 2 của A là 0,1946/0,5285, B 0,2827/0,5555, C v1.0 0,5885/0,7547, C v2.4 0,6676/0,7854. R3 v2.4 đạt 0,7960 cấp 2. Giữ nguyên tất cả mốc khóa.
- Chỉ dùng gt_moi_v2 cho 41/39 ảnh, E4 v2q và 177 ảnh sạch 10.11a. Không có dự đoán C v2.1 cho đủ tập thầy, không chấm thay bằng tập con. E4 không có nhãn giờ hoặc chuỗi gốc ngày/tiền. Trên tập thầy, 174 ảnh đủ ngày và tiền, C24 đúng cả hai 132 ảnh, R3 đúng 134 ảnh.

#### 10.13 — 23/12/2026, chuẩn bị Donut v2.5, dừng trước duyệt G3

- Đã kiểm tra train.csv thật, SHA-256 khớp 10.11a, 2.500 tên duy nhất (2.498 jpg, 2 jpeg). Xem trước CPU bằng tên và nội dung còn 1.657 sau lọc năm, 1.490 sau bỏ NEEDS_REVIEW, 1.440 sau đối chiếu tập mới, 1.389 sau đối chiếu 636 ảnh thầy, Reality và E4. Gồm 1.269 từ 2022 và 120 chưa rõ năm, 525 GOLD và 864 SILVER. Xem results/v25_filter_preview.csv cục bộ. Reality không có nhãn gốc, dùng tên và dự đoán C24/R3 đã lưu chỉ để loại trùng. Đây chưa phải số chốt sau kiểm ảnh.
- Chỉ chạy notebook 29_v25_du_lieu.ipynb trên T4, Run All. Giải nén ngoài Drive. Kiểm SHA-256, dHash chỉ cảnh báo. C24 đúng thẻ v2.4 dự đoán ứng viên và MC train 924. Tự động khi khớp ngày và tiền, thêm điều kiện giờ nếu nhãn có giờ. Hai phiếu dự kiến phân công, MC kiểm chéo 20%. Đợi logs/v25_g3.json và BAO CAO G3 để duyệt trước khi chia. Không dùng AI để điền phiếu.
- Quy tắc ghi trước khi học. Notebook 30 chặn đến khi G3 được duyệt và hai phiếu hoàn tất. Thử 20 ảnh trước G2. Từ v2.4 vòng 3, 1920 × 1440, lr 1,5e-5, warmup 5%, 3 vòng, lưu mỗi vòng và chỉ mục last/best như v2.4, hỗ trợ RESUME. Đầu vào decoder giữ đủ bốn trường, che mất mát hai trường đầu trên dữ liệu thầy. Chọn trung bình không trọng số macro-F1 val MC 116 và mới 25 đúng nhãn v2.4. Chỉ đủ điều kiện khóa nếu đạt ≥ 0,6684. Dưới ngưỡng ghi kết quả âm và không chạy test.
- Notebook 31 chặn G5, yêu cầu thẻ v2.5 và biên bản khóa, chỉ chạy C25 một lượt sau xác nhận. Lọc lại tập thầy theo train thật. G4b sửa ngày gạch sát giờ từ chẩn đoán 10.10 riêng cho cấp 2 và R3 v2.5, không sửa normalize_business hoặc chấm lại bản cũ bằng bộ đọc mới.
- 79 kiểm thử CPU đạt, có tokenizer thực khớp SHA-256 v2.4 và phiếu mô phỏng. Chưa giải nén train.rar, chưa suy luận GPU, chưa xuất/chia phiếu thật, chưa huấn luyện, khóa hoặc chạy test.

#### 24/12/2026 — 10.13a · Sửa đường dẫn Drive ở ô review notebook 29

- Theo G1 người chạy báo, còn 1.370 ứng viên, 212 nghi trùng, 102 chưa rõ năm. Ô review cũ dừng khi tìm thư mục theo tên.
- Chọn ID chung trong config (ghi đè bằng NHOM5_DRIVE_FOLDER_ID), đối chiếu lối tắt, cảnh báo tài khoản và ID thư mục riêng. Kiểm tra toàn bộ tên ảnh JPEG qua các trang Drive, lấy liên kết theo ID cha trước khi ghi phiếu.
- 86 kiểm thử CPU đạt. Giữ phiên Colab, nạp lại notebook và chỉ chạy ô REVIEW cuối để cập nhật mã, đọc logs/v25_ready.json và dự đoán đã có. Chờ BAO CAO G3 thực tế, chưa chia phiếu.

#### 24/12/2026 — 10.13b · Duyệt G3 và xuất phiếu

- Đã loại 212 nghi trùng (161 tự động, 51 cần sửa) và 2 ảnh lỗi khác. Còn 741 tự động, 415 cần sửa. G1 có đối chiếu ngoài tập, chưa có dHash nội bộ. Đếm theo ảnh có thể chồng lấn giữa các tập. MC train/val/test lần lượt 14/2/2, mới train/val/seen/unseen 152/27/17/0, test thầy 161, Reality 2, E4 0. Trong 212 có 27 ảnh khớp nội dung nội bộ theo ngày, tiền và điều kiện tên cửa hàng.
- Đã tạo hai tệp riêng sheets/kiem_tra_v25_{thay,mc}_G3.xlsx trên Drive. Thành, Hậu, Ly, Trà lần lượt 331/331/331/330 dòng, bao gồm 37/38/38/38 dòng kiểm chéo. Không ghi đè bản nháp, không thay quyền.
- Notebook 30 có ô ĐỌC PHIẾU sau 14:00 giờ VN ngày 24/12, lấy phiên bản đến hạn, báo đồng thuận và bổ sung dHash nội bộ. Bỏ ảnh thầy chưa kiểm hoặc không đọc được, che riêng trường MC thiếu, không đọc được hoặc bất đồng. Chưa chốt phiếu, chưa chạy G4.

#### 24/12/2026 — 10.13c · Quy tắc chốt phiếu lúc 14:00 giờ Việt Nam

- MC đọc J nguyên văn theo NFC và R-a/R-b. Ô ngày hoặc số bị che riêng, liệt kê tại results/v25_mc_sai_kieu.csv nếu có. BO_TRONG chọn NHAN_DUNG là nhãn rỗng hợp lệ.
- Phiếu thầy giữ chuỗi C24. SUA chỉ tính mất mát trên trường có giá trị khớp, bỏ ảnh nếu cả hai lệch. Lưu giá trị đối chiếu kể cả ảnh bị loại trong data/v25/review_g3.json. Báo tỷ lệ sai ngày và tiền trên từng trường so được trong phiếu đã kiểm, không suy rộng ra toàn bộ train.
- Kiểm thử CPU trên phiếu mô phỏng. Chưa chạy ô ĐỌC PHIẾU, chưa huấn luyện. Cần chạy lại ô khởi động notebook 30 để cập nhật mã trước khi chốt.

#### 24/12/2026 — 10.13d · Đọc tiếp khi có lỗi nhập liệu

- Ghép phiếu thầy theo image_id, MC theo image_id + trường + vai trò. Cột tham chiếu lệch thì cảnh báo và giữ bản gốc. Dòng thiếu tính chưa làm, khóa lặp tính không đọc được. Chỉ dừng kiểm tra cấu trúc khi thiếu trang, sai tiêu đề hoặc gặp khóa ngoài kế hoạch.
- Phiếu thầy nhận ngày Excel hoặc văn bản, tiền VND phân nhóm nghìn bằng dấu chấm/phẩy. Dòng SUA sai kiểu hoặc ngày không tồn tại được đánh dấu KHONG_DOC_DUOC và ghi từng ô vào results/v25_thay_sai_kieu.csv. MC chuẩn hóa cả NHAN_DUNG và SUA trước kiểm chéo.
- 93 kiểm thử CPU đạt bằng dữ liệu mô phỏng. Chưa đọc phiếu thật, chưa huấn luyện. Cập nhật mã qua ô khởi động notebook 30 trước khi chốt phiếu.

#### 24/12/2026 — 10.13e · Loại mọi ảnh thầy được chọn SUA

- Chỉ dùng chuỗi C24 của ảnh NHAN_DUNG, che loss SELLER và ADDRESS. Ảnh SUA, chưa làm, không đọc được hoặc sai định dạng đều bị loại.
- Lưu giá trị sửa để tính tỷ lệ nhãn thầy sai. Báo số dòng SUA có ngày và tiền cùng khớp C24, đây là nhóm cần lưu ý về sai lệch có thể nằm ở giờ hoặc văn bản.
- Chưa đọc phiếu thật, chưa huấn luyện. Notebook 30 đã cập nhật mô tả quy tắc.

#### 24/12/2026 — 10.13f · Chốt phiếu huấn luyện theo phiên bản hiện tại

- Quyết định lùi giờ chốt phiếu huấn luyện v2.5 vì nhóm hoàn thành phiếu MC sau 14:00. Đọc headRevision hiện tại của hai phiếu, kiểm tra phiên bản không đổi trong lúc tải, ghi revisionId, modifiedTime và thời điểm đọc vào báo cáo và log. Không đổi quy tắc revision cho nhãn test.
- Lần đọc cũ có 19 ảnh bị loại khi đối chiếu lại nội dung. Cả 19 đều thuộc NHAN_DUNG, do ngày và tiền C24 khớp bản ghi tham chiếu và tên cửa hàng thỏa điều kiện khi có. Danh sách tham chiếu đã gộp nên biên bản cũ không phân rã được theo từng tập.
- Giữ nguyên các tệp lần đọc trước. Bản 10.13f dùng tên riêng cho biên bản, danh sách train và CSV lỗi. Cột E/F phiếu thầy được cảnh báo nếu sửa, chuỗi dùng để học lấy từ C24 gốc. Tỷ lệ sai nhãn thầy chỉ tính trên CAN_SUA có giá trị đối chiếu đọc được.
- Chưa đọc phiếu phiên bản mới, chưa huấn luyện. Chạy ô khởi động notebook 30 để cập nhật mã rồi chạy ô ĐỌC PHIẾU.

#### 24/12/2026 — 10.13g · Kiểm tra nơi lưu checkpoint trước huấn luyện v2.5

- Lượt đầu dừng tại bước tạo thư mục vòng 1 vì thiếu models/donut_v25. Đã kiểm tra Drive, chưa có thư mục này. Chữ ký tính lại từ 924 + 438 × 2 + 953 = 2.753 mẫu và cấu hình đã chốt khớp probe G2.
- Trước khi huấn luyện, tạo thư mục cha rồi tạo và xóa một thư mục thử riêng. Giữ nguyên cách tạo thư mục từng vòng để tránh ghi đè. Kiểm thử CPU mô phỏng lưu ba vòng, lịch sử, bảng val và best.json.
- Chạy lại từ vòng 1 với CHAY_THU=True, FULL=True, RESUME=False. Không cần chốt lại phiếu hoặc chạy lại G2. Chưa chạy GPU sau bản sửa.

#### 25/12/2026 — 10.14 · Khóa v2.5 và chuẩn bị lượt test duy nhất

- Chốt epoch_01_9413debf4f0b4c559614ad089885479e. Trung bình macro-F1 val MC và val mới qua ba vòng là 0,67336 / 0,66831 / 0,66517. Vòng 1 đạt ngưỡng định trước 0,6684. Giữ nguyên checkpoint cả ba vòng.
- Biên bản logs/test_lock_v2.5.json ghi chữ ký G3/G4, hai phiên bản phiếu, SHA-256, luật R3 và normalize_v25. Đã đối chiếu SHA-256 của 8 tệp checkpoint với Drive. Notebook 31 kiểm tra lại trước suy luận.
- Dùng chung dự đoán cho hai bản nhãn MC và các tập thầy giao nhau. Tái sử dụng kết quả đã lưu, chỉ bổ sung ảnh thiếu ở bản cũ. Đo độ trễ theo cặp ảnh thầy cùng phiên T4, tách dòng bổ sung v2.4 với chuẩn hóa mới. Tập 636 có giao với dữ liệu huấn luyện nên chỉ tham khảo.
- Đã kiểm thử CPU, mô phỏng đủ bảy bảng theo tập và bốn tệp đầu ra. Người làm chính chạy notebooks/31_test_v25.ipynb một lần trên T4. Chưa có kết quả test thật tại thời điểm khóa. Sau khi có logs/test_v2.5_done.json, dừng ở BAO CAO và giữ nguyên thẻ.

#### 25/12/2026 — 10.15 và 10.15b · Chấm bổ sung, sau test

- Đã có biên bản hoàn tất 10.14 tại thẻ v2.5. Chạy CPU `python -m src.rescore_v25 --root data/prf12 --out results` bằng dự đoán đã lưu, giữ nguyên 105 dòng cấp 1. Cấp 2 dùng normalize_v25 cho cả bảy phương pháp và nhãn chuỗi, kể cả thầy. E4 có nhãn giá trị sẵn. Giữ 173 ảnh thầy theo danh sách 10.14.
- R3+v2.5 đúng cả ngày và tiền trên MC-OCR gt_v2 95/104, chưa thấy 27/37, đã thấy 38/38, E4 8/30, thầy 129/168. Macro-F1 cấp 2 MC-OCR của R3+v2.4 là 0,8127 và R3+v2.5 là 0,8060. E2 dùng dự đoán hộp chuẩn đã lưu, tính đủ 460 cặp với gt_v2. E3 tách 56/29/16/14 ảnh.
- Bảy cờ R3+v2.5 đánh dấu 135/357 lượt ảnh trên bốn tập ngoài test_seen. Trong 695 trường ngày hoặc tiền có nhãn hợp lệ, TP/FP/FN là 62/80/44, P 43,66% và R 58,49%. Gộp theo lượt, có 353 đầu vào riêng biệt sau tiền xử lý.
- 123 kiểm thử CPU đạt. Đã tải BAO_CAO_10_15.md và sáu tệp bang_bao_cao_*.csv lên results/ trên Drive, đối chiếu SHA-256 khớp 7/7. Giữ nguyên thẻ v2.5 và các kết quả khóa.

#### 26/12/2026 — 10.16 và 10.16b · Demo phương án đề xuất v2.5

- `src/demo.py` và `notebooks/14_demo.ipynb` có phiên bản mặc định "Nhóm đề xuất v2.5" gồm A, B, Donut v2.5 và bỏ phiếu đa số R3. Ảnh có nhãn chỉ đọc lại `preds/C25_test.jsonl` và `exports/v25_test.json`, chấm trên gt_v2, không suy luận lại.
- 10.16b sửa hình trình bày. Cột "Nhóm đề xuất" hiện ngày và tiền đã chọn, không hiện chuỗi thô của Donut. Thêm bảng giá trị sau chuẩn hóa chấm theo giá trị và cờ cảnh báo tiếng Việt. JSON vẫn giữ chuỗi thô và điểm chấm nguyên văn.
- Không kiểm SHA-256 của `training.pt` (1,6 GB) khi nạp demo vì suy luận không dùng tệp này. Gradio chỉ nạp mô hình của phiên bản đang chọn, nạp trước khi mở trang, và chỉ cho xem bốn ảnh minh họa.
- Bốn ảnh minh họa là niqeq, yqlhe, bxoir, cgpoh, được chọn sau khi có kết quả test nên chỉ để minh họa. Không dùng vnlnm vì ảnh có tên và số điện thoại khách hàng.
- Đã chạy CPU chế độ có nhãn bằng dữ liệu thật, tính lại từ dự đoán đã lưu ra 95/104 cho phương án đề xuất và 91/104 cho Donut v2.5, khớp 10.15. Chế độ ảnh mới chưa chạy trên T4.

#### 26/12/2026 — 10.16c và 10.16d · Sửa lỗi khi chạy demo trên Colab

- 10.16c. Ô cài đặt lỗi ở pip. `install_requirements.py --demo` giữ PyTorch, torchvision, NumPy có sẵn trên Colab. Chỉ dùng cho demo, chấm chính thức vẫn cần đúng bản khóa.
- 10.16d. Hình trên Gradio mất chữ vì tiến trình notebook nạp Pillow 12 trước khi cài Pillow 11.3.0. Đã tái hiện lỗi. Chuyển trang sang `src/demo_web.py` chạy ở tiến trình riêng.

### 13.3. Kết quả val/test (điền khi có)
| Phương pháp | Tập | CER ↓ | Macro F1 ↑ | EM ↑ | Receipt Acc ↑ | ms/ảnh ↓ |
|---|---|---|---|---|---|---|
| A. PP-OCR + luật | val | 0,4896 | 0,1672 | | | |
| B. YOLOv8 + VietOCR | val | 0,2951 | 0,2277 | | | |
| C. Donut v2 | val | 0,2236 | 0,5221 | | | |
| A | test gt_v1 | 0,4621 | 0,1679 | 0,1678 | 0/101 | 3426 (CPU) |
| B | test gt_v1 | 0,2389 | 0,2356 | 0,2345 | 0/101 | 1658 (T4) |
| C | test gt_v1 | 0,2115 | 0,5482 | 0,5287 | 9/101 | 986 (T4) |

**Donut v2.1 trên hai tập val** · Số liệu từ results/donut_v21_val_epochs.csv. Thời gian chỉ tính huấn luyện. Vòng 6 có trung bình F1 cao nhất.

| Vòng | Mất mát | F1 MC-OCR | F1 mới | Trung bình F1 | CER MC-OCR | CER mới | Giây |
|---|---|---|---|---|---|---|---|
| 1 | 0,6854 | 0,5469 | 0,4012 | 0,4740 | 0,1933 | 0,5785 | 530,3 |
| 2 | 0,3887 | 0,5545 | 0,4486 | 0,5016 | 0,1866 | 0,6006 | 523,9 |
| 3 | 0,2935 | 0,5540 | 0,6253 | 0,5897 | 0,1639 | 0,4536 | 521,8 |
| 4 | 0,2267 | 0,5684 | 0,6797 | 0,6240 | 0,1631 | 0,2936 | 527,8 |
| 5 | 0,1973 | 0,5541 | 0,7285 | 0,6413 | 0,1842 | 0,2918 | 522,1 |
| 6 | 0,1759 | 0,5656 | 0,7348 | 0,6502 | 0,1677 | 0,2756 | 522,4 |
| 7 | 0,1597 | 0,5228 | 0,7304 | 0,6266 | 0,1571 | 0,2756 | 522,2 |
| 8 | 0,1456 | 0,5680 | 0,7114 | 0,6397 | 0,1994 | 0,2633 | 522,1 |

**Donut v2.3 trên hai tập val** · Nguồn `results/donut_v23_val_epochs.csv`. Thời gian huấn luyện và chấm val tính bằng giây, không gồm ghi bản lưu.

| Vòng | Mất mát | F1 MC-OCR | F1 mới | Trung bình F1 | CER MC-OCR | CER mới | Học | Val |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,3603 | 0,5686 | 0,7351 | 0,6518 | 0,1494 | 0,2546 | 1520,1 | 136,5 |
| 2 | 0,2430 | 0,5770 | 0,7398 | 0,6584 | 0,1685 | 0,2698 | 1642,6 | 248,5 |
| 3 | 0,1967 | 0,5639 | 0,7401 | 0,6520 | 0,1612 | 0,1921 | 1624,5 | 141,2 |
| 4 | 0,1672 | 0,5892 | 0,7388 | 0,6640 | 0,1693 | 0,2084 | 1594,7 | 130,3 |
| 5 | 0,1495 | 0,5613 | 0,7251 | 0,6432 | 0,1606 | 0,2019 | 1590,5 | 131,6 |

Các dòng val trong bảng A/B/C đầu mục dùng gt_v0. Trên gt_v1, macro F1/CER lần lượt là A 0,1716/0,4475, B 0,2363/0,2504 và C v2 0,5408/0,1836. EM và Receipt Acc để trống vì tệp `val_so_sanh_ABC_v0_v1.csv` không có trong repo.

Độ trễ test trong bảng là trung bình. Theo bảng khoanh vùng đã lưu, B đạt mAP50 0,8829 và mAP50–95 0,5955.

---

## 14. RỦI RO VÀ CÁCH XỬ LÝ
| Rủi ro | Xử lý |
|---|---|
| Donut chưa học tiếng Việt, kết quả thấp | Bắt đầu 12/12; kiểm tra `<unk>`, thêm token; kết quả thấp vẫn báo cáo và phân tích |
| Colab ngắt / hết GPU | Lưu checkpoint mỗi epoch lên Drive; script có `--resume`; huấn luyện chiều/tối giờ VN (tránh 0h–9h); dự phòng Kaggle hoặc Colab trình duyệt |
| PaddleOCR khó cài trên Colab | Dùng `rapidocr` + `onnxruntime` (PP-OCRv5 Latin, CPU) trên Python 3.13, ghi rõ thiết bị |
| Nắn phối cảnh làm hỏng ảnh | Điều kiện an toàn ở 1.4; nếu tỷ lệ hỏng cao → chỉ sửa chiều EXIF, ghi rõ |
| Nhãn MC-OCR lỗi | Sửa trước 10/12 (1.7); sau đó sửa thì chấm lại cả 3 phương pháp |
| Trễ tiến độ | Cắt theo thứ tự: khớp mềm → E3 điều kiện ảnh → demo đẹp. **Không cắt** A/B/C, bộ chấm, bảng so sánh |

---

## 15. CÂU LỆNH MẪU

### 15.1. Với Codex trong VS Code (file này là `AGENTS.md` ở gốc repo)
- **Bắt đầu:** "Đọc AGENTS.md. Làm bước 0.3: tạo `notebooks/00_setup.ipynb` với ô khởi động mục 4.4 và `src/config.py`. Giải thích từng bước tôi cần tự bấm."
- **Một bước code:** "Làm bước 1.2 theo AGENTS.md. Dữ liệu đã giải nén ở `DRIVE_ROOT/data/raw/`. Viết `src/prepare_data.py --inspect`, chạy trên runtime Colab, báo kết quả D1–D4 và đề xuất cập nhật mục 13."
- **Huấn luyện:** "Làm bước 4.2: viết `src/yolo_train.py` có `--resume`, lưu kết quả lên Drive. Chạy thử 1 epoch trên 20 ảnh để kiểm tra, rồi đưa tôi lệnh chạy bản đầy đủ. Không tự chạy bản đầy đủ."
- **Gặp lỗi:** "Bước 4.3 báo lỗi: (dán lỗi). Sửa, không đổi kiến trúc, không động vào tập test."
- **Cuối buổi:** "Cập nhật mục 13 trong AGENTS.md theo những gì đã làm hôm nay và commit."

### 15.2. Với chat AI thường (đính kèm file này)
- **Viết báo cáo:** "Theo file kế hoạch, viết mục 2.5 VietOCR của Chương 2 (khoảng 1,5 trang), tiếng Việt, trích dẫn theo danh mục mục 12."
- **Hỏi lý thuyết:** "Theo file kế hoạch, giải thích mAP@0.5:0.95 dễ hiểu để tôi trình bày với thầy."
- **Người hỗ trợ (H2):** dán mục 1, 2, 11 rồi yêu cầu viết từng mục Chương 2.
