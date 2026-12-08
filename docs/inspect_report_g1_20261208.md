# Kiểm kê MC-OCR

## D1 — Cây thư mục raw (2 cấp)
- `data0.7/`
  - `data0.7/data0.7/`
- `data0_or_180/`
  - `data0_or_180/data0_or_180/`
- `dataset/`
  - `dataset/text_detector/`
- `kie_data/`
  - `kie_data/kie_data/`
- `mcocr_train_df.csv`
- `mcocr_val_sample_df.csv`
- `post_dict.pkl`
- `pre_dict.pkl`
- `preprocessor/`
  - `preprocessor/preprocessor/`
- `results.csv`
- `rotation_corrector/`
  - `rotation_corrector/rotation_corrector/`
- `rotation_corrector_kie/`
  - `rotation_corrector_kie/rotation_corrector_kie/`
- `text_detector/`
  - `text_detector/text_detector/`
- `text_recognition_mcocr_data/`
  - `text_recognition_mcocr_data/text_recognition_mcocr_data/`
- `text_recognition_train_data.txt`
- `text_recognition_val_data.txt`
- `train_images/`
  - `train_images/train_images/`
- `val_images/`
  - `val_images/val_images/`

### CSV
- Tổng CSV: 4
- `kie_data/kie_data/image_list.csv` — 1150 dòng; cột 1, receipt, mcocr_public_145013ddcph.jpg; chỉ kiểm kê CSV
- `mcocr_train_df.csv` — 1155 dòng; cột img_id, anno_polygons, anno_texts, anno_labels, anno_num, anno_image_quality; nguồn nhãn train được chọn
- `mcocr_val_sample_df.csv` — 391 dòng; cột img_id, anno_image_quality, anno_texts; chỉ kiểm kê CSV
- `results.csv` — 391 dòng; cột img_id, anno_image_quality, anno_texts; chỉ kiểm kê CSV

### Ảnh — 54402 file
- Ghép mcocr_train_df.csv ↔ train_images\train_images: ưu tiên basename và phần mở rộng, so không phân biệt hoa/thường; dùng stem duy nhất nếu thiếu hoặc khác đuôi.
- Kiểm tra giải mã toàn bộ ảnh train đã ghép; với ảnh ngoài tập ghép, chỉ đọc header.
- Số ảnh có nhãn tìm thấy file: 1155 (1155 dòng CSV ghép được).
- Số file ảnh không có nhãn train ghép được: 53247, trong đó 0 nằm trong thư mục train và 53247 nằm ngoài thư mục train.
- Ví dụ Ảnh ghép được: mcocr_public_145013aagqw.jpg → train_images/train_images/mcocr_public_145013aagqw.jpg; mcocr_public_145013aaprl.jpg → train_images/train_images/mcocr_public_145013aaprl.jpg; mcocr_public_145013acjke.jpg → train_images/train_images/mcocr_public_145013acjke.jpg.
- Ví dụ Ảnh không có nhãn train ghép được: data0.7/data0.7/mcocr_public_145013aagqw.jpg; data0.7/data0.7/mcocr_public_145013aaprl.jpg; data0.7/data0.7/mcocr_public_145013acjke.jpg.

| Thư mục | Ảnh | Ghép nhãn train | Kích thước gốc trung bình (rộng × cao px) | Ví dụ |
|---|---:|---:|---|---|
| data0.7/data0.7 | 1044 | 0 | 591.7 × 913.7 (1044 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| data0_or_180/data0_or_180 | 35987 | 0 | 149.6 × 23.8 (35987 đọc được header) | mcocr_public_145013aagqw_0.jpg, mcocr_public_145013aagqw_1.jpg, mcocr_public_145013aagqw_10.jpg |
| dataset/text_detector/visualize_imgs | 1155 | 0 | 569.4 × 875.8 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| kie_data/kie_data/images | 1155 | 0 | 768.6 × 1135.5 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| preprocessor/preprocessor/imgs | 1155 | 0 | 569.4 × 875.8 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| rotation_corrector/rotation_corrector/imgs | 1155 | 0 | 581.8 × 908.0 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| rotation_corrector/rotation_corrector/visualize_imgs | 1155 | 0 | 581.8 × 908.0 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| rotation_corrector_kie/rotation_corrector_kie/imgs | 1155 | 0 | 768.6 × 1135.5 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| rotation_corrector_kie/rotation_corrector_kie/visualize_imgs | 1155 | 0 | 1067.2 × 1560.0 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| text_detector/text_detector/visualize_imgs | 1155 | 0 | 569.4 × 875.8 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| text_recognition_mcocr_data/text_recognition_mcocr_data | 6585 | 0 | 185.4 × 28.3 (6585 đọc được header) | mcocr_public_145013aagqw_0.jpg, mcocr_public_145013aagqw_1.jpg, mcocr_public_145013aagqw_10.jpg |
| train_images/train_images | 1155 | 1155 | 760.6 × 1109.0 (1155 đọc được header) | mcocr_public_145013aagqw.jpg, mcocr_public_145013aaprl.jpg, mcocr_public_145013acjke.jpg |
| val_images/val_images | 391 | 0 | 769.5 × 1106.6 (391 đọc được header) | mcocr_val_145114anqqj.jpg, mcocr_val_145114aszbc.jpg, mcocr_val_145114babwd.jpg |

### ID ảnh rỗng — 0

### Nhãn có ID nhưng thiếu file ảnh — 0

### ID ảnh có nhiều file ứng viên — 0

### Ảnh không đọc được — 0

### Nhãn lặp theo ID hoặc file — 0

## D2 — Tính nhất quán của nhãn
- Đã kiểm tra 1155 dòng CSV có schema nhãn.

| category_id | Label gốc | Số lần |
|---|---|---:|
| 15 | SELLER | 1171 |
| 16 | ADDRESS | 1952 |
| 17 | TIMESTAMP | 1347 |
| 18 | TOTAL_COST | 2114 |
| 18 | TOTAL_TOTAL_COST | 1 |

### Không đọc được polygon — 0

### Sai số lượng D2 — 0

### Category không khớp label — 1
- mcocr_train_df.csv:10 — img_id='mcocr_public_145013kzjew.jpg', vị trí=4, category_id=18, label='TOTAL_TOTAL_COST', text='TỔNG TIỀN PHẢI T.TOÁN'

## D3 — Số dòng và ví dụ
- Mẫu số: 1155 ảnh train đã ghép với CSV.
- Ví dụ theo y tâm rồi x tâm, dòng thiếu polygon xếp cuối.

### SELLER — thiếu 84, 1 dòng 973, 2 dòng 96, 3+ 2
- `mcocr_public_145014btewf.jpg` — ghép: Giảm Thanh Xuân
- `mcocr_public_145014yhorz.jpg` — ghép: VINMART TÊN ĐẠI LÝ: TỔ 7 KHU MINH TIẾN A, P.CA
- `mcocr_public_145013aagqw.jpg` — ghép: WWW.UNIQLO.COM UNIQLO

### ADDRESS — thiếu 78, 1 dòng 591, 2 dòng 135, 3+ 351
- `mcocr_public_145013iadlw.jpg` — ghép: Tang 1, SH42 - Toa K3, Cong trinh chung cu ket hop dich vu tren o dat H-CT2 thuoc Da an Dau tu xay dung Khu nha o Hi Brand tai khu do thi moi Van Phu, P. Phu La, Q. Ha Dong, Tp Ha Moi
- `mcocr_public_145013tljfn.jpg` — ghép: VM+QNH 10604062 Trần Phú Số 1060-1062 Dương Trần Phú TP. Cẩm Phả, Quảng Ninh Thời gian: 20:26 Ngày: 13/08/2020
- `mcocr_public_145013wgrej.jpg` — ghép: Tang 1,SH42 - Toa K3, Cong trinh chung cu ket hop đich vu tren o dat H-CT2 thuoc Du an Dau tu xay dung Khu nha o Hi Brand tai Khu do thi moi Van Phu, P. Phu La, Q. Ha Dong, Tp Ha Noi

### TIMESTAMP — thiếu 67, 1 dòng 928, 2 dòng 108, 3+ 52
- `mcocr_public_145013cawuf.jpg` — ghép: Ngày tháng năm 31.032019 Giờ vào: 14-21 Giờ ra: 14422
- `mcocr_public_145013crgek.jpg` — ghép: 06.04.2019 Ngày: 12.16 12.16 Giờ ra: Giờ vào:
- `mcocr_public_145014dplaq.jpg` — ghép: Ngày: 21.04.2019 Giờ vào: 09,25 Giờ ra: 09:26
- `mcocr_public_145014ftlgi.jpg` — ghép: 31.03.2019 Ngày: 08:52 Giờ ra: 08.52 Giờ vào:
- `mcocr_public_145014pstow.jpg` — ghép: 21.04.2019 Ngày: Giờ ra: 10.31 10.30 Giờ vào:

### TOTAL_COST — thiếu 74, 1 dòng 106, 2 dòng 955, 3+ 20

### Phân nhóm TOTAL_COST
- Mỗi ảnh thuộc một nhóm theo thứ tự ưu tiên dưới đây. Nhóm Khác gồm cả ảnh thiếu trường.
- Các tỷ lệ lẻ có thể lệch 0,1 điểm phần trăm khi cộng do làm tròn.
- **Tách dòng từ khóa và số**: 880/1155 (76.2%).
  - `mcocr_public_145013aagqw.jpg` — ghép: Tổng cộng 2,442,000
    1. Tổng cộng
    2. 2,442,000
  - `mcocr_public_145013aaprl.jpg` — ghép: TỔNG TIỀN PHẢI T.TOÁN 81.302
    1. TỔNG TIỀN PHẢI T.TOÁN
    2. 81.302
  - `mcocr_public_145013acjke.jpg` — ghép: TỔNG TIỀN PHẢI T.TOÁN 52.700
    1. TỔNG TIỀN PHẢI T.TOÁN
    2. 52.700
- **Cùng dòng từ khóa và số**: 12/1155 (1.0%).
  - `mcocr_public_145013eknsk.jpg` — ghép: Tong so tien thanh toan: 36,490.00
    1. Tong so tien thanh toan: 36,490.00
  - `mcocr_public_145013ezyfw.jpg` — ghép: Tổng giá trị TT: 145,880
    1. Tổng giá trị TT: 145,880
  - `mcocr_public_145013jzyzz.jpg` — ghép: Tong so tien thanh toan: 27,291.20
    1. Tong so tien thanh toan: 27,291.20
- **Chỉ có số**: 17/1155 (1.5%).
  - `mcocr_public_145013bldqx.jpg` — ghép: 000 66
    1. 000 66
  - `mcocr_public_145013cdjax.jpg` — ghép: 6.500.00
    1. 6.500.00
  - `mcocr_public_145013djwis.jpg` — ghép: 73,500
    1. 73,500
- **Khác**: 246/1155 (21.3%).
  - `mcocr_public_145013ahfqj.jpg` — ghép: Tiền Thanh Toán
    1. Tiền Thanh Toán
  - `mcocr_public_145013aqeha.jpg` — ghép: TỔNG TIỀN PHẢI T.TOÁN
    1. TỔNG TIỀN PHẢI T.TOÁN
  - `mcocr_public_145013aqosh.jpg` — ghép: 7.800 HỒNG TIẾN PHẢI T.TOÁN
    1. 7.800
    2. HỒNG TIẾN PHẢI T.TOÁN
- TIMESTAMP, có giờ hh:mm: 886/1088 (81.4%)
- TIMESTAMP, có chữ Ngày hoặc Giờ: 880/1088 (80.9%)

### Số dòng theo từng ảnh
| ID ảnh | SELLER | ADDRESS | TIMESTAMP | TOTAL_COST |
|---|---:|---:|---:|---:|
| mcocr_public_145013aagqw.jpg | 2 | 4 | 3 | 2 |
| mcocr_public_145013aaprl.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013acjke.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013adyee.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013aedmq.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013aeriv.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145013ahfqj.jpg | 1 | 1 | 5 | 1 |
| mcocr_public_145013aisfu.jpg | 2 | 2 | 0 | 2 |
| mcocr_public_145013alpyf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013alybg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013amzul.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013anmiz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013apigo.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013aqeha.jpg | 0 | 0 | 1 | 1 |
| mcocr_public_145013aqosh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013arxqp.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013atlmq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013atnil.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013aukcu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013auohz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013avtwc.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145013awcbh.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145013azaup.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bajyy.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013bchvc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bcovr.jpg | 0 | 2 | 1 | 2 |
| mcocr_public_145013bdnvs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bfddt.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013bgfxq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bjvsn.jpg | 1 | 2 | 0 | 1 |
| mcocr_public_145013bkcgv.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013blbqm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bldqx.jpg | 0 | 0 | 0 | 1 |
| mcocr_public_145013blmgu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bomoz.jpg | 0 | 1 | 0 | 2 |
| mcocr_public_145013borvc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bpcpt.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013bsywa.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bvmvl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bxoir.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013bybgv.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013bykuv.jpg | 1 | 1 | 3 | 2 |
| mcocr_public_145013bynnh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013byufi.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013cawuf.jpg | 1 | 1 | 6 | 2 |
| mcocr_public_145013cdjax.jpg | 0 | 1 | 1 | 1 |
| mcocr_public_145013cezfv.jpg | 1 | 0 | 1 | 0 |
| mcocr_public_145013cgpey.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cgpoh.jpg | 1 | 2 | 2 | 3 |
| mcocr_public_145013chgcz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013cixex.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ckcsv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ckejs.jpg | 1 | 1 | 1 | 0 |
| mcocr_public_145013ckwpd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013cleap.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013clfsp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cllbf.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145013clltn.jpg | 1 | 1 | 0 | 3 |
| mcocr_public_145013cmeru.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145013cnknh.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145013coalz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cqpwh.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013crgek.jpg | 1 | 1 | 6 | 2 |
| mcocr_public_145013crqqo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013crsoa.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cuilp.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145013cuwqi.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013cuztb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cxcei.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cxgot.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013cxtop.jpg | 1 | 0 | 2 | 2 |
| mcocr_public_145013dcdmv.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013dcqda.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013ddcph.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013dfzcb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013dhnii.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013dhzmu.jpg | 0 | 0 | 0 | 1 |
| mcocr_public_145013djwis.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013dkfnl.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013dkgbh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013dnwxv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013doybn.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145013drlui.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013dsaix.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013dtobm.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013dwbmu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013dxavh.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013dxngu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013dxysa.jpg | 0 | 2 | 1 | 2 |
| mcocr_public_145013dylla.jpg | 1 | 3 | 0 | 2 |
| mcocr_public_145013ebiff.jpg | 1 | 4 | 2 | 0 |
| mcocr_public_145013ecfzg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013eekwk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013egelf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013egffi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013eicdg.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145013eituj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013eknsk.jpg | 2 | 3 | 1 | 1 |
| mcocr_public_145013emvhs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013esetg.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145013euvfm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013eygxv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013eyjmn.jpg | 0 | 1 | 4 | 2 |
| mcocr_public_145013ezyfw.jpg | 0 | 1 | 1 | 1 |
| mcocr_public_145013famty.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013fcovi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013fctzg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013fibim.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013fiibr.jpg | 1 | 0 | 2 | 2 |
| mcocr_public_145013fkkfr.jpg | 2 | 3 | 1 | 1 |
| mcocr_public_145013fomil.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145013fonbk.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013fpcxy.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013fskld.jpg | 1 | 2 | 2 | 2 |
| mcocr_public_145013fwuow.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013fxcgs.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013fybvq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013geohx.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013geoih.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013gguch.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013giwqv.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145013gklzz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013goyhg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013guoun.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013gxbkt.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013haeps.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013hewxu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013hfchp.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145013hfxkr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013hgrpn.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013hopjk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013hrtto.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013hvjbj.jpg | 1 | 3 | 4 | 2 |
| mcocr_public_145013hzddg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013iadlw.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145013ibbrd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013iblsz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013idboz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013idjei.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013iesjs.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013ifdaj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ihpxr.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013iijxa.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013ilier.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013imbop.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145013imsqw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013inxnt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ipoka.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013isfbd.jpg | 2 | 1 | 2 | 2 |
| mcocr_public_145013itmvi.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013itpoe.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013itqit.jpg | 1 | 3 | 3 | 0 |
| mcocr_public_145013iulwh.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013iurdz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013iyqnr.jpg | 1 | 2 | 1 | 1 |
| mcocr_public_145013jcwbe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013jechb.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013jgdys.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013jhxzq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013jiksh.jpg | 1 | 2 | 1 | 1 |
| mcocr_public_145013jjaqc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013joykg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013jtjmc.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013jwjnj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013jyghf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013jyzhp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013jzyzz.jpg | 2 | 1 | 1 | 1 |
| mcocr_public_145013kacze.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013kaedt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013kbhkb.jpg | 2 | 2 | 4 | 2 |
| mcocr_public_145013kcxya.jpg | 0 | 0 | 0 | 1 |
| mcocr_public_145013kfxqd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013kgaqa.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013kgypr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013kokcl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013kqcxc.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013kwckq.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013kwwha.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013kyyit.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013kzjew.jpg | 1 | 1 | 1 | 0 |
| mcocr_public_145013laiap.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013laizk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013lbslf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013lisnd.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145013lkorp.jpg | 0 | 1 | 0 | 0 |
| mcocr_public_145013lkpwc.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145013lkqkg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013lmhud.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145013lmjqa.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013lozjt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013lplfx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013lrksq.jpg | 0 | 0 | 2 | 1 |
| mcocr_public_145013lukaj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013luuro.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013lxdbt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013lxunp.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013mbytl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013mctzs.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013mfogg.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013mmpgk.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013moepq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013mqmzy.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013msokr.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145013mwcaz.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145013mwqpu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013mylmw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013mzyyu.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013nbiie.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013ndqdl.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145013nfkiq.jpg | 2 | 1 | 1 | 1 |
| mcocr_public_145013ngzwi.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013niqeq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013njeuf.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013njyzj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013nkpao.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013nnlba.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013nnxlz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013nsktd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013nsnnh.jpg | 2 | 2 | 4 | 2 |
| mcocr_public_145013nvoah.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013nwbcg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013nwgha.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013nwksx.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145013ogvmp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ogxhv.jpg | 1 | 0 | 1 | 1 |
| mcocr_public_145013ohrly.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013onyrj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013otehh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013otqcx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013oxnpr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ozjnr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013pbggg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013pedoz.jpg | 2 | 2 | 4 | 3 |
| mcocr_public_145013pkqci.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013plnfr.jpg | 1 | 1 | 5 | 2 |
| mcocr_public_145013pnbza.jpg | 2 | 3 | 3 | 2 |
| mcocr_public_145013pqnzb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ptdjx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013puwmb.jpg | 2 | 3 | 4 | 2 |
| mcocr_public_145013pvwgq.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013pytgf.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013pzwfd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013qbpjw.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013qeejy.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013qigez.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013qikxs.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013qiyft.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013qlpau.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013qmuqc.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013qqkij.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013qrpce.jpg | 2 | 2 | 2 | 3 |
| mcocr_public_145013qujjw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013qvqeu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013qvyzw.jpg | 0 | 0 | 0 | 1 |
| mcocr_public_145013qwmeo.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013qxxxo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ramij.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rcioe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rfcrv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rhwvu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rmrji.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rnpjm.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013rpxpi.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013rqfec.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145013rrmow.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rtjsr.jpg | 0 | 1 | 1 | 1 |
| mcocr_public_145013rttzk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013rtwyd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013rywqy.jpg | 0 | 2 | 1 | 2 |
| mcocr_public_145013sagoy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013satyz.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013sbulh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013sbvwi.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013scuxn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013seqfm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013shcxo.jpg | 2 | 3 | 4 | 2 |
| mcocr_public_145013shecj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013shpih.jpg | 2 | 1 | 2 | 2 |
| mcocr_public_145013sihqk.jpg | 2 | 3 | 4 | 2 |
| mcocr_public_145013skwtp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013snoxg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013sommy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013sqona.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013sqwxo.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013srvjw.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013sscqf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013sxjox.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013syjan.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013tafca.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013tcvim.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013tffpu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013tgayt.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145013tifph.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013tlipr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013tljfn.jpg | 1 | 5 | 0 | 0 |
| mcocr_public_145013tmibr.jpg | 2 | 2 | 2 | 2 |
| mcocr_public_145013tmshn.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013tnlbk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013tumhj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013tupze.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013tvyce.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013udktj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013uexmk.jpg | 2 | 2 | 2 | 3 |
| mcocr_public_145013ufbki.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013uixud.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013unjxn.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013uomce.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013uqtmx.jpg | 1 | 1 | 1 | 18 |
| mcocr_public_145013utfgs.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013uwdpy.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013vbjnr.jpg | 1 | 0 | 1 | 1 |
| mcocr_public_145013vcpta.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145013vfius.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013vgvpe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013vilkn.jpg | 0 | 0 | 2 | 4 |
| mcocr_public_145013vmxho.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013vmzzn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013vnlnm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013vpqnu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013vtqrc.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145013vullg.jpg | 2 | 2 | 2 | 3 |
| mcocr_public_145013vviou.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013vxrqg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013wacye.jpg | 2 | 1 | 4 | 2 |
| mcocr_public_145013waefm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wdcqs.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145013wdwok.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wgrej.jpg | 2 | 5 | 1 | 2 |
| mcocr_public_145013wjlkq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wjnhn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wkuuf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wokiq.jpg | 2 | 5 | 1 | 2 |
| mcocr_public_145013wraxn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wrrom.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013wrunk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013wuprd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013wwkrv.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013xafsi.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013xaojq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013xbegl.jpg | 2 | 2 | 2 | 2 |
| mcocr_public_145013xczvp.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145013xtskr.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013xyaln.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013xzfut.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013xzsri.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013yavpz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013ycbtn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013yewns.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013yhzdy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013yinzr.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145013yjpdv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013ykdsv.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013ypdox.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013yqmqe.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013ywtjf.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145013ywvkx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013yzczt.jpg | 1 | 0 | 0 | 2 |
| mcocr_public_145013zcfau.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145013zcscc.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013zftfo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013zguhy.jpg | 0 | 0 | 2 | 2 |
| mcocr_public_145013zhiwi.jpg | 2 | 1 | 1 | 2 |
| mcocr_public_145013zlljn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013zpqsi.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013zpvng.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145013zridb.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145013zrrly.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013zufms.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145013zykbw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014abbay.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014acbrl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014aclha.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014aecqi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014aglyp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ahsfe.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014aixgf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ajgaf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ajgqu.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014ajita.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ancat.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014anjdg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ansoe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014apodg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014aprcw.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014aqeur.jpg | 2 | 1 | 4 | 2 |
| mcocr_public_145014aqymg.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014armln.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145014atzjl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014auskb.jpg | 2 | 3 | 1 | 2 |
| mcocr_public_145014avkgm.jpg | 1 | 1 | 0 | 3 |
| mcocr_public_145014avuac.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014awmql.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014awmyq.jpg | 0 | 2 | 3 | 2 |
| mcocr_public_145014awwfw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014awxdd.jpg | 2 | 3 | 1 | 1 |
| mcocr_public_145014ayhsu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ayyud.jpg | 2 | 1 | 1 | 2 |
| mcocr_public_145014bbnco.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014bcbgu.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014bdeah.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145014beisj.jpg | 2 | 1 | 2 | 2 |
| mcocr_public_145014bfesf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014bfwhz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014bjahl.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014blxif.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014bnscr.jpg | 1 | 3 | 3 | 0 |
| mcocr_public_145014bokrq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014bpeci.jpg | 1 | 1 | 3 | 2 |
| mcocr_public_145014bphyw.jpg | 2 | 2 | 2 | 2 |
| mcocr_public_145014bpohg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014bqglf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014bqpcb.jpg | 2 | 2 | 4 | 2 |
| mcocr_public_145014bqwna.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014btewf.jpg | 3 | 1 | 2 | 2 |
| mcocr_public_145014btidj.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014btqny.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014buspt.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014bvfay.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014bwelu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014bwuiw.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014bxkli.jpg | 2 | 1 | 0 | 2 |
| mcocr_public_145014bxyhq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014bymkd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014bzkaq.jpg | 1 | 1 | 2 | 0 |
| mcocr_public_145014bznim.jpg | 2 | 1 | 0 | 1 |
| mcocr_public_145014caxiq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014cbbmj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014cbkkn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ccyis.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014cfgdh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014cfgjy.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014cftxo.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014cfwkp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014cgbau.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014cgzmv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014chqzo.jpg | 2 | 2 | 1 | 1 |
| mcocr_public_145014ckynq.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014clbzb.jpg | 1 | 2 | 4 | 2 |
| mcocr_public_145014cmafd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014cmcvj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014cmdbw.jpg | 0 | 0 | 0 | 1 |
| mcocr_public_145014cmghn.jpg | 1 | 1 | 3 | 0 |
| mcocr_public_145014cnkgs.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014cnphh.jpg | 1 | 1 | 1 | 0 |
| mcocr_public_145014cpzwm.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145014cqsoz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014crsgq.jpg | 0 | 2 | 1 | 2 |
| mcocr_public_145014cryzd.jpg | 0 | 0 | 1 | 1 |
| mcocr_public_145014csmbn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014cuqln.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014cwfup.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145014cwifi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014czicu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dcpkd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014depsq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dhiru.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dhito.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dhkqp.jpg | 1 | 3 | 0 | 2 |
| mcocr_public_145014diuoj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014divcp.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014dkbzw.jpg | 1 | 0 | 1 | 1 |
| mcocr_public_145014dkivp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dkmtx.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014dllhs.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014dnwoz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dplaq.jpg | 0 | 1 | 6 | 2 |
| mcocr_public_145014dqjen.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014dqrls.jpg | 1 | 0 | 1 | 1 |
| mcocr_public_145014drgcr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dspwj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dwyzl.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014dxqop.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014dxvde.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014dypib.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014dztik.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014eabnk.jpg | 1 | 2 | 1 | 1 |
| mcocr_public_145014eamas.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ebdtm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ebrwa.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145014ecchz.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014ectxq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014edoty.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014edrhv.jpg | 0 | 1 | 3 | 2 |
| mcocr_public_145014edwpt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014eeksl.jpg | 0 | 0 | 0 | 1 |
| mcocr_public_145014eercq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014egqdh.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014ehtue.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014eilwc.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014ejeba.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ejgcd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ekpfi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ekshr.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014elcju.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014elolx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014emeev.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014emepc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014emexr.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145014emqom.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014enjwd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014enllh.jpg | 1 | 2 | 4 | 2 |
| mcocr_public_145014enxgn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014epafb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014epano.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014epcqx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014epvwk.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014erruh.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014esieu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014etdhs.jpg | 1 | 4 | 2 | 2 |
| mcocr_public_145014etlhn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014etnjz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014etxsp.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014euevz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014euhfv.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014evbnu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014evdcm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014evnmr.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014evoja.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014evpom.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014evqra.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ewdtv.jpg | 0 | 2 | 1 | 2 |
| mcocr_public_145014ewmyb.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014exzpp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014eyfwj.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014ezyfv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fbeqa.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fbixi.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014fcvez.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fdjhi.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fdlxd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fegvz.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014fgfzb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fghbc.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fhbos.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fhfxn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fhimy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fhmjg.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014fiydd.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014fkqug.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fltno.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014foimu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014foulc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fsrkz.jpg | 1 | 3 | 2 | 2 |
| mcocr_public_145014ftgca.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ftlgi.jpg | 1 | 1 | 6 | 2 |
| mcocr_public_145014ftvdj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ftydn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014futkh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fvjus.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fvnus.jpg | 1 | 1 | 2 | 1 |
| mcocr_public_145014fvrpp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014fvwak.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014fxqlw.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014fzozs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gcmnd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gcszj.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014gcycl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gfgse.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gflyd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ghnst.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014ghudu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014giqwv.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145014gjtjf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gkduf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gkruw.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gkura.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014glqgm.jpg | 1 | 0 | 0 | 2 |
| mcocr_public_145014gmjkd.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014gmvig.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gndox.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gniax.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gobol.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gobum.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gqaum.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gqlrt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gqqnf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gsbke.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gvogn.jpg | 1 | 2 | 1 | 1 |
| mcocr_public_145014gvuhh.jpg | 2 | 2 | 0 | 2 |
| mcocr_public_145014gwllr.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014gxgwj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014gylsk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014haprd.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014hbjul.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hcbdo.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145014hcsva.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hdevu.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014hdquz.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014heqey.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014hexbx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hjsxj.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014hmdtg.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014hngaw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hngsl.jpg | 1 | 2 | 0 | 2 |
| mcocr_public_145014howdt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hpdwx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hpikq.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145014hpkhf.jpg | 0 | 1 | 2 | 3 |
| mcocr_public_145014hrvjc.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014htnck.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014huitj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014huwgv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hwaqw.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014hxlhz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hxoeu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hxpcf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014hyfyd.jpg | 1 | 1 | 1 | 3 |
| mcocr_public_145014ibokx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014idfgg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014idiie.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014idsgm.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014igwbv.jpg | 1 | 4 | 3 | 2 |
| mcocr_public_145014ihdjg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ihyqu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014iidaa.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ikibc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ikozz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014iksot.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014imncc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014imqdy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014iqlqw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014irdab.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014irdem.jpg | 1 | 3 | 4 | 2 |
| mcocr_public_145014iriei.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014irkqn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014itwqb.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145014iueod.jpg | 0 | 3 | 1 | 1 |
| mcocr_public_145014ivclx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ivlka.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014iwhec.jpg | 0 | 0 | 0 | 0 |
| mcocr_public_145014iwkki.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014iwlls.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014iwujb.jpg | 0 | 1 | 1 | 1 |
| mcocr_public_145014izcur.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145014iznli.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jakjq.jpg | 1 | 2 | 1 | 3 |
| mcocr_public_145014jbchc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jcmch.jpg | 2 | 3 | 4 | 2 |
| mcocr_public_145014jcwux.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145014jfncf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jfoxg.jpg | 2 | 1 | 2 | 2 |
| mcocr_public_145014jfyvi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jggjq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jgrti.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jgtbj.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014jhuyg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jiwoe.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014jixhn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jizcq.jpg | 1 | 1 | 1 | 3 |
| mcocr_public_145014jkafe.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014jkegi.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014jlxnp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jndnz.jpg | 0 | 0 | 0 | 0 |
| mcocr_public_145014jpdxp.jpg | 2 | 2 | 0 | 2 |
| mcocr_public_145014jpzwu.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145014jqbse.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014jqlcm.jpg | 2 | 2 | 2 | 0 |
| mcocr_public_145014jqtcw.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145014jvifr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014jvwce.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145014jxscx.jpg | 2 | 1 | 1 | 1 |
| mcocr_public_145014jxwwm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kbcho.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014kbzqa.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014kcbzk.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014kdvhb.jpg | 0 | 2 | 3 | 3 |
| mcocr_public_145014keyfh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kfgle.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kgyki.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014khqqq.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014khrvg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014khxoz.jpg | 2 | 1 | 1 | 2 |
| mcocr_public_145014kljgu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014klkcx.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014klyxi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014knafb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kncdk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kogop.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014kolbk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kplqb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kpsgk.jpg | 0 | 1 | 2 | 2 |
| mcocr_public_145014kscfa.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ksyep.jpg | 2 | 5 | 1 | 2 |
| mcocr_public_145014ktane.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kupdx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kuxpu.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014kvcfd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014kvqte.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014kvtrh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kxqtn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014kyxew.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014kzoxh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014lbrqe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lbzhz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lcffb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ldvxl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lesir.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lfctk.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014lfihs.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145014lijow.jpg | 2 | 3 | 4 | 2 |
| mcocr_public_145014lisam.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ljxit.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lkccn.jpg | 1 | 2 | 2 | 3 |
| mcocr_public_145014lkoul.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014llqzl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lmarv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lohnm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lopme.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014lpghh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lqgzd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014lqokm.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014lqzdv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lrken.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lshmg.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014ltjcp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ltwth.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014luapg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014lukeo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lwhgn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lwrxk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014lwxal.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014lxhnj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014maadf.jpg | 2 | 1 | 2 | 2 |
| mcocr_public_145014mbvkd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mcvls.jpg | 2 | 3 | 1 | 2 |
| mcocr_public_145014mdhan.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mdljs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mfmvh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mgasx.jpg | 1 | 5 | 2 | 2 |
| mcocr_public_145014mgcfg.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014mghmv.jpg | 1 | 3 | 1 | 0 |
| mcocr_public_145014miikd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mikss.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014miwkj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mjfti.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mjhvf.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014mjzwg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014mmnhi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mmuxs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mntfs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mnwlg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014mnwrz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014motth.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145014mpahy.jpg | 1 | 2 | 2 | 2 |
| mcocr_public_145014mppzy.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014mprun.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mpsud.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014msalk.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014mspcw.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014mtbhi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mtdoy.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014mthgu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014mudmu.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014muozt.jpg | 0 | 1 | 2 | 1 |
| mcocr_public_145014muzpf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014mvpzk.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145014mwhyh.jpg | 1 | 2 | 1 | 25 |
| mcocr_public_145014mxcxa.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014mxrld.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014mzlbz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014mzrbm.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014nasdz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nazga.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nbtki.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014nccit.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ncpxq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ndurw.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014nerzt.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014neytd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ngihg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nhvqt.jpg | 1 | 2 | 4 | 2 |
| mcocr_public_145014niegm.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nircs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014njsyx.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nkquo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nmqkb.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014noddg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014npyol.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nqpwx.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nrger.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nrlra.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nsqiz.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014nsrnp.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014nssmi.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014nuhli.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014nuiop.jpg | 2 | 3 | 2 | 2 |
| mcocr_public_145014nukhy.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014nwfmm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nwpjb.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014nxeuq.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014nxuwg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014nykks.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nymps.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014nzgjm.jpg | 2 | 1 | 1 | 3 |
| mcocr_public_145014oaduc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014obtof.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014ocmco.jpg | 1 | 2 | 1 | 1 |
| mcocr_public_145014ocyhh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014odboi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ofcbe.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014ofdxo.jpg | 2 | 2 | 2 | 2 |
| mcocr_public_145014ofqlt.jpg | 2 | 1 | 2 | 3 |
| mcocr_public_145014ofrbt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ogron.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ohtbh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014oiwct.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014ojewe.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ojudj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014okiuq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014okszg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014okzcs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ompih.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014omzxy.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014onmxs.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014onrob.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014oogiy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014oorxd.jpg | 1 | 3 | 2 | 2 |
| mcocr_public_145014ooznt.jpg | 1 | 0 | 0 | 1 |
| mcocr_public_145014oqflg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014orfyr.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014orisb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014otrlb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014owdgs.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014owkmp.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014owowx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014oxghl.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ozfbe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014paioy.jpg | 2 | 4 | 1 | 1 |
| mcocr_public_145014pbtzz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pcsfj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014pdqkk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014pevvt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pfcua.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pfjsu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pgkzd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014phbcu.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014phmqt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014phuqi.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014pjtlz.jpg | 2 | 3 | 2 | 2 |
| mcocr_public_145014pkgap.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014plbzo.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014plodi.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014pmcli.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pmuou.jpg | 2 | 1 | 2 | 3 |
| mcocr_public_145014pnuud.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pomqp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ppfqq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014pstow.jpg | 1 | 1 | 6 | 2 |
| mcocr_public_145014ptuuq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014pudoo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pvsrm.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014pwhor.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014pxnrk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014pyhgf.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014pyikk.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014pzlbd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qajwu.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145014qaueg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014qawzo.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145014qbdep.jpg | 2 | 1 | 1 | 1 |
| mcocr_public_145014qbucx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qcesc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qcume.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014qcxwq.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014qgcwi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qifdw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qikqz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qjkba.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qlemc.jpg | 0 | 0 | 2 | 2 |
| mcocr_public_145014qmagv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qmchf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qmicf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qoaez.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qodwj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qofcz.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014qojtz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qozsl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qrfai.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014quwvb.jpg | 2 | 4 | 1 | 2 |
| mcocr_public_145014qwikh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014qxkke.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014qyfft.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rczsi.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rdcoj.jpg | 1 | 3 | 3 | 0 |
| mcocr_public_145014rdhuo.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rfvhh.jpg | 1 | 3 | 3 | 0 |
| mcocr_public_145014rijtj.jpg | 1 | 2 | 2 | 2 |
| mcocr_public_145014rkuyh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rmhwd.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145014rnzgt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014rotwn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rpcdh.jpg | 2 | 3 | 1 | 2 |
| mcocr_public_145014rpmsm.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rppvz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rqund.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145014rrbnn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rrfit.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014rsbuj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rshbs.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rsxlc.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rtorl.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014ruiqd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014rvbhf.jpg | 2 | 5 | 1 | 2 |
| mcocr_public_145014rvwat.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014rwzyq.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014rxymg.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014ryyyw.jpg | 1 | 2 | 2 | 2 |
| mcocr_public_145014rzbtj.jpg | 1 | 1 | 4 | 2 |
| mcocr_public_145014sabav.jpg | 1 | 1 | 4 | 3 |
| mcocr_public_145014scxqk.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014seogk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014sfcjb.jpg | 1 | 0 | 0 | 2 |
| mcocr_public_145014sfktp.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014sftbp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014sgzjh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014shmit.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014shwyh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014skpym.jpg | 2 | 3 | 4 | 2 |
| mcocr_public_145014skzzh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014slmit.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014slzwi.jpg | 1 | 2 | 2 | 2 |
| mcocr_public_145014smasw.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014sncle.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014snrrj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014sprsy.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014sqltv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ssrmo.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014swnex.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014sxfmn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014sydpm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tbhtz.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014tckwp.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014tecsd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tetea.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tfbnr.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014tfdcx.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014tiglg.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014tihfn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tkdal.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tkpbp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tkueb.jpg | 2 | 0 | 1 | 2 |
| mcocr_public_145014tmkco.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014tnnoi.jpg | 1 | 1 | 2 | 0 |
| mcocr_public_145014tobyw.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014toiko.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014tpwuk.jpg | 1 | 0 | 0 | 0 |
| mcocr_public_145014tshzk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tsvjp.jpg | 1 | 3 | 3 | 0 |
| mcocr_public_145014ttaic.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ttrrd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014tugre.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014tvfga.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014twoee.jpg | 0 | 0 | 1 | 0 |
| mcocr_public_145014tzbvy.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014uabqc.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014uagtj.jpg | 0 | 2 | 1 | 2 |
| mcocr_public_145014uavtd.jpg | 1 | 3 | 3 | 0 |
| mcocr_public_145014ubcjg.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014ubmpt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ubwmd.jpg | 1 | 1 | 2 | 0 |
| mcocr_public_145014udhjy.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014udqjt.jpg | 1 | 2 | 2 | 2 |
| mcocr_public_145014uevcn.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014ufyxi.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014ugcvq.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014ugdwd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uilmf.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uilrh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uimoq.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014ukewl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014umhqi.jpg | 0 | 3 | 2 | 2 |
| mcocr_public_145014umwey.jpg | 2 | 1 | 1 | 1 |
| mcocr_public_145014unbru.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014upass.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014upely.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uqaia.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uqaoc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uqhki.jpg | 1 | 0 | 1 | 0 |
| mcocr_public_145014urapv.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014urzox.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014uvxyx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uwjom.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014uxlol.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014uzdqt.jpg | 1 | 3 | 3 | 2 |
| mcocr_public_145014vauus.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014vaxiy.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014vdyar.jpg | 0 | 0 | 1 | 1 |
| mcocr_public_145014vfape.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014vfxry.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145014vhiaa.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014vitnu.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014vizbq.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014vjcbu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vjvjt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vkdhy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vnfrc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vnsjq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014voijl.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014vpjby.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vpysr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vrbsr.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014vtqgy.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014vtyrp.jpg | 1 | 2 | 0 | 1 |
| mcocr_public_145014vvmgm.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014vwnco.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014vxrob.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vymtd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014vyosv.jpg | 0 | 0 | 1 | 2 |
| mcocr_public_145014wbfza.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014wbhzq.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014wbnwu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wbtei.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014wcjoc.jpg | 1 | 4 | 4 | 2 |
| mcocr_public_145014wcltx.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014wcrlk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014wdhcw.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014wdzrp.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wejxq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wgbsx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wgexm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wgimk.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014wgjvg.jpg | 2 | 5 | 1 | 2 |
| mcocr_public_145014whgiz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014wjhib.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014wkdkh.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014wkmws.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014wmjil.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wmrqi.jpg | 2 | 1 | 2 | 2 |
| mcocr_public_145014wnpbo.jpg | 0 | 0 | 0 | 2 |
| mcocr_public_145014woqkn.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014wowmj.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014wplip.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014wpnpe.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wpplc.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014wrzex.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wscvw.jpg | 1 | 1 | 2 | 0 |
| mcocr_public_145014wvmqh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wvxfq.jpg | 0 | 1 | 2 | 2 |
| mcocr_public_145014wwevk.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wxpyg.jpg | 1 | 2 | 0 | 2 |
| mcocr_public_145014wxzpz.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wyctr.jpg | 2 | 4 | 1 | 2 |
| mcocr_public_145014wymgj.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014wywkr.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014wzcxq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xajzl.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014xaqvy.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xbjfb.jpg | 0 | 0 | 1 | 0 |
| mcocr_public_145014xbkfz.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xcxaw.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145014xdscr.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xdscy.jpg | 0 | 2 | 2 | 0 |
| mcocr_public_145014xdtdp.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014xfcbh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xglvf.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xgpwb.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014xhzbt.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xinpg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xjfxx.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014xkqax.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xkuxu.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xlpvu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xmngo.jpg | 2 | 1 | 1 | 2 |
| mcocr_public_145014xnezl.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xooen.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014xozig.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xpidv.jpg | 0 | 3 | 4 | 0 |
| mcocr_public_145014xpucl.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xpuhm.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xqbce.jpg | 1 | 0 | 1 | 2 |
| mcocr_public_145014xsefn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xsppi.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xtcll.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xubtk.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xvwfa.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xwajt.jpg | 1 | 1 | 0 | 1 |
| mcocr_public_145014xxdnm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xxdza.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xxiyx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xxqwv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014xyqra.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014xyzwl.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xzfyh.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014xzqlh.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014yaivb.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014ybclw.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ybodg.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yccar.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ycgki.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ychqi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yfexx.jpg | 1 | 1 | 2 | 0 |
| mcocr_public_145014yfnqu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yhgfq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yhorz.jpg | 3 | 1 | 3 | 0 |
| mcocr_public_145014yibwb.jpg | 1 | 2 | 0 | 2 |
| mcocr_public_145014yiovk.jpg | 0 | 3 | 1 | 2 |
| mcocr_public_145014yiufn.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yivlq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yjdpq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yjivr.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yjrsk.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014ykqth.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yltna.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ymhqd.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014yngbg.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ynigt.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yphuv.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ypjsx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yqlhe.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014yrxvd.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yryue.jpg | 2 | 2 | 2 | 2 |
| mcocr_public_145014ysbpa.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014ytzcj.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014ywhyw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ywmiq.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014yworm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ywtoy.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014yxijr.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014yxiox.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zbpki.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014zckhw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zcoyr.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014zdfgy.jpg | 1 | 3 | 2 | 0 |
| mcocr_public_145014zfite.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014zgsjb.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zhaaz.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014zibrj.jpg | 1 | 1 | 0 | 2 |
| mcocr_public_145014ziulw.jpg | 2 | 5 | 2 | 2 |
| mcocr_public_145014zjcdx.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zkhdi.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zkxjr.jpg | 0 | 0 | 1 | 0 |
| mcocr_public_145014zmplv.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014zncnq.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014znijb.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014zoebw.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014zoocd.jpg | 1 | 3 | 1 | 1 |
| mcocr_public_145014zorzw.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zppme.jpg | 0 | 1 | 1 | 2 |
| mcocr_public_145014zqkgu.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zqocc.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014zqryn.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014zrswr.jpg | 2 | 2 | 1 | 2 |
| mcocr_public_145014zsdex.jpg | 1 | 1 | 1 | 1 |
| mcocr_public_145014zsgzm.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zstox.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zstut.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014zsypc.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014ztmap.jpg | 1 | 3 | 1 | 2 |
| mcocr_public_145014zuarq.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014zvjqh.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zvrla.jpg | 1 | 2 | 1 | 2 |
| mcocr_public_145014zwyas.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zxdlo.jpg | 1 | 1 | 2 | 2 |
| mcocr_public_145014zxrle.jpg | 1 | 1 | 1 | 2 |
| mcocr_public_145014zzzej.jpg | 1 | 1 | 1 | 2 |

## D4 — EXIF Orientation khác 1: 0 ảnh
- So số điểm polygon nằm trong biên và kích thước ghi trong nhãn. Nếu cả hai hệ cùng khớp biên, không kết luận chỉ dựa vào biên.

## Chất lượng và trùng ảnh train có nhãn
- n=1155, min=0.1341, trung vị=0.699, max=0.9069, ngoài [0,1]=0. Khoảng trái đóng, khoảng cuối gồm 1: 0.0–0.1: 0, 0.1–0.2: 7, 0.2–0.3: 34, 0.3–0.4: 41, 0.4–0.5: 64, 0.5–0.6: 121, 0.6–0.7: 312, 0.7–0.8: 391, 0.8–0.9: 184, 0.9–1.0: 1.
- Thiếu/không hợp lệ quality: 0
- SHA-256 tệp: 31 nhóm, 36 cặp trên 1155 tệp băm được.
- Ví dụ trùng SHA-256 (tối đa 5 nhóm):
  - train_images/train_images/mcocr_public_145013aaprl.jpg, train_images/train_images/mcocr_public_145014lopme.jpg
  - train_images/train_images/mcocr_public_145013acjke.jpg, train_images/train_images/mcocr_public_145013mwqpu.jpg
  - train_images/train_images/mcocr_public_145013atlmq.jpg, train_images/train_images/mcocr_public_145014irdab.jpg, train_images/train_images/mcocr_public_145014mtbhi.jpg, train_images/train_images/mcocr_public_145014odboi.jpg
  - train_images/train_images/mcocr_public_145013bfddt.jpg, train_images/train_images/mcocr_public_145014wjhib.jpg
  - train_images/train_images/mcocr_public_145013blbqm.jpg, train_images/train_images/mcocr_public_145014mjfti.jpg
- SELLER + TIMESTAMP + TOTAL_COST sau clean mục 8.1: 13 nhóm, 13 cặp trên 967 ảnh đủ ba trường.
- Ví dụ trùng nội dung (tối đa 5 nhóm):
  - mcocr_public_145013aaprl.jpg, mcocr_public_145014lopme.jpg — ('VinCommerce', 'Ngày bán: 14/08/2020 17:23', 'TỔNG TIỀN PHẢI T.TOÁN 81.302')
  - mcocr_public_145013acjke.jpg, mcocr_public_145013mwqpu.jpg — ('VinCommerce', 'Ngày bán: 14/08/2020 16:22', 'TỔNG TIỀN PHẢI T.TOÁN 52.700')
  - mcocr_public_145013bfddt.jpg, mcocr_public_145014wjhib.jpg — ('VinCommerce', 'Ngày bán: 14/08/2020 21:31', 'TỔNG TIỀN PHẢI T.TOÁN 10.000')
  - mcocr_public_145013blbqm.jpg, mcocr_public_145014mjfti.jpg — ('MINIMART ANAN', 'Ngày: 09/08/2020 - 20:46', '63,000 Tổng cộng :')
  - mcocr_public_145013dkgbh.jpg, mcocr_public_145014jkafe.jpg — ('VinCommerce', 'Ngày bán: 15/08/2020 11:04', 'TỔNG TIỀN PHẢI T.TOÁN 25.600')
