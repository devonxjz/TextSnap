# 6. Đánh giá kết quả

## 6.0 Chỉ số

| Bài toán | Chỉ số | Cách tính |
| --- | --- | --- |
| Phát hiện | Precision, Recall, F1 | Ghép một-một khung dự đoán với khung nhãn khi **IoU ≥ 0,5** |
| Phát hiện | **AP50**, **mAP50–95** | Xếp khung theo điểm tin cậy, lấy diện tích dưới đường Precision–Recall ở IoU 0,5, và trung bình trên IoU 0,50–0,95 bước 0,05 |
| Nhận dạng | **CER** | $(S + D + I) / N$: số phép thay, xóa, chèn ký tự chia số ký tự tham chiếu. Chuẩn hóa NFC và khoảng trắng, **giữ** dấu, hoa/thường và dấu câu |
| Nhận dạng | Accuracy toàn chuỗi | Tỷ lệ dòng hoặc từ đọc đúng hoàn toàn |
| Tốc độ | p50 / p95 (ms) | Đo sau khi làm nóng mô hình, trên Intel Core i7-6500U, 2 luồng |

Với ICDAR 2015, các vùng `###` (không đọc được) bị bỏ qua theo giao thức chính thức: dự đoán có trên 50% diện tích nằm trong vùng `###` không bị tính sai.

## 6.1 Chọn cấu hình trên tập phát triển

9 ảnh (3 trang × bản rõ / chữ nhỏ / nhỏ + tối + nhòe), 36 dòng.

| Cấu hình | Recall toàn tập | Recall chữ nhỏ | Recall nhỏ, tối, nhòe | CER | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **960 px (chốt)** | 91,67% | 83,33% | 91,67% | 1,01% | **2.060 / 2.326** |
| 1280 px | 97,22% | 91,67% | 100% | 1,01% | 2.462 / 3.121 |
| 1600 px | 100% | 100% | 100% | 1,23% | 3.385 / 4.477 |
| 960 px + quét lại | 91,67% | 83,33% | 91,67% | 1,01% | 4.046 / 4.927 |
| 960 px + quét lại + tăng nét | 91,67% | 83,33% | 91,67% | 1,01% | 4.572 / 5.527 |

![Recall, CER và p95 của năm cấu hình](diagrams/sprint5-validation.png)

960 px được chọn vì ưu tiên độ trễ cho demo: CER bằng 1280 px, chỉ sót thêm 2/36 khung, nhưng p95 thấp hơn khoảng 25%.

## 6.2 Kết quả trên các tập test

| Tập test | Chỉ số chính | Kết quả |
| --- | --- | --- |
| Văn bản hành chính tiếng Việt (9 trang thật) | CER toàn trang | **13,14%** |
| Ảnh điện thoại (vùng tổng tiền) | Lỗi ký tự | 4 / 79 (CER 5,06%) |
| Trang tổng hợp giữ riêng (4 trang, 17 dòng) | P / R / F1 dòng; CER | 100% / 100% / 100%; **1,21%** |
| SROIE test (12 trang, 612 khung) | AP50 / mAP50–95 phát hiện | **85,43% / 41,92%** |
| ICDAR 2015 ảnh đầy đủ (500 ảnh, 2.077 từ) | P / R / F1 phát hiện từ | 46,62% / 25,90% / 33,30% |
| ICDAR 2015 đầu cuối, không từ điển | P / R / F1 | 24,35% / 13,53% / 17,39% |
| ICDAR 2015 từ cắt sẵn (2.077 crop) | CER; từ đúng | 24,55%; 54,79% (58,31% bỏ qua hoa/thường) |
| Web qua HTTPS (Quick Tunnel) | Gửi ảnh → hiện văn bản, p50 / p95 | 1.919 / 2.208 ms |
| Web localhost | Gửi ảnh → hiện văn bản, p50 / p95 | 1.281 / 1.513 ms |

Trên trang tổng hợp: CER 0% với trang Việt, 2,17% với trang Anh, 1,35% với hai trang song ngữ.

## 6.3 So sánh mô hình phát hiện

| Phương pháp | Tập | Precision@0,5 | Recall@0,5 | F1 | AP50 | mAP50–95 | ms/ảnh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PP-OCRv5 Mobile Det** | SROIE | 92,05% | 88,89% | 90,44% | **85,43%** | **41,92%** | 501 |
| Otsu + đóng hình thái | SROIE | 14,14% | 23,20% | 17,57% | 4,78% | 1,10% | 9 |
| **PP-OCRv5 Mobile Det** | ICDAR 2015 | 46,63% | 25,95% | 33,34% | **16,40%** | **6,30%** | 336 |
| Otsu + đóng hình thái | ICDAR 2015 | 0,94% | 7,99% | 1,68% | 0,074% | 0,022% | 5 |

Phương pháp cổ điển nhanh hơn khoảng 55 lần nhưng không dùng được: phép đóng nối ký tự trong từ chứ không nối được cả dòng, dấu tiếng Việt và nhiễu nền tạo rất nhiều khung giả (17.734 khung trên ICDAR so với 2.077 từ thật). Xem [Hình 1.4](01_tien_xu_ly_anh.md#đối-chứng-cổ-điển-otsu-và-đóng-hình-thái).

So sánh checkpoint nhận dạng (gốc và fine-tune) nằm ở [§5.3](05_mo_hinh_va_huan_luyen.md#53-fine-tune-vietocr-trên-sroie).

## 6.4 So sánh kỹ thuật tiền xử lý

**Bảng 6.6. CER (%) của recognizer theo cách xử lý crop**, 5 trang phát triển, mỗi trang có các biến thể suy giảm:

| Điều kiện | Không xử lý | **Kéo giãn p1–p99** | Logarit | CLAHE | Unsharp mask | Butterworth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sạch | 1,4 | **1,4** | 1,2 | 1,6 | 3,7 | 2,9 |
| Tối 28% | 3,9 | **2,0** | 3,5 | 3,7 | 17,3 | 12,0 |
| Tối 15% | 5,7 | **1,6** | 3,5 | 4,7 | 17,8 | 12,2 |
| Nhòe 3 px | 2,7 | 3,5 | 3,9 | 2,9 | **2,0** | 2,2 |
| Nhỏ, tối và nhòe | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |

- **Kéo giãn tương phản** tốt nhất trên ảnh tối và không làm hại ảnh sạch. Trên mười trang có nhãn, lỗi ảnh tối 15% giảm từ 45 xuống 13, tối 28% từ 36 xuống 16, ảnh sạch giữ nguyên 12/1.008 lỗi. Đây là phép được chọn.
- **Làm nét** (unsharp, Butterworth) chỉ giúp nhẹ khi nhòe 3 px nhưng làm sai dấu trên ảnh sạch và ảnh tối, CER tăng 3–4 lần. Đã loại bỏ.
- **Logarit toàn trang trước detector** cho CER 2,7% trên ảnh tối 15%, kém kéo giãn tại crop (1,6%).

| Cấu hình detector | Recall | CER | p95 |
| --- | ---: | ---: | ---: |
| Không tăng nét | 91,67% | 1,01% | 4.927 ms (có quét lại) |
| Tăng nét Butterworth trước detector | 91,67% | 1,01% | 5.527 ms |

![Vùng chữ tối trước và sau logarit](diagrams/sprint5-dark-preprocessing.png)

## 6.5 Phân tích lỗi

**Bảng 6.7. Ca giới hạn tại 960 px** (một trang 4 dòng, 106 ký tự):

| Điều kiện | Khung khớp | Lỗi ký tự | Cảnh báo |
| --- | ---: | ---: | --- |
| Chữ nhỏ, tối và nhòe | 3/4 | 0/106 | — |
| Nhòe nặng | 0/4 | 105/106 | `image_blurred` |
| Lóa: khối trắng che chữ | 0/4 | 79/106 | — **(sót cảnh báo)** |
| Lóa mềm trên giấy xám | 4/4 | 0/106 | `glare_detected` |
| Che hai dòng cuối | 2/4 | 38/106 | — |
| Trang trắng | 0 dòng | 0 lỗi chèn | `no_text_detected` |
| Xoay 90° | 4/4 | 100/106 | `page_rotated` |
| Xoay 180° | 4/4 | 94/106 | — **(sót cảnh báo)** |
| Xoay 270° | 4/4 | 88/106 | `page_rotated` |

| Nhòe nặng | Lóa che chữ | Xoay 90° | Che hai dòng |
| --- | --- | --- | --- |
| ![](images/results/fail_heavy_blur.png) | ![](images/results/fail_glare_block.png) | ![](images/results/fail_rot90.png) | ![](images/results/fail_occluded.png) |

### Vì sao mô hình tốt hoặc kém

- **Tốt trên tài liệu in một cột** (CER 1,21%, F1 100% trên trang tổng hợp; AP50 85% trên hóa đơn): đây đúng là loại dữ liệu cả hai mô hình được huấn luyện.
- **Kém trên ICDAR 2015** (F1 33%): ảnh cảnh thực có chữ nhỏ, xiên, rời rạc, và nhãn ở **mức từ**. Detector của tài liệu thường gom cả cụm từ thành một dòng, nên IoU với từng từ thấp. CER mức từ đầu cuối lên tới 124,71% vì tính cả từ thừa và từ sót.
- **CER 13% trên văn bản hành chính thật**: trong các ví dụ ở [§4.3](04_dataset.md#43-ví-dụ-hình-ảnh), detector đóng khung cả con dấu, số viết tay ("707", "22") và nét ký trên dấu. Đây là các vùng ngoài phạm vi chữ in nên khó đọc đúng. Cần phân tích lỗi theo từng dòng để biết tỷ lệ chính xác của từng nguyên nhân.
- **Fine-tune cải thiện ít** vì chỉ học lớp cuối với 138 dòng.

### Lỗi thường gặp

1. **Ảnh lật 180°**: detector vẫn tìm đủ khung ngang nên không có tín hiệu rẻ nào để phát hiện. Kết quả là chữ rác mà không có cảnh báo.
2. **Lóa che mất chữ**: khối trắng giống hệt nền giấy, cảnh báo lóa không kích hoạt.
3. **Nhòe nặng**: mất nét thì không phép tăng cường nào khôi phục được. Hệ thống chỉ cảnh báo để người dùng chụp lại.
4. **Sai dấu** khi crop bị làm nét hoặc cắt sát mép trên.
5. **Bỏ sót dòng chữ nhỏ** ở 960 px (3/36 dòng trên tập phát triển).

### Hạn chế của dataset

- Tài liệu có nhãn dòng chủ yếu là **ảnh tổng hợp**. Ngưỡng tiền xử lý và cảnh báo được khớp trên ảnh tổng hợp, chưa hiệu chỉnh trên ảnh điện thoại thật có nhãn.
- Chỉ có **một ảnh điện thoại thật** có nhãn, và 9 trang văn bản hành chính chỉ có bản chép toàn trang (không có khung dòng).
- SROIE là hóa đơn **tiếng Anh**, nên kết quả fine-tune chưa nói lên chất lượng trên tiếng Việt.
- p95 trên tập phát triển 9 ảnh là giá trị lớn nhất, chỉ mang tính sơ bộ.

### Hướng cải thiện

- Thu thập 50–100 ảnh tài liệu tiếng Việt chụp bằng điện thoại, gán nhãn dòng, để hiệu chỉnh lại ngưỡng và đánh giá điều kiện thật.
- Thêm mô hình phân loại hướng trang (0/90/180/270°) để tự xoay ảnh.
- Thêm chỉnh phối cảnh toàn trang khi tìm được bốn góc giấy đáng tin cậy.
- Fine-tune nhiều lớp hơn của VietOCR trên dữ liệu tiếng Việt, có augmentation (xoay nhẹ, nhòe, thay đổi độ sáng).
- Hỗ trợ PDF, bố cục nhiều cột và bảng (xem [plan/SPRINTS.md](plan/SPRINTS.md), Sprint 7–9).

## 6.6 Lệnh tái lập

Chạy từ thư mục gốc. Thư mục `data/` là kết quả cục bộ, không nằm trong Git.

```powershell
# Chuẩn bị SROIE, fine-tune và so sánh detector
.\.venv\Scripts\python.exe -m scripts.prepare_sroie data/sroie_reproduction
.\.venv\Scripts\python.exe -m scripts.train_recognizer --train data/sroie_reproduction/train.json --validation data/sroie_reproduction/validation.json --test data/sroie_reproduction/test.json --output data/sroie_reproduction/run
.\.venv\Scripts\python.exe -m scripts.detection_study --manifest data/sroie_reproduction/test.json
.\.venv\Scripts\python.exe -m scripts.detection_study --icdar-images data/icdar2015_scene/ch4_test_images.zip --icdar-labels data/icdar2015_scene/Challenge4_Test_Task1_GT.zip

# Chọn cấu hình và benchmark
.\.venv\Scripts\python.exe -m scripts.validate_sprint5 > data/sprint5/validation.json
.\.venv\Scripts\python.exe -m scripts.benchmark_ocr --manifest data/sprint5/examples/heldout.json --threads 2 --detector-side 960 --rescan off > data/sprint6/documents.json
.\.venv\Scripts\python.exe -m scripts.benchmark_ocr --icdar-images data/icdar2015_scene/ch4_test_images.zip --icdar-labels data/icdar2015_scene/Challenge4_Test_Task1_GT.zip --threads 2 --detector-side 960 --rescan off > data/sprint6/icdar_scene.json

# Độ trễ web (app đang chạy)
node scripts/benchmark_web.mjs http://127.0.0.1:8000 > data/sprint6/web_local.json
```

Đặt `$env:OMP_WAIT_POLICY = "PASSIVE"` trước khi đo thời gian để số đo ổn định hơn. Danh sách lệnh đầy đủ (kể cả nhận dạng trên Parquet ICDAR) nằm trong [plan/SPRINT5_6_REPORT.md](plan/SPRINT5_6_REPORT.md#4-lệnh-tái-lập).
