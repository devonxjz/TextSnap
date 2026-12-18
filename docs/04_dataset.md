# 4. Dataset

TextSnap là bài toán OCR, gồm hai bài toán con: **phát hiện** vùng chữ và **nhận dạng** chuỗi ký tự. Vì vậy dataset không chia theo "lớp" như bài toán phân loại. Mỗi mẫu là một ảnh kèm danh sách khung chữ (tứ giác) và nội dung chữ trong từng khung. Phần "số lớp" ở cuối tài liệu giải thích cách hiểu tương ứng.

Mỗi bộ dữ liệu được ghim theo revision và SHA-256, nên có thể tải lại đúng bản.

## 4.1 Tổng hợp các bộ dữ liệu

| Bộ | Nguồn | Số ảnh | Kích thước (W × H) | Định dạng | Nhãn | Dùng để |
| --- | --- | ---: | --- | --- | --- | --- |
| **SROIE 2019** (hóa đơn quét) | [jsdnrs/ICDAR2019-SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), rev `bffe40c`, CC BY 4.0 | 43 trang | 439–2.481 × 605–3.508 | JPG | Khung dòng + chữ, 2.304 khung | Fine-tune recognizer, so sánh detector |
| **ICDAR 2015 ảnh đầy đủ** | [dlxjj/ICDAR2015](https://huggingface.co/datasets/dlxjj/ICDAR2015/tree/58ed0792a6cd437674036f21ad0488354eda4387), rev `58ed079` | 500 | 1.280 × 720 | JPG | Tứ giác mức từ, 2.077 từ chấm được | Detection và đánh giá đầu cuối |
| **ICDAR 2015 từ cắt sẵn** | [MiXaiLL76/ICDAR2015_OCR](https://huggingface.co/datasets/MiXaiLL76/ICDAR2015_OCR/tree/7993b8bd9e20756684c97d539f0043923793b1b5), rev `7993b8b` | 2.077 crop | thay đổi theo từ | PNG | Chuỗi ký tự | Recognition độc lập |
| **Văn bản hành chính tiếng Việt** | [nrl-ai/vn-ocr-documents-eval](https://huggingface.co/datasets/nrl-ai/vn-ocr-documents-eval), config `real`, rev `36f3060` | 9 trang | 1.403–1.700 × 1.989–2.431 | PNG | Bản chép toàn trang | CER trên tài liệu tiếng Việt thật |
| **Ảnh điện thoại** | [Wikimedia Commons, Martin Lewison](https://commons.wikimedia.org/wiki/File:Một_tờ_hóa_đơn_ăn_uống_ở_Việt_Nam.jpg), CC BY 2.0 | 1 vùng | 768 × 1.024, cắt 675 × 214 | JPG | Bản chép vùng tổng tiền, 79 ký tự | Kiểm tra trên ảnh chụp thật |
| **Trang tổng hợp** do nhóm tạo | [`scripts/make_baseline_samples.py`](../scripts/make_baseline_samples.py) | 10 trang + biến thể suy giảm | theo cấu hình script | PNG | Khung dòng + chữ, 41 dòng | Chọn cấu hình, kiểm thử hồi quy |

Danh sách chi tiết từng ảnh (hàng, hash, kích thước, số khung) nằm trong [evidence/sroie-selection.json](evidence/sroie-selection.json) và [evidence/vn-scanned-test.json](evidence/vn-scanned-test.json).

## 4.2 Tỉ lệ train / validation / test

| Bộ | Train | Validation | Test | Cách chia |
| --- | ---: | ---: | ---: | --- |
| SROIE (trang) | 23 (53%) | 8 (19%) | 12 (28%) | Theo split gốc và **tên cửa hàng** đã chuẩn hóa, để hóa đơn cùng cửa hàng không rơi vào hai tập. Bỏ trang trùng byte. |
| SROIE (crop dòng cho fine-tune) | 138 | 48 | 72 | Tối đa 6 crop mỗi trang |
| SROIE (khung cho Detection) | 1.245 | 447 | **612** | Toàn bộ khung của 12 trang test |
| Trang tổng hợp | — | 9 ảnh (3 trang × 3 biến thể) | 4 trang giữ riêng | Mọi biến thể của cùng một trang nằm chung một tập |
| ICDAR 2015, vn-ocr, ảnh điện thoại | — | — | toàn bộ | Chỉ dùng để đánh giá, không chạm vào khi chọn cấu hình |

Nguyên tắc: ngưỡng tiền xử lý và độ phân giải detector được chọn **chỉ trên validation**. Tập test được chạy sau khi đã chốt cấu hình.

## 4.3 Ví dụ hình ảnh

**Văn bản hành chính tiếng Việt** (ảnh nguồn, ảnh đưa vào detector, khung dự đoán):

![Quyết định 707](images/results/vn_qd707.png)

![Công văn metro](images/results/vn_metro.png)

**Ảnh chụp điện thoại** (vùng tổng tiền, khung OCR vẽ đè):

![Hóa đơn chụp điện thoại](images/results/mobile_receipt.png)

**Trang tổng hợp có suy giảm** (chữ nhỏ, tối và nhòe):

![Chữ nhỏ, tối và nhòe](images/results/fail_small_dark_blur.png)

> Ví dụ ảnh SROIE và ICDAR 2015 không được lưu trong repo vì giấy phép và dung lượng. Chạy `scripts/prepare_sroie.py` (xem [§6.6](06_danh_gia.md#66-lệnh-tái-lập)) để tải đúng các trang đã ghim.

## 4.4 Quy trình thu thập và kiểm soát

1. **Tải từ Hugging Face** qua API Dataset Viewer hoặc tệp ZIP/Parquet tại revision đã ghim.
2. **Kiểm tra SHA-256** từng ảnh với danh sách ghim. Script dừng lại nếu hash, kích thước hoặc số khung khác.
3. **Ảnh tổng hợp** được vẽ từ văn bản mẫu Việt, Anh và song ngữ bằng font DejaVu Sans. Biến thể suy giảm tạo bằng cách thu nhỏ trang vào khung lớn (chữ nhỏ), nhân độ sáng 0,15–0,28 (tối) và Gaussian blur (nhòe).
4. **Ảnh điện thoại** lấy từ Wikimedia với giấy phép CC BY 2.0, cắt vùng `(19, 800, 694, 1014)` và tự gán bản chép.

## 4.5 Tiền xử lý cơ bản

| Yêu cầu | Cách làm trong TextSnap |
| --- | --- |
| **Resize** | Detector: cạnh dài ≤ 960 px, giữ tỷ lệ, nội suy song tuyến tính. Recognizer: chiều cao 32 px, chiều rộng theo tỷ lệ. |
| **Normalize** | Recognizer chia pixel cho 255 về [0, 1]. Detector dùng chuẩn hóa mean/std trong cấu hình `inference.yml` của PaddleOCR. Văn bản đầu ra chuẩn hóa Unicode NFC. |
| **Tăng cường theo điều kiện ảnh** | Logarit, Retinex, đảo mức xám, kéo giãn tương phản p1–p99. Chi tiết ở [01_tien_xu_ly_anh.md](01_tien_xu_ly_anh.md). |
| **Augmentation** | **Không dùng** khi fine-tune. Lượt fine-tune chỉ huấn luyện lớp chiếu cuối trên đặc trưng đã trích sẵn (xem [05](05_mo_hinh_va_huan_luyen.md)), nên augmentation hình học cần trích lại đặc trưng mỗi epoch và vượt ngân sách CPU. Biến thể suy giảm (tối, nhòe, chữ nhỏ) chỉ dùng để **đánh giá** độ bền, không dùng để huấn luyện. |

## 4.6 "Số lớp" trong bài toán OCR

| Bài toán con | Tương đương với "lớp" |
| --- | --- |
| Phát hiện | 2 lớp theo pixel: **chữ** và **nền**. |
| Nhận dạng | Bảng từ vựng VietOCR: chữ Latin hoa/thường, đầy đủ nguyên âm có dấu tiếng Việt, chữ số, dấu câu, cộng các token đặc biệt (bắt đầu, kết thúc, đệm). Mỗi bước giải mã là một bài toán phân loại trên bảng này. |
| Nhóm đánh giá | Theo ngôn ngữ: **Việt**, **Anh**, **Việt–Anh**. Theo điều kiện ảnh: **rõ**, **tối**, **nhòe**, **chữ nhỏ**, **kết hợp**. |
