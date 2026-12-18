# 7. Đối chiếu yêu cầu đồ án

Bảng dưới đây đối chiếu từng mục trong *Một số yêu cầu đồ án cuối kỳ môn Xử lý ảnh số* với minh chứng trong repo. Cột **Trạng thái**: ✅ đã có, ⚠️ có nhưng còn thiếu sót, ❌ chưa có.

## 1. Dataset hình ảnh thực tế

| Yêu cầu | Trạng thái | Minh chứng |
| --- | :---: | --- |
| Nguồn từ Kaggle/HuggingFace/GitHub hoặc tự thu thập, nêu công cụ và quy trình | ✅ | [§4.1](04_dataset.md#41-tổng-hợp-các-bộ-dữ-liệu), [§4.4](04_dataset.md#44-quy-trình-thu-thập-và-kiểm-soát) |
| Kích thước ảnh (W × H) | ✅ | [§4.1](04_dataset.md#41-tổng-hợp-các-bộ-dữ-liệu) |
| Định dạng (jpg/png) | ✅ | [§4.1](04_dataset.md#41-tổng-hợp-các-bộ-dữ-liệu) |
| Số lớp và ý nghĩa | ✅ | [§4.6](04_dataset.md#46-số-lớp-trong-bài-toán-ocr), diễn giải cho bài toán OCR |
| Tỉ lệ train / validation / test | ✅ | [§4.2](04_dataset.md#42-tỉ-lệ-train--validation--test) |
| Ví dụ hình ảnh minh họa | ⚠️ | [§4.3](04_dataset.md#43-ví-dụ-hình-ảnh) có ảnh văn bản tiếng Việt, ảnh điện thoại và ảnh tổng hợp. **Thiếu ảnh ví dụ SROIE và ICDAR 2015.** |
| Resize, Normalize | ✅ | [§4.5](04_dataset.md#45-tiền-xử-lý-cơ-bản) |
| Augmentation (nếu cần) | ⚠️ | Không dùng khi fine-tune, đã giải thích lý do ở [§4.5](04_dataset.md#45-tiền-xử-lý-cơ-bản) |

## 2. Mô hình xử lý ảnh / nhận dạng

| Yêu cầu | Trạng thái | Minh chứng |
| --- | :---: | --- |
| Ít nhất một thuật toán/mô hình chính | ✅ | Deep Learning: PP-OCRv5 Det, VietOCR. Classical: Otsu, hình thái học, logarit, Retinex FFT, Butterworth ([01](01_tien_xu_ly_anh.md)) |
| Vì sao chọn mô hình | ✅ | [§5.2](05_mo_hinh_va_huan_luyen.md#52-vì-sao-chọn-hai-mô-hình-này) |
| Input–output của mô hình | ✅ | [§5.1](05_mo_hinh_va_huan_luyen.md#51-pipeline-hai-mô-hình), [§2.4](02_kien_truc_va_luong.md#24-hợp-đồng-api) |
| Sơ đồ pipeline | ✅ | [diagrams/pipeline-ocr.png](diagrams/pipeline-ocr.png), [01](01_tien_xu_ly_anh.md) |
| DL: train/val/test split | ✅ | [§4.2](04_dataset.md#42-tỉ-lệ-train--validation--test) |
| DL: biểu đồ loss, accuracy | ✅ | [evidence/recognizer-training.png](evidence/recognizer-training.png), [§5.3](05_mo_hinh_va_huan_luyen.md#53-fine-tune-vietocr-trên-sroie) |
| DL: epoch, batch size, optimizer, learning rate | ✅ | [§5.3](05_mo_hinh_va_huan_luyen.md#53-fine-tune-vietocr-trên-sroie) |

## 3. Báo cáo chuẩn khoa học

| Yêu cầu | Trạng thái | Minh chứng |
| --- | :---: | --- |
| Đủ 8 mục theo cấu trúc bắt buộc | ✅ | [submission/TextSnap_BaoCao_DoAn.pdf](submission/TextSnap_BaoCao_DoAn.pdf) |
| Tối thiểu 40 trang (không tính phụ lục) | ⚠️ | Bản PDF có 50 trang tính cả phụ lục. **Cần kiểm tra** phần thân còn đủ 40 trang |
| Hình minh họa quá trình xử lý | ✅ | Báo cáo có 22 hình. Repo có thêm ảnh từng bước ở [images/steps/](images/steps/) |
| Pseudo-code hoặc mô tả thuật toán | ✅ | [01](01_tien_xu_ly_anh.md): chọn nhánh tăng cường, Otsu + hình thái |
| Trích dẫn IEEE | ✅ | Mục tài liệu tham khảo trong báo cáo |
| Lề và định dạng theo quy định trường | ⚠️ | Đề không kèm mẫu. Báo cáo dùng A4, Times New Roman, lề trái 3 cm, phải 2 cm, trên 2,3 cm, dưới 2,25 cm. **Cần đối chiếu với quy định của trường.** |

## 4. Demo ứng dụng

| Yêu cầu | Trạng thái | Minh chứng |
| --- | :---: | --- |
| Chọn ảnh từ máy | ✅ | Nút **Chọn ảnh** và kéo thả ([§2.5](02_kien_truc_va_luong.md#25-giao-diện)) |
| Chụp ảnh bằng camera | ⚠️ | Đã kiểm tra trên Chromium qua HTTPS. **Chưa xác nhận trên điện thoại thật** (Chrome Android, Safari iPhone) |
| Chạy toàn bộ pipeline | ✅ | `POST /ocr` gọi `run_ocr` |
| Hiển thị ảnh kết quả (bounding box) | ✅ | Đa giác vẽ trên ảnh gốc, ảnh đã xử lý, histogram trước/sau |
| Giá trị dự đoán (score, label…) | ⚠️ | Hiển thị văn bản, phương pháp tiền xử lý, thời gian, cảnh báo. **Chưa hiển thị điểm tin cậy** của từng dòng (detector có `score` nhưng API chưa trả) |
| Dạng web hoặc desktop đơn giản | ✅ | FastAPI + HTML/JS |

## 5. Đánh giá kết quả

| Yêu cầu | Trạng thái | Minh chứng |
| --- | :---: | --- |
| Chỉ số phù hợp bài toán | ✅ | Detection: P/R/F1, IoU, AP50, mAP50–95. Recognition: CER, accuracy ([§6.0](06_danh_gia.md#60-chỉ-số)) |
| So sánh giữa các mô hình | ✅ | PP-OCR và Otsu + hình thái ([§6.3](06_danh_gia.md#63-so-sánh-mô-hình-phát-hiện)); VietOCR gốc và fine-tune ([§5.3](05_mo_hinh_va_huan_luyen.md#53-fine-tune-vietocr-trên-sroie)) |
| So sánh giữa các kỹ thuật preprocessing | ✅ | [§6.4](06_danh_gia.md#64-so-sánh-kỹ-thuật-tiền-xử-lý), [§6.1](06_danh_gia.md#61-chọn-cấu-hình-trên-tập-phát-triển) |
| Ảnh gốc, ảnh sau xử lý, ảnh dự đoán | ✅ | [§4.3](04_dataset.md#43-ví-dụ-hình-ảnh), [§6.5](06_danh_gia.md#65-phân-tích-lỗi), [01](01_tien_xu_ly_anh.md) |
| Vì sao tốt/xấu, lỗi thường gặp, hạn chế dataset, hướng cải thiện | ✅ | [§6.5](06_danh_gia.md#65-phân-tích-lỗi) |

## Việc còn lại trước khi nộp

1. Thêm 2–3 ảnh ví dụ SROIE và ICDAR 2015 vào [§4.3](04_dataset.md#43-ví-dụ-hình-ảnh) (tải bằng `scripts/prepare_sroie.py`).
2. Kiểm tra phần thân báo cáo (không tính phụ lục) đủ 40 trang, và định dạng lề theo quy định trường.
3. Thử nút **Chụp ảnh** trên điện thoại dùng để bảo vệ qua link Quick Tunnel.
4. Cân nhắc trả và hiển thị điểm tin cậy detector cho từng dòng, để đáp ứng rõ hơn mục "giá trị dự đoán".
