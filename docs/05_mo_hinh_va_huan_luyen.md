# 5. Mô hình và huấn luyện

## 5.1 Pipeline hai mô hình

![Pipeline OCR](diagrams/pipeline-ocr.png)

| Giai đoạn | Mô hình / thuật toán | Đầu vào | Đầu ra |
| --- | --- | --- | --- |
| Tiền xử lý | OpenCV, NumPy: histogram, logarit, Retinex FFT, đảo mức xám | Ảnh RGB nguồn | Ảnh làm việc ≤ 960 px, tên nhánh, histogram |
| Phát hiện | **PP-OCRv5_mobile_det** (DB, backbone PP-LCNetV3) | Ảnh RGB ≤ 960 px | Danh sách tứ giác vùng chữ |
| Cắt dòng | Biến đổi phối cảnh từng tứ giác trên ảnh nguồn, kéo giãn tương phản | Ảnh nguồn + tứ giác | Ảnh dòng đã nắn thẳng |
| Nhận dạng | **VietOCR `vgg_seq2seq`** (VGG19-BN + GRU seq2seq có attention) | Ảnh dòng cao 32 px | Chuỗi ký tự Unicode |
| Hậu xử lý | Khôi phục khoảng trắng, NFC, ghép theo thứ tự đọc | Chuỗi + tứ giác | Văn bản, `lines[]`, cảnh báo |

Pseudo-code từng bước nằm trong [01_tien_xu_ly_anh.md](01_tien_xu_ly_anh.md).

## 5.2 Vì sao chọn hai mô hình này

**PP-OCRv5 Mobile Det**
- Bản *mobile* nhẹ, chạy được trên CPU laptop: p95 phát hiện khoảng 480 ms ở 960 px.
- Trả về tứ giác, nên nắn được dòng chữ hơi xiên.
- Trên SROIE đạt AP50 85,4%, so với 4,8% của phương pháp cổ điển Otsu + hình thái ([§6.3](06_danh_gia.md#63-so-sánh-mô-hình-phát-hiện)).

**VietOCR `vgg_seq2seq`**
- Bảng từ vựng có đủ ký tự tiếng Việt có dấu. Từ điển của `PP-OCRv6_medium_rec` và `latin_PP-OCRv5_mobile_rec` đã đối chiếu và **thiếu** một số ký tự như `ấ`, `ệ`, `ỗ`, `ở`.
- Đọc được cả tiếng Anh, nên một mô hình xử lý được dòng trộn như `Họ và tên / Full name`.
- Có `predict_batch` gom các dòng cùng chiều rộng, giảm thời gian trên CPU.
- Theo tác giả VietOCR, biến thể `vgg_seq2seq` suy luận nhanh hơn `vgg_transformer`, phù hợp mục tiêu độ trễ trên CPU.

## 5.3 Fine-tune VietOCR trên SROIE

Đề bài yêu cầu minh chứng huấn luyện khi dùng Deep Learning. Nhóm fine-tune VietOCR từ checkpoint gốc bằng [`scripts/train_recognizer.py`](../scripts/train_recognizer.py).

**Cách làm.** Đóng băng toàn bộ mô hình trừ **lớp chiếu cuối** của bộ giải mã (`decoder.fc_out`, ánh xạ trạng thái ẩn sang xác suất trên bảng từ vựng). Đặc trưng của các lớp trước được trích một lần. Mỗi epoch chỉ cập nhật lớp chiếu bằng cross-entropy theo từng token, với teacher forcing.

| Siêu tham số | Giá trị |
| --- | --- |
| Checkpoint khởi tạo | `weights/vietocr/vgg_seq2seq.pth` |
| Optimizer | AdamW |
| Learning rate | 1 × 10⁻⁴ |
| Batch size | 8 |
| Epoch | 4 (giữ epoch có validation loss thấp nhất: epoch 4) |
| Seed | 31 |
| Dữ liệu | 138 / 48 / 72 crop dòng (train / validation / test) từ 23 / 8 / 12 trang SROIE |
| Hàm mất mát | Cross-entropy trên token |

![Loss và token accuracy theo epoch](evidence/recognizer-training.png)

| Epoch | Train loss | Train token acc. | Val loss | Val token acc. |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,626 | 89,33% | 0,529 | 90,75% |
| 2 | 0,564 | 89,95% | 0,493 | 90,75% |
| 3 | 0,516 | 90,23% | 0,468 | 90,91% |
| 4 | 0,479 | 90,58% | **0,449** | **90,91%** |

**Kết quả trên 72 crop test:**

| Checkpoint | CER | Đúng toàn chuỗi |
| --- | ---: | ---: |
| VietOCR gốc | 34,05% | 38,89% |
| Fine-tune lớp chiếu | **33,51%** | 38,89% |

**Nhận xét.** Loss giảm đều trên cả train và validation, không có dấu hiệu quá khớp sau 4 epoch. Cải thiện trên test nhỏ (CER giảm 0,54 điểm), vì chỉ lớp cuối được học và tập train chỉ có 138 dòng. Demo **giữ checkpoint gốc**: dữ liệu fine-tune là hóa đơn tiếng Anh, còn demo hướng tới tài liệu tiếng Việt, nên chưa có bằng chứng bản fine-tune tốt hơn trên tiếng Việt. Có thể thử bản fine-tune bằng `TEXTSNAP_CHECKPOINT`.

Nhật ký đầy đủ: [evidence/recognizer-training.json](evidence/recognizer-training.json).

## 5.4 Cấu hình suy luận đã chốt

| Tham số | Giá trị | Lý do |
| --- | --- | --- |
| Cạnh detector | 960 px | 1280 px tăng Recall phát triển nhưng p95 tăng khoảng 34%, CER không đổi |
| Số luồng CPU | 2 | 1 luồng chậm hơn, 4 luồng tranh chấp trên CPU 2 lõi |
| Lượt OCR đồng thời / lượt chờ | 1 / 2 | Giữ độ trễ ổn định trên laptop |
| Quét lại vùng nghi sót | Tắt | Không tăng Recall trên tập phát triển, p95 tăng gấp đôi |
| PaddlePaddle | 3.2.2 với oneDNN | p95 Detection giảm từ 961 xuống 480 ms so với 3.3.1 |
