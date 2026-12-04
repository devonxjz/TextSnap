# TextSnap

**Ứng dụng OCR tài liệu Việt–Anh từ ảnh chụp · Đồ án môn Xử lý ảnh**

| Họ và tên | Mã số sinh viên |
| --- | --- |
| Trần Lê Thái | 24110331 |
| Trần Xuân An | 24110153 |
| Nông Hoàng Anh | 24110154 |

**Giảng viên hướng dẫn** · Thầy Phù Khắc Anh

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-00796B?logo=fastapi&amp;logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/OpenCV-3657B8?logo=opencv&amp;logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/PaddleOCR-243A6B?logo=github&amp;logoColor=white" alt="PaddleOCR">
  <img src="https://img.shields.io/badge/VietOCR-B33225?logo=pytorch&amp;logoColor=white" alt="VietOCR">
  <img src="https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&amp;logoColor=111827" alt="JavaScript">
  <img src="https://img.shields.io/badge/Cloudflare-F38020?logo=cloudflare&amp;logoColor=111827" alt="Cloudflare">
</p>

## Tổng quan

TextSnap được thiết kế để chụp ảnh bằng điện thoại hoặc tải JPG/PNG từ máy tính, rồi trích xuất chữ in **tiếng Việt, tiếng Anh và song ngữ**. Bản đầu tập trung vào tài liệu một trang, một cột. Giao diện cho xem ảnh gốc, ảnh sau xử lý, các khung chữ và văn bản có thể sao chép. [Mẫu trên máy tính](docs/design/desktop-result.png) · [Mẫu trên điện thoại](docs/design/mobile.png)

Hiện dự án có đặc tả, kiến trúc và mẫu giao diện. Phần ứng dụng và benchmark CPU đang ở giai đoạn thiết kế.

## Pipeline OCR

![Pipeline dùng OpenCV để phân tích ảnh, PP-OCRv5 Mobile Det để phát hiện dòng và VietOCR vgg_seq2seq để nhận dạng](docs/diagrams/pipeline-ocr.png)

Histogram giúp chọn ảnh gốc, logarit hoặc Retinex tùy độ sáng. Vùng chữ nhỏ nghi bị sót có thể được quét lại. Sau khi chốt khung, hệ thống cắt dòng từ ảnh gốc và đọc theo lô. [Model phát hiện PP-OCRv5 Mobile Det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det) · [Model nhận dạng VietOCR](https://github.com/pbcquoc/vietocr/blob/master/config/vgg-seq2seq.yml)

## Kiến trúc hệ thống

![Kiến trúc TextSnap từ trình duyệt qua Quick Tunnel tới FastAPI và OCR trên laptop, có nhánh trọng số cục bộ và benchmark ICDAR 2015](docs/diagrams/system-architecture.png)

Cloudflare Quick Tunnel cấp link HTTPS cho buổi demo. FastAPI phục vụ cả giao diện và API. OpenCV và hai model chạy trên CPU laptop. [Chi tiết kiến trúc và cách demo](docs/ARCHITECTURE.md#7-kiến-trúc-triển-khai-demo)

## Luồng dữ liệu

![Tệp ảnh được giải mã, phát hiện đa giác chữ, cắt thành ảnh dòng và trả văn bản, khung cùng thời gian dưới dạng JSON](docs/diagrams/data-flow.png)

## Sơ đồ tuần tự

![Trình duyệt gửi POST /ocr tới FastAPI, FastAPI gọi pipeline OCR và trả JSON kết quả về trình duyệt](docs/diagrams/sequence-ocr.png)

## Dữ liệu và đánh giá

| Bộ dữ liệu | Nội dung đánh giá |
| --- | --- |
| [ICDAR 2015 · 2.077 ảnh từ cắt sẵn](https://huggingface.co/datasets/MiXaiLL76/ICDAR2015_OCR/viewer/default/test) | Đo lỗi ký tự và tỷ lệ đọc đúng từ của VietOCR. |
| [ICDAR 2015 · 500 ảnh đầy đủ](https://huggingface.co/datasets/dlxjj/ICDAR2015/tree/main) | Đo phát hiện vùng chữ và đánh giá toàn pipeline theo nhãn ICDAR. |
| Ảnh tài liệu Việt–Anh do nhóm thu thập | Đo Recall, CER và độ trễ p50/p95 trên CPU cho các nhóm ảnh rõ, tối, nhòe và chữ nhỏ. |

## Tài liệu dự án

- [Đặc tả](SPEC.md) có yêu cầu, công thức tiền xử lý, link tải trọng số và kế hoạch benchmark.
- [Kiến trúc ứng dụng](docs/ARCHITECTURE.md) có cấu trúc thư mục, hợp đồng API và luồng camera điện thoại.
- [Hướng dẫn đóng góp](AGENTS.md) có quy ước mã nguồn và kiểm thử.
