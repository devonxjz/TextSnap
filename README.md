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

TextSnap được thiết kế để chụp ảnh bằng điện thoại hoặc tải JPG/PNG từ máy tính, rồi trích xuất chữ in **tiếng Việt, tiếng Anh và song ngữ**. Bản đầu tập trung vào tài liệu một trang, một cột. Giao diện cho xem ảnh gốc, ảnh sau xử lý, các khung chữ và văn bản có thể sao chép. [Mẫu trên máy tính](data/sprint6/screenshots/desktop-result.png) · [Mẫu trên điện thoại](data/sprint6/screenshots/mobile-result.png)

Hiện dự án có giao diện chụp hoặc chọn ảnh, pipeline OCR CPU, benchmark và API `POST /ocr`.

[Hồ sơ nộp đồ án](docs/submission/README.md) có báo cáo Word/PDF, kết quả đánh giá trên ảnh thật và hướng dẫn tái lập fine-tune, đối chứng hình thái và phép đo AP.

## Chạy và kiểm thử cục bộ

Chạy các lệnh từ thư mục gốc dự án. Với máy mới, tạo `.venv` Python 3.12 và cài phụ thuộc CPU. Nếu đã có `.venv`, chạy lệnh cài để đồng bộ phụ thuộc.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirment.txt
```

Các ca tích hợp và API chạy thật cần hai checkpoint trong `weights/`. Nếu chưa có thư mục ảnh mẫu `data/sprint1_baseline/`, tạo theo [hướng dẫn chuẩn bị ảnh và trọng số](docs/overview/SPRINT1_BASELINE.md).

### Chạy test tự động

```bash
# Toàn bộ test, gồm tích hợp với checkpoint thật khi có đủ dữ liệu cục bộ
.venv/bin/python -m pytest -q

# Chỉ test API upload, giới hạn byte/pixel, hợp đồng JSON và hàng chờ
.venv/bin/python -m pytest -q tests/test_api.py
```

### Thử API với ảnh thật

Khởi động Uvicorn ở terminal thứ nhất và chờ dòng `Application startup complete`.

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Mở [http://127.0.0.1:8000](http://127.0.0.1:8000) rồi chọn hoặc kéo thả ảnh JPG/PNG, hoặc bấm **Dùng ảnh mẫu**. Trên điện thoại, bấm **Chụp ảnh** để dùng camera sau khi trình duyệt hỗ trợ. Xem trước rồi bấm **Đọc chữ** để gửi ảnh. **Ảnh gốc** có khung chữ. **Ảnh đã xử lý** hiển thị ảnh đưa vào bước phát hiện chữ và cho biết phương pháp đã dùng. Hai histogram mức xám bên dưới dùng chung thang logarit để so sánh trước và sau tăng cường. Trên điện thoại, mở tab **Ảnh** để xem phần này.

Ở terminal thứ hai, gửi ảnh mẫu hoặc thay đường dẫn bằng ảnh JPG/PNG của bạn.

```bash
curl --fail-with-body -sS -F 'file=@data/sprint1_baseline/01.png' http://127.0.0.1:8000/ocr
```

Ảnh hợp lệ trả HTTP 200 và JSON gồm văn bản, đa giác từng dòng, kích thước ảnh và thời gian xử lý. Thêm `-F 'preview=true'` để lấy ảnh đã xử lý và hai histogram. Có thể thử upload từ trình duyệt tại [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). [Hợp đồng JSON và mã lỗi](docs/overview/SPEC.md#hợp-đồng-đầu-vào-và-đầu-ra)

Để kiểm thử giao diện khi đã có Playwright và Chromium, giữ Uvicorn chạy rồi dùng `node --test tests/test_web.mjs`. Có thể đặt `PLAYWRIGHT_MODULE` trỏ đến bản Playwright có sẵn và `TEXTSNAP_TEST_URL` nếu dùng cổng khác.

Xem cấu hình CPU, lệnh benchmark cho từng bộ dữ liệu và kịch bản trình diễn trong [báo cáo Sprint 5–6](docs/overview/SPRINT5_6_REPORT.md).

## Pipeline OCR

![Pipeline dùng OpenCV để phân tích ảnh, PP-OCRv5 Mobile Det để phát hiện dòng và VietOCR vgg_seq2seq để nhận dạng](docs/diagrams/pipeline-ocr.png)

Histogram giúp chọn ảnh gốc, logarit hoặc Retinex tùy độ sáng. Vùng chữ nhỏ nghi bị sót có thể được quét lại. Sau khi chốt khung, hệ thống cắt dòng từ ảnh gốc và đọc theo lô. Ảnh PNG trong suốt được ghép lên nền trắng trước khi đọc, và crop thiếu tương phản (dưới 128 mức xám) được kéo giãn về toàn dải trước khi nhận dạng. Khi mọi khung chữ đều nhòe, 2–50% ảnh là trắng bão hòa hoặc đa số khung cao hơn rộng, kết quả kèm cảnh báo `image_blurred`, `glare_detected`, `page_rotated` để gợi ý chụp lại. [Model phát hiện PP-OCRv5 Mobile Det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det) · [Model nhận dạng VietOCR](https://github.com/pbcquoc/vietocr/blob/master/config/vgg-seq2seq.yml)

## Kiến trúc hệ thống

![Sơ đồ kiến trúc TextSnap với Cloudflare Quick Tunnel, FastAPI, pipeline OCR trên CPU, trọng số cục bộ và benchmark ngoại tuyến](docs/diagrams/textsnap-system-design.png)

Cloudflare Quick Tunnel cấp link HTTPS cho buổi demo. FastAPI phục vụ cả giao diện và API. OpenCV và hai model chạy trên CPU laptop. [Chỉnh sửa sơ đồ trong Excalidraw](docs/diagrams/textsnap-system-design.excalidraw) · [Chi tiết kiến trúc và cách demo](docs/overview/ARCHITECTURE.md#7-kiến-trúc-triển-khai-demo)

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

- [Đặc tả](docs/overview/SPEC.md) có yêu cầu, công thức tiền xử lý, link tải trọng số và kế hoạch benchmark.
- [Kiến trúc ứng dụng](docs/overview/ARCHITECTURE.md) có cấu trúc thư mục, hợp đồng API và luồng camera điện thoại.
- [Hướng dẫn đóng góp](docs/agents/AGENTS.md) có quy ước mã nguồn và kiểm thử.

## run command 
python3 -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1

## real quick file tunnel

cloudflared tunnel --url http://localhost:8000
