# 2. Kiến trúc và các luồng

## 2.1 Tổng quan hệ thống

![Sơ đồ kiến trúc TextSnap](diagrams/textsnap-system-design.png)

*[Sửa sơ đồ trong Excalidraw](diagrams/textsnap-system-design.excalidraw)*

Một tiến trình **FastAPI** phục vụ cả giao diện web và API `POST /ocr`. OpenCV và hai mô hình chạy trên CPU của laptop. Khi demo trên điện thoại, **Cloudflare Quick Tunnel** cấp một URL HTTPS tạm, trỏ về `http://127.0.0.1:8000`. HTTPS là điều kiện để trình duyệt điện thoại cho mở camera.

## 2.2 Các module

| Tệp | Trách nhiệm |
| --- | --- |
| [app/main.py](../app/main.py) | Khởi tạo FastAPI, nạp detector và recognizer **một lần** khi khởi động (`lifespan`), gắn `GET /`, `/static`, `POST /ocr`. Đọc các biến môi trường `TEXTSNAP_*`. |
| [app/api.py](../app/api.py) | Nhận multipart, gọi giải mã và pipeline, trả JSON. Giới hạn 1 lượt OCR chạy và 2 lượt chờ, quá thì trả 503 kèm `Retry-After`. |
| [app/image_io.py](../app/image_io.py) | Kiểm tra định dạng thật, giới hạn byte và pixel, xoay theo EXIF, ghép PNG trong suốt lên nền trắng. |
| [app/ocr/pipeline.py](../app/ocr/pipeline.py) | `run_ocr`: điều phối tiền xử lý, phát hiện, cắt dòng, nhận dạng, ghép văn bản, cảnh báo và đo thời gian từng công đoạn. |
| [app/ocr/preprocess.py](../app/ocr/preprocess.py) | Resize, histogram, chọn nhánh gốc / logarit / Retinex / đảo mức xám, các bộ lọc miền tần số. |
| [app/ocr/detection.py](../app/ocr/detection.py) | Nạp PP-OCRv5 Mobile Det, phát hiện đối chứng bằng Otsu + hình thái, quét lại vùng nghi sót. |
| [app/ocr/recognition.py](../app/ocr/recognition.py) | Nạp VietOCR và gọi `predict_batch`. |
| [app/ocr/line_cleanup.py](../app/ocr/line_cleanup.py) | Khôi phục khoảng trắng, xử lý dòng trên nền tối, sửa lỗi kiểm chứng được trên ảnh. |
| [app/ocr/ui_layout.py](../app/ocr/ui_layout.py), [ui_text.py](../app/ocr/ui_text.py) | Đọc ảnh chụp màn hình giao diện theo khối, bỏ biểu tượng. |
| [app/web/](../app/web/) | Giao diện một trang: chọn, chụp hoặc kéo thả ảnh, xem trước, vẽ khung, histogram, sao chép văn bản. |
| [scripts/](../scripts/) | Benchmark, chuẩn bị dataset, fine-tune và so sánh detector. Dùng chung `run_ocr` với app. |
| [tests/](../tests/) | Kiểm thử pytest cho xử lý ảnh, pipeline, API, script và Playwright cho giao diện. |

```mermaid
flowchart LR
    WEB[Trình duyệt] -->|POST /ocr| API[app/api.py]
    BENCH[scripts/benchmark_ocr.py] --> IO[app/image_io.py]
    API --> IO
    API --> OCR[app/ocr/pipeline.py]
    BENCH --> OCR
    OCR --> PRE[preprocess.py]
    OCR --> DET[detection.py]
    OCR --> REC[recognition.py]
```

Web và benchmark gọi cùng một hàm `run_ocr`, nên số đo trong báo cáo phản ánh đúng mã mà demo chạy.

## 2.3 Luồng một yêu cầu OCR

![Sơ đồ tuần tự](diagrams/sequence-ocr.png)

1. Trình duyệt gửi ảnh gốc trong trường `file` khi người dùng bấm **Đọc chữ**. Thêm `preview=true` nếu muốn nhận ảnh đã xử lý và histogram.
2. API kiểm tra kích thước, định dạng, giải mã và xoay EXIF. Lỗi đầu vào trả mã 4xx kèm `detail.code`.
3. `run_ocr` chạy Bước 2–8 trong [tài liệu xử lý ảnh](01_tien_xu_ly_anh.md).
4. Web dùng `image_size` để co giãn đa giác theo kích thước ảnh đang hiển thị, rồi vẽ khung lên ảnh gốc.

![Luồng dữ liệu](diagrams/data-flow.png)

## 2.4 Hợp đồng API

`POST /ocr` nhận multipart với trường `file` (JPEG/PNG) và trường tùy chọn `preview` (`true`/`false`). Trả HTTP 200 kể cả khi không tìm thấy chữ.

| Trường | Nội dung |
| --- | --- |
| `text` | Văn bản toàn trang theo thứ tự đọc. |
| `lines[]` | Mỗi dòng có `text` và `polygon` gồm bốn điểm `[x, y]` theo pixel ảnh nguồn. |
| `image_size` | `width`, `height` của ảnh sau xoay EXIF. |
| `preprocessing` | `method`: `original`, `log`, `retinex` hoặc `invert`. |
| `timings_ms` | `preprocessing`, `detection`, `cropping`, `recognition`, `assembly`, `total`, `queue_wait`, và `rescan` nếu bật. |
| `warnings` | Danh sách mã cảnh báo, xem [Bước 8](01_tien_xu_ly_anh.md#bước-8-cảnh-báo-chất-lượng-ảnh). |
| `preview` | Data URL JPEG của ảnh đưa vào detector, cạnh dài ≤ 640 px. Chỉ có khi `preview=true`. |
| `histograms` | `before` và `after`, mỗi mảng 256 số đếm. Chỉ có khi `preview=true`. |

| Mã HTTP | Khi nào |
| --- | --- |
| 400 | Ảnh hỏng hoặc multipart lỗi |
| 413 | Vượt 20 MiB, 25 triệu pixel hoặc 20 MiB + 64 KiB cho cả yêu cầu |
| 415 | Định dạng chưa hỗ trợ |
| 422 | Thiếu trường `file` hoặc `preview` sai giá trị |
| 503 | Hàng chờ đã đầy, kèm `Retry-After` |

## 2.5 Giao diện

| Desktop: tải ảnh | Desktop: kết quả | Điện thoại |
| --- | --- | --- |
| ![Tải ảnh](images/ui/desktop-upload.png) | ![Kết quả desktop](images/ui/desktop-result.png) | ![Kết quả mobile](images/ui/mobile-result.png) |

- **Chọn ảnh** mở trình chọn tệp. Trên desktop có thể kéo thả JPG/PNG.
- **Chụp ảnh** dùng `<input type="file" accept="image/*" capture="environment">` để mở camera sau của điện thoại.
- Sau khi chọn, người dùng xem trước, có thể **Chụp lại** hoặc **Đổi ảnh**, rồi bấm **Đọc chữ**. Khi đang xử lý, nút bị khóa để tránh gửi trùng. Khi mạng lỗi, ảnh được giữ lại để **Thử lại**.
- Kết quả gồm **Ảnh gốc** có khung chữ, **Ảnh đã xử lý** kèm tên phương pháp, hai histogram cùng thang logarit, văn bản có nút **Sao chép** và mục **Chi tiết xử lý** với thời gian từng công đoạn.
- Màn hình hẹp chia thành hai tab **Văn bản** và **Ảnh**.

## 2.6 Mô hình và giới hạn CPU

- Mô hình được nạp một lần, mọi yêu cầu dùng lại.
- Mỗi lượt OCR dùng 2 luồng tính toán. Chỉ 1 lượt chạy cùng lúc và tối đa 2 lượt chờ, để độ trễ không tăng vọt khi nhiều người gửi ảnh.
- Tác vụ CPU chạy ngoài vòng lặp sự kiện, nên giao diện tĩnh vẫn phản hồi khi đang OCR.
- Nhật ký chỉ ghi trạng thái, phương pháp, kích thước và thời gian. Nội dung tài liệu không được ghi lại.
