# 3. Cài đặt và chạy

## 3.1 Yêu cầu

- **Python 3.12**. Đây là phiên bản đã kiểm tra với các thư viện trong `requirements.txt`.
- CPU x86-64. Không cần GPU. Số đo trong docs lấy trên Intel Core i7-6500U, 2 lõi.
- Khoảng 1 GB dung lượng cho thư viện và trọng số.
- Để demo trên điện thoại: [`cloudflared`](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/).
- Để kiểm thử giao diện: Node.js và Playwright có Chromium.

## 3.2 Cài thư viện

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
(Get-Content requirements.txt) -notmatch '^torch' | Set-Content requirements-win.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
```

`requirements.txt` ghim wheel PyTorch CPU cho **Linux** x86-64, nên trên Windows cần cài `torch` và `torchvision` cùng phiên bản từ chỉ mục CPU của PyTorch trước, rồi cài phần còn lại. Đã kiểm tra trên Windows 11 với Python 3.12: cài thành công, `pytest` đạt 63 ca (3 ca bỏ qua do thiếu dữ liệu benchmark) và app đọc đúng ảnh mẫu. Các số đo hiệu năng trong docs lấy trên Linux.

**Linux / macOS**

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Các lệnh bên dưới viết theo Windows. Trên Linux/macOS, thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.

## 3.3 Tải trọng số

Trọng số không nằm trong Git. Tải về đúng đường dẫn sau:

| Đường dẫn | Nguồn |
| --- | --- |
| `weights/PP-OCRv5_mobile_det/` gồm `inference.json`, `inference.pdiparams`, `inference.yml` | [PaddlePaddle/PP-OCRv5_mobile_det, revision `0d63e78`](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det/tree/0d63e78e2b680928f6b1747d76a08db6e645efb7) |
| `weights/vietocr/vgg_seq2seq.pth` | [Checkpoint của tác giả VietOCR](https://vocr.vn/data/vietocr/vgg_seq2seq.pth) |
| `weights/vietocr/base.yml`, `vgg-seq2seq.yml` | [Cấu hình VietOCR, commit `ebd1a86`](https://github.com/pbcquoc/vietocr/tree/ebd1a86d1d26ca65306e97b72779563e76e00dd8/config) |

SHA-256 của từng tệp nằm trong [plan/SPRINT1_BASELINE.md](plan/SPRINT1_BASELINE.md#tài-sản-cục-bộ). So khớp để chắc chắn tải đúng bản.

## 3.4 Chạy ứng dụng

| Lệnh | Mục đích |
| --- | --- |
| `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log` | Chạy app. Chờ dòng `Application startup complete`, rồi mở http://127.0.0.1:8000. |
| `cloudflared tunnel --url http://127.0.0.1:8000` | Ở terminal thứ hai. In ra link `https://…trycloudflare.com` để mở trên điện thoại. |
| `curl.exe -F "file=@app/web/static/sample.jpg" -F "preview=true" http://127.0.0.1:8000/ocr` | Gọi API trực tiếp với ảnh mẫu. |
| http://127.0.0.1:8000/docs | Thử API từ trang Swagger. |

Link Quick Tunnel là công khai trong lúc chạy: ai có link đều mở được. Khi demo chỉ dùng ảnh mẫu hoặc ảnh được phép chia sẻ, và tắt tunnel sau buổi demo.

### Biến môi trường

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `TEXTSNAP_CPU_THREADS` | `2` | Số luồng tính toán mỗi lượt OCR |
| `TEXTSNAP_DETECTOR_MAX_SIDE` | `960` | Cạnh dài tối đa của ảnh đưa vào detector |
| `TEXTSNAP_DETECTOR_DIR` | `weights/PP-OCRv5_mobile_det` | Thư mục detector |
| `TEXTSNAP_CHECKPOINT` | `weights/vietocr/vgg_seq2seq.pth` | Checkpoint VietOCR, ví dụ đổi sang bản fine-tune |
| `TEXTSNAP_RESCAN` | `off` | `on` để bật quét lại vùng nghi sót |

```powershell
$env:TEXTSNAP_DETECTOR_MAX_SIDE = "1280"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

## 3.5 Kiểm thử

| Lệnh | Kiểm tra |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q` | Toàn bộ test. Các ca tích hợp tự bỏ qua khi thiếu trọng số hoặc dữ liệu. |
| `.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py` | Upload, giới hạn byte/pixel, hợp đồng JSON, hàng chờ |
| `node --test tests/test_web.mjs` | Giao diện trên Chromium (cần app đang chạy). Đặt `TEXTSNAP_TEST_URL` nếu dùng cổng khác, `PLAYWRIGHT_MODULE` nếu Playwright cài ở nơi khác. |

Lệnh tái lập benchmark và fine-tune nằm ở [§6.6](06_danh_gia.md#66-lệnh-tái-lập).

## 3.6 Lỗi thường gặp

| Triệu chứng | Nguyên nhân và cách xử lý |
| --- | --- |
| `pip` báo không có bản `paddlepaddle` phù hợp | Phiên bản Python khác 3.12. Tạo lại `.venv` bằng `py -3.12`. |
| `pip` báo wheel `torch` không hợp với nền tảng | Đang cài thẳng `requirements.txt` trên Windows. Làm theo các lệnh Windows ở [§3.2](#32-cài-thư-viện). |
| Khởi động báo không tìm thấy `inference.json` hoặc `.pth` | Thiếu trọng số, xem [§3.3](#33-tải-trọng-số), hoặc đặt lại `TEXTSNAP_DETECTOR_DIR` / `TEXTSNAP_CHECKPOINT`. |
| Detector dừng khi xử lý thuộc tính PIR | Lỗi của PaddlePaddle 3.3.1 với oneDNN. Giữ đúng phiên bản trong `requirements.txt` (3.2.2). |
| Nút **Chụp ảnh** trên điện thoại chỉ mở thư viện ảnh | Trang đang mở qua HTTP. Dùng link HTTPS của Quick Tunnel. Một số trình duyệt luôn mở trình chọn tệp, khi đó chọn "Máy ảnh". |
| API trả 503 `ocr_busy` | Đã có 1 lượt chạy và 2 lượt chờ. Đợi vài giây rồi gửi lại. |
| API trả 413 | Ảnh trên 20 MiB hoặc 25 triệu pixel. Giảm kích thước ảnh. |
| Kết quả có `page_rotated` hoặc chữ rác | Ảnh xoay 90°/180°. Xoay ảnh về đúng chiều rồi gửi lại. Ảnh lật 180° chưa được phát hiện tự động. |
| Kết quả có `image_blurred` | Chụp lại gần hơn, giữ máy ổn định. |
| Lần đọc đầu tiên chậm hơn hẳn | Lượt đầu khởi tạo bộ nhớ của mô hình. Đọc thử một ảnh trước khi demo. |
