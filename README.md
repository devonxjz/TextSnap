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


## Mục lục

- [Tổng quan](#tổng-quan)
- [Kết quả chính](#kết-quả-chính)
- [Bắt đầu nhanh](#bắt-đầu-nhanh)
- [Kiến trúc](#kiến-trúc)
- [Công nghệ](#công-nghệ)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Kiểm thử](#kiểm-thử)
- [Tài liệu](#tài-liệu)

## Tổng quan

TextSnap nhận ảnh chụp bằng điện thoại hoặc ảnh JPG/PNG từ máy tính, rồi trích xuất chữ in **tiếng Việt, tiếng Anh và song ngữ**. Phạm vi là tài liệu một trang, một cột, chạy hoàn toàn trên CPU.

| Ảnh gốc có khung chữ, ảnh đã xử lý, histogram và văn bản | Giao diện điện thoại |
| --- | --- |
| ![Kết quả trên desktop](docs/images/ui/desktop-result.png) | ![Kết quả trên điện thoại](docs/images/ui/mobile-result.png) |

- **Tiền xử lý theo histogram.** Tự chọn giữ nguyên, biến đổi logarit (ảnh tối), Single-Scale Retinex qua FFT (ảnh có bóng) hoặc đảo mức xám (nền tối). [Xem từng bước](docs/01_tien_xu_ly_anh.md)
- **Hai mô hình.** PP-OCRv5 Mobile Det tìm dòng chữ, VietOCR `vgg_seq2seq` đọc từng dòng, có đủ dấu tiếng Việt.
- **Cảnh báo ảnh khó đọc.** Báo ảnh nhòe, lóa, xoay ngang hoặc không có chữ.
- **Chụp hoặc chọn ảnh.** Chụp bằng camera điện thoại qua HTTPS, chọn hoặc kéo thả ảnh trên máy tính.

## Kết quả chính

| Phép đo | Kết quả |
| --- | --- |
| Phát hiện trên hóa đơn SROIE (612 khung) | AP50 **85,43%**, mAP50–95 41,92% |
| CER trên văn bản hành chính tiếng Việt thật (9 trang) | **13,14%** |
| CER trên trang tổng hợp Việt/Anh/song ngữ giữ riêng | **1,21%**, F1 dòng 100% |
| Đối chứng cổ điển Otsu + hình thái trên SROIE | AP50 4,78% |
| Độ trễ web qua HTTPS, p50 / p95 | 1,9 / 2,2 s trên Intel i7-6500U |

Chi tiết, bảng so sánh và phân tích lỗi: [docs/06_danh_gia.md](docs/06_danh_gia.md). Báo cáo nộp môn: [docs/submission/](docs/submission/README.md).

## Bắt đầu nhanh

Cần **Python 3.12** và hai bộ trọng số đặt trong `weights/` ([hướng dẫn tải](docs/03_cai_dat_va_chay.md#33-tải-trọng-số)). Mở PowerShell tại thư mục gốc:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
(Get-Content requirements.txt) -notmatch '^torch' | Set-Content requirements-win.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-win.txt
```

`requirements.txt` ghim wheel PyTorch cho Linux, nên trên Windows cài `torch` riêng trước. Trên Linux chỉ cần `pip install -r requirements.txt`.

| Lệnh | Mục đích |
| --- | --- |
| `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log` | Chạy app, rồi mở http://127.0.0.1:8000 |
| `cloudflared tunnel --url http://127.0.0.1:8000` | Lấy link HTTPS tạm để mở trên điện thoại |
| `curl.exe -F "file=@app/web/static/sample.jpg" -F "preview=true" http://127.0.0.1:8000/ocr` | Gọi API trực tiếp |

Trên giao diện: chọn, kéo thả hoặc chụp ảnh, hoặc bấm **Dùng ảnh mẫu**, rồi bấm **Đọc chữ**. Lệnh cho Linux/macOS, biến môi trường và lỗi thường gặp nằm trong [docs/03_cai_dat_va_chay.md](docs/03_cai_dat_va_chay.md).

## Kiến trúc

![Sơ đồ kiến trúc TextSnap](docs/diagrams/textsnap-system-design.png)

Cloudflare Quick Tunnel cấp link HTTPS cho buổi demo. FastAPI phục vụ cả giao diện và API. OpenCV và hai mô hình chạy trên CPU laptop. [Sửa sơ đồ trong Excalidraw](docs/diagrams/textsnap-system-design.excalidraw)

![Sơ đồ tuần tự một yêu cầu OCR](docs/diagrams/sequence-ocr.png)

Chi tiết module và hợp đồng API: [docs/02_kien_truc_va_luong.md](docs/02_kien_truc_va_luong.md).

## Công nghệ

| Thành phần | Công nghệ |
| --- | --- |
| Xử lý ảnh | OpenCV, NumPy, Pillow |
| Phát hiện chữ | PaddleOCR 3.8, PP-OCRv5 Mobile Det, PaddlePaddle 3.2.2 |
| Nhận dạng chữ | VietOCR `vgg_seq2seq`, PyTorch |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript thuần |
| Demo từ xa | Cloudflare Quick Tunnel |
| Kiểm thử | pytest, Playwright |

## Cấu trúc thư mục

```text
TextSnap/
├── app/
│   ├── main.py, api.py, image_io.py   # FastAPI, upload, giải mã ảnh
│   ├── ocr/                           # tiền xử lý, phát hiện, nhận dạng, pipeline
│   └── web/                           # giao diện
├── scripts/                           # benchmark, chuẩn bị dataset, fine-tune
├── tests/                             # pytest và Playwright
├── docs/                              # tài liệu, sơ đồ, minh chứng, báo cáo
├── requirements.txt
├── weights/                           # trọng số, tải riêng, không có trong Git
└── data/                              # dữ liệu benchmark cục bộ, không có trong Git
```

## Kiểm thử

| Lệnh | Kiểm tra |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest -q` | Toàn bộ test. Ca tích hợp tự bỏ qua khi thiếu trọng số. |
| `.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py` | Upload, giới hạn byte/pixel, hợp đồng JSON, hàng chờ |
| `node --test tests/test_web.mjs` | Giao diện trên Chromium, cần app đang chạy |

## Tài liệu

| Tài liệu | Nội dung |
| --- | --- |
| [01. Các bước xử lý ảnh](docs/01_tien_xu_ly_anh.md) | Từng bước có ảnh minh họa, công thức, pseudo-code |
| [02. Kiến trúc và các luồng](docs/02_kien_truc_va_luong.md) | Module, luồng yêu cầu, API, giao diện |
| [03. Cài đặt và chạy](docs/03_cai_dat_va_chay.md) | Cài đặt, trọng số, biến môi trường, lỗi thường gặp |
| [04. Dataset](docs/04_dataset.md) | Nguồn, kích thước, chia tập, ví dụ ảnh |
| [05. Mô hình và huấn luyện](docs/05_mo_hinh_va_huan_luyen.md) | Lý do chọn mô hình, fine-tune, biểu đồ loss |
| [06. Đánh giá kết quả](docs/06_danh_gia.md) | Bảng so sánh, phân tích lỗi, lệnh tái lập |
| [07. Đối chiếu yêu cầu đồ án](docs/07_doi_chieu_yeu_cau.md) | Từng mục của đề bài và minh chứng |
| [Báo cáo nộp môn](docs/submission/README.md) | Word và PDF |
| [Lưu trữ kế hoạch](docs/plan/) | Đặc tả ban đầu, kế hoạch sprint, nhật ký đo |
| [Hướng dẫn cho AI agent](docs/agents/AGENTS.md) | Quy ước khi dùng AI coding agent trong repo |
