# Tài liệu TextSnap

| Tài liệu | Nội dung |
| --- | --- |
| [01. Các bước xử lý ảnh](01_tien_xu_ly_anh.md) | Từng bước từ ảnh vào đến văn bản, có ảnh minh họa, công thức và pseudo-code |
| [02. Kiến trúc và các luồng](02_kien_truc_va_luong.md) | Module, sơ đồ tuần tự, hợp đồng API, giao diện |
| [03. Cài đặt và chạy](03_cai_dat_va_chay.md) | Cài đặt trên Windows/Linux, trọng số, biến môi trường, kiểm thử, lỗi thường gặp |
| [04. Dataset](04_dataset.md) | Nguồn, kích thước, định dạng, chia tập, ví dụ ảnh, tiền xử lý cơ bản |
| [05. Mô hình và huấn luyện](05_mo_hinh_va_huan_luyen.md) | Lý do chọn mô hình, input/output, fine-tune VietOCR, biểu đồ loss |
| [06. Đánh giá kết quả](06_danh_gia.md) | Chỉ số, bảng so sánh mô hình và tiền xử lý, phân tích lỗi, lệnh tái lập |
| [07. Đối chiếu yêu cầu đồ án](07_doi_chieu_yeu_cau.md) | Từng mục của đề bài và minh chứng tương ứng, kèm việc còn thiếu |

## Thư mục khác

| Thư mục | Nội dung |
| --- | --- |
| [submission/](submission/README.md) | Báo cáo Word/PDF nộp môn |
| [evidence/](evidence/) | Kết quả đo dạng JSON và biểu đồ huấn luyện |
| [diagrams/](diagrams/) | Sơ đồ kiến trúc, pipeline, tuần tự, luồng dữ liệu |
| [images/](images/) | Ảnh từng bước xử lý, ảnh kết quả, ảnh giao diện |
| [plan/](plan/) | **Lưu trữ**: đặc tả ban đầu, kế hoạch sprint, nhật ký đo Sprint 1 và Sprint 5–6 |
| [agents/AGENTS.md](agents/AGENTS.md) | Hướng dẫn cho AI coding agent làm việc trong repo |

Ảnh trong `images/steps/` và ba sơ đồ `diagrams/pipeline-ocr.png`, `data-flow.png`, `sequence-ocr.png` được tạo bằng `python -m scripts.make_doc_figures docs/images`: script chạy pipeline thật trên ảnh mẫu của app, cần trọng số trong `weights/`. Ảnh trong `images/results/` lấy từ báo cáo nộp môn. Ảnh giao diện trong `images/ui/` là ảnh chụp từ bài kiểm thử Playwright.
