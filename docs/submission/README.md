# Hồ sơ đồ án TextSnap

[Báo cáo Word](TextSnap_BaoCao_DoAn.docx) · [Báo cáo PDF](TextSnap_BaoCao_DoAn.pdf)

| Mục đề bài | Minh chứng |
| --- | --- |
| Dataset thật | 500 ảnh cảnh ICDAR, 43 hóa đơn quét SROIE, 9 trang hành chính tiếng Việt và một vùng hóa đơn chụp bằng điện thoại. Các tập có mục đích đánh giá riêng. |
| Pipeline và Deep Learning | Sơ đồ, pseudo-code và đầu vào/đầu ra trong báo cáo. Fine-tune lớp chiếu VietOCR qua 4 epoch trên tập SROIE tách riêng. |
| Báo cáo | Tám mục theo đề bài, có hình minh họa, bảng số liệu, phân tích lỗi và tài liệu tham khảo IEEE. |
| Demo | Ứng dụng FastAPI nhận ảnh, hiển thị ảnh gốc và ảnh xử lý, đa giác và văn bản dự đoán. |
| Đánh giá | CER, accuracy, Precision/Recall/F1, IoU, AP50 và mAP50–95. Có đối chứng mô hình phát hiện, checkpoint nhận dạng và các cách tiền xử lý. |

## Dữ liệu và kết quả kiểm tra

- [SROIE](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), bản phân phối CC BY 4.0. [Danh sách đã ghim](../evidence/sroie-selection.json) ghi revision, hàng, hash, kích thước và số khung. Train/validation/test gồm 23/8/12 trang. Nhóm phân tập theo split nguồn và tên cửa hàng đã chuẩn hóa, rồi bỏ trang trùng byte. Toàn bộ 612 khung test dùng cho Detection. Training lấy tối đa 6 crop có chữ hợp lệ trên mỗi trang.
- [Văn bản hành chính tiếng Việt](https://huggingface.co/datasets/nrl-ai/vn-ocr-documents-eval), config `real`, split `test`. [Kết quả từng trang](../evidence/vn-scanned-test.json) ghi revision, nguồn, hash và số lỗi. Phép đo trên toàn bộ 9 trang đạt CER 13,14%. Nhãn chỉ có bản chép toàn trang nên phép đo dùng CER.
- [Ảnh điện thoại của Martin Lewison](https://commons.wikimedia.org/wiki/File:Một_tờ_hóa_đơn_ăn_uống_ở_Việt_Nam.jpg), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). [Kết quả vùng tổng tiền](../evidence/mobile-photo-test.json) có 4 lỗi trên 79 ký tự. Bản tải 768 × 1024 pixel được cắt vùng `(19, 800, 694, 1014)` và thêm lớp khung khi minh họa.
- [Đối chứng Detection trên SROIE](../evidence/sroie-detection.json) và [trên ICDAR 2015](../evidence/icdar-detection.json). PP-OCR đạt AP50/mAP50–95 là 85,43%/41,92% trên SROIE, và 16,40%/6,30% trên ICDAR. Otsu và đóng ngang đạt 4,78%/1,10% trên SROIE và 0,074%/0,022% trên ICDAR.
- [Nhật ký fine-tune](../evidence/recognizer-training.json) và [biểu đồ loss, accuracy](../evidence/recognizer-training.png). Cùng 72 crop test, CER của checkpoint gốc và fine-tune là 34,05% và 33,51%. Độ đúng toàn chuỗi là 38,89% ở cả hai lượt. Demo giữ checkpoint gốc vì thí nghiệm fine-tune diễn ra trên hóa đơn tiếng Anh.

## Chạy lại từ thư mục gốc

```bash
.venv/bin/python -m scripts.prepare_sroie data/sroie_reproduction
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.train_recognizer \
  --train data/sroie_reproduction/train.json \
  --validation data/sroie_reproduction/validation.json \
  --test data/sroie_reproduction/test.json \
  --output data/sroie_reproduction/run
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.detection_study \
  --manifest data/sroie_reproduction/test.json
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.detection_study \
  --icdar-images data/icdar2015_scene/ch4_test_images.zip \
  --icdar-labels data/icdar2015_scene/Challenge4_Test_Task1_GT.zip
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Lệnh chuẩn bị dataset và lệnh huấn luyện cần thư mục đầu ra mới. Checkpoint fine-tune của lượt báo cáo ở `data/sroie_course/run/vgg_seq2seq.pth`. Có thể thử trong một phiên demo riêng bằng biến môi trường `TEXTSNAP_CHECKPOINT`. Thư mục dữ liệu và checkpoint cục bộ không thuộc Git.

Camera phần cứng trên điện thoại bảo vệ vẫn cần kiểm tra. Đề bài yêu cầu canh lề và định dạng theo trường nhưng không kèm mẫu Word hoặc thông số lề. Bản báo cáo dùng A4, Times New Roman, lề trái 3 cm, phải 2 cm, trên 2,3 cm và dưới 2,25 cm.
