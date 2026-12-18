# Sprint 1 · Baseline CPU

> **Tài liệu lưu trữ.** Đây là bản kế hoạch và nhật ký trong quá trình làm. Phần mô tả hệ thống hiện tại nằm ở [docs/](../README.md). Một số mục ở đây là dự định chưa triển khai, ví dụ chỉnh phối cảnh và Sprint 7–9.

[Phạm vi và nghiệm thu Sprint 1](SPRINTS.md#sprint-1--baseline-ocr-trên-cpu) · [Đặc tả benchmark](SPEC.md#6-dữ-liệu-và-thiết-kế-thực-nghiệm)

## Tài sản cục bộ

| Nguồn | Bản dùng |
| --- | --- |
| [PP-OCRv5 Mobile Det](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det/tree/0d63e78e2b680928f6b1747d76a08db6e645efb7) | Revision `0d63e78e2b680928f6b1747d76a08db6e645efb7`, gói Paddle inference |
| [Cấu hình VietOCR](https://github.com/pbcquoc/vietocr/tree/ebd1a86d1d26ca65306e97b72779563e76e00dd8/config) · [Checkpoint VietOCR](https://vocr.vn/data/vietocr/vgg_seq2seq.pth) | Cấu hình và từ vựng ghim Git commit, checkpoint tác giả phát hành |
| [ICDAR từ cắt sẵn](https://huggingface.co/datasets/MiXaiLL76/ICDAR2015_OCR/tree/7993b8bd9e20756684c97d539f0043923793b1b5) | Split `test`, 2.077 mẫu `image` và `text` theo metadata của revision đã ghim |
| [ICDAR ảnh đầy đủ](https://huggingface.co/datasets/dlxjj/ICDAR2015/tree/58ed0792a6cd437674036f21ad0488354eda4387) | 500 JPEG và 500 nhãn ZIP ghép được theo mã ảnh, đã kiểm tra CRC của cả hai ZIP |

| Tệp cục bộ | SHA-256 |
| --- | --- |
| `weights/PP-OCRv5_mobile_det/inference.json` | `05feef1acb00aa4cd7362b15f7f501fc4f99d7b1fa73c1c871e0c7b1504b0f5c` |
| `weights/PP-OCRv5_mobile_det/inference.pdiparams` | `afa1820cb16c1fd0dad589d0f8b389139061c1ef6d68019685fd07be997dda5b` |
| `weights/PP-OCRv5_mobile_det/inference.yml` | `98069072e1b6b37d727fd9d9f11725faa46d6ea0de012f2ed26caea011c37699` |
| `weights/vietocr/base.yml` | `9c8283fadb950f06f5d3400475f80d5355700ff315c9c48b7875e6ea66647d1c` |
| `weights/vietocr/vgg-seq2seq.yml` | `0160ba8d442ae96f4c6095b92ac3521c59b83ce6eda9fd5459e8628a5586c3e8` |
| `weights/vietocr/vgg_seq2seq.pth` | `0921503a41375a0584268e23ef3d414ea478a8fe8777865c7745d38f2d0bc5db` |
| `data/icdar2015_recognition/test-00000-of-00001.parquet` | `f00020e3030b0cbb65297f00ae366ebce2b7ada73f3b65f93a94a2c577e4aa7c` |
| `data/icdar2015_scene/ch4_test_images.zip` | `ecfb2488333372b7381b14ccb5ac2127de88fb935f6759fe89e5c041b0e87358` |
| `data/icdar2015_scene/Challenge4_Test_Task1_GT.zip` | `8f434c410cfcf680b8421e3c22abf31b9297d8e255c3b13acc2890fddc6db6b0` |

`data/sprint1_baseline/` có 10 trang chữ in tổng hợp và 41 khung dòng, chia thành 3 trang Việt, 3 trang Anh và 4 trang trộn trong cùng dòng. Bộ này dùng để thử luồng và so cấu hình phát triển. Tập ảnh chụp thật do nhóm gán nhãn và hai bộ test Hugging Face dùng cho đánh giá riêng theo kế hoạch. Giữ `dataset/` cho lượt chạy từ đường dẫn cục bộ.

## Đo baseline

Môi trường đã đo dùng Python 3.12 trên Linux x86-64. Cài lại vào `.venv` từ [requirements.txt](../../requirements.txt). Lệnh tạo mẫu chỉ cần chạy cho thư mục đầu ra mới.

```bash
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m scripts.make_baseline_samples data/sprint1_baseline --font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf
.venv/bin/python -m scripts.benchmark_ocr --manifest data/sprint1_baseline/manifest.json --repeats 3
```

Benchmark trả JSON với phiên bản thư viện, số mẫu, văn bản, đa giác theo ảnh nguồn, p50/p95 từng công đoạn và chất lượng tổng hợp. Kết quả thời gian pipeline tách khỏi tải mô hình và giải mã tệp. CER so văn bản theo NFC và quy tắc khoảng trắng thống nhất. Detection dùng cặp khung một-một ở IoU ≥ 0,5 cho nhãn dòng của bộ phát triển.

## So sánh cấu hình trên CPU

Đo trên Intel Core i7-6500U với 2 lõi vật lý và 4 luồng. Mỗi cấu hình dùng cùng 10 trang, 41 dòng có nhãn và hai checkpoint cục bộ. Chạy nối tiếp, làm nóng trước khi lấy 30 số đo pipeline cho mỗi cấu hình. Cấu hình đủ điều kiện nếu Recall không giảm và CER tăng tối đa 1 điểm phần trăm trên toàn tập cũng như trong từng nhóm Việt, Anh và Việt–Anh.

| PaddlePaddle 3.3.1, chế độ Paddle | Luồng | CER | Recall dòng | p95 pipeline |
| --- | ---: | ---: | ---: | ---: |
| 960 px, mốc so sánh | 2 | 1,19% | 100% | 1.608 ms |
| 960 px | 1 | 1,19% | 100% | 3.964 ms |
| 960 px | 4 | 1,19% | 100% | 3.877 ms |
| 768 px | 2 | 2,08% | 100% | 1.642 ms |
| 640 px | 2 | 1,59% | 97,56% | 1.653 ms |
| 512 px | 2 | 2,38% | 95,12% | 1.390 ms |

PaddlePaddle 3.3.1 với oneDNN dừng khi xử lý thuộc tính PIR của detector. Thử nghiệm dùng PaddlePaddle 3.2.2 với oneDNN giữ nguyên checkpoint và FP32. [Vấn đề upstream của Paddle](https://github.com/PaddlePaddle/Paddle/issues/77340)

| PaddlePaddle 3.2.2, oneDNN | Luồng | CER | Recall dòng | p95 pipeline |
| --- | ---: | ---: | ---: | ---: |
| **960 px, cấu hình đã chọn** | **2** | **1,19%** | **100%** | **1.347 ms** |
| 960 px | 1 | 1,19% | 100% | 1.640 ms |
| 960 px | 4 | 1,19% | 100% | 2.060 ms |
| 960 px, VietOCR channels-last | 2 | 1,19% | 100% | 1.974 ms |
| 864 px, VietOCR channels-last | 2 | 1,39% | 100% | 1.409 ms |

Ở cấu hình đã chọn, cả 10 văn bản giống hệt mốc, khớp 41/41 dòng và p95 Detection giảm từ 961 xuống 480 ms. Sau khi cài lại từ lockfile, lượt 960 px xác nhận CER 1,19% và Recall 100%. Trong cặp đo lại nối tiếp, p95 lần lượt là 2.234 ms ở 864 px và 2.329 ms ở 960 px, với CER 1,39% và 1,19%. Độ trễ dao động giữa các lượt trên laptop, nên giữ cạnh 960 px để bảo toàn văn bản của mốc. Mặc định CLI là 960 px và 2 luồng.

Đối chiếu lại trên cùng hai lõi vật lý bằng `taskset -c 0,1` và `OMP_WAIT_POLICY=PASSIVE`. Với 10 trang và một lượt đo mỗi trang sau khi làm nóng, p95 pipeline đi từ 2.756 ms ở Paddle 3.3.1 sang 2.152 ms ở Paddle 3.2.2 oneDNN, giảm 21,9%. p95 Detection đi từ 1.441 xuống 570 ms. Hai lượt đạt cùng CER 1,19% và Recall 100%.

## Tối ưu và giới hạn của phép đo

- Giải mã sửa EXIF tại chỗ để bỏ bản sao dư của ảnh đã tải. Trên Intel i7-6500U, một JPEG 12 MP tái tạo từ ảnh mẫu, 30 lượt xen kẽ cho mỗi phiên bản, giảm p50 từ 100,41 xuống 68,73 ms và p95 từ 107,32 xuống 75,55 ms. Kết quả RGB giống hệt trên JPEG 12 MP và cả 500 JPEG ở `dataset/`. Đây là số đo riêng của bước giải mã.
- Cạnh 768 px làm CER nhóm Việt–Anh tăng từ 1,17% lên 2,57%. Cạnh 640 và 512 px lần lượt mất 1 và 2 cặp khung dòng so với mốc. Giữ ảnh cắt từ nguồn và cách gom lô theo chiều rộng sẵn có của VietOCR.
- Sau khi chốt, chạy thử ba ảnh từ ZIP Hugging Face và ba ảnh tương ứng từ `dataset/` trong một lượt riêng. Cả hai lượt đều trả văn bản và lần lượt 2, 9, 4 đa giác cho ba ảnh.
- Chỉ số phát triển dùng ảnh chữ in tổng hợp. Báo cáo nghiệm thu riêng cho ảnh tài liệu chụp thật và hai bộ Hugging Face theo [Sprint 6](SPRINTS.md#sprint-6--benchmark-nghiệm-thu-và-demo).
