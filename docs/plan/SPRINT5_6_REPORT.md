# TextSnap · Sprint 5 và 6

> **Tài liệu lưu trữ.** Đây là bản kế hoạch và nhật ký trong quá trình làm. Phần mô tả hệ thống hiện tại nằm ở [docs/](../README.md). Một số mục ở đây là dự định chưa triển khai, ví dụ chỉnh phối cảnh và Sprint 7–9.

[Tiêu chí sprint](SPRINTS.md#sprint-5--tối-ưu-cpu-và-chốt-cấu-hình) · [Yêu cầu chấm điểm](SPEC.md#9-đối-chiếu-phiếu-chấm)

## 1. Phương pháp và cấu hình CPU

![Hình 1. Pipeline OCR tài liệu](../diagrams/pipeline-ocr.png)

*Hình 1. Luồng phát hiện khung, cắt dòng và nhận dạng trên ảnh tài liệu.*

Một worker FastAPI tái sử dụng PP-OCRv5 Mobile Det và VietOCR `vgg_seq2seq` trên CPU. Mỗi yêu cầu OCR dùng tối đa hai luồng tính toán. Máy đo dùng Intel Core i7-6500U. Phiên bản gói, nguồn mô hình và SHA-256 của checkpoint nằm trong [manifest Sprint 1](SPRINT1_BASELINE.md#tài-sản-cục-bộ).

Cấu hình chốt dùng cạnh detector **960 px**, **2 luồng**, **1 lượt OCR đồng thời**, **2 vị trí chờ** và **tắt quét lại**. Giữ ngưỡng trung vị tối 90 và chênh lệch ô 65. Đảo mức xám nếu ít nhất 90% pixel dưới mức 24 và ít nhất 1% pixel từ mức 128. Trên tài liệu tối đều, dùng $I'=\ln(1+9I)/\ln(10)$ với $I$ trong khoảng từ 0 đến 1. Histogram trên giao diện dùng $\log_{10}(1+n)$ với $n$ là số pixel của từng mức xám. [Đặc tả tiền xử lý](SPEC.md#histogram-và-lựa-chọn-phép-tăng-cường)

## 2. Chọn cấu hình trên tập phát triển

Tập phát triển có ba trang tổng hợp độc lập `01`, `04` và `07`, lần lượt là tiếng Việt, tiếng Anh và song ngữ. Mỗi trang có bản rõ, bản chữ nhỏ do đặt trang vào khung lớn và bản chữ nhỏ vừa làm tối vừa làm nhòe. Tổng cộng có chín ảnh và 36 dòng tham chiếu. Các ảnh gốc `02`, `05`, `08`, `10` được giữ riêng để đo tài liệu sau khi chốt.

**Bảng 1. So sánh cấu hình sau khi làm nóng mô hình**

| Cấu hình | Recall toàn tập | Recall chữ nhỏ | Recall nhỏ, tối, nhòe | CER toàn tập | p50 / p95 toàn tập, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 960 px | 91,67% | 83,33% | 91,67% | 1,01% | 2.060 / 2.326 |
| 1280 px | 97,22% | 91,67% | 100% | 1,01% | 2.462 / 3.121 |
| 1600 px | 100% | 100% | 100% | 1,23% | 3.385 / 4.477 |
| 960 px, quét lại | 91,67% | 83,33% | 91,67% | 1,01% | 4.046 / 4.927 |
| 960 px, quét lại và tăng nét | 91,67% | 83,33% | 91,67% | 1,01% | 4.572 / 5.527 |

![Hình 2. Recall, CER và p95 của năm cấu hình](../diagrams/sprint5-validation.png)

*Hình 2. Năm cấu hình trên cùng chín ảnh. Thanh xanh đậm là cấu hình chốt.*

Mức 1280 khớp 35/36 khung so với 33/36 tại 960, trong khi CER bằng nhau và p95 tăng khoảng 34%. Mức 960 phù hợp với ưu tiên độ trễ của demo. Quét lại kích hoạt ở sáu ảnh thử có chữ nhỏ. Lượt quét dùng tối đa bốn ô nguồn chồng mép, tăng sáng tự động theo từng ô, quy đổi bốn góc và bỏ khung trùng trước nhận dạng. Trên tập này, cả hai cấu hình quét lại đạt cùng Recall với 960 px và làm p95 tăng. Tăng nét trước detector không đổi Recall và CER so với quét lại thường nhưng làm chậm thêm khoảng 0,5 s, nên chế độ `sharpen` đã được loại bỏ khỏi mã nguồn và `--rescan` chỉ còn `off` hoặc `on`. Đặt `TEXTSNAP_RESCAN=on` trước khi chạy app nếu cần thử nghiệm.

P95 của phép đo nhỏ này lấy điểm lớn nhất trong chín lượt. Ngưỡng xử lý được khóa cho benchmark hiện tại và còn cần đánh giá thêm trên tài liệu chụp thật.

Trong phép đo riêng của recognizer, mỗi trang có bốn dòng, bốn nhóm chiều rộng và độ dài tham chiếu 13–36 ký tự. Trung vị p50 qua ba trang là 2.652 ms, 2.804 ms và 1.698 ms tương ứng với 1, 2 và 4 luồng. Kết quả chấm của từng trang trùng nhau. Cấu hình chốt 2 luồng theo phép đo **toàn pipeline** trong Sprint 1. Lượt tách recognizer không đo chi phí detector hoặc tải đồng thời. [Số đo Sprint 1](SPRINT1_BASELINE.md#so-sánh-cấu-hình-trên-cpu)

Ba ảnh nhỏ, tối và nhòe cho CER 0,67% với khung dự đoán tại 960 px và 2,01% khi cắt theo khung nhãn. Kết quả chỉ phản ánh ba ảnh suy giảm nhân tạo. Khung nhãn và khung dự đoán có viền khác nhau, nên chênh lệch CER phụ thuộc cả vào cách cắt. Tập nhỏ này chưa cho lý do để đổi checkpoint hay thêm recognizer riêng.

![Hình 3. Vùng chữ nhỏ, tối và nhòe trước và sau biến đổi logarit](../diagrams/sprint5-dark-preprocessing.png)

*Hình 3. Cùng vùng chữ trong ảnh thử, ở độ phân giải detector.*

## 3. Benchmark nghiệm thu

Tài liệu dùng IoU từ 0,5 để ghép từng khung một lần. CER chuẩn hóa NFC và khoảng trắng, giữ dấu, chữ hoa/thường và dấu câu. Ảnh trắng được tính riêng theo số ảnh báo chữ nhầm. ICDAR ảnh đầy đủ dùng mức từ, loại dự đoán có trên 50% diện tích nằm trong vùng `###`, ghép một-một với IoU trên 0,5. End-to-end so nội dung từ sau khi bỏ khác biệt hoa/thường và chạy không có từ điển. CER mức từ tính cả từ sót và từ thừa. [1]

Hai bộ test Hugging Face, tập tài liệu và lượt `dataset/` được báo riêng. Đã xác minh ba SHA-256 khớp bản ghim. Cả 500 ảnh `dataset/` khớp SHA-256 theo tên với ZIP đã ghim, nên ICDAR ảnh đầy đủ có **500 ảnh độc lập**. [2], [3]

**Bảng 2. ICDAR ảnh đầy đủ từ ZIP ghim, 500 ảnh và 2.077 từ được chấm**

| Phép đo | Precision | Recall | F1 | Khớp |
| --- | ---: | ---: | ---: | ---: |
| Phát hiện từ | 46,62% | 25,90% | 33,30% | 538 |
| Đầu cuối không từ điển | 24,35% | 13,53% | 17,39% | 281 |

Độ trễ pipeline p50/p95 là 890/1.732 ms. CER theo từ là 124,71% khi tính cả từ thừa và từ sót. CER có thể vượt 100% vì số lỗi chèn và xóa có thể lớn hơn số ký tự tham chiếu. Mô hình phục vụ tài liệu một cột và thường phát hiện theo dòng. Vì vậy, ảnh cảnh có nhiều từ nhỏ, rời hoặc xiên là nhóm có độ chính xác thấp trong phép đo này.

Lượt cục bộ đọc đủ 500 ảnh từ `dataset/` và khớp điểm từng ảnh với lượt ZIP. Độ trễ pipeline p50/p95 của lượt cục bộ là 683/1.601 ms. Hai lượt đo cùng dữ liệu ảnh.

**Bảng 3. Nhận dạng từ cắt sẵn trên 2.077 PNG của Parquet ghim**

| CER | Từ đúng theo từng ký tự | Từ đúng khi bỏ khác biệt hoa/thường | p50 / p95 CPU phân bổ cho mỗi crop |
| ---: | ---: | ---: | ---: |
| 24,55% | 54,79% | 58,31% | 69,8 / 103,1 ms |

Thời gian mỗi crop bằng thời gian suy luận của lô chia cho số crop trong lô. Lượt này dùng tối đa 32 ảnh một lô và chỉ nạp recognizer. Kết quả ảnh từ tiếng Anh trong cảnh được giữ riêng với đánh giá tài liệu in.

**Bảng 4. Tài liệu có nhãn giữ riêng, bốn trang tổng hợp và 17 dòng**

| Cấu hình | Precision / Recall / F1 dòng | CER toàn trang | CER tính theo cặp dòng | p50 / p95, ms |
| --- | ---: | ---: | ---: | ---: |
| 960 px, cấu hình chốt | 100% / 100% / 100% | 1,21% | 1,25% | 1.600 / 1.752 |
| 1280 px, đối chứng | 100% / 100% / 100% | 3,64% | 3,76% | 2.670 / 3.511 |

Ở 960 px, CER toàn trang là 0% trên một trang Việt, 2,17% trên một trang Anh và 1,35% trên hai trang song ngữ. Bốn tài liệu tổng hợp này đánh giá hồi quy trên chữ in. Cần bộ ảnh chụp thật có nhãn để đánh giá điều kiện chụp trong thực tế.

**Bảng 5. Ca giới hạn có nhãn tại 960 px sau khi bổ sung cảnh báo và ảnh xoay**

| Điều kiện | Khung khớp | Lỗi ký tự | Cảnh báo |
| --- | ---: | ---: | --- |
| Chữ nhỏ, tối và nhòe | 3/4 | 0/106 | Rỗng |
| Nhòe nặng | 0/4 | 105/106 | `image_blurred` |
| Lóa mô phỏng bằng khối trắng | 0/4 | 79/106 | Rỗng |
| Lóa mềm trên giấy xám | 4/4 | 0/106 | `glare_detected` |
| Che hai dòng cuối | 2/4 | 38/106 | Rỗng |
| Trắng | 0 dòng dự đoán | 0 lỗi chèn | `no_text_detected` |
| Xoay 90° | 4/4 | 100/106 | `page_rotated` |
| Xoay 180° | 4/4 | 94/106 | Rỗng |
| Xoay 270° | 4/4 | 88/106 | `page_rotated` |

Pipeline cảnh báo khi mọi khung chữ đều mềm hơn ngưỡng **0,0025** (phương sai Laplacian chia bình phương độ tương phản của crop), khi 2–50% pixel là trắng bão hòa, hoặc khi đa số khung cao hơn rộng. Trang trắng phẳng, trang tối nhưng sắc và trang thưa chữ không bị báo nhòe. Ảnh PNG trong suốt được ghép lên nền trắng trước khi đọc, nên chữ đen không còn mất vào nền. Các ngưỡng được khớp trên ảnh tổng hợp và cần hiệu chỉnh trên ảnh chụp điện thoại có nhãn.

**Ca đọc sai mà không có cảnh báo:** khối trắng mô phỏng trùng dấu hiệu với nền giấy trắng, và trang xoay 180° cho chữ rác ở cả bốn dòng vì detector vẫn tìm đủ khung ngang. Với mô hình hiện có không có tín hiệu rẻ nào phân biệt đúng hay ngược 180° (điểm tin cậy của detector, vị trí đường mực và độ ổn định của recognizer đều chồng lấn). Tự động xoay lại cần mô hình phân loại hướng trang; chờ đo trên ảnh chụp thật trước khi thêm.

Trên localhost, ảnh xiên mô phỏng giữ đủ bốn khung trong hệ tọa độ nguồn. Tệp hỏng trả HTTP 400. Đường dẫn tới checkpoint trả HTTP 404. Chứng nhận từng dùng để kiểm tra hồi quy vẫn khớp 9/9 dòng.

**Tăng sáng và làm nét trước khi nhận dạng.** Detector đã tìm khung trên ảnh tăng sáng, nhưng crop đưa vào recognizer vẫn lấy từ ảnh nguồn. Bảng 6 so sánh các cách xử lý crop trên năm trang phát triển (`01`, `03`, `05`, `07`, `09`) với ba điều kiện suy giảm nhân tạo, cùng lúc đo trên cả năm trang giữ riêng trước khi chọn.

**Bảng 6. CER (%) của recognizer theo cách xử lý crop**

| Điều kiện | Không xử lý | Kéo giãn tương phản p1–p99 | Logarit | CLAHE | Unsharp mask | Butterworth (có sẵn) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sạch | 1,4 | 1,4 | 1,2 | 1,6 | 3,7 | 2,9 |
| Tối 28% | 3,9 | 2,0 | 3,5 | 3,7 | 17,3 | 12,0 |
| Tối 15% | 5,7 | 1,6 | 3,5 | 4,7 | 17,8 | 12,2 |
| Nhòe 3 px | 2,7 | 3,5 | 3,9 | 2,9 | 2,0 | 2,2 |
| Nhỏ, tối và nhòe | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 | 0,0 |

Kéo giãn tương phản từng crop (mức 1% → 0, mức 99% → 255) chỉ áp dụng khi crop hẹp hơn 128 mức xám. Trên mười trang có nhãn, ảnh sạch giữ nguyên 12/1.008 lỗi, ảnh tối 15% giảm từ 45 xuống 13 lỗi và ảnh tối 28% từ 36 xuống 16 lỗi. Làm nét làm sai dấu trên ảnh sạch và ảnh tối, chỉ đỡ nhẹ ở nhòe 3 px, nên đã loại bỏ khỏi pipeline. Tăng sáng toàn trang bằng logarit trước detector cho 2,7% trên ảnh tối 15%, kém hơn xử lý tại crop (1,6%) và làm thay đổi đầu vào của detector.

## 4. Lệnh tái lập

Chạy tại thư mục gốc dự án. `data/sprint5/` và `data/sprint6/` là thư mục kết quả cục bộ. Sau khi loại bỏ chế độ tăng nét, `validate_sprint5` chạy bốn cấu hình; Bảng 1 và Hình 2 giữ nguyên số đo của năm cấu hình gốc.

```bash
mkdir -p data/sprint5 data/sprint6
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.validate_sprint5 > data/sprint5/validation.json
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.validate_sprint5 --recognition-study > data/sprint5/recognition_threads.json
.venv/bin/python -m scripts.validate_sprint5 --examples data/sprint5/examples
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.validate_sprint5 --examples data/sprint7/examples
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.benchmark_ocr \
  --manifest data/sprint7/examples/failure_cases.json --threads 2 --detector-side 960 --rescan off \
  > data/sprint7/failures.json
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.benchmark_ocr \
  --manifest data/sprint5/examples/heldout.json --threads 2 --detector-side 960 --rescan off \
  > data/sprint6/documents.json
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.benchmark_ocr \
  --icdar-images data/icdar2015_scene/ch4_test_images.zip \
  --icdar-labels data/icdar2015_scene/Challenge4_Test_Task1_GT.zip \
  --threads 2 --detector-side 960 --rescan off > data/sprint6/icdar_scene.json
OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.benchmark_ocr \
  --icdar-images dataset --icdar-labels data/icdar2015_scene/Challenge4_Test_Task1_GT.zip \
  --threads 2 --detector-side 960 --rescan off > data/sprint6/local_scene.json
BENCH_TOOLS=$(mktemp -d)
uv pip install --target "$BENCH_TOOLS" 'pyarrow==26.0.1'
PYTHONPATH="$BENCH_TOOLS" OMP_WAIT_POLICY=PASSIVE .venv/bin/python -m scripts.benchmark_ocr \
  --icdar-crops data/icdar2015_recognition/test-00000-of-00001.parquet \
  --threads 2 > data/sprint6/icdar_recognition.json
```

Lượt nhận dạng đọc trực tiếp 2.077 PNG trong Parquet ghim. Dataset Viewer cung cấp ảnh JPEG tái mã hóa, nên benchmark dùng PNG gốc để giữ đúng đầu vào. PyArrow nằm trong thư mục riêng của benchmark. Thời gian mở tệp và giải mã, khởi động mô hình, suy luận và chờ worker được báo riêng theo đường chạy. Tùy chọn `--limit` dành cho smoke test. Dùng thư mục đầu ra mới khi tạo lại các ảnh thử.

## 5. Kịch bản demo và phiếu chấm

1. Khởi động FastAPI ở loopback, chọn **Dùng ảnh mẫu**, đọc chữ và sao chép. Mở **Ảnh gốc** để xem khung chữ, rồi mở **Ảnh đã xử lý** và hai histogram để giải thích tiền xử lý. Mở **Chi tiết xử lý** để trình bày thời gian chờ và suy luận.
2. Mở màn hình hẹp hoặc điện thoại. Thử chụp, hủy hoặc chụp lại, nhập ảnh dọc từ thư viện và sửa lỗi mạng bằng **Thử lại**. Dùng ảnh trắng để kiểm tra cảnh báo và dùng ảnh nhỏ, tối, nhòe để minh họa giới hạn.
3. Khi `cloudflared` đã sẵn sàng và được phép mở HTTPS tạm, chạy `cloudflared tunnel --url http://127.0.0.1:8000`. Mở URL được cấp trên thiết bị bảo vệ. Dùng ảnh mẫu công khai của repo. [4]

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
TEXTSNAP_TEST_URL=http://127.0.0.1:8000 TEXTSNAP_SCREENSHOTS=data/sprint6 node --test tests/test_web.mjs
node scripts/benchmark_web.mjs http://127.0.0.1:8000 > data/sprint6/web_local.json
```

Chương trình đo trình duyệt ghi từ lúc gửi `POST /ocr` đến khi văn bản xuất hiện, sau một lượt làm nóng. Đo laptop localhost và URL HTTPS thành hai lượt, kèm trình duyệt, thiết bị, kết nối mạng và trạng thái preview.

**Bảng 7. Độ trễ web, Chromium 156 trên laptop**

| Phép đo | Localhost p50 / p95 | HTTPS p50 / p95 |
| --- | ---: | ---: |
| Gửi ảnh đến khi hiển thị văn bản | 1.281 / 1.513 ms | 1.919 / 2.208 ms |
| Pipeline OCR trả về từ API | 1.236 / 1.430 ms | 1.451 / 1.722 ms |
| Chờ worker | 0,07 / 0,17 ms | 0,05 / 0,07 ms |

Mỗi lượt đo gồm năm lần đọc ảnh mẫu công khai với preview bật và một lượt làm nóng. Localhost dùng loopback trên cổng 8014. HTTPS đi qua Cloudflare Quick Tunnel `cloudflared` 2026.12.0 bằng QUIC, qua mạng của cùng laptop. Bản ghi DNS công khai được xác minh trước khi đo và trình duyệt giữ kiểm tra TLS. Tunnel đã đóng sau lượt đo.

`pytest` đạt 44/44 ca và Chromium đạt 5/5 ca, gồm kéo thả, mô phỏng chọn ảnh từ camera, hủy, thử lại, ảnh kết quả, khung chữ và sao chép. Lượt HTTPS xác nhận trình duyệt có secure context và trường camera có `capture="environment"`. Camera trên điện thoại thật, Chrome Android và Safari iPhone vẫn cần xác nhận trên thiết bị bảo vệ. [Hình 4. Màn hình tải ảnh](../images/ui/desktop-upload.png) · [Hình 5. Kết quả desktop](../images/ui/desktop-result.png) · [Hình 6. Kết quả mobile](../images/ui/mobile-result.png)

| Phiếu chấm | Minh chứng |
| --- | --- |
| 1.1–1.5 | Hình 1, công thức, ảnh trước/sau, màn hình OCR và histogram. |
| 2.1–2.5 | Bảng 1, benchmark nhãn, đối chứng quét lại và các ảnh suy giảm. |
| 3.1–3.5 | Cấu hình tái lập, số liệu chạy, kịch bản demo và giới hạn. |

Mỗi nội dung cần một người phụ trách vấn đáp. Trần ba thành viên cộng lại là 300 trong khi phiếu có 330 điểm, nên cần giảng viên xác nhận cách tính phần 30 điểm chênh lệch. Đề cuối kỳ yêu cầu minh chứng huấn luyện khi dùng Deep Learning. ICDAR 2015 là bộ đối chứng do dự án chọn.

## Tài liệu tham khảo

1. [ICDAR 2015 Competition on Robust Reading, Challenge 4](https://rrc.cvc.uab.es/files/short_rrc_2015.pdf)
2. [MiXaiLL76/ICDAR2015_OCR, revision `7993b8bd9e20756684c97d539f0043923793b1b5`](https://huggingface.co/datasets/MiXaiLL76/ICDAR2015_OCR/tree/7993b8bd9e20756684c97d539f0043923793b1b5)
3. [dlxjj/ICDAR2015, revision `58ed0792a6cd437674036f21ad0488354eda4387`](https://huggingface.co/datasets/dlxjj/ICDAR2015/tree/58ed0792a6cd437674036f21ad0488354eda4387)
4. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)
