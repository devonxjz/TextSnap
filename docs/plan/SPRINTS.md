# Kế hoạch sprint TextSnap

> **Tài liệu lưu trữ.** Đây là bản kế hoạch và nhật ký trong quá trình làm. Phần mô tả hệ thống hiện tại nằm ở [docs/](../README.md). Một số mục ở đây là dự định chưa triển khai, ví dụ chỉnh phối cảnh và Sprint 7–9.

Kế hoạch đi theo thứ tự trong [đặc tả OCR](SPEC.md#8-trình-tự-triển-khai-và-tiêu-chí-nghiệm-thu) và [kiến trúc ứng dụng](ARCHITECTURE_GOC.md#6-thứ-tự-triển-khai-và-phần-mở-rộng). Sprint 1–6 hoàn thành bản web OCR ảnh chữ in Việt–Anh, một trang, một cột, chạy trên CPU. Sprint 7–9 triển khai các phần mở rộng sau khi nghiệm thu bản đầu.

| Sprint | Phụ thuộc | Đầu ra | Mục đặc tả |
| --- | --- | --- | --- |
| [1](#sprint-1--baseline-ocr-trên-cpu) | — | Pipeline OCR trực tiếp và baseline CPU | §1, §4, §6, §8.1 |
| [2](#sprint-2--api-upload-và-vòng-đời-mô-hình) | 1 | API upload, hợp đồng JSON và giới hạn CPU | §2–3, §5, §8.2 |
| [3](#sprint-3--giao-diện-mobile-và-desktop) | 2 | Web theo mockup và luồng camera qua HTTPS | §2–3, §8.2 |
| [4](#sprint-4--phối-cảnh-và-tăng-cường-ảnh) | 1–3 | Phối cảnh, histogram, logarit, Retinex và chế độ đối chiếu | §2, §4–6, §8.3 |
| [5](#sprint-5--tối-ưu-cpu-và-chốt-cấu-hình) | 4 | Thử nghiệm chữ nhỏ, tối ưu theo số đo và chốt cấu hình | §4–6, §8.4 |
| [6](#sprint-6--benchmark-nghiệm-thu-và-demo) | 5 | Benchmark đủ bộ, demo và báo cáo | §6, §8.2–5, §9 |
| [7](#sprint-7--pdf-có-lớp-chữ-và-pdf-scan) | 6 | Trích chữ và OCR theo trang PDF | §7 |
| [8](#sprint-8--bố-cục-bảng-và-pdf-tìm-kiếm-được) | 7 | Nhiều cột, bảng và PDF tìm kiếm được | §7 |
| [9](#sprint-9--chữ-viết-tay) | 6 | Đặc tả riêng và đánh giá khả thi cho chữ viết tay | §1 |

## Quy tắc kiểm thử và dữ liệu

| Dữ liệu | Dùng khi nào | Bằng chứng cần lưu |
| --- | --- | --- |
| `tests/fixtures/` | Chạy `python -m pytest` cho logic, quy đổi tọa độ và API. Dùng ảnh nhỏ được phép chia sẻ và mô hình giả lập khi kiểm thử logic. | Ca kiểm thử và kết quả. Với bug fix, ghi nhận ca tái hiện thất bại trước khi sửa. |
| [Hugging Face · MiXaiLL76/ICDAR2015_OCR](SPEC.md#dữ-liệu-test-trên-hugging-face) | Bộ nghiệm thu Recognition bắt buộc. Dùng split `test`, revision `7993b8bd9e20756684c97d539f0043923793b1b5`, đủ 2.077 ảnh từ cắt sẵn và nhãn `text`. | CER, tỷ lệ từ đọc đúng và thời gian CPU, kèm revision và số mẫu thực chạy. |
| [Hugging Face · dlxjj/ICDAR2015](SPEC.md#dữ-liệu-test-trên-hugging-face) | Bộ nghiệm thu Detection và đầu cuối bắt buộc. Dùng `ch4_test_images.zip` và `Challenge4_Test_Task1_GT.zip` tại revision `58ed0792a6cd437674036f21ad0488354eda4387`. Ghép ảnh và nhãn theo tên gốc cho đủ 500 ảnh. | Precision, Recall, F1 ở mức từ, kết quả đầu cuối theo giao thức ICDAR và số đo CPU. Áp dụng quy tắc *do not care*. |
| `dataset/` | Chạy riêng từ thư mục có sẵn để kiểm tra đường dẫn cục bộ, nạp ảnh và chạy pipeline. Cả 500 JPG hiện khớp tên và SHA-256 với gói ảnh đầy đủ của `dlxjj`. | Số ảnh chạy, số lỗi và thời gian của lượt cục bộ. Ghi đây là bản sao của cùng 500 mẫu ICDAR. Khi cần chấm điểm, dùng nhãn ZIP tương ứng và giữ nguyên số mẫu độc lập của ICDAR. |
| Tài liệu Việt–Anh có nhãn của nhóm | Bắt đầu với khoảng 10 trang, sau đó mở rộng theo nhóm Việt, Anh, Việt–Anh cùng trang và cùng dòng. Gán bản chép theo thứ tự đọc và đa giác từng dòng. Chia tập theo trang gốc, kể cả ảnh biến thể. | Số trang độc lập, số ảnh, kích thước, số dòng, điều kiện chụp và chỉ số theo nhóm. Báo riêng ảnh suy giảm nhân tạo nếu có. |

Tải nguồn Hugging Face về `data/icdar2015_recognition/` và `data/icdar2015_scene/`, ghi URL, revision, split và SHA-256 của tệp đã tải. Dùng tập validation để chọn cấu hình. Sau khi khóa cấu hình ở Sprint 5, chạy bộ `test` ở Sprint 6. Dùng cùng checkpoint cục bộ cho app và benchmark, làm nóng mô hình và tách thời gian tải dữ liệu, khởi động mô hình khỏi thời gian OCR. Giữ ảnh, checkpoint và đầu ra benchmark ngoài thư mục tài nguyên web.

## Sprint 1 · Baseline OCR trên CPU

**Phạm vi**

- Khởi tạo `pyproject.toml` sau khi được duyệt các phụ thuộc cần thiết. Ghi nguồn, phiên bản và checksum checkpoint. Đặt dữ liệu và trọng số tại các đường dẫn trong [kiến trúc](ARCHITECTURE_GOC.md#lưu-trọng-số-và-dữ-liệu-cục-bộ) và loại khỏi phiên bản Git.
- Dựng `app/image_io.py` để trả ảnh RGB đã chuẩn hóa EXIF. Dùng `app/ocr/types.py` và `pipeline.py` cho hợp đồng `run_ocr` chung. `detection.py` chạy PP-OCRv5 Mobile Det trên CPU. Pipeline quy đổi khung về ảnh nguồn, cắt và nắn dòng có chừa viền. `recognition.py` dùng VietOCR `vgg_seq2seq` và `predict_batch()`. Ghép dòng một cột theo thứ tự đọc, chuẩn hóa NFC và giữ dấu, hoa/thường, dấu câu.
- Tạo đường chạy trực tiếp trong `scripts/benchmark_ocr.py` và ghi thời gian từng công đoạn. Chuẩn bị danh sách ảnh, nhãn và cách chia tập tài liệu theo trang gốc. Kiểm tra nguồn và cấu trúc hai bộ Hugging Face trước khi hiện thực phần chấm điểm.

**Đầu ra** · Chạy được OCR một ảnh trên CPU bằng checkpoint cục bộ. Có baseline ảnh rõ và manifest nguồn dữ liệu, mô hình.

**Nghiệm thu** · Viết test trước cho thứ tự đọc, liên kết crop với kết quả, quy đổi tọa độ và ảnh trắng. Chạy ít nhất một ca tích hợp với cả hai checkpoint thật, đồng thời lấy khung, văn bản và thời gian trên ảnh rõ tiếng Việt có dấu, tiếng Anh và ảnh trộn trong cùng dòng. Dùng số đo trên CPU đích để đề xuất mục tiêu Recall, CER và độ trễ.

[Manifest nguồn, lệnh đo và kết quả Sprint 1](SPRINT1_BASELINE.md)

## Sprint 2 · API upload và vòng đời mô hình

**Phạm vi**

- Tạo `app/main.py` và `app/api.py`. Phục vụ `GET /`, `/static` và `POST /ocr` cùng nguồn. Chỉ public `app/web/static/` qua `/static`. Nhận multipart trường `file` và xử lý ảnh qua `image_io.py` trước khi gọi `run_ocr`.
- Xác minh định dạng thực tế JPG, JPEG hoặc PNG, giới hạn yêu cầu và byte đọc, kiểm tra pixel trước khi giải mã toàn ảnh, xử lý ảnh hỏng và chuẩn hóa EXIF một lần. Ánh xạ lỗi HTTP ở API. Trả đủ các trường theo [hợp đồng API](SPEC.md#hợp-đồng-đầu-vào-và-đầu-ra), gồm preview thu nhỏ khi yêu cầu và kết quả rỗng thành công có cảnh báo.
- Nạp hai mô hình một lần trong `lifespan`. Bắt đầu với một tiến trình, một lượt inference đồng thời ngoài vòng lặp sự kiện và hàng chờ hữu hạn. Đo thời gian chờ riêng với OCR. Nhật ký chỉ ghi trạng thái, nhánh, kích thước và thời gian.

**Đầu ra** · Web và benchmark dùng chung pipeline và hợp đồng tọa độ theo ảnh chuẩn hóa hướng.

**Nghiệm thu** · Viết `test_api.py` trước cho upload hợp lệ, ảnh xoay, thiếu tệp, ảnh hỏng, sai định dạng, quá byte/pixel, ảnh không chữ, yêu cầu preview, trường JSON, căn khung và quá tải hàng chờ. Kiểm tra ảnh, nhãn và trọng số nằm ngoài tài nguyên tĩnh.

## Sprint 3 · Giao diện mobile và desktop

**Phạm vi**

- Dùng HTML, CSS và JavaScript trong `app/web/`. Bám ba mockup [tải ảnh trên desktop](../images/ui/desktop-upload.png), [kết quả desktop](../images/ui/desktop-result.png) và [điện thoại](../images/ui/mobile-result.png). Thực hiện **Dùng ảnh mẫu** với ảnh được phép chia sẻ.
- Gộp camera sau, chọn ảnh và kéo thả desktop vào cùng luồng xem trước. Hỗ trợ chụp lại, đổi ảnh, hủy chụp và thử lại khi lỗi mạng. Chỉ gửi tệp nguồn khi bấm **Đọc chữ**, chặn gửi lặp và thu hồi URL tạm khi đổi ảnh.
- Hiển thị ảnh và văn bản cạnh nhau trên desktop. Trên mobile, dùng tab **Văn bản** và **Ảnh** cùng nút **Sao chép** có khoảng an toàn dưới. Dùng `image_size` để vẽ đa giác trên ảnh đúng hướng. Hiển thị cảnh báo bằng chữ và đánh dấu vùng khi có tọa độ. Chèn kết quả OCR dưới dạng văn bản thuần. Thêm điều khiển ảnh gốc, ảnh đã xử lý, thu phóng và chi tiết xử lý theo mockup.

**Đầu ra** · Người dùng chọn hoặc chụp ảnh, xem trước, đọc chữ và sao chép trên cả hai dạng màn hình.

**Nghiệm thu** · Kiểm tra desktop chọn tệp và kéo thả JPG/PNG. Kiểm tra mobile ở 360 và 390 CSS px, vùng chạm 44 × 44 CSS px, phóng to trình duyệt, hủy camera, ảnh dọc, xoay máy và căn khung khi chuyển tab. Thử tích hợp HTTPS trên điện thoại dùng để bảo vệ theo [luồng Quick Tunnel](ARCHITECTURE_GOC.md#7-kiến-trúc-triển-khai-demo).

## Sprint 4 · Phối cảnh và tăng cường ảnh

**Phạm vi**

- Trong `preprocess.py`, tìm bốn góc trang trên ảnh thu nhỏ, chỉnh phối cảnh khi đủ tin cậy và dùng toàn ảnh khi không đủ. Giữ phép biến đổi để đưa bốn điểm của mỗi khung về ảnh nguồn.
- Tính histogram mức xám, `P50`, `P90 − P10` và chênh lệch trung vị giữa các ô lưới 4 × 4. Dùng logarit cho ảnh tối đều, Single-Scale Retinex cho ảnh sáng tối không đều và giữ ảnh làm việc ở các trường hợp còn lại. Chọn ngưỡng trên validation.
- Tăng cường ảnh cho detector và giữ ảnh cắt từ nguồn cho recognizer ở cấu hình chính. Nối chế độ demo đối chiếu trực tiếp và tăng cường trên cùng ảnh, kèm ảnh trước/sau, kết quả và thời gian.

**Đầu ra** · Các nhánh tiền xử lý có thể bật riêng để benchmark và xem đối chiếu trên web.

**Nghiệm thu** · Viết `test_preprocess.py` trước cho ảnh rõ, tối đều, bóng đổ, góc trang yếu, resize và biến đổi tọa độ. Trên validation, so bật/tắt phối cảnh và các nhánh ảnh gốc, logarit, Retinex, tự động với cùng ảnh và checkpoint. Lưu Precision, Recall, F1, CER và p95 cùng ảnh trước/sau. Nếu crop theo khung đúng vẫn đọc sai ở vùng tối, chạy thí nghiệm riêng với crop đã tăng cường.

## Sprint 5 · Tối ưu CPU và chốt cấu hình

**Phạm vi**

- Sử dụng thời gian từng công đoạn để chọn phần cần tối ưu. So giới hạn cạnh dài của detector, bắt đầu từ 960, 1280 và 1600 px. Đo theo số dòng, số lô, độ dài dòng và số luồng khi recognizer chiếm nhiều thời gian.
- Trên validation, thử một lượt quét lại có giới hạn khi nghi sót chữ hoặc lượt đầu không tìm thấy khung dù còn dấu hiệu chữ. Cắt vùng từ ảnh nguồn, dùng ô chồng mép khi cần, quy đổi và gộp khung trùng trước nhận dạng. Thử tăng sáng cục bộ với chữ nhỏ tối hoặc bị bóng và đánh giá tăng nét nhẹ ở cấu hình riêng. Ghi ca nhòe nặng, lóa, mất phần trang và ca đọc sai mà không có cảnh báo.
- So crop theo nhãn chuẩn với crop từ khung dự đoán để tách lỗi Detection và Recognition. Chỉ thử recognizer tiếng Anh riêng nếu CER tiếng Anh thuần cao. Nếu học phần bắt buộc huấn luyện hoặc lỗi trên crop chuẩn cho thấy cần cải thiện, fine-tune VietOCR trên train và chọn checkpoint trên validation.

**Đầu ra** · Cấu hình và ngân sách CPU đã chốt theo baseline, kèm quyết định giữ hoặc tắt quét lại có số liệu.

**Nghiệm thu** · Viết test cho kích hoạt quét lại, giới hạn vùng, quy đổi ô và khử trùng khung. So mức phát hiện cao, mức nhanh và mức nhanh có quét lại trên cùng ảnh, báo Recall dòng nhỏ, CER và chi phí p95. Có ít nhất một ca chữ nhỏ, tối và nhòe đồng thời, với kết quả hoặc giới hạn quan sát được. Khóa checkpoint, ngưỡng, kích thước detector, số luồng và mức đồng thời trước khi chạy test.

## Sprint 6 · Benchmark nghiệm thu và demo

**Phạm vi**

- Hoàn thiện `scripts/benchmark_ocr.py` cho hai bộ Hugging Face, lượt dữ liệu cục bộ và tập tài liệu Việt–Anh theo [quy tắc kiểm thử](#quy-tắc-kiểm-thử-và-dữ-liệu). Chốt quy tắc ghép một-một theo IoU cho tài liệu ở mức dòng và quy tắc *do not care* của ICDAR ở mức từ. Chuẩn hóa NFC và khoảng trắng nhất quán khi chấm CER. Tính chữ bỏ sót vào lỗi xóa và báo phát hiện nhầm trên trang trắng riêng.
- Chạy test với cấu hình đã khóa, gồm baseline và các đối chứng cần báo cáo. Ghi Precision, Recall, F1, CER theo dòng/toàn trang, tỷ lệ từ đúng trên crop ICDAR và p50/p95. Báo theo ngôn ngữ và điều kiện ảnh khi có nhãn phân nhóm. Ghi CPU, mô hình, số luồng, mức đồng thời, số ảnh, số trang độc lập và lỗi tiêu biểu.
- Demo FastAPI tại `127.0.0.1:8000` rồi qua Cloudflare Quick Tunnel theo [kiến trúc demo](ARCHITECTURE_GOC.md#7-kiến-trúc-triển-khai-demo). Đo từ gửi ảnh đến hiển thị văn bản trên localhost và URL HTTPS, ghi trạng thái preview, thiết bị và mạng. Báo thời gian pipeline, thời gian chờ và độ trễ web theo từng phép đo.
- Hoàn thiện báo cáo và demo theo [phiếu chấm](SPEC.md#9-đối-chiếu-phiếu-chấm). Chuẩn bị sơ đồ, công thức, ảnh theo bước, bảng đối chứng, lỗi điển hình, giới hạn và cấu hình tái lập. Dùng nhất quán IEEE và đánh số hình, bảng. Khi phân công, áp dụng giới hạn 40 điểm mỗi người trong một nhóm mục, 100 điểm mỗi người toàn phiếu và một người phụ trách vấn đáp mỗi nội dung. Xác nhận cách phân bổ 330 điểm khi tổng trần của ba thành viên là 300 điểm. Áp dụng yêu cầu minh chứng huấn luyện khi dùng Deep Learning. Báo ICDAR là bộ đối chứng do dự án chọn.

**Đầu ra** · Web chạy trên laptop CPU, kết quả benchmark có thể tái lập, tài liệu báo cáo và kịch bản demo.

**Nghiệm thu** · Chạy toàn bộ `pytest`, ca tích hợp checkpoint thật, đủ 2.077 crop và 500 ảnh đầy đủ từ Hugging Face, lượt `dataset/` riêng và test tài liệu có nhãn. Xác nhận camera HTTPS trên điện thoại bảo vệ. Thử Chrome Android và Safari iPhone khi có thiết bị, cùng các ca hủy chụp, ảnh trong thư viện, ảnh dọc/xiên, ảnh trắng, tệp hỏng và retry. Lưu bảng chỉ số đối chiếu mục tiêu đã chốt và ảnh minh chứng ba trạng thái giao diện theo mockup.

[Cấu hình, số đo và kịch bản demo Sprint 5–6](SPRINT5_6_REPORT.md)

## Sprint 7 · PDF có lớp chữ và PDF scan

**Phạm vi** · Sau khi duyệt phụ thuộc, thêm xử lý PDF theo từng trang như [đặc tả mở rộng](SPEC.md#7-nhánh-mở-rộng-cho-pdf-và-tài-liệu-có-bố-cục). Trích lớp chữ và tọa độ khi dùng được. Với trang scan, thử render 200–300 DPI rồi gọi lại `run_ocr`. Với trang lai, OCR vùng thiếu chữ và hợp nhất theo tọa độ.

**Đầu ra** · Văn bản và tọa độ theo trang cho PDF chữ, scan và lai.

**Nghiệm thu** · Viết test trước cho ba kiểu PDF, giữ thứ tự trang và tọa độ đúng, kiểm tra giới hạn tài nguyên và tệp hỏng. Đo CER và thời gian CPU trên trang scan có chữ nhỏ.

## Sprint 8 · Bố cục, bảng và PDF tìm kiếm được

**Phạm vi** · Phân tích bố cục để đọc nhiều cột đúng thứ tự, phục hồi cấu trúc ô bảng và xuất PDF có lớp chữ tìm kiếm được. Chốt hợp đồng đầu ra và tập nhãn của từng tính năng theo [đặc tả mở rộng](SPEC.md#7-nhánh-mở-rộng-cho-pdf-và-tài-liệu-có-bố-cục).

**Đầu ra** · Văn bản nhiều cột, kết quả bảng có cấu trúc và tệp PDF có lớp chữ.

**Nghiệm thu** · Kiểm thử trước với tài liệu gán nhãn thứ tự đọc, bảng gán nhãn hàng/cột và trang scan có bản chép. Kiểm tra từ có thể tìm, chọn và sao chép trong PDF, với lớp chữ khớp vị trí trên trang.

## Sprint 9 · Chữ viết tay

**Phạm vi** · Bổ sung yêu cầu về chữ viết tay, dữ liệu có quyền sử dụng, cấu hình mô hình và tiêu chí chất lượng CPU vì [phạm vi gốc](SPEC.md#1-bài-toán-và-phạm-vi) mới nêu đây là hướng mở rộng. Đo tính khả thi trước khi tích hợp luồng viết tay với web.

**Đầu ra** · Đặc tả và benchmark khả thi, sau đó tích hợp luồng viết tay khi kết quả đạt tiêu chí đã chốt.

**Nghiệm thu** · Có tập test viết tay độc lập với train/validation, số đo CER và độ trễ trên CPU, cùng kiểm thử hồi quy cho luồng chữ in khi tích hợp.
