# Kiến trúc ứng dụng web OCR Việt–Anh

> **Tài liệu lưu trữ.** Đây là bản kế hoạch và nhật ký trong quá trình làm. Phần mô tả hệ thống hiện tại nằm ở [docs/](../README.md). Một số mục ở đây là dự định chưa triển khai, ví dụ chỉnh phối cảnh và Sprint 7–9.

Ứng dụng bản đầu chạy trong **một tiến trình web FastAPI**, phục vụ giao diện HTML, CSS và JavaScript cùng nguồn với API. Web và chương trình benchmark dùng chung một pipeline Python. OpenCV chuẩn hóa và tăng cường ảnh, PP-OCRv5 Mobile Det tìm vùng chữ, VietOCR `vgg_seq2seq` đọc từng dòng trên CPU. Phạm vi, công thức xử lý ảnh và tiêu chí đánh giá nằm trong [đặc tả OCR](SPEC.md). [Tài liệu FastAPI về tài nguyên tĩnh](https://fastapi.tiangolo.com/tutorial/static-files/)

Phương án triển khai demo đã chốt là **FastAPI và OCR trên laptop, Cloudflare Quick Tunnel cấp URL HTTPS tạm**. Chi tiết kết nối và đo tốc độ qua tunnel nằm ở [mục triển khai demo](#7-kiến-trúc-triển-khai-demo).

## 1. Cây thư mục đề xuất

Tạo các tệp khi bắt đầu bước triển khai tương ứng. Tên dưới đây là cấu trúc đích.

```text
ImageProcess/
├── SPEC.md
├── docs/
│   └── ARCHITECTURE.md
├── pyproject.toml
├── app/
│   ├── main.py
│   ├── api.py
│   ├── image_io.py
│   ├── ocr/
│   │   ├── pipeline.py
│   │   ├── preprocess.py
│   │   ├── detection.py
│   │   ├── recognition.py
│   │   └── types.py
│   └── web/
│       ├── index.html
│       └── static/
│           ├── app.js
│           └── styles.css
├── scripts/
│   └── benchmark_ocr.py
├── weights/                 # trọng số tải cục bộ
├── data/                    # dữ liệu benchmark tải cục bộ
└── tests/
    ├── test_api.py
    ├── test_preprocess.py
    ├── test_pipeline.py
    └── fixtures/
```

| Nơi đặt mã | Trách nhiệm |
| --- | --- |
| `app/main.py` | Khởi tạo FastAPI, cấu hình vòng đời tiến trình, nạp mô hình và gắn `GET /`, `/static`, `POST /ocr`. |
| `app/api.py` | Nhận `multipart/form-data`, gọi hàm giải mã ảnh và pipeline, chuyển dữ liệu kết quả thành JSON theo `SPEC.md`. Quy định lỗi HTTP và giới hạn mức đồng thời tại đây. |
| `app/image_io.py` | Kiểm tra loại tệp thực tế, giới hạn byte và pixel, giải mã và áp dụng hướng EXIF. Trả ảnh RGB đã chuẩn hóa để API và script benchmark dùng chung. |
| `app/ocr/pipeline.py` | Điều phối tiền xử lý, phát hiện, quét lại nếu bật, cắt dòng, nhận dạng và ghép kết quả. Đo thời gian theo công đoạn. |
| `app/ocr/preprocess.py` | Tìm vùng trang, chỉnh phối cảnh, tính histogram, chọn ảnh gốc, logarit hoặc Retinex. Trả ảnh làm việc và thông tin quy đổi tọa độ về ảnh nguồn. |
| `app/ocr/detection.py` | Chạy PP-OCRv5 Mobile Det và chuẩn hóa khung trả về. Chứa logic quét lại ở vùng chọn, chia ô chồng mép và loại khung trùng khi tính năng này được triển khai. |
| `app/ocr/recognition.py` | Chuẩn bị ảnh dòng và gọi VietOCR `predict_batch()`. Giữ thứ tự tương ứng giữa các crop và kết quả. |
| `app/ocr/types.py` | Kiểu dữ liệu dùng chung như đa giác dòng, kết quả OCR và thời gian từng công đoạn. Kiểu dữ liệu công khai của pipeline dùng tọa độ pixel trên ảnh đã chuẩn hóa hướng. |
| `app/web/` | `index.html` chứa thao tác camera và chọn ảnh. `app.js` quản lý ảnh xem trước, gửi OCR, vẽ khung và sao chép. `styles.css` bố trí ưu tiên điện thoại và chuyển sang hai cột trên desktop. Chỉ thư mục `static/` được phục vụ dưới `/static`. |
| `scripts/benchmark_ocr.py` | Đọc danh sách mẫu và nhãn, gọi pipeline, tính chỉ số và ghi kết quả thí nghiệm. |
| `tests/` | Kiểm thử các phép xử lý ảnh, luồng pipeline và hợp đồng HTTP. `fixtures/` chỉ chứa ảnh nhỏ đã được phép dùng cho kiểm thử. |
| `pyproject.toml` | Khai báo phiên bản Python, phụ thuộc trực tiếp và cấu hình công cụ kiểm thử khi bắt đầu cài đặt. |

## 2. Giao diện pipeline và hướng phụ thuộc

Web chỉ trao đổi với backend qua HTTP. `api.py` và `benchmark_ocr.py` cùng gọi một hàm `run_ocr` trong `app/ocr/pipeline.py`. Hàm nhận ảnh RGB đã chuẩn hóa hướng, tham chiếu đến hai mô hình đã nạp và các tham số xử lý ảnh. Kết quả chứa văn bản, các dòng theo thứ tự đọc, đa giác, nhánh xử lý, cảnh báo và thời gian. Kiểu dữ liệu của pipeline độc lập với FastAPI và định dạng JSON.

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

`pipeline.py` giữ phần cắt dòng, ghép kết quả và sắp xếp thứ tự đọc trong bản đầu. Các module xử lý ảnh và thực thi mô hình trả dữ liệu về pipeline thay vì viết kết quả ra tệp. Tùy chọn preview chỉ ảnh hưởng đến việc tạo ảnh xem trước và kích thước phản hồi. Phép tiền xử lý có thể được chọn riêng để tái lập các cấu hình A/B trong benchmark.

## 3. Luồng upload và hợp đồng tọa độ

1. Trình duyệt nhận ảnh chụp hoặc ảnh từ thiết bị và hiển thị xem trước. Khi người dùng bấm **Đọc chữ**, gửi tệp ảnh nguồn trong trường `file` tới `POST /ocr`. Khi chế độ demo cần xem ảnh tiền xử lý, gửi thêm tùy chọn lấy preview.
2. Backend kiểm tra kích thước yêu cầu và byte đọc vào. Kiểm tra kích thước pixel trước khi giải mã toàn ảnh. Chuẩn hóa EXIF một lần, lấy ảnh này làm **hệ tọa độ nguồn**. Trả thông báo rõ cho ảnh hỏng, định dạng chưa hỗ trợ hoặc ảnh vượt giới hạn. [Tài liệu FastAPI về upload](https://fastapi.tiangolo.com/tutorial/request-files/)
3. Pipeline xác định vùng trang, chọn phép tăng cường, rồi chạy detector. Nếu lượt quét cục bộ được kích hoạt, nhận khung từ các vùng trên ảnh nguồn và hợp nhất trước khi cắt. Đa giác từ ảnh thu nhỏ, ảnh đã nắn hoặc ô con đều được quy đổi về hệ tọa độ nguồn.
4. Cắt và nắn dòng từ ảnh nguồn có chừa viền, đọc theo lô, ghép theo thứ tự đọc của trang một cột và chuẩn hóa Unicode NFC. Khi ảnh hợp lệ nhưng không tìm thấy chữ, trả danh sách rỗng cùng cảnh báo để web phân biệt với lỗi upload.
5. Web dùng `image_size` để quy đổi các điểm `polygon` sang kích thước hiển thị của ảnh nguồn. Ảnh đã chỉnh phối cảnh được trình bày ở khung xem riêng. Văn bản OCR được chèn dưới dạng văn bản thuần để nội dung trên tài liệu được hiển thị đúng như dữ liệu.

### Tải ảnh từ máy tính

Nút **Chọn ảnh** dùng trình chọn tệp của hệ điều hành. Vùng kéo thả desktop nhận cùng các định dạng JPG, JPEG và PNG. Cả hai thao tác tạo một `File` đi qua luồng xem trước, xác nhận **Đọc chữ** và gửi `POST /ocr` chung với điện thoại. Kiểm tra định dạng thật ở backend. [Mẫu giao diện desktop](../images/ui/desktop-upload.png)

### Mở camera trên điện thoại

- Nút **Chụp ảnh** kích hoạt trường `input type="file" accept="image/*" capture="environment"` để yêu cầu ứng dụng camera của điện thoại, ưu tiên camera sau. Nút **Chọn ảnh** dùng trường chọn tệp riêng với `accept="image/*"`. Tùy trình duyệt, nút chụp có thể mở trình chọn tệp. Cả hai trường trả về đối tượng `File` và đi vào cùng luồng xem trước. Khi hủy, giữ lại trạng thái trước đó. [Thuộc tính HTML `capture`](https://developer.mozilla.org/en-US/docs/Web/HTML/Reference/Attributes/capture)
- Hiển thị ảnh vừa chọn bằng URL tạm từ `File` trong trình duyệt, giải phóng URL khi đổi ảnh. Giữ nguyên tệp nguồn để gửi `multipart/form-data` khi bấm **Đọc chữ**. FastAPI kiểm tra định dạng thực tế và trả thông báo nếu thiết bị gửi định dạng chưa hỗ trợ. Trong lúc upload và OCR, chặn gửi lặp. Khi lỗi mạng, giữ ảnh để thử lại.
- Bố cục mobile dùng viewport theo chiều rộng thiết bị, cuộn dọc và hai tab **Văn bản** và **Ảnh**. Thanh **Sao chép** chừa khoảng cho vùng an toàn của máy. Tab ảnh tính tỷ lệ đa giác theo đúng kích thước ảnh hiển thị, kể cả khi xoay thiết bị. Bản rộng hiển thị hai khung đồng thời. Bám [mẫu giao diện điện thoại](../images/ui/mobile-result.png) và đặt mục tiêu vùng chạm 44 × 44 CSS px khi triển khai các thao tác chính.

## 4. Vòng đời mô hình và giới hạn CPU

- Nạp detector và recognizer một lần trong `lifespan` của FastAPI. Nạp lại khi tiến trình khởi động lại. Script benchmark nạp hai mô hình một lần cho mỗi lượt chạy và làm nóng trước khi đo. [Vòng đời ứng dụng FastAPI](https://fastapi.tiangolo.com/advanced/events/)
- Bắt đầu với một tiến trình web và **một lượt inference đồng thời** trên cặp mô hình dùng chung. Chạy tác vụ CPU ngoài vòng lặp sự kiện của web. Giới hạn số yêu cầu chờ để kiểm soát độ trễ khi có nhiều người tải ảnh. Kiểm chứng mức đồng thời và số luồng CPU trước khi tăng tải. [Tài liệu FastAPI về tác vụ đồng bộ và bất đồng bộ](https://fastapi.tiangolo.com/async/#path-operation-functions)
- Cấu hình đường dẫn checkpoint, số luồng, kích thước ảnh và số ô quét thêm tại điểm khởi động. Bật quét lại sau khi thử độ phân giải cao hơn trên vùng nguồn và đo được lợi ích. Mỗi lượt quét thêm có giới hạn vùng để giữ p95 trong ngân sách đã chọn.
- Đặt ảnh người dùng, dữ liệu đánh giá, checkpoint và kết quả benchmark ngoài thư mục tài nguyên web. Cấu hình đường dẫn cục bộ cho dữ liệu và mô hình. Nhật ký vận hành chỉ ghi trạng thái, nhánh xử lý, kích thước ảnh và thời gian, giúp truy lỗi mà vẫn giữ riêng nội dung tài liệu.

Sprint 2 khởi động một worker CPU để nạp và sử dụng cặp mô hình trên cùng luồng. API nhận tối đa ba yêu cầu cùng lúc, gồm một lượt xử lý và tối đa hai lượt chờ. Cấu hình mặc định dùng 2 luồng tính toán và cạnh dài detector 960 px. Đặt `TEXTSNAP_CPU_THREADS`, `TEXTSNAP_DETECTOR_MAX_SIDE`, `TEXTSNAP_DETECTOR_DIR` hoặc `TEXTSNAP_CHECKPOINT` trước khi khởi động nếu cần đổi giá trị.

Chạy thử API cục bộ bằng hai lệnh sau từ thư mục dự án. Chạy Uvicorn ở một terminal và gửi ảnh từ terminal khác.

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
curl -sS -F 'file=@data/sprint1_baseline/01.png' -F 'preview=true' http://127.0.0.1:8000/ocr
```

### Lưu trọng số và dữ liệu cục bộ

| Thư mục hoặc tệp | Nội dung |
| --- | --- |
| `weights/PP-OCRv5_mobile_det/` | Gói inference dành cho PaddleOCR, tải từ tài khoản PaddlePaddle. |
| `weights/vietocr/vgg_seq2seq.pth` | Checkpoint VietOCR từ nguồn của tác giả. |
| `data/icdar2015_recognition/` | Bản dữ liệu từ đã cắt để đo nhận dạng độc lập. |
| `data/icdar2015_scene/` | Ảnh cảnh thực đầy đủ và nhãn tứ giác để đo Detection và đầu cuối. |

Đặt `weights/` và `data/` trong thư mục dự án để dùng offline, rồi thêm chúng vào `.gitignore` khi dùng Git. Giữ mã, tài liệu và manifest nguồn trong Git. Test fixture nhỏ được phép chia sẻ vẫn đặt riêng dưới `tests/fixtures/`. Tải trọng số một lần trước demo, sau đó cấu hình FastAPI và benchmark trỏ vào cùng bản cục bộ. [Nguồn trọng số](SPEC.md#nguồn-trọng-số-mô-hình) · [Nguồn dữ liệu benchmark](SPEC.md#dữ-liệu-test-trên-hugging-face)

## 5. Benchmark và kiểm thử theo thư mục

**Benchmark trực tiếp** dùng `scripts/benchmark_ocr.py` để đo pipeline sau khi làm nóng, tách thời gian tiền xử lý, phát hiện, quét lại, cắt dòng và nhận dạng. Mỗi dòng số liệu gắn với mã ảnh, nhóm Việt/Anh/Việt–Anh, điều kiện ảnh, phiên bản mô hình và cấu hình CPU. Trên ICDAR 2015, chương trình đánh giá Recognition độc lập bằng crop theo nhãn từ. Đánh giá đầu cuối chạy từ ảnh đầy đủ. Tập tài liệu tự thu thập dùng nhãn dòng theo `SPEC.md`.

Nạp mẫu benchmark từ dữ liệu đã tải về và ghi nguồn, revision, split cùng số mẫu thực tế. Bản từ đã cắt trên Hugging Face đưa trực tiếp vào recognizer. Bản ảnh đầy đủ đọc ZIP nhãn riêng để chấm detector và đầu cuối. Đo cùng tập ảnh và cấu hình CPU khi so các nhánh. Phần thời gian tải dữ liệu từ Hugging Face được tách khỏi số đo OCR.

Nghiệm thu OCR chạy cả hai bộ Hugging Face đã ghim revision. Chạy `dataset/` riêng để kiểm tra luồng đọc ảnh từ thư mục cục bộ. Các ảnh hiện là bản sao của bộ ICDAR đầy đủ, vì vậy số mẫu độc lập lấy từ một bộ 500 ảnh. [Quy tắc kiểm thử và dữ liệu](SPRINTS.md#quy-tắc-kiểm-thử-và-dữ-liệu)

**Benchmark web** đo từ lúc gửi ảnh đến lúc văn bản được hiển thị, với chế độ preview và đường truy cập (`localhost` hoặc URL Quick Tunnel) được ghi rõ trên mỗi phép chạy. So p50 và p95 ở web với thời gian pipeline để nhận ra phần chờ, truyền tệp hoặc hiển thị. Báo CER và Recall cùng độ trễ để thấy chi phí của nhánh quét chữ nhỏ hoặc ảnh tối, nhòe.

| Tệp kiểm thử | Tình huống cần bắt lỗi |
| --- | --- |
| `test_preprocess.py` | Chọn đúng nhánh với dữ liệu mẫu sáng đều, tối đều và có bóng. Quy đổi được tọa độ sau resize và chỉnh phối cảnh. |
| `test_pipeline.py` | Khung phát hiện trùng sau quét lại chỉ được đọc một lần. Kết quả theo thứ tự dòng, gồm dòng Việt–Anh có dấu. Trang không có chữ trả kết quả rỗng. |
| `test_api.py` | Upload hợp lệ, ảnh xoay, ảnh hỏng, vượt giới hạn byte/pixel và định dạng chưa hỗ trợ. JSON trả đủ trường mà web cần và tọa độ khớp hệ ảnh đã chuẩn hóa. |

Viết kiểm thử trước cho nhánh xử lý ảnh, quy đổi tọa độ và kiểm tra đầu vào. Dùng ảnh nhỏ và mô hình giả lập cho các kiểm thử logic. Chạy riêng một ca tích hợp bằng checkpoint thật trên CPU để kiểm tra cả hai mô hình nối đúng và để lấy baseline ban đầu.

## 6. Thứ tự triển khai và phần mở rộng

1. Dựng pipeline xử lý một ảnh ở chế độ trực tiếp. Lấy được khung chữ, văn bản và thời gian với các ảnh Việt, Anh và ảnh có dòng trộn.
2. Nối `POST /ocr` với pipeline rồi làm trang upload và hiển thị khung. Kiểm thử ảnh xoay, lỗi file và cảnh báo ảnh khó đọc.
3. Thêm logarit và Retinex vào `preprocess.py`. Chạy benchmark A/B, sau đó mới chọn tham số và đánh giá nhánh quét lại trong `detection.py`.
4. Khi triển khai PDF, thêm module xử lý tài liệu để quyết định từng trang đi theo nhánh lấy lớp chữ hoặc render ra ảnh. Trang scan gọi lại `run_ocr` theo từng trang. Các bước sắp xếp nhiều cột và khôi phục bảng nằm ở module phân tích bố cục khi phạm vi mở rộng cần đến chúng.

## 7. Kiến trúc triển khai demo

```mermaid
flowchart LR
    WEB[Điện thoại hoặc máy tính người xem] -->|HTTPS| TUN[Cloudflare Quick Tunnel]
    subgraph LAPTOP[Laptop chạy demo]
        CF[cloudflared] -->|HTTP cục bộ| API[FastAPI 127.0.0.1:8000]
        API -->|POST /ocr| OCR[PP-OCRv5 Mobile Det và VietOCR trên CPU]
    end
    TUN -->|Yêu cầu qua kênh đã mở| CF
```

FastAPI phục vụ cả `GET /`, `/static` và `POST /ocr`. Trình duyệt dùng **cùng URL** cho giao diện và API, với đường dẫn tương đối `/ocr`. `cloudflared` mở kết nối từ laptop đến Cloudflare và chuyển tiếp yêu cầu đến `http://127.0.0.1:8000`. CPU trên laptop chạy tiền xử lý và cả hai mô hình. Quick Tunnel cấp link `trycloudflare.com` miễn phí cho buổi demo. Link hoạt động trong khi FastAPI và tunnel còn chạy. Theo mặc định, ai có URL tạm đều có thể truy cập, nên buổi demo dùng ảnh mẫu và ảnh được phép chia sẻ. [Cloudflare Quick Tunnels](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

1. Khi app đã chạy được, khởi động FastAPI trên `127.0.0.1:8000` và thử phân tích một ảnh mẫu tại địa chỉ này. Sau khi mô hình đã nạp, chạy `cloudflared tunnel --url http://127.0.0.1:8000` để lấy link demo.
2. Dùng điện thoại bảo vệ mở link HTTPS, bấm **Chụp ảnh**, xem trước, thử **Chụp lại** rồi bấm **Đọc chữ**. Lặp lại với **Chọn ảnh** và xác nhận hai luồng đều trả được khung chữ, văn bản cùng chức năng sao chép. Thử hủy thao tác camera và chuyển giữa hai tab khi màn hình nhỏ. Nếu mạng gián đoạn, có thể demo tại `http://127.0.0.1:8000` trên laptop.
3. Báo số đo CPU từ benchmark gọi pipeline trực tiếp trên laptop. Báo độ trễ đầu cuối của web qua link Quick Tunnel ở kết quả riêng và ghi rõ thiết bị, kết nối mạng cùng trạng thái đã làm nóng mô hình.
