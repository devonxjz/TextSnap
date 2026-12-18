# Đặc tả hệ thống OCR tài liệu Việt–Anh trên CPU

> **Tài liệu lưu trữ.** Đây là bản kế hoạch và nhật ký trong quá trình làm. Phần mô tả hệ thống hiện tại nằm ở [docs/](../README.md). Một số mục ở đây là dự định chưa triển khai, ví dụ chỉnh phối cảnh và Sprint 7–9.

## 1. Bài toán và phạm vi

Người dùng chụp hoặc tải lên ảnh tài liệu để lấy văn bản tiếng Việt và tiếng Anh. Ảnh từ điện thoại có thể chụp xiên, thiếu sáng, đổ bóng, nhòe do rung hoặc có chữ nhỏ. Hệ thống cần phát hiện dòng, đọc chữ và dấu theo ngôn ngữ gốc, rồi trả kết quả với độ trễ đo được trên CPU.

**Phạm vi bản đầu** là ảnh chụp một trang chữ in, bố cục một cột, gồm tài liệu tiếng Việt, tiếng Anh và Việt–Anh cùng trang hoặc cùng dòng. Web hiển thị ảnh gốc, ảnh sau tiền xử lý, các khung dòng chữ và văn bản có thể sao chép. Cùng pipeline có thể dùng cho ảnh scan. Hỗ trợ tệp PDF, bảng biểu, nhiều cột và chữ viết tay thuộc phạm vi mở rộng. ICDAR 2015 dùng để đánh giá riêng trên ảnh cảnh thực.

**Cấu hình đã chốt** dùng **PP-OCRv5 Mobile Det** (`PP-OCRv5_mobile_det`) để phát hiện vùng chữ và **VietOCR `vgg_seq2seq`** để nhận dạng từng dòng. OpenCV xử lý ảnh. FastAPI là lựa chọn cho backend. Bản đầu dùng trọng số pretrained. Nếu học phần yêu cầu huấn luyện hoặc lỗi nhận dạng vẫn cao trên các ảnh dòng được cắt chuẩn, có thể fine-tune riêng VietOCR từ checkpoint có sẵn.

Bộ nhận dạng cần có từ vựng chứa các chữ và dấu tiếng Việt. Từ điển của hai bản phát hành `PP-OCRv6_medium_rec` và `latin_PP-OCRv5_mobile_rec` đã đối chiếu thiếu một số ký tự như `ấ`, `ệ`, `ỗ`, `ở`. Từ vựng VietOCR có các ký tự này. Độ đúng trên ảnh thực tế được đánh giá bằng CER. [Từ điển PP-OCRv6](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec/blob/main/inference.yml) · [Từ điển PP-OCRv5 Latin](https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec/blob/main/inference.yml) · [Từ vựng VietOCR](https://github.com/pbcquoc/vietocr/blob/master/config/base.yml)

### Nguồn trọng số mô hình

| Bước | Trọng số và cách dùng |
| --- | --- |
| Phát hiện dòng với `PP-OCRv5_mobile_det` | Lấy bản inference của PaddlePaddle trên Hugging Face. Nếu tải thủ công, giữ chung các tệp `inference.json`, `inference.pdiparams` và `inference.yml` trong một thư mục để nạp bằng `TextDetection` trên CPU. [Model card chính thức](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det) · [Tệp inference](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det/tree/0d63e78e2b680928f6b1747d76a08db6e645efb7) |
| Đọc dòng với VietOCR `vgg_seq2seq` | Dùng cấu hình `vgg_seq2seq` cùng checkpoint `.pth` do tác giả phát hành. Đặt `weights` trỏ đến tệp cục bộ khi chạy demo và benchmark. [Cấu hình của tác giả](https://github.com/pbcquoc/vietocr/blob/master/config/vgg-seq2seq.yml) · [Tải checkpoint](https://vocr.vn/data/vietocr/vgg_seq2seq.pth) |

Có thể tải trọng số vào `weights/` và dữ liệu benchmark vào `data/` bên trong thư mục dự án. Lưu các thư mục này cục bộ và loại khỏi các commit Git. Giữ trong tài liệu hoặc manifest các thông tin để tải lại đúng bản gồm URL, revision nếu có và mã SHA-256 của tệp đã tải. Xem [cách tổ chức tài sản cục bộ](ARCHITECTURE_GOC.md#lưu-trọng-số-và-dữ-liệu-cục-bộ).

## 2. Yêu cầu sản phẩm

- Giao diện ưu tiên điện thoại. Người dùng có thể bấm **Chụp ảnh** để mở camera hoặc **Chọn ảnh** để lấy ảnh có sẵn. Web cho xem trước và chụp lại trước khi gửi ảnh đi OCR.
- Trên máy tính, **Chọn ảnh** mở trình chọn tệp của hệ điều hành. Người dùng cũng có thể kéo thả ảnh JPG, JPEG hoặc PNG. Hai thao tác cùng mở màn xem trước và gửi ảnh qua `POST /ocr` khi bấm **Đọc chữ**. [Mẫu màn hình tải ảnh](../images/ui/desktop-upload.png)
- API giới hạn dung lượng tệp và số pixel giải mã. Kiểm tra định dạng thực tế và khả năng giải mã trước khi đưa ảnh vào mô hình. Trả lỗi rõ ràng cho tệp quá lớn, định dạng chưa hỗ trợ hoặc ảnh hỏng.
- Kết quả gồm văn bản toàn trang, từng dòng kèm đa giác, nhánh tiền xử lý đã chọn và thời gian theo công đoạn. Khi xử lý thành công nhưng không phát hiện được dòng, trả kết quả rỗng kèm thông báo để người dùng kiểm tra hoặc chụp lại.
- Demo có thể bật chế độ đối chiếu cùng một ảnh giữa OCR trực tiếp và OCR có tăng cường. Web hiển thị ảnh trước/sau, khung chữ trên ảnh gốc và văn bản có thể sao chép.
- Bộ xử lý chạy trên CPU. Mô hình được nạp khi tiến trình khởi động và dùng lại cho các yêu cầu sau. Bắt đầu với một tiến trình xử lý OCR và giới hạn số yêu cầu chạy đồng thời. Điều chỉnh số luồng và mức đồng thời dựa vào benchmark.

### Giao diện điện thoại và luồng chụp ảnh

1. **Mở camera.** Trên điện thoại, **Chụp ảnh** là nút chính và ưu tiên camera sau. **Chọn ảnh** luôn sẵn để dùng ảnh trong thư viện hoặc khi trình duyệt mở trình chọn tệp. Camera chỉ được mở theo thao tác của người dùng. Nếu hủy chụp, giữ nguyên ảnh và kết quả đang có. [HTML Media Capture](https://www.w3.org/TR/html-media-capture/)
2. **Xem trước và gửi ảnh.** Khi chụp hoặc chọn xong, hiển thị ảnh với hai thao tác **Chụp lại** hoặc **Đổi ảnh**, và **Đọc chữ**. Gợi ý chụp đủ bốn góc giấy, giữ máy ổn định và tránh bóng che chữ. Chỉ gửi ảnh khi bấm **Đọc chữ**. OCR dùng tệp ảnh người dùng chọn ở độ phân giải nguồn. Khi đang xử lý, giữ ảnh xem trước và chặn gửi trùng. Nếu upload lỗi, giữ ảnh để có thể thử lại.
3. **Xem kết quả.** Màn hình hẹp hiển thị một cột với hai tab **Văn bản** và **Ảnh**. Tab **Ảnh** cho xem ảnh gốc có khung chữ và ảnh sau xử lý. Nút **Sao chép** nằm ở vị trí dễ bấm. Khi có vùng khó đọc, hiển thị nhãn bằng chữ cạnh dấu hiệu màu và chỉ vị trí nếu backend trả được tọa độ.

Các nút chính trên điện thoại có vùng chạm tối thiểu **44 × 44 CSS px** theo mục tiêu thiết kế. Kiểm tra bố cục ở chiều rộng **360 và 390 CSS px**, cuộn dọc và giữ quyền phóng to của trình duyệt. Chừa khoảng cho thanh thao tác dưới cùng để phần cuối văn bản vẫn đọc được. Trên desktop, giữ bố cục đối chiếu ảnh và văn bản cạnh nhau. [Mẫu giao diện điện thoại](../images/ui/mobile-result.png) · [WCAG 2.2](https://www.w3.org/TR/WCAG22/)

## 3. Kiến trúc và luồng dữ liệu

**Triển khai demo** dùng URL HTTPS tạm của **Cloudflare Quick Tunnel** để truy cập FastAPI chạy trên laptop. Giao diện và `POST /ocr` dùng cùng hostname. FastAPI, xử lý ảnh và hai mô hình OCR cùng chạy trên CPU laptop. Xem [kiến trúc triển khai demo](ARCHITECTURE_GOC.md#7-kiến-trúc-triển-khai-demo).

| Thành phần | Trách nhiệm |
| --- | --- |
| Trình duyệt | Chụp hoặc chọn ảnh, tải lên, vẽ khung chữ và hiển thị kết quả. Đo thời gian từ lúc gửi ảnh đến lúc hiển thị văn bản. |
| FastAPI | Nhận `POST /ocr`, kiểm tra đầu vào, gọi pipeline và trả JSON. Tách thời gian chờ xử lý khỏi thời gian chạy OCR khi đo tải đồng thời. |
| Pipeline OCR trong tiến trình backend | Chuẩn hóa hướng, chọn phép xử lý ảnh, phát hiện dòng, cắt vùng chữ, nhận dạng và ghép văn bản. Ghi thời gian theo từng bước. |

```mermaid
sequenceDiagram
    participant Web as Trình duyệt
    participant API as FastAPI
    participant OCR as Pipeline OCR trên CPU
    Web->>API: POST /ocr với ảnh chụp hoặc ảnh tải lên
    API->>API: Kiểm tra tệp, giải mã và chuẩn hóa hướng
    alt Ảnh hợp lệ
        API->>OCR: Ảnh đã chuẩn hóa
        OCR->>OCR: Xác định vùng trang và đo histogram
        OCR->>OCR: Chọn ảnh gốc, logarit hoặc Retinex
        OCR->>OCR: PP-OCRv5 Mobile Det phát hiện khung dòng
        opt Kích hoạt quét lại cục bộ
            OCR->>OCR: Phát hiện trên vùng ảnh nguồn và gộp khung trùng
        end
        OCR->>OCR: Quy đổi tọa độ, cắt và nắn từng dòng
        OCR->>OCR: VietOCR nhận dạng theo lô và ghép văn bản
        OCR-->>API: Văn bản, khung dòng, cảnh báo và số đo
        API-->>Web: JSON kết quả
        Web->>Web: Hiển thị ảnh, khung dòng và văn bản
    else Tệp không hợp lệ
        API-->>Web: Lỗi có thông báo rõ ràng
    end
```

### Hợp đồng đầu vào và đầu ra

`POST /ocr` nhận một ảnh JPEG hoặc PNG trong trường multipart `file`. Trường tùy chọn `preview` nhận `true` hoặc `false`, mặc định `false`. Trả HTTP 200 kể cả khi danh sách dòng rỗng.

| Trường | Nội dung |
| --- | --- |
| `text` | Văn bản toàn trang theo thứ tự đọc. Ảnh giao diện nhận diện được có dòng trống giữa các khối. |
| `lines` | Danh sách theo thứ tự đọc. Mỗi mục gồm `text` và `polygon` chứa bốn cặp `[x, y]` theo pixel của ảnh đã chuẩn hóa hướng. |
| `image_size` | Đối tượng gồm `width` và `height` theo pixel sau chuẩn hóa hướng, dùng để vẽ khung đúng tỷ lệ trên trình duyệt. |
| `preprocessing` | `method` cho biết nhánh tăng cường. `perspective_corrected` cho biết có chỉnh phối cảnh hay không. |
| `timings_ms` | `preprocessing`, `detection`, `cropping`, `recognition`, `assembly` và `total` tính trong pipeline. `queue_wait` đo thời gian chờ worker sau khi nhận multipart. Bổ sung thời gian quét lại nếu bật tính năng. |
| `warnings` | Danh sách mã cảnh báo. `no_text_detected` khi không tìm thấy chữ hoặc mọi dòng đọc ra rỗng. `image_blurred` khi mọi khung chữ đều quá mềm, `glare_detected` khi 2–50% pixel là trắng bão hòa, `page_rotated` khi đa số khung chữ cao hơn rộng. Cảnh báo vùng khó đọc kèm tọa độ khi hệ thống xác định được vị trí. |
| `preview` | Data URL JPEG của ảnh đã tiền xử lý dùng cho detector, với cạnh dài tối đa 640 px khi gửi `preview=true`. |
| `histograms` | Khi gửi `preview=true`, `before` và `after` chứa 256 số đếm pixel theo mức xám của ảnh làm việc trước và sau tăng cường. Web dùng chung thang `log₁₀(1 + số pixel)` để so sánh. |

Ảnh dùng để vẽ đa giác phải cùng hướng với ảnh mà API dùng làm hệ tọa độ. Trong luồng chính, vẽ khung trên ảnh gốc đã chuẩn hóa hướng. Ảnh tăng cường dùng một khung xem riêng. Phần ảnh xem trước và thời gian hiển thị được tính vào số đo đầu cuối của web khi chế độ demo bật.

Với ảnh giao diện nền sáng có đường ngăn thanh bên, thanh đầu trang và các thẻ nội dung rõ, pipeline đọc lần lượt từng khối. Các nhãn và giá trị trong thẻ được ghép theo ô điều khiển. Biểu tượng nhận diện được được loại trước bước đọc chữ. Pipeline dùng lọc thông cao Butterworth trong miền FFT ở mép phải vùng cắt để kiểm tra dấu chấm sau ngoặc đóng và dấu chấm than bị bỏ sót. Ảnh tài liệu dùng thứ tự đọc một cột.

API giới hạn **20 MiB mỗi ảnh**, **25 triệu pixel** và **20 MiB + 64 KiB cho cả multipart**. Phản hồi lỗi chứa `detail.code` và `detail.message`. Mã HTTP gồm 400 cho ảnh hỏng hoặc multipart lỗi, 413 khi vượt giới hạn, 415 cho định dạng gửi chưa hỗ trợ và 422 cho thiếu trường ảnh hoặc giá trị preview sai. Khi hết chỗ nhận yêu cầu, API trả 503 cùng `Retry-After`.

## 4. Thiết kế xử lý ảnh và OCR

### Hình học và ảnh nguồn

Chuẩn hóa hướng ảnh theo thông tin xoay có sẵn. Tìm vùng trang trên ảnh thu nhỏ. Khi xác định được bốn góc đủ tin cậy, tính phép biến đổi phối cảnh và dùng góc trang để tạo ảnh làm việc cho detector. Khi góc giấy không đáng tin cậy, dùng toàn ảnh đã chuẩn hóa hướng. Giữ ảnh nguồn và phép biến đổi giữa hai hệ tọa độ để quy đổi **bốn góc** của từng khung về ảnh nguồn. Cắt có viền nhỏ và nắn từng dòng từ nguồn để giữ nét nhỏ và dấu tiếng Việt. [Biến đổi hình học trong OpenCV](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

### Histogram và lựa chọn phép tăng cường

Tính histogram mức xám trên vùng trang làm việc. $P_{50}$ là trung vị cường độ. Hiệu $P_{90}-P_{10}$ mô tả độ rộng của phần giữa phân bố. Để nhận biết ánh sáng không đều, chia trang thành lưới khởi đầu $4\times4$. Gọi $m_i$ là trung vị cường độ của ô thứ $i$ và dùng $D=P_{90}(m)-P_{10}(m)$ để đo chênh lệch độ sáng giữa các ô. Chọn ngưỡng trên tập validation vì vùng ảnh minh họa, mảng đậm và viền trang cũng có thể làm các thống kê thay đổi.

| Tình trạng | Nhánh chọn |
| --- | --- |
| Nền gần đen với một phần nhỏ pixel sáng | Đảo mức xám cho detector và cho các dòng cắt từ ảnh ở độ phân giải nguồn. |
| Có dấu hiệu sáng tối không đều, $D > \tau_D$ | Ước lượng nền sáng bằng bộ lọc thông thấp Gaussian trong miền tần số rồi chuẩn hóa trong miền logarit theo Single-Scale Retinex. |
| Tối đều, $D \leq \tau_D$ và $P_{50} < \tau_L$ | Áp dụng biến đổi logarit với $I\in[0,1]$ và $\alpha>0$. |
| Các trường hợp còn lại | Dùng ảnh làm việc hiện có cho detector. |

Với nhánh đảo mức xám, loại nét trang trí nhận biết được trong vùng cắt. Khi nhận dạng một khoảng ngày tiếng Anh, đối chiếu dấu phân cách với nét ngang giữa hai số ngày trên ảnh trước khi sửa. Sửa `Al` thành `AI` khi toàn bộ cụm từ khớp với một dòng tiêu đề viết hoa có `AI` trên cùng ảnh.

Với ảnh tối đều, hàm logarit kéo giãn các mức xám thấp:

$$
I_{\mathrm{log}}=\frac{\ln(1+\alpha I)}{\ln(1+\alpha)}
$$

Với ảnh có bóng, $G_\sigma * I$ ước lượng nền sáng biến thiên chậm. Pipeline nhân phổ FFT của ảnh với đáp ứng Gaussian rồi dùng FFT ngược để lấy nền. $\varepsilon>0$ giúp phép logarit xác định. Kéo giãn kết quả về dải mức xám đầu vào của bước phát hiện. Chọn $\sigma$ theo tỷ lệ ảnh làm việc và thử trên tập validation.

$$
R=\ln(I+\varepsilon)-\ln((G_\sigma * I)+\varepsilon)
$$

Khi quét lại, từng ô lấy từ ảnh nguồn được tăng sáng theo cùng quy tắc với ảnh làm việc. Chế độ tăng nét bằng bộ lọc thông cao Butterworth đã bị loại bỏ: nó không đổi Recall và CER so với quét lại thường nhưng làm chậm thêm khoảng 0,5 s, và khi áp trước recognizer thì CER tăng vì sai dấu.

Cấu hình đầu dùng ảnh tăng cường cho **phát hiện** và ảnh cắt từ nguồn cho **nhận dạng**. Crop hẹp hơn 128 mức xám được kéo giãn tương phản (mức 1% → 0, mức 99% → 255) trước khi nhận dạng; trên mười trang có nhãn, ảnh tối giảm hơn một nửa lỗi ký tự và ảnh sạch không đổi. [Bài báo gốc về Retinex](https://doi.org/10.1109/83.557356)

### Chữ nhỏ và ảnh có nhiều lỗi cùng lúc

1. **Chữ nhỏ trên ảnh thu gọn nhưng còn đủ nét ở ảnh nguồn.** Chạy phát hiện toàn ảnh ở mức nhanh làm baseline. Thử thêm một lượt phát hiện ở độ phân giải cao hơn trên vùng nghi sót, chẳng hạn một dải có nét chữ nằm ngoài các khung đã tìm được. Khi lượt đầu không ra khung nhưng vùng trang vẫn có dấu hiệu chứa chữ, thử lượt bổ sung trong giới hạn đã đặt. Với vùng rộng, chia từ **ảnh nguồn** thành các ô có phần chồng mép để giảm nguy cơ cắt ngang dòng. Quy đổi khung về ảnh nguồn và gộp các khung trùng trước khi nhận dạng. Đo tỷ lệ dòng nhỏ tìm lại được và chi phí của lượt bổ sung.
2. **Chữ vừa nhỏ, vừa tối hoặc nhòe.** Lấy vùng từ ảnh nguồn trước, điều chỉnh độ sáng cục bộ nếu còn tối hoặc bị bóng rồi chạy detector ở độ phân giải cao hơn trên vùng đó. Dùng logarit khi vùng tối đều, Retinex khi nền sáng không đều. Không tăng nét: đã thử trước detector và trước recognizer, Recall không đổi mà CER tăng vì sai dấu. Cắt và nhận dạng sau khi đã gộp khung.
3. **Ảnh nguồn đã mất chi tiết.** Nếu các nét nhỏ đã dính vào nhau vì nhòe nặng, bị lóa trắng hoặc nằm ngoài khung ảnh, phóng to chỉ nội suy từ các pixel hiện có. Hiển thị kết quả đọc được cùng cảnh báo khi phát hiện dấu hiệu ảnh khó đọc. Gợi ý chụp gần hơn, giữ máy ổn định và dùng ánh sáng đều. Giới hạn lượt quét bổ sung theo ngân sách CPU. Khi kiểm thử, ghi riêng trường hợp hệ thống đọc sai mà không phát cảnh báo.

Chọn mức độ phân giải, phần chồng mép và điều kiện kích hoạt trên tập validation. Đánh giá riêng trường hợp kết hợp **chữ nhỏ + tối + nhòe**, vì kết quả trên từng lỗi riêng khó dự báo chất lượng khi chúng xuất hiện cùng lúc. [Thông số giới hạn kích thước Detection](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_detection.html) · [Phép nội suy và biến đổi hình học OpenCV](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html)

### Phát hiện, nhận dạng và hậu xử lý

Dùng `TextDetection` của PaddleOCR để chạy riêng detector. Thử giới hạn cạnh dài, chẳng hạn 960, 1280 và 1600 px. Đây là các mức thử nghiệm. Chọn cấu hình có độ trễ thấp nhất trong số các cấu hình đạt mục tiêu Recall và CER trên tập validation. Gọi `predict_batch()` của VietOCR cho các ảnh dòng. Giữ liên kết giữa kết quả và khung dòng, rồi ghép từ trên xuống cho tài liệu một cột. Chuẩn hóa Unicode NFC và giữ dấu, chữ hoa/thường cùng dấu câu trong văn bản trả về. [Cấu hình PaddleOCR Detection](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_detection.html) · [Mã VietOCR `predict_batch()`](https://github.com/pbcquoc/vietocr/blob/master/vietocr/tool/predictor.py)

Dùng VietOCR làm baseline cho cả ba nhóm Việt, Anh và Việt–Anh. Kiểm tra dòng trộn như `Họ và tên / Full name: Nguyễn Văn An`. Nếu CER trên tiếng Anh thuần cao, đối chiếu `en_PP-OCRv5_mobile_rec` trên cùng các ảnh cắt tiếng Anh để xem có đáng thêm chế độ English hay không. Với dòng trộn, giữ một bộ nhận dạng đã được kiểm chứng trên cả hai ngôn ngữ. [Mô hình PP-OCRv5 dành cho tiếng Anh](https://www.paddleocr.ai/latest/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html)

## 5. Bottleneck, rủi ro và cách kiểm tra

| Bottleneck hoặc lỗi | Dấu hiệu cần đo | Cách xử lý theo thứ tự ưu tiên |
| --- | --- | --- |
| Ảnh nhỏ làm detector bỏ sót dòng | Recall giảm trên vùng chữ nhỏ, chú thích hoặc phần trang bị bóng | Cắt nền ngoài trang nếu tìm được biên giấy. So sánh các độ phân giải detector và thử quét vùng ảnh nguồn hoặc các ô chồng mép. Giữ vùng cắt cho recognizer ở độ phân giải nguồn. |
| Chỉnh phối cảnh sai hoặc crop mất dấu | Khung chạm mép dấu. Dòng cắt chuẩn đọc tốt hơn dòng cắt tự động | Giữ nhánh dùng ảnh nguồn khi góc trang yếu. Quy đổi đúng bốn góc, chừa viền và kiểm tra ảnh cắt. |
| Tăng cường ảnh làm sai thêm | CER hoặc số lỗi dấu tăng mặc dù ảnh trông tương phản hơn | So sánh giữ nguyên ảnh, logarit và Retinex theo từng điều kiện. Dùng ngưỡng phân nhánh trên validation để giữ ảnh rõ đi thẳng. |
| Chữ nhỏ, tối và nhòe cùng lúc | Recall và CER xấu ngay cả khi vùng đã được quét lại. Ảnh dòng theo khung chuẩn cũng khó đọc | Giữ ảnh nguồn để kiểm tra chi tiết còn lại. Ưu tiên tăng sáng cục bộ và quét vùng có giới hạn. Đánh dấu cần kiểm tra hoặc chụp lại khi có dấu hiệu mất nét nghiêm trọng. |
| VietOCR xử lý nhiều dòng hoặc dòng rất dài | Thời gian nhận dạng tăng theo số dòng hoặc số lô. Dòng dài có thể bị nén khi chạm giới hạn chiều rộng | Dùng `predict_batch()` trước. Đo số dòng, số lô và thời gian nhận dạng. Tối ưu cách gom lô và số luồng sau khi có số đo. VietOCR gom theo chiều rộng hậu resize và giải mã tuần tự theo ký tự. [Mã xử lý đầu vào và giải mã VietOCR](https://github.com/pbcquoc/vietocr/blob/master/vietocr/tool/translate.py) |
| Quét lại làm tăng độ trễ ở ảnh khó | p95 tăng và có nhiều trang bị kích hoạt do bóng hoặc đường kẻ | Dùng một lượt phát hiện cho baseline. Khi thử quét lại, tìm dải ngang có dấu hiệu chữ chưa được khung bao phủ, gộp vùng nghi sót và giới hạn một lượt bổ sung. Gộp khung trùng trước nhận dạng. Chỉ giữ tính năng khi lợi ích chất lượng tương xứng với chi phí. |
| Tắc CPU khi nhiều lượt upload | p95 của web tăng trong khi thời gian OCR đơn lẻ ít thay đổi | Dùng lại mô hình, thử giới hạn mức đồng thời, đo riêng thời gian chờ và thời gian thực thi. Phân biệt độ trễ do OCR với tải ảnh, giải mã và hiển thị. |

## 6. Dữ liệu và thiết kế thực nghiệm

### Thu thập và gán nhãn

Bắt đầu thử luồng với khoảng 10 trang khác nhau. Sau đó mở rộng tập đánh giá với ảnh rõ, tối đều, bóng đổ, chụp xiên, chữ nhỏ và một số ảnh mờ hoặc lóa. Chụp nhiều điều kiện trên cùng một trang để đối chiếu. Gán **bản chép đúng theo thứ tự đọc** và **khung từng dòng** cho tập dùng để chấm Detection. Ghi số trang gốc, số ảnh, điều kiện chụp, kích thước ảnh và số dòng. Mọi ảnh của cùng trang gốc nằm trong cùng một tập. Dùng validation để chọn ngưỡng và độ phân giải, rồi đánh giá cấu hình đã chốt trên test. Nếu fine-tune, huấn luyện trên tập train và giữ nguyên cách chia theo trang gốc.

Chia tập tài liệu thành ba nhóm **Việt**, **Anh** và **Việt–Anh**. Nhóm Việt–Anh có mẫu trộn ngay trong cùng dòng. Ghi riêng điều kiện ảnh rõ, tối, nhòe, chữ nhỏ và trường hợp kết hợp nhiều lỗi. Nếu bổ sung ảnh suy giảm nhân tạo có kiểm soát, giữ ảnh gốc và các biến thể của nó trong cùng tập, rồi báo nhóm nhân tạo riêng với ảnh chụp thật.

### Benchmark ICDAR 2015

Challenge 4 dùng ảnh cảnh thực chụp bằng Google Glass và gán nhãn bằng tứ giác ở **mức từ**. Bộ dữ liệu có chữ nhòe và méo phối cảnh. Báo kết quả bộ này riêng với tập tài liệu Việt–Anh. Khi báo theo giao thức chính thức, áp dụng quy tắc bỏ qua vùng *do not care*, gồm các từ người gán nhãn đánh giá là không đọc được. [Bài báo ICDAR 2015](https://doi.org/10.1109/ICDAR.2015.7333942) · [Quy tắc gán nhãn và đánh giá](https://rrc.cvc.uab.es/files/short_rrc_2015.pdf#page=2) · [Ví dụ ảnh có nhòe và nhiễu](https://cmp.felk.cvut.cz/~neumalu1/publications/LukasNeumann_Disertation.pdf#page=36)

- **Recognition độc lập.** Cắt và nắn từ theo tứ giác chuẩn, rồi đối chiếu đầu ra với bản chép. Dùng đúng các ảnh cắt đó để so OCR trực tiếp và OCR sau tăng cường. Báo CER hoặc tỷ lệ từ đọc đúng cùng thời gian CPU. Gắn nhãn chất lượng rõ, tối, nhòe và chữ nhỏ cho tập con trước khi xem kết quả OCR, kèm số mẫu và tiêu chí phân nhóm.
- **Detection và đánh giá đầu cuối.** Chạy trên ảnh cảnh thực đầy đủ theo nhánh dùng toàn ảnh, sau đó nắn từng vùng chữ được phát hiện. Với benchmark ở mức từ, dùng giao thức tương ứng của ICDAR 2015. Báo riêng kết quả tài liệu chấm ở mức dòng để giữ đúng đơn vị nhãn.

#### Dữ liệu test trên Hugging Face

| Nguồn | Cách sử dụng |
| --- | --- |
| [MiXaiLL76/ICDAR2015_OCR](https://huggingface.co/datasets/MiXaiLL76/ICDAR2015_OCR/viewer/default/test) | Split `test` có **2.077 ảnh từ cắt sẵn**, với hai cột `image` và `text`. Dùng để đo riêng Recognition của VietOCR trên CPU bằng CER hoặc tỷ lệ từ đọc đúng. Ghi revision `7993b8bd9e20756684c97d539f0043923793b1b5` khi chạy bản đã đối chiếu. |
| [dlxjj/ICDAR2015](https://huggingface.co/datasets/dlxjj/ICDAR2015/tree/main) | Bản sao các gói ICDAR. Lấy `ch4_test_images.zip` và `Challenge4_Test_Task1_GT.zip` tại revision `58ed0792a6cd437674036f21ad0488354eda4387`. Ghép ảnh với nhãn tứ giác theo tên gốc để đánh giá Detection và toàn pipeline trên **500 ảnh đầy đủ**. Dataset Viewer của bản sao chỉ có cột ảnh, nên đọc nhãn riêng từ tệp ZIP. [Nguồn và giao thức Challenge 4](https://rrc.cvc.uab.es/?ch=4) |

Nạp split Recognition bằng Python khi đã có thư viện `datasets`.

```python
from datasets import load_dataset

ds = load_dataset(
    "MiXaiLL76/ICDAR2015_OCR",
    split="test",
    revision="7993b8bd9e20756684c97d539f0043923793b1b5",
)
```

Chạy cả hai bộ Hugging Face khi nghiệm thu OCR. Tải dữ liệu một lần và chạy benchmark cục bộ bằng cùng checkpoint với app. Nếu fine-tune, cập nhật trọng số trên `train` và chọn ngưỡng hoặc cấu hình trên validation tách từ train. Giữ nguyên `test` cho đánh giá sau khi chốt cấu hình. Khi đo độ bền, báo riêng kết quả nhóm tối, nhòe và chữ nhỏ nếu đã gán nhóm trước khi xem kết quả. Ghi rõ bản sao sử dụng và trích nguồn ICDAR gốc. Kết quả OCR Việt–Anh trên trang tài liệu vẫn lấy từ tập ảnh tự thu thập.

Chạy `dataset/` trong một lượt test cục bộ riêng. Thư mục hiện có 500 JPG khớp tên và SHA-256 với `ch4_test_images.zip` ở revision trên và chỉ chứa ảnh. Nếu chấm lượt này, lấy nhãn từ ZIP tương ứng. Báo lượt chạy theo nguồn đường dẫn cục bộ và giữ một bộ 500 mẫu độc lập trong thống kê ICDAR. [Ma trận kiểm thử và dữ liệu](SPRINTS.md#quy-tắc-kiểm-thử-và-dữ-liệu)

### Các phép so sánh

| Thí nghiệm | Cấu hình và điều kiện giữ cố định | Câu hỏi cần trả lời |
| --- | --- | --- |
| Chỉnh phối cảnh | Bật và tắt chỉnh phối cảnh trên cùng ảnh chụp thẳng và chụp xiên. Dùng cùng mô hình và phép tăng cường độ sáng. | Bước chỉnh góc giúp trên kiểu ảnh nào và có gây cắt nhầm vùng chữ không? |
| Tăng cường ảnh | Ảnh làm việc gốc, logarit, Retinex, rồi cấu hình tự chọn theo histogram. Cùng hình học, mô hình, độ phân giải và chính sách cắt dòng. | Mỗi phép xử lý cứu được bao nhiêu dòng hoặc dấu, trên loại ảnh nào và tốn bao nhiêu thời gian? |
| Tốc độ phát hiện và chữ nhỏ | Toàn trang ở mức cao làm mốc, mức thấp, rồi mức thấp có quét lại vùng từ nguồn. Cùng mô hình và chính sách tiền xử lý. Báo riêng nhóm chữ nhỏ và nhóm chữ nhỏ đồng thời tối hoặc nhòe. | Độ phân giải nào cân bằng tốc độ và Recall? Quét lại cứu được bao nhiêu dòng so với chi phí p95? |
| Tách lỗi phát hiện và nhận dạng | Dùng cùng VietOCR đọc ảnh dòng cắt theo nhãn chuẩn và ảnh dòng cắt từ khung dự đoán. Với ICDAR 2015, đo Recognition riêng trên ảnh cắt theo nhãn từ. | Nhóm lỗi nằm ở phát hiện, cắt dòng hay nhận dạng? Có cần fine-tune bộ nhận dạng? |

### Chỉ số và quy trình đo

- **Detection.** Báo Precision, Recall và F1 theo dòng. Dùng ghép một-một theo IoU trên cùng hệ tọa độ. Có thể bắt đầu với IoU tối thiểu 0,5 và cố định quy tắc trước khi chấm tập test.
- **Recognition và toàn trang.** Báo CER trên các dòng có bản chép và trên văn bản toàn trang. Với $S,D,I$ lần lượt là số phép thay, xóa và chèn, CER bằng $(S+D+I)/N$, trong đó $N$ là số ký tự tham chiếu. Chuẩn hóa NFC và dùng cùng quy tắc khoảng trắng cho mọi cấu hình. Giữ dấu, chữ hoa/thường và dấu câu khi chấm. Nội dung bị bỏ sót được tính vào lỗi xóa trên toàn trang. Với trang trắng, báo riêng trường hợp phát hiện chữ nhầm.
- **CPU và trải nghiệm web.** Cố định máy, phiên bản mô hình, số luồng và mức đồng thời trong từng phép so sánh. Làm nóng mô hình trước khi đo, dùng cùng tập ảnh và báo số mẫu. Ghi p50 và p95 theo ms/trang. Báo riêng thời gian pipeline chạy trực tiếp trên laptop và thời gian từ lúc gửi ảnh đến lúc hiển thị kết quả qua URL Quick Tunnel. Báo thời gian khởi động riêng nếu có đo.
- **Phân tích sai.** Chọn ảnh đúng và sai theo nhóm điều kiện. Phân biệt lỗi bỏ sót dòng, mất dấu do crop, đọc sai dấu và sai thứ tự dòng. Nếu tập còn nhỏ, ghi số trang độc lập và trình bày p95 như số đo sơ bộ.

## 7. Nhánh mở rộng cho PDF và tài liệu có bố cục

Dùng PyMuPDF để xử lý theo từng trang. Trang có lớp chữ sử dụng được thì trích xuất chữ và tọa độ khối trực tiếp. Trang scan thì render và dùng pipeline OCR ảnh. Thử 200–300 DPI làm mốc ban đầu rồi đo lại trên tài liệu chữ nhỏ. Trang có cả chữ nhúng và ảnh chứa chữ thì OCR các vùng thiếu nội dung, sau đó hợp nhất kết quả theo tọa độ. Đọc đúng thứ tự nhiều cột, phục hồi ô bảng hoặc xuất PDF có lớp chữ tìm kiếm được là các đầu ra riêng với tiêu chí kiểm thử riêng. [Trích xuất văn bản PDF](https://pymupdf.readthedocs.io/en/latest/recipes-text.html) · [Render trang PDF thành ảnh](https://pymupdf.readthedocs.io/en/latest/recipes-images.html)

## 8. Trình tự triển khai và tiêu chí nghiệm thu

Xem [kế hoạch sprint](SPRINTS.md) để tra phạm vi, đầu ra và tiêu chí nghiệm thu của từng bước.

1. **Dựng baseline OCR trên CPU.** Chạy OCR trên ảnh rõ, lưu khung dòng và văn bản, đo thời gian từng bước. Kiểm tra ảnh tiếng Việt có dấu, ảnh tiếng Anh và ảnh có hai ngôn ngữ trên cùng dòng.
2. **Nối web và API.** Hoàn thành camera, chọn ảnh, xem trước, chụp lại, hiển thị khung dòng và sao chép văn bản. Trên máy tính, thử chọn tệp và kéo thả JPG/PNG. Qua URL HTTPS của Quick Tunnel, kiểm tra trên Chrome Android và Safari iPhone nếu có hai thiết bị. Xác nhận trên điện thoại dùng để bảo vệ rằng nút **Chụp ảnh** mở được camera, ảnh dọc hiển thị đúng hướng và khung chữ khớp khi chuyển tab. Thử hủy chụp, chọn ảnh từ thư viện, ảnh chụp xiên, ảnh không chữ, tệp hỏng và upload lỗi rồi thử lại.
3. **Thêm nhánh tăng cường có điều kiện.** Lưu ảnh trước/sau ở chế độ demo. Chọn ngưỡng trên validation, rồi báo CER, Recall, F1 và p95 trên test theo nhóm ngôn ngữ và điều kiện ảnh. Có ít nhất một ca minh họa chữ nhỏ, tối và nhòe cùng lúc, kèm kết quả đọc được hoặc giới hạn quan sát được.
4. **Tối ưu theo bước chiếm thời gian thực tế.** Ưu tiên độ phân giải phát hiện nếu detector chậm và ưu tiên thông số theo lô, số luồng nếu VietOCR chậm. Đưa quét lại cục bộ vào khi có số đo đủ để quyết định. Fine-tune nếu yêu cầu học phần hoặc lỗi trên ảnh cắt chuẩn cho thấy cần cải thiện recognizer.
5. **Đóng gói bằng chứng cho báo cáo và demo.** Chuẩn bị sơ đồ, ảnh từng bước, bảng thực nghiệm và ví dụ thất bại. Mỗi cấu hình cần có thông số đủ để chạy lại. Các mục tiêu CER và độ trễ tuyệt đối được chốt sau khi có baseline trên CPU đích.

## 9. Đối chiếu phiếu chấm

| Nhóm mục trong phiếu | Minh chứng |
| --- | --- |
| 1.1–1.5 · Giải pháp và cài đặt | Mô tả ảnh điện thoại, sơ đồ luồng, công thức histogram và logarit, ảnh trước/sau, giải thích Detection và Recognition, demo upload và cải tiến theo điều kiện ảnh. |
| 2.1–2.5 · Thực nghiệm và đánh giá | Tập ảnh có nhãn, cách chia tập, bảng Precision/Recall/F1/CER và thời gian CPU, so sánh baseline, ca thất bại và thử nghiệm bỏ bước xử lý. |
| 3.1–3.5 · Báo cáo | Cơ sở lý thuyết, phương pháp, thiết lập thực nghiệm, kết quả và giới hạn. Đánh số hình, bảng và thống nhất trích dẫn IEEE. |

Phiếu có ba nhóm mục, mỗi nhóm 110 điểm, tổng thang điểm 330. Khi chia nhiệm vụ, áp dụng giới hạn 40 điểm mỗi sinh viên trong một nhóm mục, 100 điểm mỗi sinh viên toàn phiếu và một sinh viên phụ trách vấn đáp cho mỗi nội dung. Đề cuối kỳ yêu cầu minh chứng huấn luyện khi dùng Deep Learning, báo cáo tối thiểu 40 trang không tính phụ lục và trích dẫn IEEE. ICDAR 2015 là bộ đối chứng do dự án chọn. Thang 330 điểm nêu ở trên thuộc phiếu phân công của nhóm và không xuất hiện trong đề cuối kỳ ba trang.
