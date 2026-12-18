# 1. Các bước xử lý ảnh

Tài liệu này đi qua từng bước mà một ảnh trải qua trong `run_ocr` ([app/ocr/pipeline.py](../app/ocr/pipeline.py)), kèm ảnh minh họa, công thức và lý do chọn. Mọi ảnh trong tài liệu này được tạo bởi [scripts/make_doc_figures.py](../scripts/make_doc_figures.py): script chạy **pipeline thật** (cả PP-OCRv5 và VietOCR) trên [ảnh mẫu của app](../app/web/static/sample.jpg) và ghi lại đầu vào, đầu ra của từng bước. Ảnh tối, ảnh có bóng và ảnh nền tối là **ảnh mô phỏng** dựng từ ảnh mẫu, vì repo chưa có ảnh chụp thật ở các điều kiện này; kết quả OCR trên chúng vẫn là kết quả chạy thật. Kết quả từng lần chạy lưu ở [images/real/figures_summary.json](images/real/figures_summary.json).

```text
Ảnh JPG/PNG ─► Giải mã + EXIF ─► Resize ≤ 960 px ─► Histogram ─► Chọn nhánh ─► PP-OCRv5 Det
                                                                 │ gốc / log / retinex / đảo
             Văn bản ◄─ Ghép + NFC ◄─ VietOCR ◄─ Kéo giãn tương phản ◄─ Cắt dòng từ ảnh nguồn
```

![Sơ đồ pipeline](diagrams/pipeline-ocr.png)

## Bước 1. Giải mã và chuẩn hóa hướng

[app/image_io.py](../app/image_io.py) kiểm tra định dạng thật của tệp (JPEG hoặc PNG), giới hạn **20 MiB** và **25 triệu pixel** trước khi giải mã toàn ảnh, rồi xoay ảnh theo thẻ EXIF. PNG trong suốt được ghép lên nền trắng để chữ đen không biến mất vào nền. Ảnh sau bước này là **hệ tọa độ nguồn**: mọi khung chữ trả về đều tính theo pixel của ảnh này.

## Bước 2. Resize và histogram mức xám

Detector chỉ cần ảnh có cạnh dài tối đa **960 px**. Ảnh lớn hơn được thu nhỏ bằng nội suy song tuyến tính, giữ tỷ lệ. Ảnh nguồn vẫn được giữ lại để cắt dòng ở độ phân giải đầy đủ ở Bước 6.

Từ ảnh đã thu nhỏ, pipeline chuyển sang mức xám và tính histogram 256 mức. Histogram dùng để chọn phép tăng cường ở Bước 3, đồng thời được trả về giao diện (thang `log₁₀(1 + n)`) để so sánh trước và sau.

![Ảnh gốc, ảnh xám sau resize và histogram](images/steps/b01_resize_gray_histogram.png)

*Hình 1.1. Ảnh mẫu 1.374×1.145 được thu về 960×800. Histogram trải rộng nên pipeline chọn nhánh `original`.*

## Bước 3. Chọn phép tăng cường theo histogram

```text
THUẬT TOÁN ChọnNhánhTăngCường(ảnh_xám G, histogram h, N = số pixel)
  nếu  Σ h[0..23] ≥ 0,9·N  và  Σ h[128..255] ≥ 0,01·N:      # nền gần đen, có nét sáng
        trả về ĐẢO(G), "invert"
  chia G thành lưới 4×4, m_i = trung vị ô i
  D ← P90(m) − P10(m)                                         # chênh sáng giữa các ô
  nếu  D > 65:
        nền ← Gaussian_FFT(G, σ = 0,02·min(rộng, cao))
        R   ← ln(1+G) − ln(1+nền);  trả về Chuẩn_hóa_0_255(R), "retinex"
  nếu  Σ h[0..89] > 0,5·N:                                    # trung vị < 90, tối đều
        trả về LUT_log(G), "log"
  trả về G, "original"
```

Các ngưỡng (24, 128, 65, 90) được chọn trên tập phát triển, xem [Bảng 1 trong đánh giá](06_danh_gia.md#61-chọn-cấu-hình-trên-tập-phát-triển).

### 3a. Ảnh tối đều: biến đổi logarit

$$I' = \frac{\ln(1+\alpha I)}{\ln(1+\alpha)},\quad I\in[0,1],\ \alpha = 9$$

Hàm logarit có độ dốc lớn ở mức xám thấp nên kéo giãn vùng tối, nén vùng sáng. Pipeline tính sẵn một bảng tra (LUT) 256 phần tử để áp dụng trong O(N).

![Đường cong logarit](images/steps/b02b_log_curve.png)

![Ảnh tối trước và sau logarit kèm histogram](images/steps/b02_log_transform.png)

*Hình 1.2. Ảnh mẫu làm tối ×0,3 (mô phỏng). Pipeline tự chọn nhánh `log`. Kết quả OCR thật trên ảnh này: 5 dòng nội dung đọc đúng, nhưng tiêu đề bị tách thành hai dòng "Phiếu" và "giao nhận", và có thêm một dòng rác "1". So với 6/6 dòng đúng trên ảnh gốc, đây là giới hạn thật của nhánh tối.*

### 3b. Ánh sáng không đều: Single-Scale Retinex trong miền tần số

Ảnh chụp có bóng đổ được mô hình hóa là $I = L \cdot R$, trong đó $L$ là độ rọi biến thiên chậm và $R$ là độ phản xạ (giấy và mực). Lọc thông thấp Gaussian ước lượng $L$, và phép trừ trong miền logarit tách $R$:

$$R = \ln(I+\varepsilon) - \ln\big((G_\sigma * I)+\varepsilon\big)$$

Thay vì tích chập trực tiếp (chi phí tăng theo σ²), pipeline nhân phổ FFT của ảnh với đáp ứng Gaussian $H(f)=e^{-2\pi^2\sigma^2 f^2}$ rồi biến đổi ngược. Biên ảnh được đệm phản xạ để FFT không coi hai mép đối diện là liền nhau.

![Ảnh có bóng, nền ước lượng và kết quả Retinex](images/steps/b03_retinex.png)

*Hình 1.3. Ảnh mẫu phủ bóng (mô phỏng). Pipeline chọn nhánh `retinex` và đọc đúng cả 6 dòng.*

### 3c. Nền tối, chữ sáng: đảo mức xám

Detector và recognizer được huấn luyện chủ yếu với chữ tối trên nền sáng. Khi ít nhất 90% pixel dưới mức 24 và có ít nhất 1% pixel từ mức 128 trở lên, pipeline đảo $I' = 255 - I$. Điều kiện thứ hai giúp phân biệt ảnh giao diện tối với ảnh giấy bị thiếu sáng.

![Ảnh nền tối, đầu vào detector sau đảo và văn bản đọc được](images/steps/b05_invert.png)

*Hình 1.4. Ảnh giao diện nền tối dựng bằng Pillow. Pipeline chọn nhánh `invert` và đọc đúng 3 dòng tiếng Việt.*

## Bước 4. Phát hiện dòng chữ: PP-OCRv5 Mobile Det

Ảnh làm việc đi vào **PP-OCRv5_mobile_det**, một mạng phân đoạn kiểu DB (Differentiable Binarization). Mạng dự đoán bản đồ xác suất "pixel thuộc chữ", nhị phân hóa rồi lấy đa giác bao từng vùng. Kết quả là danh sách tứ giác theo tọa độ ảnh làm việc. Pipeline nhân ngược theo tỷ lệ resize để đưa bốn đỉnh về hệ tọa độ nguồn.

![Tứ giác trên ảnh làm việc và sau khi quy đổi về ảnh nguồn](images/steps/b04_detection.png)

*Hình 1.5. Kết quả thật: 6 tứ giác, mỗi tứ giác một dòng. Không có bước chỉnh phối cảnh toàn trang: detector nhận ảnh đúng góc chụp.*

### Đối chứng cổ điển: Otsu và đóng hình thái

Để có mốc so sánh với phương pháp không học, [`detect_with_morphology`](../app/ocr/detection.py) tìm khung chữ bằng các phép xử lý ảnh cổ điển:

```text
THUẬT TOÁN PhátHiệnHìnhThái(ảnh_xám G)
  B ← NGƯỠNG_OTSU(G), đảo để mực = 1                      # ngưỡng tối ưu phương sai giữa hai lớp
  nếu mực chiếm > 50% ảnh: B ← NOT B
  K ← hình chữ nhật (rộng/110) × 1                          # phần tử cấu trúc ngang
  J ← ĐÓNG(B, K) = CO(GIÃN(B, K), K)                         # nối các ký tự gần nhau
  với mỗi thành phần liên thông của J:
      giữ nếu cao ≥ 4, rộng ≥ 1,5·cao, cao ≤ H/5
  trả về các khung chữ nhật, điểm = mật độ mực
```

![Otsu, đóng hình thái và khung ứng viên](images/steps/b06_otsu_closing_baseline.png)

*Hình 1.6. Kết quả gọi trực tiếp `detect_with_morphology`: 22 khung, so với 6 dòng của PP-OCR. Phép đóng chỉ nối được các ký tự trong một từ. Khoảng trắng giữa các từ lớn hơn phần tử cấu trúc nên khung bị tách theo từ, và các dấu tiếng Việt rời ra thành thành phần riêng. Đây là lý do phương pháp này đạt AP50 thấp (4,78% trên SROIE), xem [§6.3](06_danh_gia.md#63-so-sánh-mô-hình-phát-hiện).*

## Bước 5. Sắp xếp và lọc khung

Các khung được sắp xếp từ trên xuống, từ trái sang theo tổng tung độ bốn đỉnh. Với ảnh chụp màn hình giao diện (nền sáng, có thanh bên và thẻ), [app/ocr/ui_layout.py](../app/ocr/ui_layout.py) tìm các khối bố cục, bỏ khung chứa biểu tượng và đọc theo từng khối.

## Bước 6. Cắt dòng từ ảnh nguồn và kéo giãn tương phản

Mỗi tứ giác được cắt và nắn thẳng từ **ảnh nguồn** bằng biến đổi phối cảnh (`cv2.getPerspectiveTransform` + `warpPerspective`), có chừa viền nhỏ. Cắt từ ảnh nguồn thay vì ảnh 960 px giữ được nét mảnh và dấu tiếng Việt.

Nếu dải mức xám p1–p99 của crop hẹp hơn 128 mức, crop được kéo giãn tuyến tính:

$$I' = \operatorname{clip}\!\left(\frac{I - p_1}{p_{99} - p_1}\cdot 255,\ 0,\ 255\right)$$

![Dòng tối trước và sau kéo giãn](images/steps/b08_contrast_stretch.png)

*Hình 1.7. Dòng đầu tiên do detector tìm trên ảnh tối mô phỏng, cắt bằng chính `_crop_line` của pipeline. Trên mười trang có nhãn, bước này giảm lỗi ký tự ảnh tối 15% từ 45 xuống 13 và giữ nguyên ảnh sạch ([Bảng 6.6](06_danh_gia.md#64-so-sánh-kỹ-thuật-tiền-xử-lý)).*

## Bước 7. Nhận dạng: VietOCR `vgg_seq2seq`

VietOCR resize mỗi crop về **chiều cao 32 px**, chiều rộng thay đổi theo tỷ lệ (giới hạn trong cấu hình), chia giá trị pixel cho 255 để đưa về [0, 1], rồi gom các crop có chiều rộng gần nhau thành lô (`predict_batch`). Backbone VGG trích đặc trưng, bộ giải mã seq2seq có attention sinh lần lượt từng ký tự trong bảng từ vựng có đủ chữ và dấu tiếng Việt.

![Các dòng cắt từ ảnh nguồn và chuỗi VietOCR trả về](images/steps/b07_crops_recognition.png)

*Hình 1.8. Kết quả thật trên ảnh mẫu. Lượt đọc đầu trả "Deliverynote" (dính chữ, tô đỏ); bước khôi phục khoảng trắng tách dòng thành từng từ, đọc lại và sửa thành "Delivery note".*

Sau đó pipeline khôi phục khoảng trắng giữa các từ khi mô hình đọc dính, sửa một số lỗi có thể kiểm chứng trên ảnh ([app/ocr/line_cleanup.py](../app/ocr/line_cleanup.py)), chuẩn hóa Unicode **NFC** và ghép các dòng thành văn bản.

## Bước 8. Cảnh báo chất lượng ảnh

| Mã | Điều kiện |
| --- | --- |
| `no_text_detected` | Không có dòng nào, hoặc mọi dòng đọc ra rỗng. |
| `image_blurred` | Mọi crop có phương sai Laplacian chia bình phương độ tương phản dưới **0,0025**. |
| `glare_detected` | 2–50% pixel ở mức ≥ 250 (vùng lóa trắng). |
| `page_rotated` | Đa số khung cao hơn rộng, tức trang đang nằm ngang 90° hoặc 270°. |

Các ngưỡng này được khớp trên ảnh tổng hợp. Xem các ca cảnh báo sai và bỏ sót ở [§6.5](06_danh_gia.md#65-phân-tích-lỗi).

## Các phép đã thử và loại bỏ

| Phép | Kết quả | Quyết định |
| --- | --- | --- |
| Tăng nét Butterworth thông cao trước detector | Recall và CER không đổi, chậm thêm khoảng 0,5 s | Loại bỏ |
| Unsharp mask hoặc Butterworth trên crop | CER ảnh sạch 1,4% → 3,7% / 2,9%, ảnh tối tăng lên 12–18% vì sai dấu | Loại bỏ |
| CLAHE trên crop | Kém kéo giãn p1–p99 ở mọi điều kiện tối | Không dùng |
| Quét lại vùng nghi sót ở độ phân giải cao | Cùng Recall với 960 px, p95 tăng gấp đôi | Tắt mặc định (`TEXTSNAP_RESCAN=on` để thử) |
| Chỉnh phối cảnh toàn trang | Có trong kế hoạch ban đầu nhưng **chưa triển khai** | Hướng phát triển |

Butterworth vẫn được giữ ở một chỗ hẹp: trên ảnh giao diện, lọc thông cao ở mép phải crop giúp tìm dấu chấm cuối câu bị bỏ sót.
