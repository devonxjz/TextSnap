"""Generate labeled clean development pages for the Sprint 1 CPU comparison."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PAGES = (
    ("vi", ("Phiếu giao hàng", "Người nhận: Nguyễn Văn An", "Địa chỉ: 12 Nguyễn Trãi", "Ghi chú: Giữ hàng khô ráo.")),
    ("vi", ("Lịch học trong tuần", "Thứ hai: Xử lý ảnh", "Thứ tư: Thực hành nhận dạng", "Phòng B203, bắt đầu lúc 08:15.")),
    ("vi", ("Thư viện trường", "Vui lòng giữ trật tự trong phòng đọc.", "Trả sách trước ngày 8 tháng 12.", "Mã sách: A-178.")),
    ("en", ("Delivery note", "Recipient: Alex Nguyen", "Delivery address: 12 Maple Street", "Please keep this package dry.")),
    ("en", ("Workshop schedule", "Doors open at 08:15.", "Bring a notebook and photo ID.", "Questions are welcome.")),
    ("en", ("Library card", "Account number: 524170", "Return all books by December 8.", "Renewals are available online.")),
    ("vi-en", ("Phiếu giao nhận / Delivery note", "Họ và tên / Full name: Nguyễn Văn An", "Phòng / Room: B203", "Đã nhận / Received")),
    ("vi-en", ("Lịch hẹn / Appointment", "Ngày / Date: 04-12-2026", "Khu A / Building A", "Mang giấy tờ / Bring your ID")),
    ("vi-en", ("Thư viện / Library", "Mã sách / Book ID: A-178", "Hạn trả / Due date: 08-12-2026", "Đóng cửa / Closed: 17:30")),
    ("vi-en", ("Hướng dẫn / Instructions", "Kiểm tra tên / Check the name", "Ký xác nhận / Sign to confirm", "Giữ bản sao / Keep a copy", "Cảm ơn / Thank you")),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    fonts = {size: ImageFont.truetype(args.font, size) for size in (28, 42, 56)}
    args.output.mkdir(parents=True)

    rows = []
    for index, (language, lines) in enumerate(PAGES, 1):
        size = (1080, 1440)
        image = Image.new("RGB", size, "white")
        drawing = ImageDraw.Draw(image)
        polygons = []
        for line_index, line in enumerate(lines):
            font_size = 56 if line_index == 0 else 42
            if line_index == len(lines) - 1:
                font_size = 28
            origin = (95, 125 + line_index * 79)
            font = fonts[font_size]
            drawing.text(origin, line, font=font, fill="black")
            left, top, right, bottom = drawing.textbbox(origin, line, font=font)
            assert 0 <= left < right < size[0] and 0 <= top < bottom < size[1]
            polygons.append([(left, top), (right, top), (right, bottom), (left, bottom)])
        filename = f"{index:02d}.png"
        image.save(args.output / filename)
        rows.append({
            "image": filename,
            "language": language,
            "condition": "synthetic_clean_with_small_footer",
            "text": "\n".join(lines),
            "polygons": polygons,
        })

    (args.output / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
