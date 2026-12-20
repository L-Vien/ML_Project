# fastText · Phân loại văn bản hiệu quả

[Xem video Full HD](video/fasttext_vi.mp4) · [Phụ đề tiếng Việt](video/fasttext_vi.srt) · [Bài báo gốc](https://aclanthology.org/E17-2068.pdf)

Hai câu “Phim này hay, không dở” và “Phim này dở, không hay” có cùng túi từ nhưng trái nghĩa. Video dùng ví dụ này để giải thích cách fastText biểu diễn câu, giảm chi phí tính toán và dùng bigram để giữ lại thông tin về thứ tự từ.

Bài báo *Bag of Tricks for Efficient Text Classification* của Armand Joulin, Edouard Grave, Piotr Bojanowski và Tomas Mikolov được trình bày tại EACL 2017, trang 427–431.

## Xem video

Mở `video/fasttext_vi.mp4` bằng trình phát video. Tệp phụ đề cùng tên nằm bên cạnh video. Bản nộp dài **6 phút 54 giây**, độ phân giải 1920 × 1080, 60 khung hình mỗi giây.

| Bắt đầu | Nội dung |
| --- | --- |
| 00:00 | Câu đố khen hay chê |
| 00:42 | Thời gian kiểm thử và Precision@1 |
| 01:22 | Mô hình tuyến tính và mạng sâu |
| 01:48 | Ma trận hạng thấp, bảng tra từ và phân loại |
| 03:34 | Cây Huffman và softmax phân cấp |
| 04:34 | Bigram và va chạm băm |
| 05:26 | Kết quả thực nghiệm |
| 06:10 | Giới hạn, kết luận và tài liệu tham khảo |

Số liệu về YFCC100M lấy từ mục 3.2 và Bảng 5. Dung lượng 371 GB và 122 MB được tính từ số trọng số lưu ở dạng float32 trong ví dụ chỉ dùng từ đơn với 50 chiều. Các vector, xác suất trên cây và nhãn cảm xúc của hai câu phim là ví dụ minh họa.

## Mã nguồn và dữ liệu

| Đường dẫn | Vai trò |
| --- | --- |
| `build_video.py` | Dựng các cảnh, phối âm, ghép video và xuất phụ đề |
| `src/scenes.py` | Tám cảnh Manim, hoạt ảnh và biểu thức LaTeX |
| `src/music.py` | Tổng hợp nhạc nền 112 BPM và tiếng chuông |
| `assets/cues.json` | Thứ tự cảnh, lời thoại, thời điểm từng câu và khoảng nghỉ |
| `assets/audio/` | Tám bản thuyết minh tiếng Việt tạo bằng Gemini TTS |
| `assets/formulas/` | Mười công thức đã kết xuất bằng STIX Two Math |

## Dựng lại từ mã nguồn

Môi trường đã sử dụng gồm Python 3.13, Manim Community 0.22.1, Cairo, Pango và phông **STIX Two Text**. Cài phông này để giữ đúng kiểu chữ. Nếu máy thiếu thư viện hệ thống, xem [hướng dẫn cài đặt Manim](https://docs.manim.community/en/stable/installation.html).

Từ thư mục chứa `build_video.py`, chạy các lệnh sau trên macOS hoặc Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_video.py
```

Trên Windows, dùng `py -3.13 -m venv .venv` và kích hoạt bằng `.venv\Scripts\Activate.ps1` trong PowerShell trước khi chạy hai lệnh cuối.

Chương trình đọc trực tiếp các bản thu và ảnh công thức có sẵn. Quá trình dựng không cần khóa API hoặc cài LaTeX. FFmpeg được cung cấp qua `imageio-ffmpeg`. Video và phụ đề mới được ghi vào `build/`. Bản nộp trong `video/` được giữ nguyên.
