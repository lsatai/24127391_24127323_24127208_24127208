# Môi trường Manim cho đồ án Dropout

Thư mục này chứa môi trường Manim và video giải thích dựa trên bản `Dropout_Theory_EN_v2.docx`. Cảnh `SetupCheck` chỉ dùng kiểm tra cài đặt. Video chính gồm 13 cảnh, lời thuyết minh tiếng Anh và phụ đề.

## Video chính thức

Bản v5 dùng bố cục nền tối, màu nhấn vàng và xanh, so sánh song song, cùng các bước minh họa khớp từng đoạn lời đọc. Nội dung lời dẫn và 52 đoạn âm thanh chậm được giữ từ bản đã rà soát. Dòng chú thích nhỏ đã bỏ trong toàn bộ video. Bản đồ nội dung và phạm vi các ví dụ nằm trong `output/storytelling_review_notes.txt`.

Video sau khi build nằm tại `Manim\output\Dropout_Explained_1080p.mp4`. Phụ đề có sẵn trên hình, đồng thời được cung cấp dưới dạng track có thể bật/tắt trong MP4 và file SRT riêng. Track phụ đề có thể tắt; phần chữ đã render trên hình vẫn hiển thị.

Từ thư mục `D:\HocTapHCMUS\ML\final`, render toàn bộ 1080p ở 30 fps:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Manim\render_film.ps1 -Mode final -OpenVideo
```

Render bản xem trước nhanh ở 480p:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Manim\render_film.ps1 -Mode preview -OpenVideo
```

Video dùng số liệu được công bố trong paper, được giới thiệu trong lời dẫn. Đồ thị overfitting là hình minh họa; lịch xác suất giữ ở cảnh 12 là giả thuyết cần kiểm chứng. Các dòng chú thích nguồn nhỏ phía trên phụ đề đã được bỏ trong toàn bộ video theo yêu cầu; nguồn vẫn lưu trong narration.json và gói mã nguồn.

Các nguồn chính là bản lý thuyết v2, paper Srivastava và cộng sự (JMLR 2014), cùng tài liệu PyTorch về quy ước Dropout. Lời dẫn làm rõ độc lập của mặt nạ không phải giả định độc lập của dữ liệu, và weight scaling trong mạng sâu là phép xấp xỉ.

## Sửa nội dung và lời đọc

Bản v6 dùng 140 đoạn phụ đề ngắt theo câu và cụm ý trong `subtitles.json`. Tối đa hai dòng, giữ liền số thập phân và thuật ngữ. Mốc từng từ nằm trong `audio/word_timings.json`; chúng được kiểm tra bằng âm thanh tổng hợp giống hệt WAV đang dùng. `retime_subtitles.py` phủ lại vùng phụ đề và giữ nguyên âm thanh cùng thời gian hoạt hình. Build toàn bộ tự chạy bước này sau khi ghép cảnh.

Nếu đổi nội dung, giọng hoặc tốc độ đọc, cập nhật `subtitles.json` cho khớp lời dẫn, tạo lại WAV, rồi chạy:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Manim\align_voice.ps1
```

Để chỉ xuất lại phụ đề trên video hiện tại:

```powershell
.\Manim\.venv\Scripts\python.exe .\Manim\retime_subtitles.py
```

- `dropout.py`: toàn bộ 13 cảnh và các hình tự dựng từ primitive Manim.
- `narration.json`: lời dẫn tiếng Anh, thứ tự cảnh, nguồn và giọng đọc.
- `audio/*.wav`: lời đọc từng đoạn, được chèn theo đúng thời điểm trong cảnh.
- `generate_voice.ps1`: tạo lại WAV bằng giọng Microsoft Zira Desktop cài trên Windows, không gửi nội dung tới dịch vụ bên ngoài.
- `build_video.py`: render, ghép cảnh, tạo SRT và nhúng track phụ đề.
- `qa_video.py`: kiểm tra metadata, thời lượng, thứ tự phụ đề và trích ảnh kiểm tra.
- `output/narration_script_en.txt`: bản lời dẫn dễ đọc.
- `output/film_manifest_1080p.json`: thời điểm các chương và phụ đề.

Sau khi sửa `narration.json`, tạo lại giọng đọc:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Manim\generate_voice.ps1 -Force
```

Giữ nguyên mã ID của từng đoạn nếu không sửa lời gọi tương ứng trong `dropout.py`. Có thể thay WAV bằng giọng tự thu của nhóm, giữ đúng tên file; thời lượng được đọc tự động khi render lại.

Render riêng một cảnh:

```powershell
.\Manim\.venv\Scripts\python.exe .\Manim\build_video.py --quality h --scenes BernoulliMasks --workers 1
```

Các WAV đã lưu cho phép render mà không cần bộ tổng hợp giọng nói Windows; chỉ bước tạo lại giọng bằng PowerShell phụ thuộc Windows. Cần cài LaTeX, dvisvgm và font Arial hoặc điều chỉnh font trong code trên máy khác.

Nhóm cần xem lại video, khai báo sử dụng AI và giọng tổng hợp trong báo cáo. Nếu đăng công khai theo đề bài, thêm `#fithcmus #machinelearning #ai #ml` và nộp URL thật của video. Script không tự đăng tải hoặc tạo URL giả.

## Render cảnh kiểm tra

Mở PowerShell tại `D:\HocTapHCMUS\ML\final` và chạy:

```powershell
.\Manim\render.ps1
```

Video xuất ra tại `Manim\media\videos\check_setup\480p15\SetupCheck.mp4`.

Render thử rồi mở video:

```powershell
.\Manim\render.ps1 -Preview
```

Xuất 1080p:

```powershell
.\Manim\render.ps1 -Quality h
```

Chạy cảnh khác khi đã có code:

```powershell
.\Manim\render.ps1 -SceneFile dropout.py -Scene DropoutIntro -Quality h
```

Nếu PowerShell chặn chạy script, có thể dùng lệnh chỉ áp dụng cho tiến trình hiện tại, không thay đổi chính sách toàn hệ thống:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Manim\render.ps1
```

## Sử dụng trực tiếp trong terminal

Không cần kích hoạt môi trường để chạy script `render.ps1`. Nếu muốn dùng CLI trực tiếp:

```powershell
cd Manim
python -m uv run manim -ql check_setup.py SetupCheck
```

Sau khi cài MiKTeX, mở terminal mới để nhận PATH mới. Script `render.ps1` tự thêm đường dẫn MiKTeX chuẩn cho tiến trình hiện tại.

## Khôi phục môi trường Python

`pyproject.toml` khai báo phụ thuộc và `uv.lock` cố định phiên bản. Môi trường có thể cài lại từ thư mục đồ án bằng:

```powershell
python -m pip install --user uv
python -m uv sync --project Manim --locked
```

Hoặc dùng `requirements.txt` trong một virtual environment Python 3.12 mới. MiKTeX là phần mềm riêng, không được cài bằng pip. Để dựng công thức với `MathTex`, máy cần có `latex` và `dvisvgm`. Kiểm tra bằng:

```powershell
python -m uv run --project Manim manim checkhealth
```

Tham khảo: [hướng dẫn cài Manim chính thức](https://docs.manim.community/en/stable/installation/uv.html) và [MiKTeX](https://miktex.org/download).
