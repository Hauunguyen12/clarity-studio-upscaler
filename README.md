# Clarity Studio — Video Upscaler trên Modal (480p → 1080p)

Ứng dụng web làm nét video lên **1080p** chạy serverless trên **Modal** (chỉ tính tiền GPU đúng lúc xử lý, tự tắt khi rảnh):
- **Web UI (CPU)**: Giao diện kéo-so sánh Trước/Sau (`ui/index.html`), bảo vệ bằng mật khẩu, tự động dọn file tạm sau 24h.
- **3 chế độ làm nét**:
  - **Siêu tốc AI 1080p (`fast_gan`)**: RealESRGAN x2 (`L4` / `A10G`), nhanh ~30–45s cho clip 30s.
  - **Swap 30 FPS + Nét nhanh (`swap_30fps`)**: Chuyển 60fps → 30fps + kéo nét Lanczos/unsharp tức thì.
  - **Pro — SeedVR2 (`seedvr2`)**: AI Diffusion 3B (`L40S` / `A100-40GB`) cho video mờ nặng, giữ chi tiết sâu.
- **Tự động giữ**: Âm thanh gốc, đúng tỉ lệ khung hình dọc/ngang, thống kê chất lượng (`SSIM`, độ nét tăng thêm).

---

## Cách 1: Giao cho AI Agent của bạn tự làm (Nhanh nhất)

Tải repo này về máy (ví dụ ngoài Desktop), mở thư mục bằng **Antigravity / Cursor / Claude Code / Windsurf**, rồi copy nguyên đoạn dưới đây gửi cho Agent:

```text
Hãy giúp tôi cài đặt và deploy dự án Clarity Studio trong thư mục hiện tại lên tài khoản Modal của tôi:
1. Kiểm tra Python, tạo `.venv` và cài `requirements-local.txt`.
2. Kiểm tra kết nối Modal (`modal setup` nếu chưa đăng nhập).
3. Đổi `DEFAULT_PASSWORD` trong `app_core/config.py` sang một mật khẩu riêng an toàn (và báo lại mật khẩu đó cho tôi).
4. Chạy `modal deploy modal_app.py` và gửi lại cho tôi đường link `.modal.run` sau khi hoàn tất.
```

---

## Cách 2: Tự bấm 1-click trên Windows (Không cần biết code)

1. Bấm nút xanh **Code → Download ZIP** ở trên cùng trang GitHub này → giải nén ra **Desktop**.
   *(Hoặc chạy `git clone https://github.com/Hauunguyen12/clarity-studio-upscaler.git`)*.
2. **Đổi mật khẩu (nên làm):** Mở file `app_core\config.py` bằng Notepad, sửa chữ `"seedvr2-1234"` ở dòng 5 thành mật khẩu bạn muốn rồi lưu lại.
3. Nháy đúp chuột vào file **`DEPLOY.bat`**:
   - Máy sẽ tự cài môi trường `.venv`.
   - Trình duyệt sẽ mở ra 1 lần để bạn đăng nhập tài khoản [Modal](https://modal.com) (tặng sẵn $30 credit miễn phí/tháng).
   - Đợi vài giây để deploy xong → copy link `https://...modal.run` hiện trên màn hình là dùng được ngay!

---

## Cách 3: Chạy bằng lệnh PowerShell (Thủ công)

```powershell
# 1. Tạo môi trường ảo và cài thư viện
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-local.txt

# 2. Đăng nhập Modal (chỉ làm 1 lần)
.\.venv\Scripts\python.exe -m modal setup

# 3. Deploy lên Modal
.\.venv\Scripts\python.exe -m modal deploy modal_app.py
```

### Xem trước giao diện ở máy local (không tốn GPU)
```powershell
.\.venv\Scripts\python.exe local_ui.py
```
Mở `http://127.0.0.1:8000` trên trình duyệt.
