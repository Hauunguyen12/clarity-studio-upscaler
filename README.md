# Clarity Studio — Video Upscaler trên Modal (480p → 1080p)

Ứng dụng web upscale video lên **1080p** chạy serverless trên **Modal** (chỉ tính tiền GPU đúng lúc xử lý, tự tắt khi rảnh):
- **Web UI (CPU)**: Giao diện kéo-so sánh Trước/Sau (`ui/index.html`), bảo vệ bằng mật khẩu, tự động dọn file tạm sau 24h.
- **3 chế độ làm nét**:
  - **Siêu tốc AI 1080p (`fast_gan`)**: RealESRGAN x2 (`L4` / `A10G`), nhanh ~30-45s cho clip 30s.
  - **Swap 30 FPS + Nét nhanh (`swap_30fps`)**: Chuyển 60fps → 30fps + kéo nét Lanczos/unsharp tức thì.
  - **Pro — SeedVR2 (`seedvr2`)**: AI Diffusion 3B (`L40S` / `A100-40GB`) cho video mờ nặng, giữ chi tiết sâu.
- **Tự động giữ**: Âm thanh gốc, đúng tỉ lệ khung hình dọc/ngang, thống kê chất lượng (`SSIM`, độ nét tăng thêm) và telemetry (`/api/stats`).

---

## 1. Cài đặt môi trường local (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-local.txt
```

## 2. Kết nối tài khoản Modal của bạn
```powershell
.\.venv\Scripts\python.exe -m modal setup
```
Trình duyệt sẽ mở để bạn đăng nhập tài khoản Modal cá nhân (Modal tặng sẵn credit miễn phí hàng tháng).

## 3. Đổi mật khẩu trước khi deploy (khuyến nghị)
Mặc định trong `app_core/config.py` là `seedvr2-1234`. Bạn nên đổi biến `DEFAULT_PASSWORD` ở máy bạn (không đẩy mật khẩu thật lên Git) hoặc thiết lập biến môi trường `APP_PASSWORD` qua Modal Secret.

## 4. Deploy lên Modal
```powershell
.\.venv\Scripts\python.exe -m modal deploy modal_app.py
```
Sau khi deploy xong, terminal sẽ in ra link dạng:
`https://<ten-modal-cua-ban>--seedvr2-video-upscaler-web.modal.run`

## 5. Xem trước UI ở máy local (không tốn GPU)
```powershell
.\.venv\Scripts\python.exe local_ui.py
```
Mở `http://127.0.0.1:8000` (chế độ local chỉ để xem giao diện, không chạy upscale GPU).
