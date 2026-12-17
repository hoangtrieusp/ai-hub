# Hướng dẫn cộng tác (Contributing)

Cảm ơn bạn đã tham gia cải tiến `ai-hub`! Để tránh xung đột và bảo vệ tài nguyên cloud/secrets, vui lòng làm theo quy trình dưới đây.

## 1. Cài đặt môi trường cục bộ
```bash
git clone https://github.com/hoangtrieusp/ai-hub.git
cd ai-hub
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

- **GPU cục bộ**: Hệ thống hỗ trợ mọi card NVIDIA **NVIDIA GPU (cấu hình ngưỡng VRAM qua `LOCAL_MIN_VRAM_GB`)** (backend ID trong D1 giữ nguyên là `local_4060`). Chỉnh `LOCAL_MIN_VRAM_GB` trong `.env` nếu máy bạn có dung lượng VRAM khác.
- **Tài khoản Kaggle riêng**: Điền `KAGGLE_T4_SLUG` và `KAGGLE_TPU_SLUG` trong `.env` — không sửa cứng vào `dispatch.py`.
- **Chạy test không cần API key cloud**:
  ```bash
  python -m pytest -q tests
  ```
- **Kiểm tra TypeScript Cloudflare Worker** (nếu có sửa `cloudflare/`):
  ```bash
  cd cloudflare && npm ci && npx tsc --noEmit
  ```

## 2. Quy trình Branch & Pull Request
1. **Không push trực tiếp lên `main`**. Luôn tạo nhánh mới từ `main`:
   ```bash
   git checkout -b feat/ten-tinh-nang   # hoặc fix/ten-loi
   ```
2. Commit rõ ràng, chạy pass toàn bộ `pytest` và `py_compile`.
3. Push nhánh của bạn lên GitHub và mở **Pull Request** vào `main`.
4. Chờ CI (`AI-Hub CI Tests`) báo xanh và chủ repo (`@hoangtrieusp`) review + merge.

## 3. Quy tắc bảo mật bắt buộc
- **Tuyệt đối không commit** `.env`, API key, token, hoặc ảnh chụp chứa URL/secret thật.
- Không sửa `.github/workflows/` để in hoặc truyền Secrets ra ngoài; mọi thay đổi trong `.github/` và `cloudflare/` đều được kiểm duyệt chặt qua `CODEOWNERS`.

## Bản quyền & Tiêu đề SPDX (License & Attribution)

- Dự án phát hành theo giấy phép **Apache License 2.0** (`LICENSE`, `NOTICE`).
- Mọi mã nguồn đóng góp qua Pull Request đều được cấp phép theo Điều 5 của Apache-2.0.
- Trước khi gửi PR, chạy `python scripts/check_license_headers.py` để đảm bảo mọi tệp mã nguồn mới đều có tiêu đề `SPDX-FileCopyrightText` và `SPDX-License-Identifier: Apache-2.0`.
