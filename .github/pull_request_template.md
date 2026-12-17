## Mô tả thay đổi
<!-- Mô tả ngắn gọn vấn đề đã sửa hoặc tính năng mới -->

## Issue liên quan
<!-- Ví dụ: Closes #123 -->

## Loại thay đổi
- [ ] Sửa lỗi (bug fix)
- [ ] Tính năng mới (feature)
- [ ] Vá bảo mật (security fix)
- [ ] Thay đổi phá vỡ tương thích (breaking change)
- [ ] Cải thiện tài liệu / test / refactor

## Checklist trước khi gửi PR
- [ ] Đã chạy `python -m pytest -q tests` và pass 100%
- [ ] Đã chạy `python scripts/check_license_headers.py` và pass 100%
- [ ] Nếu sửa `cloudflare/`: đã chạy `npx tsc --noEmit` không lỗi
- [ ] **Zero-Secrets**: Không commit `.env`, `.dev.vars`, `kaggle.json`, API key, token, private key, hay URL/ID hạ tầng cá nhân
- [ ] Thay đổi cấu hình cá nhân (VRAM, Kaggle slug...) đi qua biến môi trường `.env`
- [ ] **Bản quyền & Ghi nguồn (Apache-2.0 / Attribution)**: Mã nguồn đóng góp giữ nguyên tiêu đề SPDX và tuân thủ giấy phép Apache-2.0
