## Mô tả thay đổi
<!-- Mô tả ngắn gọn vấn đề đã sửa hoặc tính năng mới -->

## Loại thay đổi
- [ ] Sửa lỗi (bug fix)
- [ ] Tính năng mới (feature)
- [ ] Cải thiện tài liệu / test / refactor

## Checklist trước khi gửi PR
- [ ] Đã chạy `python -m pytest -q tests` và pass 100%
- [ ] Nếu sửa `cloudflare/`: đã chạy `npx tsc --noEmit` không lỗi
- [ ] Không commit file `.env`, API key, token, hay URL/ID hạ tầng cá nhân
- [ ] Thay đổi cấu hình cá nhân (VRAM, Kaggle slug...) đi qua biến môi trường `.env`
