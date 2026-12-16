# AI-Hub

H? th?ng ?i?u ph?i hu?n luy?n AI v? nghi?n c?u t? ??ng ?a n?n t?ng 100% Free-Tier ($0/th?ng), k?t h?p GPU c?c b? (RTX 4060 8GB) v?i h? t?ng cloud (Cloudflare Worker/D1, Hugging Face Hub Xet, Kaggle T4/TPU, Modal L4/A100, GitHub Actions v? Gmail `[AI-HUB]` qua Google Apps Script).

## Ki?n tr?c t?ng th?

- **Control Plane (24/7):** Cloudflare Worker (`cloudflare/worker.ts`) + D1 SQLite (`cloudflare/schema.sql`) qu?n l? h?ng ??i job, c?p/thu h?i lease nguy?n t? v? kh?a tr?n quota/ng?n s?ch.
- **Checkpoint Storage:** Hugging Face Hub Xet (100 GB private repo) l?u checkpoint Safetensors k?m ki?m tra SHA-256 ?? resume li?n t?c khi chuy?n backend.
- **Cloud Auto-Dispatcher:** GitHub Actions (`.github/workflows/cloud_dispatcher.yml`) ch?y m?i 30 ph?t v?i `dispatch.py --cloud-only`, t? ??ng k?ch v? failover c?c worker cloud ngay c? khi t?t PC.
- **Gmail Bridge:** Google Apps Script (`apps_script_bridge.gs`) ??c l?nh t? email `[AI-HUB]` v? g?i th?ng b?o tr?ng th?i job v? Gmail.

## C?u tr?c th? m?c

```text
ai-hub/
??? dispatch.py                 # B? ?i?u ph?i c?c b? & --cloud-only
??? worker_wrapper.py           # Giao ti?p lease, heartbeat & upload checkpoint
??? train_local.py              # Worker cho RTX 4060 Laptop (8 GB)
??? modal_worker.py             # Worker cho Modal L4 / A100
??? kaggle_t4/run.py            # Worker cho Kaggle T4
??? kaggle_tpu/run.py           # Worker cho Kaggle TPU v5e-8
??? healthcheck.py              # Ki?m tra end-to-end to?n h? th?ng
??? apps_script_bridge.gs       # C?u n?i Gmail 2 chi?u
??? engines/
?   ??? train_unsloth.py        # QLoRA 4-bit (Unsloth + Liger-Kernel + ?P)
?   ??? data_factory.py         # T?o/l?c d? li?u s1K/LIMO (Groq -> OpenRouter :free -> Local)
?   ??? auto_research.py        # V?ng l?p HPO + ace_memory + ?P cloud promotion
??? plugins/
?   ??? merge_soar.py           # G?p LoRA tr?n CPU (TIES + Gram-Schmidt)
?   ??? ttc_router.py           # s1 budget forcing, First Finish Search, Symbolic-MoE
??? cloudflare/                 # Worker API, D1 schema & c?u h?nh Wrangler
??? .github/workflows/          # Cloud Auto-Dispatcher & Data/Eval Factory
```

## C?i ??t nhanh

1. Sao ch?p `.env.example` th?nh `.env` v? ?i?n ??y ?? token/URL c?a b?n.
2. C?i ??t th? vi?n Python:

```bash
pip install -r requirements.txt
```

3. Ki?m tra s?c kh?e to?n h? th?ng:

```bash
python healthcheck.py
```

## V?n h?nh

```bash
# Ch?y ?i?u ph?i c?c b? (t?n d?ng RTX 4060 + cloud)
python dispatch.py --loop 60

# Xem b?ng tr?ng th?i quota v? h?ng ??i theo th?i gian th?c
python dispatch.py --watch

# Ch? ?i?u ph?i c?c backend cloud (d?ng cho GitHub Actions)
python dispatch.py --cloud-only
```

## B?o m?t & Gi?i h?n Free-Tier

- Tuy?t ??i kh?ng commit `.env` (?? ch?n b?i `.gitignore`).
- Modal ???c kh?a tr?n c?ng tr?n t?i kho?n ($29/th?ng) v? tr?n m?m trong D1 ($28.50/th?ng).
- GitHub Actions `cloud_dispatcher.yml` ch?y m?i 30 ph?t (~1.440 ph?t/th?ng, d??i m?c mi?n ph? 2.000 ph?t/th?ng cho private repo).
