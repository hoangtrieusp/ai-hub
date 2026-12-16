# AI-Hub

H? th?ng ?i?u ph?i hu?n luy?n AI, t?o d? li?u v? nghi?n c?u t? ??ng ?a n?n t?ng v?i chi ph? **$0/th?ng** (100% Free-Tier). H? th?ng k?t h?p GPU c?c b? (RTX 4060) v?i h? t?ng cloud mi?n ph? (Cloudflare Worker/D1, Hugging Face Hub Xet, Kaggle T4/TPU, Modal L4/A100, GitHub Actions v? Gmail `[AI-HUB]`), t? ??ng l?u checkpoint v? chuy?n m?y khi b? ng?t ? **ho?t ??ng 24/7 ngay c? khi t?t m?y t?nh c? nh?n**.

---

## 1. Ki?n tr?c h? th?ng

1. **Control Plane (Cloudflare Worker + D1):** Ch?y 24/7 l?m b? n?o gi? h?ng ??i job, c?p/thu h?i lease nguy?n t? (tr?nh 2 m?y ch?y tr?ng 1 job) v? ki?m so?t tr?n quota/ti?n.
2. **Kho Checkpoint (Hugging Face Hub Xet):** Repo private mi?n ph? (l?n t?i 100 GB) l?u checkpoint `.safetensors` k?m ki?m tra m? b?m SHA-256 ?? resume li?n t?c khi chuy?n backend.
3. **Compute Workers (Th?c thi):**
   - `local_4060`: GPU NVIDIA t?i nh? (debug, proxy nh?, kh?ng gi?i h?n gi?).
   - `kaggle_t4` / `kaggle_tpu`: 30h GPU T4 + 20h TPU/tu?n mi?n ph?.
   - `modal_l4` / `modal_a100`: Qu? $30 free/th?ng (kh?a tr?n an to?n ? $29) cho c?c job ch?t b?n l?n.
   - `gh_actions`: T?o/l?c d? li?u CPU qua API mi?n ph? (Groq / OpenRouter `:free`).
4. **Cloud Auto-Dispatcher (GitHub Actions):** Ch?y `dispatch.py --cloud-only` m?i 30 ph?t (~1.440 ph?t/th?ng, d??i tr?n 2.000 ph?t/th?ng cho private repo) ?? t? k?ch v? chuy?n m?y tr?n cloud khi t?t PC.
5. **Gmail Bridge (Google Apps Script):** Cho ph?p g?i email ti?u ?? `[AI-HUB]` ?? ra l?nh t? xa v? nh?n email b?o c?o khi job xong ho?c l?i.

---

## 2. Y?u c?u chu?n b? tr??c khi c?i ??t

### Ph?n m?m tr?n m?y t?nh (Windows 11 / Linux)
- **Python 3.11+** (`python --version`)
- **Node.js 20+** & **npm** (`node -v`) ? d?ng cho Cloudflare Wrangler
- **Git** & **GitHub CLI (`gh`)** (`gh auth login`)
- (Khuy?n d?ng n?u ch?y local) **GPU NVIDIA + CUDA** cho `local_4060`

### T?i kho?n Free-Tier c?n t?o (1 t?i kho?n/n?n t?ng)
1. **GitHub** (repo **Private** ?? ch?y Actions mi?n ph? 2.000 ph?t/th?ng)
2. **Cloudflare** (g?i Free cho Workers & D1)
3. **Hugging Face** (t?o 1 Private Model Repo)
4. **Kaggle** (x?c th?c S?T ?? b?t GPU/TPU mi?n ph?)
5. **Modal** (g?i Starter mi?n ph? $30/th?ng)
6. **Groq** & **OpenRouter** (t?o API Key; tr?n OpenRouter n?n ??t h?n m?c chi ti?u `$0` ?? ch?ng ph?t sinh ph?)
7. **Google Account** (d?ng Gmail & Google Apps Script)

---

## 3. H??ng d?n c?i ??t t? con s? 0

### B??c 1: T?i m? ngu?n & c?i th? vi?n

```bash
git clone https://github.com/<your-gh-user>/ai-hub.git
cd ai-hub
pip install -r requirements.txt
pip install kaggle modal huggingface_hub python-dotenv
```

### B??c 2: T?o kho l?u Checkpoint tr?n Hugging Face

1. ??ng nh?p Hugging Face ? t?o **New Model** ? ??t t?n v? d? `<your-hf-user>/ai-hub-ckpts` ? ch?n **Private**.
2. V?o **Settings ? Access Tokens ? Create new token ? Fine-grained**:
   - Ch? c?p quy?n **Write** cho ??ng repo `<your-hf-user>/ai-hub-ckpts` (v? Read own repos).
   - L?u token l?i d?ng cho bi?n `HF_TOKEN`.

### B??c 3: Tri?n khai Control Plane l?n Cloudflare (Worker + D1)

```bash
cd cloudflare
npm install
npx wrangler login
```

1. T?o D1 database:
   ```bash
   npx wrangler d1 create ai-hub-db
   ```
   Copy `database_id` v?a hi?n ra v? d?n thay v?o file `cloudflare/wrangler.toml`.
2. N?p c?u tr?c b?ng v?o D1:
   ```bash
   npx wrangler d1 execute ai-hub-db --remote --file=schema.sql
   ```
3. T?o 3 chu?i m?t kh?u ng?u nhi?n (32+ k? t?) cho `HUB_ADMIN_TOKEN`, `HUB_WORKER_TOKEN`, `ALERT_WEBHOOK_SECRET`, r?i n?p v?o Worker:
   ```bash
   npx wrangler secret put HUB_ADMIN_TOKEN
   npx wrangler secret put HUB_WORKER_TOKEN
   npx wrangler secret put ALERT_WEBHOOK_SECRET
   ```
4. Deploy Worker:
   ```bash
   npx wrangler deploy
   ```
   Ghi l?i URL Worker d?ng `https://ai-hub-control-plane.<your-subdomain>.workers.dev` (??y l? `AI_HUB_URL`).

### B??c 4: Thi?t l?p c?u n?i Gmail `[AI-HUB]` (Google Apps Script)

1. M? [script.google.com](https://script.google.com) ? **New project**.
2. X?a code m?c ??nh, d?n to?n b? n?i dung file `apps_script_bridge.gs` v?o.
3. V?o **Project Settings (b?nh r?ng) ? Script Properties ? Add script property**, th?m 3 bi?n:
   - `WEBHOOK_SECRET`: tr?ng v?i `ALERT_WEBHOOK_SECRET` ? B??c 3.
   - `AI_HUB_URL`: URL Cloudflare Worker ? B??c 3.
   - `AI_HUB_ADMIN_TOKEN`: tr?ng v?i `HUB_ADMIN_TOKEN` ? B??c 3.
4. Nh?n **Deploy ? New deployment ? Web app**:
   - **Execute as:** `Me`
   - **Who has access:** `Anyone`
   - Copy **Web app URL** v?a t?o (??y l? `ALERT_WEBHOOK_URL`) v? n?p v?o Cloudflare Worker:
     ```bash
     npx wrangler secret put ALERT_WEBHOOK_URL
     ```
5. Trong Apps Script, v?o m?c **Triggers (??ng h?) ? Add Trigger**:
   - Function: `pollCommands` | Event source: `Time-driven` | Type: `Minutes timer` | Interval: `Every minute`.

### B??c 5: C?u h?nh Kaggle (`kaggle_t4` & `kaggle_tpu`)

1. V?o **Kaggle ? Settings ? API** ? t?o Access Token (ho?c t?i `kaggle.json`).
   - ??t token v?o `~/.kaggle/access_token` (Linux/Mac) ho?c `C:\Users\<USER>\.kaggle\access_token` (Windows).
2. Ki?m tra tr?n m?y:
   ```bash
   kaggle kernels list --mine
   ```
3. V?o **Kaggle ? Settings ? Secrets (Add-ons / User Secrets)**, th?m ?? **4 Secrets** sau ?? worker tr?n Kaggle c? th? g?i v? Hub v? ??y checkpoint:
   - `AI_HUB_URL`
   - `AI_HUB_WORKER_TOKEN`
   - `HF_TOKEN`
   - `HF_CKPT_REPO` (`<your-hf-user>/ai-hub-ckpts`)
4. S?a `id` trong `dispatch.py` (`KAGGLE_PROFILES`) t? `tyonesp/...` sang `<your-kaggle-username>/ai-hub-worker-t4` v? `<your-kaggle-username>/ai-hub-worker-tpu`.

### B??c 6: C?u h?nh Modal (`modal_l4` & `modal_a100`)

1. X?c th?c Modal tr?n m?y:
   ```bash
   modal setup
   ```
2. V?o **Modal Dashboard ? Settings ? Usage Limits**, ??t gi?i h?n chi ti?u th?ng ? m?c **`$29`** (th?p h?n m?c $30 free h?ng th?ng ?? ??m b?o kh?ng bao gi? tr? ti?n).
3. T?o Secret tr?n Modal:
   ```bash
   modal secret create ai-hub-secrets ^
     AI_HUB_URL="https://ai-hub-control-plane.<your-subdomain>.workers.dev" ^
     AI_HUB_WORKER_TOKEN="<your-worker-token>" ^
     HF_TOKEN="<your-hf-token>" ^
     HF_CKPT_REPO="<your-hf-user>/ai-hub-ckpts"
   ```

### B??c 7: T?o file `.env` c?c b?

Sao ch?p `.env.example` th?nh `.env` t?i th? m?c g?c v? ?i?n ??y ?? gi? tr?:

```env
AI_HUB_URL=https://ai-hub-control-plane.<your-subdomain>.workers.dev
AI_HUB_ADMIN_TOKEN=<tr?ng HUB_ADMIN_TOKEN>
AI_HUB_WORKER_TOKEN=<tr?ng HUB_WORKER_TOKEN>
ALERT_WEBHOOK_SECRET=<tr?ng ALERT_WEBHOOK_SECRET>
ALERT_WEBHOOK_URL=<Web app URL c?a Apps Script>
HF_TOKEN=<token Hugging Face fine-grained>
HF_CKPT_REPO=<your-hf-user>/ai-hub-ckpts
GH_REPO=<your-gh-user>/ai-hub
GROQ_API_KEY=<key Groq mi?n ph?>
OPENROUTER_API_KEY=<key OpenRouter gi?i h?n $0>
```

> **L?u ? b?o m?t:** File `.env` ?? ???c ch?n trong `.gitignore`. Tuy?t ??i kh?ng commit ho?c chia s? c?ng khai file n?y.

### B??c 8: Ch?y ki?m tra to?n h? th?ng (`healthcheck.py`)

Quay v? th? m?c g?c `ai-hub` v? ch?y:

```bash
python healthcheck.py
```

L?nh n?y s? t? ??ng ki?m tra: ?? 10 bi?n `.env`, bi?n d?ch to?n b? file Python, ki?m tra b?o m?t t? ch?i token sai (HTTP 401), ??y 1 smoke job qua `train_local.py`, upload checkpoint l?n Hugging Face ki?m tra SHA-256, c?p nh?t D1 v? g?i email test `[AI-HUB]`.

### B??c 9: B?t Cloud Auto-Dispatcher 24/7 (t?t PC v?n ch?y)

1. ??y to?n b? code l?n **Private Repo** tr?n GitHub c?a b?n (`<your-gh-user>/ai-hub`).
2. V?o **GitHub Repo ? Settings ? Secrets and variables ? Actions ? New repository secret**, th?m **5 Secrets**:
   - `AI_HUB_URL`
   - `AI_HUB_ADMIN_TOKEN`
   - `KAGGLE_API_TOKEN` (n?i dung file `access_token` c?a Kaggle)
   - `MODAL_TOKEN_ID` (l?y trong `~/.modal.toml`)
   - `MODAL_TOKEN_SECRET` (l?y trong `~/.modal.toml`)
3. V?o tab **Actions ? AI-Hub Cloud Auto-Dispatcher ? Run workflow** ?? ch?y th?. Khi b?o xanh (`success`), h? th?ng s? t? ??ng qu?t v? ?i?u ph?i job m?i 30 ph?t 24/7.

---

## 4. H??ng d?n v?n h?nh h?ng ng?y

### ?i?u ph?i & theo d?i

```bash
# Ch?y ?i?u ph?i tr?n PC (t?n d?ng RTX 4060 + cloud, t? gi? m?y kh?ng sleep)
python dispatch.py --loop 60

# Xem b?ng tr?ng th?i h?ng ??i v? quota th?c t?
python dispatch.py --watch

# Ch?y 1 l??t ch? cho c?c backend cloud
python dispatch.py --cloud-only
```

### S? d?ng c?c Engine & Plugin AI

- **Sinh & l?c d? li?u (`engines/data_factory.py`):** T?ng Groq ? OpenRouter `:free` ? Local 4060, t? l?c tr?ng v? ki?m to?n to?n/code (`math-verify` / `pytest`).
- **Hu?n luy?n QLoRA (`engines/train_unsloth.py`):** 4-bit Unsloth + Liger-Kernel + `?P` LR scaling + resume checkpoint Safetensors.
- **T? nghi?n c?u HPO (`engines/auto_research.py`):** Th? nghi?m c?u h?nh nh? tr?n m?y r? r?i t? scale `?P` ??y l?n cloud m?nh.
- **G?p LoRA tr?n CPU (`plugins/merge_soar.py`):** TIES + tr?c giao Gram-Schmidt kh?ng t?n VRAM.
- **Suy lu?n t?ng c??ng (`plugins/ttc_router.py`):** `s1` budget forcing, `First Finish Search` song song, `Symbolic-MoE`.

### Quy t?c ch?n Backend ?? t?i ?u $0/th?ng

| Nhu c?u | `target_backend` | `fallback_backend` |
|---|---|---|
| T?o/l?c dataset, eval API | `gh_actions` | `local_4060` |
| Debug, HPO proxy, model 1.5B?3B | `local_4060` (ho?c `kaggle_t4`) | `kaggle_t4` |
| Train QLoRA 7B d?i h?i | `kaggle_t4` / `kaggle_tpu` | `modal_l4` |
| Ch?t b?n final, model 14B+ | `modal_l4` / `modal_a100` | `kaggle_t4` |

---

## 5. X? l? l?i th??ng g?p

- **HTTP 403 khi g?i `*.workers.dev`:** Cloudflare WAF ch?n `User-Agent` m?c ??nh c?a Python `urllib`. T?t c? script trong repo ?? g?n s?n header `User-Agent: AI-Hub-.../2.0`.
- **PowerShell b?o l?i v?i `&&`:** Windows PowerShell 5.1 kh?ng h? tr? `&&`, h?y d?ng `;` ho?c ch?y t?ng l?nh ri?ng.
- **Kaggle b?o kernel ?ang `RUNNING` ho?c k?t:** Ch? phi?n c? k?t th?c ho?c h?y th? c?ng tr?n Kaggle Kernels; `dispatch.py` t? b? qua ?? tr?nh ??y tr?ng.
