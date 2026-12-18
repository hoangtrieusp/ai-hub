# AI-Hub

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI Tests](https://github.com/hoangtrieusp/ai-hub/actions/workflows/ci_tests.yml/badge.svg)](https://github.com/hoangtrieusp/ai-hub/actions/workflows/ci_tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Cloudflare Workers](https://img.shields.io/badge/Cloudflare-Workers%20%2B%20D1-F38020?logo=cloudflare&logoColor=white)](cloudflare/worker.ts)

Hệ thống điều phối huấn luyện AI, tạo dữ liệu và nghiên cứu tự động đa nền tảng với chi phí **$0/tháng** (100% Free-Tier). Hệ thống kết hợp GPU NVIDIA cục bộ (ngưỡng VRAM tùy chỉnh qua `LOCAL_MIN_VRAM_GB`) với hạ tầng cloud miễn phí (Cloudflare Worker/D1, Hugging Face Hub Xet, Kaggle T4/TPU, Modal L4/A100, GitHub Actions và Gmail `[AI-HUB]`), tự động lưu checkpoint và chuyển máy khi bị ngắt — **hoạt động 24/7 ngay cả khi tắt máy tính cá nhân**.

---

## 1. Kiến trúc hệ thống

```mermaid
flowchart TB
    User["User / CLI / Gmail [AI-HUB]"] -->|Email Cmd & Alerts| GAS["Google Apps Script Bridge<br/>(apps_script_bridge.gs)"]
    User -->|Submit / Watch / Export| Disp["Dispatcher (dispatch.py)<br/>Local PC or GitHub Actions Cron"]

    GAS <-->|Webhook & Admin API| CP["Control Plane<br/>Cloudflare Worker + D1<br/>(Atomic Lease, Quotas, Telemetry)"]
    Disp <-->|Admin API| CP

    Disp -->|Dispatch| Local["Local NVIDIA GPU (local_4060)<br/>Configurable LOCAL_MIN_VRAM_GB"]
    Disp -->|Dispatch| Kaggle["Kaggle Workers<br/>(kaggle_t4 / kaggle_tpu)"]
    Disp -->|Dispatch| Modal["Modal Workers<br/>(modal_l4 / modal_a100 · LLM & Vision)"]
    Disp -->|Dispatch| GHA["GitHub Actions Factory (gh_actions)<br/>Groq / OpenRouter :free"]

    Local & Kaggle & Modal & GHA <-->|Claim / Heartbeat / Finish| CP
    Local & Kaggle & Modal & GHA <-->|Safetensors + SHA-256 Resume| HF["Hugging Face Hub Xet<br/>(Private Checkpoint & Dataset Repo)"]
```


1. **Control Plane (Cloudflare Worker + D1):** Chạy 24/7 làm bộ não giữ hàng đợi job, cấp/thu hồi lease nguyên tử (tránh 2 máy chạy trùng 1 job) và kiểm soát trần quota/tiền.
2. **Kho Checkpoint (Hugging Face Hub Xet):** Repo private miễn phí (lên tới 100 GB) lưu checkpoint `.safetensors` kèm kiểm tra mã băm SHA-256 để resume liên tục khi chuyển backend.
3. **Compute Workers (Thực thi):**
   - `local_4060`: GPU NVIDIA tại nhà (debug, proxy nhỏ, không giới hạn giờ).
   - `kaggle_t4` / `kaggle_tpu`: 30h GPU T4 + 20h TPU/tuần miễn phí.
   - `modal_l4` / `modal_a100`: Quỹ $30 free/tháng (khóa trần an toàn ở $29) cho các job chốt bản lớn.
   - `gh_actions`: Tạo/lọc dữ liệu CPU qua API miễn phí (Groq / OpenRouter `:free`).
4. **Cloud Auto-Dispatcher (GitHub Actions):** Chạy `dispatch.py --cloud-only` mỗi 30 phút (~1.440 phút/tháng, dưới trần 2.000 phút/tháng cho private repo) để tự kích và chuyển máy trên cloud khi tắt PC.
5. **Gmail Bridge (Google Apps Script):** Cho phép gửi email tiêu đề `[AI-HUB]` để ra lệnh từ xa và nhận email báo cáo khi job xong hoặc lỗi.

---

## 2. Yêu cầu chuẩn bị trước khi cài đặt

### Phần mềm trên máy tính (Windows 11 / Linux)
- **Python 3.11+** (`python --version`)
- **Node.js 22+** & **npm** (`node -v`) — dùng cho Cloudflare Wrangler
- **Git** & **GitHub CLI (`gh`)** (`gh auth login`)
- (Khuyên dùng nếu chạy local) **GPU NVIDIA + CUDA** cho `local_4060`

### Tài khoản Free-Tier cần tạo (1 tài khoản/nền tảng)
1. **GitHub** (repo **Private** để chạy Actions miễn phí 2.000 phút/tháng)
2. **Cloudflare** (gói Free cho Workers & D1)
3. **Hugging Face** (tạo 1 Private Model Repo)
4. **Kaggle** (xác thực SĐT để bật GPU/TPU miễn phí)
5. **Modal** (gói Starter miễn phí $30/tháng)
6. **Groq** & **OpenRouter** (tạo API Key; trên OpenRouter nên đặt hạn mức chi tiêu `$0` để chống phát sinh phí)
7. **Google Account** (dùng Gmail & Google Apps Script)

---

## 3. Hướng dẫn cài đặt từ con số 0

### Bước 1: Tải mã nguồn & cài thư viện

```bash
git clone https://github.com/<your-gh-user>/ai-hub.git
cd ai-hub
pip install -r requirements.txt
pip install kaggle modal huggingface_hub python-dotenv
```

### Bước 2: Tạo kho lưu Checkpoint trên Hugging Face

1. Đăng nhập Hugging Face → tạo **New Model** → đặt tên ví dụ `<your-hf-user>/ai-hub-ckpts` → chọn **Private**.
2. Vào **Settings → Access Tokens → Create new token → Fine-grained**:
   - Chỉ cấp quyền **Write** cho đúng repo `<your-hf-user>/ai-hub-ckpts` (và Read own repos).
   - Lưu token lại dùng cho biến `HF_TOKEN`.

### Bước 3: Triển khai Control Plane lên Cloudflare (Worker + D1)

```bash
cd cloudflare
npm install
npx wrangler login
```

1. Tạo D1 database:
   ```bash
   npx wrangler d1 create ai-hub-db
   ```
   Copy `database_id` vừa hiện ra và dán thay vào file `cloudflare/wrangler.toml`.
2. Nạp cấu trúc bảng vào D1:
   ```bash
   npx wrangler d1 execute ai-hub-db --remote --file=schema.sql
   ```
3. Tạo 3 chuỗi mật khẩu ngẫu nhiên (32+ ký tự) cho `HUB_ADMIN_TOKEN`, `HUB_WORKER_TOKEN`, `ALERT_WEBHOOK_SECRET`, rồi nạp vào Worker:
   ```bash
   npx wrangler secret put HUB_ADMIN_TOKEN
   npx wrangler secret put HUB_WORKER_TOKEN
   npx wrangler secret put ALERT_WEBHOOK_SECRET
   ```
4. Deploy Worker:
   ```bash
   npx wrangler deploy
   ```
   Ghi lại URL Worker dạng `https://ai-hub-control-plane.<your-subdomain>.workers.dev` (đây là `AI_HUB_URL`).

### Bước 4: Thiết lập cầu nối Gmail `[AI-HUB]` (Google Apps Script)

1. Mở [script.google.com](https://script.google.com) → **New project**.
2. Xóa code mặc định, dán toàn bộ nội dung file `apps_script_bridge.gs` vào.
3. Vào **Project Settings (bánh răng) → Script Properties → Add script property**, thêm 4 biến:
   - `WEBHOOK_SECRET`: tương ứng với `ALERT_WEBHOOK_SECRET` trên Cloudflare ở Bước 3 (**bắt buộc khác** `CMD_SECRET`).
   - `CMD_SECRET`: bí mật xác thực lệnh email (**bắt buộc khác** `WEBHOOK_SECRET`, khớp với `apps_script_bridge.gs`).
   - `AI_HUB_URL`: URL Cloudflare Worker ở Bước 3.
   - `AI_HUB_ADMIN_TOKEN`: trùng với `HUB_ADMIN_TOKEN` ở Bước 3.
   Khi gửi lệnh điều khiển qua Gmail tới chính bạn, chèn `[AI-HUB-CMD] {"action":"pause","job_id":"...","secret":"<CMD_SECRET>"}` vào nội dung email.
4. Nhấn **Deploy → New deployment → Web app**:
   - **Execute as:** `Me`
   - **Who has access:** `Anyone`
   - Copy **Web app URL** vừa tạo (đây là `ALERT_WEBHOOK_URL`) và nạp vào Cloudflare Worker:
     ```bash
     npx wrangler secret put ALERT_WEBHOOK_URL
     ```
5. Trong Apps Script, vào mục **Triggers (đồng hồ) → Add Trigger**:
   - Function: `pollCommands` | Event source: `Time-driven` | Type: `Minutes timer` | Interval: `Every minute`.

### Bước 5: Cấu hình Kaggle (`kaggle_t4` & `kaggle_tpu`)

1. Vào **Kaggle → Settings → API** → tạo Access Token (hoặc tải `kaggle.json`).
   - Đặt token vào `~/.kaggle/access_token` (Linux/Mac) hoặc `C:\Users\<USER>\.kaggle\access_token` (Windows).
2. Kiểm tra trên máy:
   ```bash
   kaggle kernels list --mine
   ```
3. Vào **Kaggle → Settings → Secrets (Add-ons / User Secrets)**, thêm đủ **4 Secrets** sau để worker trên Kaggle có thể gọi về Hub và đẩy checkpoint:
   - `AI_HUB_URL`
   - `AI_HUB_WORKER_TOKEN`
   - `HF_TOKEN`
   - `HF_CKPT_REPO` (`<your-hf-user>/ai-hub-ckpts`)
4. Đặt `KAGGLE_T4_SLUG=<your-kaggle-username>/ai-hub-worker-t4` và `KAGGLE_TPU_SLUG=<your-kaggle-username>/ai-hub-worker-tpu` trong file `.env` (không cần sửa trực tiếp `dispatch.py`).

### Bước 6: Cấu hình Modal (`modal_l4` & `modal_a100`)

1. Xác thực Modal trên máy:
   ```bash
   modal setup
   ```
2. Vào **Modal Dashboard → Settings → Usage Limits**, đặt giới hạn chi tiêu tháng ở mức **`$29`** (thấp hơn mức $30 free hàng tháng để đảm bảo không bao giờ trừ tiền).
3. Tạo Secret trên Modal:
   ```bash
   modal secret create ai-hub-secrets \
     AI_HUB_URL="https://ai-hub-control-plane.<your-subdomain>.workers.dev" \
     AI_HUB_WORKER_TOKEN="<your-worker-token>" \
     HF_TOKEN="<your-hf-token>" \
     HF_CKPT_REPO="<your-hf-user>/ai-hub-ckpts"
   ```

### Bước 7: Tạo file `.env` cục bộ

Sao chép `.env.example` thành `.env` tại thư mục gốc và điền đầy đủ giá trị:

```env
AI_HUB_URL=https://ai-hub-control-plane.<your-subdomain>.workers.dev
AI_HUB_ADMIN_TOKEN=<trùng HUB_ADMIN_TOKEN>
AI_HUB_WORKER_TOKEN=<trùng HUB_WORKER_TOKEN>
ALERT_WEBHOOK_SECRET=<trùng ALERT_WEBHOOK_SECRET trên Cloudflare / WEBHOOK_SECRET trên Apps Script; khác CMD_SECRET>
ALERT_WEBHOOK_URL=<Web app URL của Apps Script>
HF_TOKEN=<token Hugging Face fine-grained>
HF_CKPT_REPO=<your-hf-user>/ai-hub-ckpts
GH_REPO=<your-gh-user>/ai-hub
GROQ_API_KEY=<key Groq miễn phí>
OPENROUTER_API_KEY=<key OpenRouter giới hạn $0>
```

> **Lưu ý bảo mật:** File `.env` đã được chặn trong `.gitignore`. Tuyệt đối không commit hoặc chia sẻ công khai file này.

### Bước 8: Chạy kiểm tra toàn hệ thống (`healthcheck.py`)

Quay về thư mục gốc `ai-hub` và chạy:

```bash
python healthcheck.py
```

Lệnh này sẽ tự động kiểm tra: 5 biến `.env` bắt buộc (`AI_HUB_URL`, `AI_HUB_ADMIN_TOKEN`, `AI_HUB_WORKER_TOKEN`, `HF_TOKEN`, `HF_CKPT_REPO`) và cảnh báo nếu thiếu `ALERT_WEBHOOK_URL`, biên dịch toàn bộ file Python, kiểm tra bảo mật RBAC (từ chối token sai và `AI_HUB_WORKER_TOKEN` trên `/status` với HTTP 401), đẩy 1 smoke job qua `train_local.py`, xác nhận file checkpoint có mặt trên Hugging Face (rồi tự dọn dẹp), kiểm tra trạng thái hoàn tất trên D1 và bộ lọc export.

### Bước 9: Bật Cloud Auto-Dispatcher 24/7 (tắt PC vẫn chạy)

1. Đẩy toàn bộ code lên **Private Repo** trên GitHub của bạn (`<your-gh-user>/ai-hub`).
2. Vào **GitHub Repo → Settings → Secrets and variables → Actions → Secrets → New repository secret**, thêm **5 Secrets**:
   - `AI_HUB_URL`
   - `AI_HUB_ADMIN_TOKEN`
   - `KAGGLE_API_TOKEN` (nội dung file `access_token` của Kaggle)
   - `MODAL_TOKEN_ID` (lấy trong `~/.modal.toml`)
   - `MODAL_TOKEN_SECRET` (lấy trong `~/.modal.toml`)
   - Nếu dùng workflow `data_eval_factory.yml`, thêm **5 Secrets** bổ sung:
     - `AI_HUB_WORKER_TOKEN`
     - `HF_TOKEN`
     - `HF_CKPT_REPO`
     - `GROQ_API_KEY`
     - `OPENROUTER_API_KEY`
3. Vào **GitHub Repo → Settings → Secrets and variables → Actions → Variables → New repository variable**, thêm **2 Variables** để `cloud_dispatcher.yml` đẩy job Kaggle đúng kernel của bạn:
   - `KAGGLE_T4_SLUG` (`<your-kaggle-username>/ai-hub-worker-t4`)
   - `KAGGLE_TPU_SLUG` (`<your-kaggle-username>/ai-hub-worker-tpu`)
4. Chạy điều phối cloud bằng `python dispatch.py --cloud-only` (hoặc bật scheduled workflow cron 30 phút `.github/workflows/cloud_dispatcher.yml`).

---

## 4. Hướng dẫn vận hành hàng ngày

### Điều phối & theo dõi

```bash
# Chạy điều phối trên PC (tận dụng GPU NVIDIA cục bộ với ngưỡng VRAM qua LOCAL_MIN_VRAM_GB + cloud, tự giữ máy không sleep)
python dispatch.py --loop 60

# Chặn job train nếu điểm eval dưới ngưỡng
python dispatch.py --min-eval-score 0.6

# Xem bảng trạng thái theo chế độ (all / research / eval / train)
python dispatch.py --watch --mode research

# Xuất báo cáo kết quả không chứa smoke-test (md / csv / json / tex)
python dispatch.py --export nckh-project --format tex

# Chạy 1 lượt chỉ cho các backend cloud
python dispatch.py --cloud-only
```

### Tự nghiên cứu HPO đa seed

```bash
python engines/auto_research.py sweep --project nckh-demo --study st1 --trials 3 --seeds 42,43,44
python engines/auto_research.py promote --project nckh-demo --study st1 --target-model unsloth/Qwen2.5-7B-Instruct-bnb-4bit
```

### Sử dụng các Engine & Plugin AI

- **Sinh & lọc dữ liệu (`engines/data_factory.py`):** Tầng Groq → OpenRouter `:free` → Local OpenAI-compatible endpoint (`LOCAL_OPENAI_URL`), tự lọc trùng và kiểm toán toán/code (`math-verify` / `python -I`).
- **Huấn luyện QLoRA (`engines/train_unsloth.py`):** 4-bit Unsloth + Liger-Kernel + `μP` LR scaling + resume checkpoint Safetensors.
- **Tự nghiên cứu HPO (`engines/auto_research.py`):** Thử nghiệm cấu hình nhỏ trên máy rẻ rồi tự scale `μP` đẩy lên cloud mạnh.
- **Gộp LoRA trên CPU (`plugins/merge_soar.py`):** TIES + trực giao Gram-Schmidt không tốn VRAM.
- **Suy luận tăng cường (`plugins/ttc_router.py`):** `s1` budget forcing, `First Finish Search` song song, `Symbolic-MoE`.

### Universal Multi-Model Registry (`engines/registry.py`)

`engines/registry.py` cung cấp registry lazy-loading thống nhất cho **11 nhóm mô hình (families)** và **46 loại tác vụ (`task_type`)**, điều phối qua runner chung `engines/multimodal_worker.py` (giữ tương thích ngược với các alias cũ như `qlora`, `llm`, `vision`):

| Family | Số `task_type` | Ví dụ `task_type` | Extra trong `pyproject.toml` |
|---|---:|---|---|
| `llm` | 7 | `sft_lora`, `sft_full`, `cpt`, `pref_dpo`, `pref_orpo`, `pref_kto`, `pref_simpo` | `llm`, `llm-trl` |
| `llm_rl` | 1 | `rl_grpo` | `rl` |
| `embed` | 2 | `embedding`, `reranker` | `embed` |
| `compress` | 3 | `distill`, `prune`, `quantize` | `compress`, `quant` |
| `vision` | 7 | `vision`, `vision_cls`, `vision_det`, `vision_seg`, `vision_ocr`, `vision_depth`, `vision_restore` | `vision` |
| `vlm` | 4 | `qwen25_vl_lora`, `llava_lora`, `gemma3_vl_lora`, `vlm_sft` | `vlm` |
| `audio` | 4 | `whisper_asr_lora`, `whisper_asr_ft`, `tts_clone`, `audio_cls` | `audio` |
| `diffusion` | 4 | `sdxl_lora`, `flux_lora`, `dreambooth`, `controlnet` | `diffusion` |
| `tabular` | 5 | `xgboost`, `lightgbm`, `catboost`, `sklearn`, `pytorch_mlp` | `tabular` |
| `timeseries` | 3 | `patchtst`, `chronos_ft`, `chronos_eval` | `timeseries` |
| `graph_rl` | 6 | `pyg_node_cls`, `pyg_link_pred`, `pyg_graph_cls`, `sb3_ppo`, `sb3_sac`, `sb3_dqn` | `graph`, `rl` |

Cài đặt chọn lọc thư viện theo từng nhóm tác vụ từ `pyproject.toml` (tránh tải các gói nặng không cần thiết):

```bash
pip install -e '.[llm-trl]'      # DPO/ORPO/KTO/SimPO/Full SFT/CPT
pip install -e '.[vision]'       # Classification/Detection/Segmentation/OCR/Depth
pip install -e '.[tabular]'      # XGBoost, LightGBM, CatBoost, scikit-learn
pip install -e '.[audio,vlm]'    # Kết hợp nhiều extra cùng lúc (hỗ trợ: llm, llm-trl, rl, embed, compress, quant, vision, vlm, audio, diffusion, tabular, timeseries, graph, dev)
```

### Quy tắc chọn Backend để tối ưu $0/tháng

| Nhu cầu | `target_backend` | `fallback_backend` |
|---|---|---|
| Tạo/lọc dataset, eval API | `gh_actions` | `local_4060` |
| Debug, HPO proxy, model 1.5B–3B | `local_4060` (hoặc `kaggle_t4`) | `kaggle_t4` |
| Train QLoRA 7B dài hơi | `kaggle_t4` / `kaggle_tpu` | `modal_l4` |
| Chốt bản final, model 14B+ | `modal_l4` / `modal_a100` | `kaggle_t4` |

---

## 5. Xử lý lỗi thường gặp

- **HTTP 403 khi gọi `*.workers.dev`:** Cloudflare WAF chặn `User-Agent` mặc định của Python `urllib`. Tất cả script trong repo đã gắn sẵn header `User-Agent: AI-Hub-.../2.0`.
- **PowerShell báo lỗi với `&&`:** Windows PowerShell 5.1 không hỗ trợ `&&`, hãy dùng `;` hoặc chạy từng lệnh riêng.
- **Kaggle báo kernel đang `RUNNING` hoặc kẹt:** Chờ phiên cũ kết thúc hoặc hủy thủ công trên Kaggle Kernels; `dispatch.py` tự bỏ qua để tránh đẩy trùng.

## Cấu hình GPU cục bộ & Cộng tác
- Backend cục bộ dùng mã định danh `local_4060` để tương thích D1, hỗ trợ mọi card NVIDIA **ngưỡng VRAM tùy chỉnh qua `LOCAL_MIN_VRAM_GB`** (hoặc tùy chỉnh ngưỡng trống qua `LOCAL_MIN_VRAM_GB` trong `.env`, mặc định `5.5`).
- Cộng tác viên chỉ cần đặt `KAGGLE_T4_SLUG` / `KAGGLE_TPU_SLUG` trong `.env` riêng, không cần sửa trực tiếp `dispatch.py`.
- Xem quy trình tạo nhánh, kiểm thử và gửi Pull Request tại [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Kết nối & Trao đổi với Chatbot / AI Agents (Gemini, ChatGPT, Claude...)

AI-Hub được thiết kế để các chatbot và AI agent (Gemini, ChatGPT, Claude, Cursor, Windsurf, n8n, LangChain...) có thể tự động gửi job train/eval, đọc kết quả, phân tích metric và điều phối nghiên cứu. **Không bắt buộc phải có MCP** — bạn có thể chọn 1 trong 3 cách kết nối sau tùy nền tảng:

| Nhu cầu / Nền tảng | Cách kết nối | Có cần MCP không? |
|---|---|---|
| **ChatGPT (Custom GPT Actions), Gemini Function Calling, Claude Tool Use, n8n, LangChain** | Gọi trực tiếp **HTTP REST API** của Cloudflare Worker | **Không cần MCP** |
| **Gemini kết nối Gmail / Điều khiển từ xa qua điện thoại** | Qua **Gmail Bridge** (`apps_script_bridge.gs`) | **Không cần MCP** |
| **Claude Desktop, Cursor, Gemini CLI, Desktop Commander** (muốn AI tự đọc/sửa code, chạy CLI local, theo dõi log) | Chạy trực tiếp **CLI / MCP** trên máy cá nhân | **Tùy chọn (khuyên dùng nếu muốn AI thao tác sâu trên repo)** |

### Cách 1: Gọi HTTP REST API trực tiếp (Không cần MCP)
Mọi agent hỗ trợ gọi HTTP/OpenAPI chỉ cần dùng `AI_HUB_URL` và header `Authorization: Bearer <AI_HUB_ADMIN_TOKEN>`:
- `POST /jobs` — tạo job mới (`train`, `eval`, `data_prep`, `proxy_search`, `merge`) kèm `config`
- `GET /status` — kiểm tra trạng thái hàng đợi, tiến độ job và hạn mức quota của từng backend
- `POST /command` — điều khiển job (`pause`, `cancel`, `retry`)
- `GET /export?format=json|md|csv|tex` — trích xuất bảng kết quả thực nghiệm (JSON/Markdown/CSV/LaTeX) để chatbot phân tích và đề xuất bước tiếp theo

```bash
curl -H "Authorization: Bearer $AI_HUB_ADMIN_TOKEN" "$AI_HUB_URL/status"
curl -H "Authorization: Bearer $AI_HUB_ADMIN_TOKEN" "$AI_HUB_URL/export?format=md"
```

### Cách 2: Trao đổi qua Gmail Bridge (Không cần MCP)
Phù hợp cho các chatbot có quyền đọc/gửi Gmail (ví dụ Gemini kết nối Google Workspace) hoặc khi bạn muốn điều khiển từ xa mà không cần mở terminal:
- **Nhận kết quả tự động:** Worker gửi báo cáo tiến độ, cảnh báo lỗi và kết quả đánh giá về Gmail với tiêu đề `[AI-HUB-NOTIFY] ...` để chatbot đọc và tóm tắt/đánh giá.
- **Gửi lệnh điều khiển:** Gửi email từ chính tài khoản chủ sở hữu với nội dung chứa khối lệnh:
  ```text
  [AI-HUB-CMD] {"action": "pause", "job_id": "<job_id>", "secret": "<CMD_SECRET>"}
  ```
  *(Hỗ trợ các action: `pause`, `cancel`, `retry`; bắt buộc kèm `"job_id"` hợp lệ.)*

### Cách 3: Tích hợp qua CLI / MCP Agent (Tùy chọn)
Khi kết nối AI agent có quyền chạy terminal/MCP (như Desktop Commander, Claude Desktop, Cursor, Gemini CLI), agent có thể vận hành trọn vòng lặp nghiên cứu trực tiếp trên repo:
- Điều phối job: `python dispatch.py` (chạy 1 lượt, không dùng `--loop`) hoặc `python dispatch.py --watch`
- Gửi job Vision: `python submit_vision.py ...`
- Chạy vòng lặp tự động tìm siêu tham số & đánh giá: `python engines/auto_research.py ...`
- Đọc log, sửa code, chạy `python -m pytest -q tests` và mở Pull Request theo quy trình chuẩn.

## Bản quyền, Ghi nguồn & Chống đạo văn (License, Attribution & Citation)

- **Bản quyền (Copyright):** © 2026 [Hoàng Triều (@hoangtrieusp)](https://github.com/hoangtrieusp). Phát hành theo giấy phép **Apache License 2.0** (`SPDX-License-Identifier: Apache-2.0`). Xem đầy đủ tại [`LICENSE`](LICENSE) và [`NOTICE`](NOTICE).
- **Quy định ghi nguồn & chống đạo văn (Attribution & Anti-Plagiarism):**
  - Mọi bản fork, phái sinh, tích hợp thương mại hoặc nghiên cứu học thuật sử dụng lại mã nguồn, kiến trúc điều phối hoặc pipeline của `ai-hub` **bắt buộc** giữ nguyên thông báo bản quyền, tệp `LICENSE`, tệp `NOTICE` và tiêu đề `SPDX-License-Identifier` theo Điều 4 của Apache-2.0.
  - Nghiêm cấm sao chép mã nguồn, xóa thông tin tác giả, re-up sang kho lưu trữ khác hoặc lấy làm sản phẩm cá nhân (đồ án, báo cáo, dự thi, portfolio...) mà không ghi rõ nguồn về kho lưu trữ gốc.
  - Khi công bố bài báo, báo cáo nghiên cứu hoặc benchmark sử dụng `ai-hub`, vui lòng trích dẫn theo `CITATION.cff` hoặc BibTeX dưới đây.

```bibtex
@software{hoangtrieusp_ai_hub_2026,
  author       = {Hoàng, Triều},
  title        = {AI-Hub: Zero-Cost Multi-Backend AI Training and Research Orchestrator},
  year         = {2026},
  url          = {https://github.com/hoangtrieusp/ai-hub},
  license      = {Apache-2.0}
}
```
