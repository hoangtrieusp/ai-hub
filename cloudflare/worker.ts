// SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
// SPDX-License-Identifier: Apache-2.0

export interface Env {
  DB: D1Database;
  BUCKET?: R2Bucket;
  R2?: R2Bucket;
  HUB_ADMIN_TOKEN: string;
  HUB_WORKER_TOKEN: string;
  ALERT_WEBHOOK_URL?: string;
  ALERT_WEBHOOK_SECRET?: string;
  ALLOWED_ORIGINS?: string;
  DASHBOARD_URL?: string;
}

const SAFE_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$/;
const VALID_CKPT_TYPES = new Set(["lora_only", "full_state", "dataset", "merged", "gguf", "control_vector", "eval"]);
const MAX_PREEMPTS = 20;
const BUDGET_RESERVE_CENTS_PER_SESSION = 10;
const MAX_ACE_MEMORY_ROWS = 500;
const MAX_CONFIG_JSON_BYTES = 32_768;
const MAX_ALERT_BODY_BYTES = 4096;

const VISION_VALID_STAGES = new Set(["train", "eval", "proxy_search"]);
const VISION_BLOCKED_BACKENDS = new Set(["kaggle_t4", "local_4060"]);

interface EngineRule {
  validStages: Set<string>;
  blockedBackends: Set<string>;
}

const ENGINE_RULES: Record<string, EngineRule> = {
  vision: { validStages: VISION_VALID_STAGES, blockedBackends: VISION_BLOCKED_BACKENDS },
  vlm: { validStages: new Set(["train", "eval", "proxy_search"]), blockedBackends: new Set(["local_4060", "kaggle_tpu", "gh_actions"]) },
  diffusion: { validStages: new Set(["train", "eval", "proxy_search"]), blockedBackends: new Set(["local_4060", "kaggle_tpu", "gh_actions"]) },
  audio: { validStages: new Set(["train", "eval", "proxy_search"]), blockedBackends: new Set(["kaggle_tpu", "gh_actions"]) },
  tabular: { validStages: new Set(["train", "eval", "proxy_search", "data_prep"]), blockedBackends: new Set() },
  timeseries: { validStages: new Set(["train", "eval", "proxy_search"]), blockedBackends: new Set() },
  graph_rl: { validStages: new Set(["train", "eval", "proxy_search"]), blockedBackends: new Set() },
};

function utf8ByteLength(str: string): number {
  return new TextEncoder().encode(str).length;
}

function validateEngineRules(
  engine: unknown,
  stage: string,
  targetBackend: string,
  fallbackBackend: string | null
): string | null {
  if (typeof engine !== "string") return null;
  const rule = ENGINE_RULES[engine];
  if (!rule) return null;
  if (!rule.validStages.has(stage)) {
    return `${engine} engine only supports ${Array.from(rule.validStages).join(", ")} stages`;
  }
  if (rule.blockedBackends.has(targetBackend)) {
    return `${engine} engine does not support target_backend ${targetBackend}`;
  }
  if (fallbackBackend !== null && rule.blockedBackends.has(fallbackBackend)) {
    return `${engine} engine does not support fallback_backend ${fallbackBackend}`;
  }
  return null;
}

function isSafeId(val: unknown): val is string {
  return typeof val === "string" && SAFE_ID_RE.test(val) && !val.includes("..");
}

function redactSecrets(input: string): string {
  return input
    .replace(/\b(Bearer\s+)[A-Za-z0-9._~+/=-]+/gi, "$1[REDACTED]")
    .replace(/\bhf_[A-Za-z0-9]{8,}\b/g, "hf_[REDACTED]")
    .replace(/\bgsk_[A-Za-z0-9_-]{8,}\b/g, "gsk_[REDACTED]")
    .replace(/\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}\b/g, "[REDACTED_GH_TOKEN]")
    .replace(/\bgithub_pat_[A-Za-z0-9_]{20,}\b/g, "[REDACTED_GH_TOKEN]")
    .replace(/\bsk-[A-Za-z0-9_-]{16,}\b/g, "sk-[REDACTED]")
    .replace(/(https?:\/\/)([^:@\s/]+:[^@\s/]+)@/gi, "$1[REDACTED]@")
    .replace(
      /([?&;\s"'(](?:access_token|api_?key|token|key|secret|password|auth)\s*[:=]\s*)([^\s&"',;}\])]+)/gi,
      "$1[REDACTED]"
    );
}

function safeFiniteReal(val: unknown): number | null {
  if (val === null || val === undefined || typeof val === "boolean" || Array.isArray(val) || (typeof val === "string" && val.trim() === "")) {
    return null;
  }
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

function extractSafeR2Key(uri: string, jobId: string): string | null {
  const m = /^r2:\/\/[^/]+\/(.+)$/.exec(uri);
  if (!m) return null;
  const key = m[1];
  if (!key.startsWith(`${jobId}/`) || key.includes("..") || key.includes("\\")) return null;
  return key;
}

function texEsc(v: unknown): string {
  const map: Record<string, string> = {
    "\\": "\\textbackslash{}",
    "{": "\\{",
    "}": "\\}",
    "^": "\\textasciicircum{}",
    "~": "\\textasciitilde{}",
    "_": "\\_",
    "%": "\\%",
    "&": "\\&",
    "#": "\\#",
    "$": "\\$",
  };
  return String(v ?? "-")
    .replace(/\r\n|\r|\n/g, " ")
    .replace(/[\\{}^~_%&#$]/g, (c) => map[c] ?? c);
}

const SHA256_RE = /^[a-f0-9]{64}$/i;
const VALID_STAGES = new Set(["data_prep", "proxy_search", "train", "eval", "merge", "steer"]);
const VALID_BACKENDS = new Set([
  "local_4060",
  "kaggle_t4",
  "kaggle_tpu",
  "modal_l4",
  "modal_a100",
  "molab_96g",
  "lightning_t4",
  "colab_t4",
  "colab_tpu",
  "gh_actions",
]);
const FORBIDDEN_PATCH_KEYS = new Set(["__proto__", "constructor", "prototype"]);

const MAX_AUTH_TOKEN_LEN = 512;
const MAX_BODY_BYTES = 65_536;
const WORKER_POST_PATHS = new Set([
  "/jobs/claim",
  "/jobs/heartbeat",
  "/checkpoints",
  "/jobs/finish",
]);
const SECURITY_HEADERS: Readonly<Record<string, string>> = {
  "X-Content-Type-Options": "nosniff",
  "X-Frame-Options": "DENY",
  "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
  "Referrer-Policy": "no-referrer",
  "Cache-Control": "no-store",
  "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...SECURITY_HEADERS,
    },
  });
}

function textResponse(body: string, contentType: string, status = 200): Response {
  return new Response(body, {
    status,
    headers: {
      "Content-Type": contentType,
      ...SECURITY_HEADERS,
    },
  });
}

function isValidHttpsUrl(raw: string | undefined): boolean {
  if (!raw) return false;
  try {
    const u = new URL(raw);
    return u.protocol === "https:" && !u.username && !u.password && Boolean(u.hostname);
  } catch {
    return false;
  }
}

function normalizeEngineTag(engine: string): string {
  return engine === "llm" ? "qlora" : engine;
}

function buildCorsHeaders(request: Request, env: Env): Record<string, string> {
  const origin = request.headers.get("Origin");
  if (!origin || origin === "null") return {};
  const allowedRaw = (env.ALLOWED_ORIGINS || "").trim();
  if (!allowedRaw) return {};
  let allowOrigin = "";
  if (allowedRaw === "*") {
    allowOrigin = "*";
  } else {
    const allowed = new Set(allowedRaw.split(",").map((s) => s.trim()).filter(Boolean));
    if (allowed.has(origin)) {
      allowOrigin = origin;
    }
  }
  if (!allowOrigin) return {};
  return {
    "Access-Control-Allow-Origin": allowOrigin,
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Authorization, Content-Type, If-None-Match, X-D1-Bookmark, X-Request-Id",
    "Access-Control-Expose-Headers": "ETag, X-D1-Bookmark, X-Request-Id",
    "Access-Control-Max-Age": "600",
    Vary: "Origin",
  };
}

function withCors(resp: Response, request: Request, env: Env): Response {
  const cors = buildCorsHeaders(request, env);
  if (Object.keys(cors).length === 0) return resp;
  const headers = new Headers(resp.headers);
  for (const [k, v] of Object.entries(cors)) headers.set(k, v);
  return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers });
}

async function computeWeakEtag(payload: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(payload));
  const hex = Array.from(new Uint8Array(digest).slice(0, 12))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  return `W/"${hex}"`;
}

async function constantTimeEqual(a: string, b: string | undefined): Promise<boolean> {
  if (typeof a !== "string" || typeof b !== "string" || a.length === 0 || b.length === 0) {
    return false;
  }
  const enc = new TextEncoder();
  const [da, db] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  const va = new Uint8Array(da);
  const vb = new Uint8Array(db);
  let diff = 0;
  for (let i = 0; i < va.length; i++) diff |= va[i] ^ vb[i];
  return diff === 0;
}

async function checkAuth(request: Request, env: Env, requireAdmin: boolean): Promise<boolean> {
  const auth = request.headers.get("Authorization") ?? "";
  const schemeMatch = /^bearer\s+(.+)$/i.exec(auth);
  if (!schemeMatch) return false;
  const token = schemeMatch[1];
  if (!token || token.length > MAX_AUTH_TOKEN_LEN) return false;
  const [isAdmin, isWorker] = await Promise.all([
    constantTimeEqual(token, env.HUB_ADMIN_TOKEN),
    constantTimeEqual(token, env.HUB_WORKER_TOKEN),
  ]);
  return isAdmin || (!requireAdmin && isWorker);
}

async function readJsonObject(
  request: Request
): Promise<{ ok: true; data: Record<string, unknown> } | { ok: false; response: Response }> {
  const cl = request.headers.get("Content-Length");
  if (cl !== null && Number(cl) > MAX_BODY_BYTES) {
    return { ok: false, response: json({ error: "Payload too large" }, 413) };
  }
  let raw: string;
  if (request.body) {
    const reader = request.body.getReader();
    const chunks: Uint8Array[] = [];
    let totalBytes = 0;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) {
          totalBytes += value.byteLength;
          if (totalBytes > MAX_BODY_BYTES) {
            await reader.cancel();
            return { ok: false, response: json({ error: "Payload too large" }, 413) };
          }
          chunks.push(value);
        }
      }
    } finally {
      reader.releaseLock();
    }
    const merged = new Uint8Array(totalBytes);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.byteLength;
    }
    raw = new TextDecoder().decode(merged);
  } else {
    raw = await request.text();
    if (new TextEncoder().encode(raw).byteLength > MAX_BODY_BYTES) {
      return { ok: false, response: json({ error: "Payload too large" }, 413) };
    }
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw, (key, value) => (FORBIDDEN_PATCH_KEYS.has(key) ? undefined : value));
  } catch {
    return { ok: false, response: json({ error: "Invalid JSON" }, 400) };
  }
  if (!isPlainObject(parsed)) {
    return { ok: false, response: json({ error: "JSON body must be an object" }, 400) };
  }
  return { ok: true, data: parsed };
}

function sanitizeUntrusted(input: unknown, maxLen = 300): string {
  const raw = String(input ?? "");
  return redactSecrets(
    raw
      .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, "")
      .replace(/\x1b\[[0-?]*[ -/]*[@-~]/g, "")
      .replace(/\x1b[@-Z\\-_]/g, "")
      .replace(/[\r\n\t]+/g, " ")
      .replace(/[\x00-\x1f\x7f-\x9f]/g, "")
      .replace(/[<>]/g, "")
  )
    .trim()
    .slice(0, maxLen);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  if (!v || typeof v !== "object" || Array.isArray(v)) return false;
  for (const k of Object.keys(v)) {
    if (FORBIDDEN_PATCH_KEYS.has(k)) return false;
  }
  return true;
}

function parseStrictInt(val: unknown, min: number, max: number): number | null {
  if (
    val === null ||
    val === undefined ||
    typeof val === "boolean" ||
    Array.isArray(val) ||
    (typeof val === "string" && val.trim() === "")
  ) {
    return null;
  }
  const n = Number(val);
  if (!Number.isFinite(n)) return null;
  const floored = Math.floor(n);
  if (floored < min || floored > max) return null;
  return floored;
}

function safeInt(val: unknown, fallback: number, min: number, max: number): number {
  const parsed = parseStrictInt(val, min, max);
  return parsed === null ? fallback : parsed;
}

function clampSeed(val: unknown, fallback = 42): number {
  if (
    val === null ||
    val === undefined ||
    typeof val === "boolean" ||
    Array.isArray(val) ||
    (typeof val === "string" && val.trim() === "")
  ) {
    return fallback;
  }
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return (Math.trunc(n) & 0x7fffffff) >>> 0;
}

function estimateBackendCents(backend: string | null, elapsedSec: number): number {
  if (!backend || elapsedSec <= 0) return 0;
  if (backend === "modal_a100") return Math.ceil((elapsedSec * 6) / 60);
  if (backend === "modal_l4") return Math.ceil((elapsedSec * 2) / 60);
  return 0;
}

const VALID_OUTCOMES = new Set(["completed", "cancelled", "paused", "pruned", "preempted", "failed"]);

async function readBoundedText(resp: Response, maxBytes = MAX_ALERT_BODY_BYTES): Promise<string> {
  if (!resp.body) {
    const text = await resp.text().catch(() => "");
    const encoded = new TextEncoder().encode(text);
    if (encoded.length <= maxBytes) return text;
    return new TextDecoder().decode(encoded.subarray(0, maxBytes));
  }
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (total < maxBytes) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        const remaining = maxBytes - total;
        const slice = value.byteLength > remaining ? value.subarray(0, remaining) : value;
        chunks.push(slice);
        total += slice.byteLength;
        if (total >= maxBytes) {
          await reader.cancel().catch(() => {});
          break;
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
  const merged = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  return new TextDecoder().decode(merged);
}


async function recordJobEvent(
  db: D1Database,
  jobId: string,
  eventType: string,
  actor: string,
  details: Record<string, unknown> = {},
): Promise<void> {
  try {
    await db
      .prepare(
        `INSERT INTO job_events (job_id, event_type, actor, details_json)
         VALUES (?, ?, ?, ?)`
      )
      .bind(jobId, eventType, actor, JSON.stringify(details).slice(0, 2000))
      .run();
  } catch (err) {
    console.warn("recordJobEvent skipped:", err);
  }
}

const ALERT_COOLDOWN_SEC = 900; // 15 minutes dedup window to prevent Gmail inbox storms

async function shouldSendAlertWithCooldown(db: D1Database, alertKey: string): Promise<{ send: boolean; suppressed: number }> {
  try {
    const now = Math.floor(Date.now() / 1000);
    const existing = await db
      .prepare(`SELECT last_sent_at, suppressed_count FROM alert_dedup WHERE alert_key = ?`)
      .bind(alertKey)
      .first<{ last_sent_at: number; suppressed_count: number }>();
    if (existing && now - Number(existing.last_sent_at) < ALERT_COOLDOWN_SEC) {
      await db
        .prepare(`UPDATE alert_dedup SET suppressed_count = suppressed_count + 1 WHERE alert_key = ?`)
        .bind(alertKey)
        .run();
      return { send: false, suppressed: Number(existing.suppressed_count) + 1 };
    }
    const prevSuppressed = existing ? Number(existing.suppressed_count || 0) : 0;
    await db
      .prepare(
        `INSERT INTO alert_dedup (alert_key, last_sent_at, suppressed_count)
         VALUES (?, ?, 0)
         ON CONFLICT(alert_key) DO UPDATE SET last_sent_at = excluded.last_sent_at, suppressed_count = 0`
      )
      .bind(alertKey, now)
      .run();
    return { send: true, suppressed: prevSuppressed };
  } catch {
    // Graceful fallback if alert_dedup migration has not been applied yet
    return { send: true, suppressed: 0 };
  }
}

async function sendGeminiAlert(
  env: Env,
  eventTitle: string,
  details: Record<string, unknown>
): Promise<void> {
  if (!env.ALERT_WEBHOOK_URL || !env.ALERT_WEBHOOK_SECRET) {
    console.warn("sendGeminiAlert skipped: ALERT_WEBHOOK_URL or ALERT_WEBHOOK_SECRET missing");
    return;
  }
  if (!isValidHttpsUrl(env.ALERT_WEBHOOK_URL)) {
    console.error("sendGeminiAlert rejected: ALERT_WEBHOOK_URL must be a valid https:// URL without credentials");
    return;
  }
  const cleanTitle = sanitizeUntrusted(eventTitle, 80);
  const jobIdRaw = typeof details.job_id === "string" ? details.job_id.trim() : "";
  const dedupKey = `${cleanTitle}:${jobIdRaw}`.slice(0, 128);
  const dedup = await shouldSendAlertWithCooldown(env.DB, dedupKey);
  if (!dedup.send) {
    return;
  }

  const upper = cleanTitle.toUpperCase();
  const severity = /FATAL|FAIL|ERROR|ZOMBIE|OOM/.test(upper)
    ? "FATAL"
    : /WARN|PREEMPT|QUOTA|RETRY/.test(upper)
      ? "WARN"
      : "OK";
  const safeDetails: Record<string, unknown> = {
    severity,
    ...(dedup.suppressed > 0 ? { previously_suppressed: dedup.suppressed } : {}),
  };
  for (const [k, v] of Object.entries(details)) {
    safeDetails[k] = typeof v === "string" ? sanitizeUntrusted(v, 300) : v;
  }
  if (jobIdRaw && isSafeId(jobIdRaw)) {
    safeDetails.retry_cmd = `aihub retry ${jobIdRaw}`;
    safeDetails.watch_cmd = `aihub watch ${jobIdRaw}`;
    if (isValidHttpsUrl(env.DASHBOARD_URL)) {
      safeDetails.dashboard_url = `${env.DASHBOARD_URL!.replace(/\/+$/, "")}#job=${encodeURIComponent(jobIdRaw)}`;
    }
  }
  const payload = JSON.stringify({
    secret: env.ALERT_WEBHOOK_SECRET,
    subject: `[ai-hub] [${severity}] ${cleanTitle}`,
    timestamp: new Date().toISOString(),
    data: safeDetails,
  });

  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const resp = await fetch(env.ALERT_WEBHOOK_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
        redirect: "manual",
        signal: AbortSignal.timeout(8000),
      });
      if (resp.status >= 300 && resp.status < 400) {
        console.error(`sendGeminiAlert rejected redirect status=${resp.status}`);
        return;
      }
      const contentType = (resp.headers.get("Content-Type") ?? "").toLowerCase();
      const bodyText = await readBoundedText(resp, MAX_ALERT_BODY_BYTES);
      const isHtml =
        contentType.includes("text/html") ||
        /^\s*<!doctype\s+html/i.test(bodyText) ||
        /<html[\s>]/i.test(bodyText);
      const isBusyRetry = /Busy\s*-\s*Retry/i.test(bodyText) || resp.status === 429 || resp.status === 503;

      if (isBusyRetry && attempt === 0) {
        await new Promise((r) => setTimeout(r, 1000));
        continue;
      }
      if (
        !resp.ok ||
        isHtml ||
        /Forbidden|Busy|Rate Limited|Email Error|Quota Reserved|Bad Request|Payload Too Large/i.test(bodyText)
      ) {
        console.error(
          `sendGeminiAlert delivery failure: status=${resp.status} html=${isHtml} body=${sanitizeUntrusted(bodyText.slice(0, 200), 200)}`
        );
      }
      return;
    } catch (err) {
      const errMsg = redactSecrets(err instanceof Error ? `${err.name}: ${err.message}` : "unknown");
      if (attempt === 0) {
        await new Promise((r) => setTimeout(r, 500));
        continue;
      }
      console.error("sendGeminiAlert error:", errMsg);
    }
  }
}

async function refreshExpiredQuotas(db: D1Database): Promise<void> {
  // Select expired shared pools first so updating one row never hides expiry from sibling rows.
  const expiredPoolsRes = await db
    .prepare(
      `SELECT DISTINCT budget_pool FROM backend_quotas
       WHERE budget_pool IS NOT NULL
         AND reset_period_sec > 0
         AND reset_at > 0
         AND unixepoch() >= reset_at`
    )
    .all<{ budget_pool: string }>();
  const expiredPools = (expiredPoolsRes.results ?? [])
    .map((r) => r.budget_pool)
    .filter((p): p is string => typeof p === "string" && p.length > 0);

  const stmts: D1PreparedStatement[] = [
    db.prepare(
      `UPDATE backend_quotas
       SET used_sec = 0,
           used_cents = 0,
           reset_at = CASE
             WHEN reset_period_sec >= 2500000 THEN CAST(strftime('%s', date('now', 'start of month', '+1 month')) AS INTEGER)
             WHEN reset_period_sec = 604800 THEN CAST(strftime('%s', date('now', '+1 day', 'weekday 1')) AS INTEGER)
             ELSE reset_at + ((unixepoch() - reset_at) / reset_period_sec + 1) * reset_period_sec
           END,
           updated_at = unixepoch()
       WHERE budget_pool IS NULL
         AND reset_period_sec > 0
         AND reset_at > 0
         AND unixepoch() >= reset_at`
    ),
  ];

  for (const pool of expiredPools) {
    stmts.push(
      db
        .prepare(
          `UPDATE backend_quotas
           SET used_sec = 0,
               used_cents = 0,
               reset_at = CASE
                 WHEN reset_period_sec >= 2500000 THEN CAST(strftime('%s', date('now', 'start of month', '+1 month')) AS INTEGER)
                 WHEN reset_period_sec = 604800 THEN CAST(strftime('%s', date('now', '+1 day', 'weekday 1')) AS INTEGER)
                 ELSE reset_at + ((unixepoch() - reset_at) / reset_period_sec + 1) * reset_period_sec
               END,
               updated_at = unixepoch()
           WHERE budget_pool = ?`
        )
        .bind(pool)
    );
  }
  await db.batch(stmts);
}

async function cascadeFailedDependencies(db: D1Database): Promise<number> {
  let totalCancelled = 0;
  for (let depth = 0; depth < 5; depth++) {
    const res = await db
      .prepare(
        `UPDATE jobs
         SET status = 'cancelled',
             last_error = COALESCE(last_error, 'parent_job_terminal_failure'),
             updated_at = unixepoch()
         WHERE status = 'queued'
           AND (
             EXISTS (
               SELECT 1 FROM jobs p
               WHERE p.job_id = jobs.parent_job_id
                 AND p.status IN ('failed', 'cancelled', 'pruned')
             )
             OR EXISTS (
               SELECT 1 FROM job_dependencies d
               JOIN jobs dp ON d.parent_job_id = dp.job_id
               WHERE d.job_id = jobs.job_id
                 AND dp.status IN ('failed', 'cancelled', 'pruned')
             )
           )`
      )
      .run();
    const changed = Number(res.meta?.changes ?? 0);
    totalCancelled += changed;
    if (changed === 0) break;
  }
  return totalCancelled;
}

async function getPoolUsedCents(db: D1Database, pool: string | null, backend: string): Promise<number> {
  if (!pool) {
    const row = await db
      .prepare(`SELECT used_cents FROM backend_quotas WHERE backend = ?`)
      .bind(backend)
      .first<{ used_cents: number }>();
    return row?.used_cents ?? 0;
  }
  const row = await db
    .prepare(`SELECT COALESCE(SUM(used_cents), 0) AS total FROM backend_quotas WHERE budget_pool = ?`)
    .bind(pool)
    .first<{ total: number }>();
  return row?.total ?? 0;
}

async function getPoolReservedCents(db: D1Database, pool: string | null, backend: string): Promise<number> {
  const row = pool
    ? await db
        .prepare(
          `SELECT COUNT(*) * ${BUDGET_RESERVE_CENTS_PER_SESSION} AS reserved
           FROM jobs r
           JOIN backend_quotas q ON r.running_backend = q.backend
           WHERE r.worker_instance_id IS NOT NULL AND q.budget_pool = ?`
        )
        .bind(pool)
        .first<{ reserved: number }>()
    : await db
        .prepare(
          `SELECT COUNT(*) * ${BUDGET_RESERVE_CENTS_PER_SESSION} AS reserved
           FROM jobs r
           WHERE r.worker_instance_id IS NOT NULL AND r.running_backend = ?`
        )
        .bind(backend)
        .first<{ reserved: number }>();
  return Number(row?.reserved ?? 0);
}

function csvCell(val: unknown): string {
  let s = String(val ?? "");
  const isPlainNumber = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(s);
  if (!isPlainNumber) {
    s = s.replace(/([\r\n]+)([=+\-@])/g, "$1'$2");
    if (/^[=+\-@\t\r\n]/.test(s)) {
      s = "'" + s;
    }
  }
  if (/[,"\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const rawReqId = (request.headers.get("X-Request-Id") || "").trim();
    const reqId = rawReqId && isSafeId(rawReqId) ? rawReqId : crypto.randomUUID();
    const attachReqId = (resp: Response): Response => {
      const headers = new Headers(resp.headers);
      headers.set("X-Request-Id", reqId);
      return new Response(resp.body, { status: resp.status, statusText: resp.statusText, headers });
    };
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: { ...SECURITY_HEADERS, ...buildCorsHeaders(request, env), "X-Request-Id": reqId } });
    }
    try {
      const resp = await this.handleFetch(request, env, ctx);
      return attachReqId(withCors(resp, request, env));
    } catch (err) {
      console.error(`Unhandled worker error [req_id=${reqId}]:`, err instanceof Error ? err.name : "unknown");
      return attachReqId(withCors(json({ error: "Internal server error", request_id: reqId }, 500), request, env));
    }
  },

  async handleFetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;

    if (request.method === "GET" && path === "/healthz") {
      const deep = url.searchParams.get("deep") === "1" || url.searchParams.get("deep") === "true";
      if (!deep) {
        return json({ ok: true, status: "healthy" }, 200);
      }
      if (!(await checkAuth(request, env, true))) {
        return json({ error: "Unauthorized" }, 401);
      }
      const t0 = Date.now();
      try {
        await env.DB.prepare("SELECT 1 AS ok").first();
        return json({ ok: true, status: "healthy", d1_ok: true, d1_latency_ms: Date.now() - t0 }, 200);
      } catch {
        return json({ ok: false, status: "degraded", d1_ok: false, d1_latency_ms: Date.now() - t0 }, 503);
      }
    }

    const isWorkerRoute = request.method === "POST" && WORKER_POST_PATHS.has(path);
    const adminOnly = !isWorkerRoute;

    if (!(await checkAuth(request, env, adminOnly))) {
      return json({ error: "Unauthorized" }, 401);
    }

    let body: Record<string, any> = {};
    if (request.method === "POST") {
      const parsedRes = await readJsonObject(request);
      if (!parsedRes.ok) return parsedRes.response;
      body = parsedRes.data;
    }

    if (request.method === "POST" && path === "/jobs") {
      if (typeof body.job_id !== "string" || typeof body.project !== "string") {
        return json({ error: "job_id and project must be strings" }, 400);
      }
      const jobId = body.job_id;
      const project = body.project;
      const stage = body.stage === undefined ? "train" : body.stage;
      const targetBackend = body.target_backend;
      if (typeof stage !== "string" || typeof targetBackend !== "string") {
        return json({ error: "stage and target_backend must be strings" }, 400);
      }
      let fallbackBackend: string | null = null;
      if (body.fallback_backend !== undefined && body.fallback_backend !== null) {
        if (typeof body.fallback_backend !== "string") {
          return json({ error: "Invalid fallback_backend" }, 400);
        }
        const trimmed = body.fallback_backend.trim();
        fallbackBackend = trimmed !== "" ? trimmed : null;
      }

      if (!isSafeId(jobId) || !isSafeId(project)) {
        return json({ error: "Invalid job_id or project" }, 400);
      }
      if (body.study_id != null && !isSafeId(body.study_id)) {
        return json({ error: "Invalid study_id" }, 400);
      }
      if (body.parent_job_id != null && !isSafeId(body.parent_job_id)) {
        return json({ error: "Invalid parent_job_id" }, 400);
      }
      if (body.parent_job_id === jobId) {
        return json({ error: "Self-dependency not allowed" }, 400);
      }
      if (body.parent_job_ids != null) {
        if (
          !Array.isArray(body.parent_job_ids) ||
          body.parent_job_ids.length > 50 ||
          !body.parent_job_ids.every((id: unknown) => isSafeId(id) && id !== jobId)
        ) {
          return json({ error: "Invalid parent_job_ids" }, 400);
        }
      }
      if (!VALID_STAGES.has(stage)) {
        return json({ error: "Invalid stage" }, 400);
      }
      if (!VALID_BACKENDS.has(targetBackend)) {
        return json({ error: "Invalid target_backend" }, 400);
      }
      if (fallbackBackend !== null && !VALID_BACKENDS.has(fallbackBackend)) {
        return json({ error: "Invalid fallback_backend" }, 400);
      }

      let maxSteps = 1;
      if (body.max_steps !== undefined && body.max_steps !== null) {
        const parsedMaxSteps = parseStrictInt(body.max_steps, 1, 10000000);
        if (parsedMaxSteps === null) {
          return json({ error: "Invalid max_steps (must be integer >= 1)" }, 400);
        }
        maxSteps = parsedMaxSteps;
      }
      const priority = safeInt(body.priority, 50, -1000, 1000);

      if (body.config !== undefined && !isPlainObject(body.config)) {
        return json({ error: "config must be a JSON object" }, 400);
      }
      const config = (body.config ?? {}) as Record<string, unknown>;
      const configJson = JSON.stringify(config);
      if (utf8ByteLength(configJson) > MAX_CONFIG_JSON_BYTES) {
        return json({ error: "config_json exceeds 32KB limit" }, 400);
      }

      const resolveJobTag = (
        bodyVal: unknown,
        cfgVal: unknown,
        fallback: string,
        fieldName: string
      ): { ok: true; value: string } | { ok: false; response: Response } => {
        if (bodyVal !== undefined && bodyVal !== null) {
          if (typeof bodyVal !== "string") {
            return { ok: false, response: json({ error: `Invalid ${fieldName}` }, 400) };
          }
          const trimmed = bodyVal.trim();
          if (trimmed !== "") {
            if (!isSafeId(trimmed)) {
              return { ok: false, response: json({ error: `Invalid ${fieldName}` }, 400) };
            }
            return { ok: true, value: trimmed };
          }
        }
        if (typeof cfgVal === "string") {
          const trimmed = cfgVal.trim();
          if (trimmed !== "" && isSafeId(trimmed)) {
            return { ok: true, value: trimmed };
          }
        }
        return { ok: true, value: fallback };
      };

      const engineRes = resolveJobTag(body.engine, config.engine, "qlora", "engine");
      if (!engineRes.ok) return engineRes.response;
      const modalityRes = resolveJobTag(body.modality, config.modality, "text", "modality");
      if (!modalityRes.ok) return modalityRes.response;
      const taskTypeRes = resolveJobTag(body.task_type, config.task_type, "sft_lora", "task_type");
      if (!taskTypeRes.ok) return taskTypeRes.response;

      const jobEngine = normalizeEngineTag(engineRes.value);
      const jobModality = modalityRes.value;
      const jobTaskType = taskTypeRes.value;

      const engineRuleErr = validateEngineRules(jobEngine, stage, targetBackend, fallbackBackend);
      if (engineRuleErr) {
        return json({ error: engineRuleErr }, 400);
      }

      const modelFamily = sanitizeUntrusted(config.model_id ?? "unknown", 64);
      const lessons = await env.DB.prepare(
        `SELECT outcome, lesson_summary FROM ace_memory
         WHERE model_family = ? AND backend = ?
         ORDER BY helpful_score DESC LIMIT 5`
      )
        .bind(modelFamily, targetBackend)
        .all();

      const studyId: string | null = body.study_id ?? null;
      const stmts: D1PreparedStatement[] = [];
      let jobInsertIdx = 0;

      if (studyId) {
        stmts.push(
          env.DB.prepare(
            `INSERT OR IGNORE INTO studies (study_id, project, base_config_json) VALUES (?, ?, '{}')`
          ).bind(studyId, project)
        );
        jobInsertIdx = stmts.length;
        if (stage === "proxy_search") {
          stmts.push(
            env.DB.prepare(
              `INSERT INTO jobs (job_id, parent_job_id, study_id, project, stage, status, priority, target_backend, fallback_backend, engine, modality, task_type, config_json, max_steps)
               SELECT ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?
               WHERE EXISTS (
                 SELECT 1 FROM studies
                 WHERE study_id = ? AND project = ? AND status = 'running' AND trials_spawned < max_trials
               )`
            ).bind(
              jobId,
              body.parent_job_id ?? null,
              studyId,
              project,
              stage,
              priority,
              targetBackend,
              fallbackBackend,
              jobEngine,
              jobModality,
              jobTaskType,
              configJson,
              maxSteps,
              studyId,
              project
            )
          );
          stmts.push(
            env.DB.prepare(
              `UPDATE studies
               SET trials_spawned = trials_spawned + 1
               WHERE study_id = ? AND project = ? AND status = 'running' AND trials_spawned < max_trials
                 AND EXISTS (SELECT 1 FROM jobs WHERE job_id = ?)`
            ).bind(studyId, project, jobId)
          );
        } else {
          stmts.push(
            env.DB.prepare(
              `INSERT INTO jobs (job_id, parent_job_id, study_id, project, stage, status, priority, target_backend, fallback_backend, engine, modality, task_type, config_json, max_steps)
               SELECT ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?
               WHERE EXISTS (SELECT 1 FROM studies WHERE study_id = ? AND project = ?)`
            ).bind(
              jobId,
              body.parent_job_id ?? null,
              studyId,
              project,
              stage,
              priority,
              targetBackend,
              fallbackBackend,
              jobEngine,
              jobModality,
              jobTaskType,
              configJson,
              maxSteps,
              studyId,
              project
            )
          );
        }
        if (body.promote_study === true || (stage === "train" && jobId.endsWith("-promoted"))) {
          stmts.push(
            env.DB.prepare(
              `UPDATE studies SET status = 'promoted', promoted_job_id = ?
               WHERE study_id = ? AND project = ? AND status = 'running' AND EXISTS (SELECT 1 FROM jobs WHERE job_id = ?)`
            ).bind(jobId, studyId, project, jobId)
          );
        }
      } else {
        jobInsertIdx = stmts.length;
        stmts.push(
          env.DB.prepare(
            `INSERT INTO jobs (job_id, parent_job_id, study_id, project, stage, status, priority, target_backend, fallback_backend, engine, modality, task_type, config_json, max_steps)
             VALUES (?, ?, NULL, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?)`
          ).bind(
            jobId,
            body.parent_job_id ?? null,
            project,
            stage,
            priority,
            targetBackend,
            fallbackBackend,
            jobEngine,
            jobModality,
            jobTaskType,
            configJson,
            maxSteps
          )
        );
      }

      if (Array.isArray(body.parent_job_ids)) {
        for (const pid of body.parent_job_ids) {
          stmts.push(
            env.DB.prepare(
              `INSERT OR IGNORE INTO job_dependencies (job_id, parent_job_id)
               SELECT ?, ? WHERE EXISTS (SELECT 1 FROM jobs WHERE job_id = ?)`
            ).bind(jobId, String(pid), jobId)
          );
        }
      }

      let batchRes: D1Result[];
      try {
        batchRes = await env.DB.batch(stmts);
      } catch (err: unknown) {
        const msg = String(err ?? "");
        if (/UNIQUE|PRIMARY KEY/i.test(msg)) {
          return json({ error: "job_id_already_exists" }, 409);
        }
        if (/FOREIGN KEY|CHECK constraint/i.test(msg)) {
          return json({ error: "constraint_violation" }, 400);
        }
        throw err;
      }

      if (Number(batchRes[jobInsertIdx]?.meta?.changes ?? 0) !== 1) {
        if (studyId) {
          const st = await env.DB.prepare(`SELECT project, status, trials_spawned, max_trials FROM studies WHERE study_id = ?`)
            .bind(studyId)
            .first<{ project: string; status: string; trials_spawned: number; max_trials: number }>();
          if (st && st.project !== project) {
            return json({ error: "study_id belongs to another project" }, 409);
          }
          if (st && (st.status !== "running" || st.trials_spawned >= st.max_trials)) {
            return json({ error: "study_max_trials_reached" }, 409);
          }
        }
        return json({ error: "job_insert_rejected" }, 409);
      }

      return json({ status: "queued", job_id: jobId, ace_warnings: lessons.results });
    }

    if (request.method === "POST" && path === "/jobs/claim") {
      if (typeof body.backend !== "string" || typeof body.worker_instance_id !== "string") {
        return json({ error: "Invalid backend or worker_instance_id" }, 400);
      }
      const backend = body.backend;
      const rawWorkerId = body.worker_instance_id;
      const workerId = sanitizeUntrusted(rawWorkerId, 64);
      if (!VALID_BACKENDS.has(backend) || !workerId || workerId !== rawWorkerId) {
        return json({ error: "Invalid backend or worker_instance_id" }, 400);
      }

      let requestedJobId: string | null = null;
      if (body.job_id !== undefined && body.job_id !== null && body.job_id !== "") {
        if (!isSafeId(body.job_id)) {
          return json({ error: "Invalid job_id" }, 400);
        }
        requestedJobId = body.job_id;
      }

      let requestedEngine: string | null = null;
      if (body.engine !== undefined && body.engine !== null && body.engine !== "") {
        if (!isSafeId(body.engine)) {
          return json({ error: "Invalid engine" }, 400);
        }
        requestedEngine = body.engine;
      }

      await refreshExpiredQuotas(env.DB);

      const quota = await env.DB.prepare(`SELECT * FROM backend_quotas WHERE backend = ?`)
        .bind(backend)
        .first<any>();
      if (!quota) return json({ error: "Unknown backend" }, 400);

      if (quota.monthly_limit_cents != null) {
        const poolUsed = await getPoolUsedCents(env.DB, quota.budget_pool, backend);
        if (poolUsed >= quota.monthly_limit_cents) {
          return json({ job: null, reason: "monthly_budget_cap", pool_used_cents: poolUsed });
        }
        const reservedCents = await getPoolReservedCents(env.DB, quota.budget_pool, backend);
        if (poolUsed + reservedCents >= quota.monthly_limit_cents) {
          return json({ job: null, reason: "reserved_capacity", pool_used_cents: poolUsed, reserved_cents: reservedCents });
        }
      }

      if (
        quota.active_sessions >= quota.max_concurrent ||
        (quota.weekly_limit_sec != null && quota.used_sec >= quota.weekly_limit_sec - 600) ||
        (quota.monthly_limit_sec != null && quota.used_sec >= quota.monthly_limit_sec - 300)
      ) {
        return json({ job: null, reason: "concurrency_or_time_quota" });
      }

      const claimBatch = await env.DB.batch([
        env.DB.prepare(
          `UPDATE jobs
           SET status = 'running',
               running_backend = ?,
               worker_instance_id = ?,
               started_at = unixepoch(),
               last_heartbeat_at = unixepoch(),
               last_reported_sec = 0,
               updated_at = unixepoch()
           WHERE job_id = (
             SELECT j.job_id FROM jobs j
             LEFT JOIN jobs p ON j.parent_job_id = p.job_id
             WHERE j.status IN ('queued', 'preempted')
               AND (? IS NULL OR j.job_id = ?)
               AND (? IS NULL OR CASE COALESCE(NULLIF(j.engine, ''), CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.engine') END, 'qlora') WHEN 'llm' THEN 'qlora' ELSE COALESCE(NULLIF(j.engine, ''), CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.engine') END, 'qlora') END = ?)
               AND (j.target_backend = ? OR (j.status = 'preempted' AND j.fallback_backend = ?))
               AND (j.parent_job_id IS NULL OR p.status = 'completed')
               AND NOT EXISTS (
                 SELECT 1 FROM job_dependencies d
                 JOIN jobs dp ON d.parent_job_id = dp.job_id
                 WHERE d.job_id = j.job_id AND dp.status != 'completed'
               )
             ORDER BY j.priority DESC, j.created_at ASC
             LIMIT 1
           )
             AND status IN ('queued', 'preempted')
             AND EXISTS (
               SELECT 1 FROM backend_quotas q
               WHERE q.backend = ?
                 AND q.active_sessions < q.max_concurrent
                 AND (SELECT COUNT(*) FROM jobs r WHERE r.running_backend = q.backend AND r.worker_instance_id IS NOT NULL) < q.max_concurrent
                 AND (q.weekly_limit_sec IS NULL OR q.used_sec < q.weekly_limit_sec - 600)
                 AND (q.monthly_limit_sec IS NULL OR q.used_sec < q.monthly_limit_sec - 300)
                 AND (
                   q.monthly_limit_cents IS NULL
                   OR (
                     COALESCE((SELECT SUM(p.used_cents) FROM backend_quotas p WHERE (q.budget_pool IS NOT NULL AND p.budget_pool = q.budget_pool) OR (q.budget_pool IS NULL AND p.backend = q.backend)), 0)
                     + (
                       SELECT COUNT(*) * ${BUDGET_RESERVE_CENTS_PER_SESSION} FROM jobs r2
                       JOIN backend_quotas q2 ON r2.running_backend = q2.backend
                       WHERE r2.worker_instance_id IS NOT NULL
                         AND ((q.budget_pool IS NOT NULL AND q2.budget_pool = q.budget_pool) OR (q.budget_pool IS NULL AND q2.backend = q.backend))
                     )
                   ) < q.monthly_limit_cents
                 )
             )
           RETURNING *`
        ).bind(
          backend,
          workerId,
          requestedJobId,
          requestedJobId,
          requestedEngine ? normalizeEngineTag(requestedEngine) : null,
          requestedEngine ? normalizeEngineTag(requestedEngine) : null,
          backend,
          backend,
          backend
        ),
        env.DB.prepare(
          `UPDATE backend_quotas
           SET active_sessions = (
             SELECT COUNT(*) FROM jobs WHERE running_backend = ? AND worker_instance_id IS NOT NULL
           ),
           updated_at = unixepoch()
           WHERE backend = ?`
        ).bind(backend, backend),
      ]);

      const claimedRows = (claimBatch[0]?.results ?? []) as Record<string, unknown>[];
      const claimed = claimedRows.length > 0 ? claimedRows[0] : null;
      if (!claimed) {
        if (quota.monthly_limit_cents != null) {
          const [poolUsedNow, reservedNow] = await Promise.all([
            getPoolUsedCents(env.DB, quota.budget_pool, backend),
            getPoolReservedCents(env.DB, quota.budget_pool, backend),
          ]);
          if (poolUsedNow >= quota.monthly_limit_cents) {
            return json({ job: null, reason: "monthly_budget_cap", pool_used_cents: poolUsedNow });
          }
          if (poolUsedNow + reservedNow >= quota.monthly_limit_cents) {
            return json({ job: null, reason: "reserved_capacity", pool_used_cents: poolUsedNow, reserved_cents: reservedNow });
          }
        }
        return json({ job: null, reason: "queue_empty" });
      }

      const latestCkpt = await env.DB.prepare(
        `SELECT * FROM checkpoints WHERE job_id = ? AND ckpt_type = 'full_state' AND tier NOT IN ('deleting', 'deleted') ORDER BY step DESC, created_at DESC, ckpt_id DESC LIMIT 1`
      )
        .bind(claimed.job_id)
        .first<Record<string, unknown>>();

      return json({ job: claimed, latest_checkpoint: latestCkpt ?? null });
    }

    if (request.method === "POST" && path === "/jobs/heartbeat") {
      if (typeof body.job_id !== "string" || typeof body.worker_instance_id !== "string") {
        return json({ error: "Invalid job_id or worker_instance_id" }, 400);
      }
      const jobId = body.job_id;
      const workerId = body.worker_instance_id;
      const step = parseStrictInt(body.step ?? 0, 0, 10000000);
      const costCents = parseStrictInt(body.cost_cents ?? 0, 0, 500);
      if (step === null || costCents === null) {
        return json({ error: "Invalid step or cost_cents" }, 400);
      }

      await refreshExpiredQuotas(env.DB);

      const jobRow = await env.DB.prepare(
        `SELECT status, worker_instance_id, running_backend, last_reported_sec FROM jobs WHERE job_id = ?`
      )
        .bind(jobId)
        .first<{ status: string; worker_instance_id: string | null; running_backend: string | null; last_reported_sec: number | null }>();

      if (!jobRow || jobRow.worker_instance_id !== workerId) {
        return json({ ok: false, action: "abort", reason: "stale_or_reaped_worker" }, 409);
      }

      const prevReported = Number(jobRow.last_reported_sec ?? 0);
      let elapsedDelta = 0;
      let nextReported = prevReported;
      if (body.cumulative_elapsed_sec !== undefined && body.cumulative_elapsed_sec !== null) {
        const cumSec = parseStrictInt(body.cumulative_elapsed_sec, 0, 8640000);
        if (cumSec === null) {
          return json({ error: "Invalid cumulative_elapsed_sec" }, 400);
        }
        elapsedDelta = Math.min(3600, Math.max(0, cumSec - prevReported));
        nextReported = Math.max(prevReported, cumSec);
      } else {
        const rawElapsed = parseStrictInt(body.elapsed_sec ?? 0, 0, 3600);
        if (rawElapsed === null) {
          return json({ error: "Invalid elapsed_sec" }, 400);
        }
        elapsedDelta = rawElapsed;
        nextReported = prevReported + elapsedDelta;
      }

      const usedBackend = jobRow.running_backend ?? "";

      if (jobRow.status === "paused" || jobRow.status === "cancelled" || jobRow.status === "pruned") {
        const stopStmts: D1PreparedStatement[] = [
          env.DB.prepare(
            `UPDATE jobs
             SET last_heartbeat_at = unixepoch(),
                 last_reported_sec = MAX(last_reported_sec, ?),
                 updated_at = unixepoch()
             WHERE job_id = ? AND worker_instance_id = ? AND status IN ('paused', 'cancelled', 'pruned')`
          ).bind(nextReported, jobId, workerId),
        ];
        if (VALID_BACKENDS.has(usedBackend) && (elapsedDelta > 0 || costCents > 0)) {
          stopStmts.push(
            env.DB.prepare(
              `UPDATE backend_quotas
               SET used_sec = used_sec + ?, used_cents = used_cents + ?, updated_at = unixepoch()
               WHERE backend = ? AND EXISTS (
                 SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status IN ('paused', 'cancelled', 'pruned')
               )`
            ).bind(elapsedDelta, costCents, usedBackend, jobId, workerId)
          );
        }
        await env.DB.batch(stopStmts);
        return json({ ok: true, action: jobRow.status });
      }
      if (jobRow.status !== "running") {
        return json({ ok: false, action: "abort", reason: "job_not_running" }, 409);
      }

      if (!VALID_BACKENDS.has(usedBackend)) {
        return json({ ok: false, error: "Missing running_backend" }, 400);
      }

      const stmts: D1PreparedStatement[] = [
        env.DB.prepare(
          `UPDATE jobs
           SET current_step = MAX(current_step, ?),
               last_heartbeat_at = unixepoch(),
               last_reported_sec = MAX(last_reported_sec, ?),
               updated_at = unixepoch()
           WHERE job_id = ? AND worker_instance_id = ? AND status = 'running'`
        ).bind(step, nextReported, jobId, workerId),
        env.DB.prepare(
          `UPDATE backend_quotas SET used_sec = used_sec + ?, used_cents = used_cents + ?, updated_at = unixepoch()
           WHERE backend = ? AND EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status = 'running')`
        ).bind(elapsedDelta, costCents, usedBackend, jobId, workerId),
      ];

      const tLoss = safeFiniteReal(body.loss);
      const tGrad = safeFiniteReal(body.grad_norm);
      const tLr = safeFiniteReal(body.lr);
      const tVramClean = body.vram_mb != null ? parseStrictInt(body.vram_mb, 0, 1048576) : null;
      const tTps = safeFiniteReal(body.tokens_per_sec);
      const tThroughput = safeFiniteReal(body.throughput);
      let tThroughputUnit: string | null = null;
      if (typeof body.throughput_unit === "string") {
        const cleanedUnit = sanitizeUntrusted(body.throughput_unit, 32);
        tThroughputUnit = cleanedUnit !== "" ? cleanedUnit : null;
      }
      if (
        tLoss !== null ||
        tGrad !== null ||
        tLr !== null ||
        tVramClean !== null ||
        tTps !== null ||
        tThroughput !== null
      ) {
        stmts.push(
          env.DB.prepare(
            `INSERT INTO telemetry (job_id, step, loss, grad_norm, lr, vram_mb, tokens_per_sec, throughput, throughput_unit)
             SELECT ?, ?, ?, ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status = 'running')`
          ).bind(jobId, step, tLoss, tGrad, tLr, tVramClean, tTps, tThroughput, tThroughputUnit, jobId, workerId)
        );
      }
      const batchRes = await env.DB.batch(stmts);
      if (Number(batchRes[0]?.meta?.changes ?? 0) === 0) {
        const fresh = await env.DB.prepare(`SELECT status, worker_instance_id FROM jobs WHERE job_id = ?`)
          .bind(jobId)
          .first<{ status: string; worker_instance_id: string | null }>();
        if (
          fresh &&
          fresh.worker_instance_id === workerId &&
          (fresh.status === "paused" || fresh.status === "cancelled" || fresh.status === "pruned")
        ) {
          return json({ ok: true, action: fresh.status });
        }
        return json({ ok: false, action: "abort", reason: "stale_or_reaped_worker" }, 409);
      }

      const quota = await env.DB.prepare(
        `SELECT budget_pool, monthly_limit_cents, weekly_limit_sec, monthly_limit_sec, used_sec FROM backend_quotas WHERE backend = ?`
      )
        .bind(usedBackend)
        .first<{
          budget_pool: string | null;
          monthly_limit_cents: number | null;
          weekly_limit_sec: number | null;
          monthly_limit_sec: number | null;
          used_sec: number;
        }>();
      if (quota?.monthly_limit_cents != null) {
        const poolUsed = await getPoolUsedCents(env.DB, quota.budget_pool, usedBackend);
        if (poolUsed >= quota.monthly_limit_cents) {
          return json({ ok: true, action: "preempt", reason: "monthly_budget_cap" });
        }
      }
      if (quota?.weekly_limit_sec != null && quota.used_sec >= quota.weekly_limit_sec - 300) {
        return json({ ok: true, action: "preempt", reason: "weekly_time_quota" });
      }
      if (quota?.monthly_limit_sec != null && quota.used_sec >= quota.monthly_limit_sec - 300) {
        return json({ ok: true, action: "preempt", reason: "monthly_time_quota" });
      }

      return json({ ok: true, action: "continue" });
    }

    if (request.method === "POST" && path === "/checkpoints") {
      if (
        typeof body.sha256 !== "string" ||
        typeof body.storage_uri !== "string" ||
        typeof body.worker_instance_id !== "string" ||
        typeof body.ckpt_id !== "string" ||
        typeof body.job_id !== "string"
      ) {
        return json({ error: "Missing or non-string checkpoint identifiers" }, 400);
      }
      const sha = body.sha256.toLowerCase();
      const uri = body.storage_uri;
      const step = parseStrictInt(body.step, 0, 100000000);
      const workerId = body.worker_instance_id;
      const ckptId = body.ckpt_id;
      const ckptType = body.ckpt_type === undefined ? "full_state" : body.ckpt_type;
      const jobId = body.job_id;
      if (
        typeof ckptType !== "string" ||
        step === null ||
        !isSafeId(jobId) ||
        !isSafeId(ckptId) ||
        !VALID_CKPT_TYPES.has(ckptType)
      ) {
        return json({ error: "Invalid step, job_id, ckpt_id, or ckpt_type" }, 400);
      }
      if (!SHA256_RE.test(sha) || !(uri.startsWith("hf://") || uri.startsWith("r2://") || uri.startsWith("kaggle://"))) {
        return json({ error: "Invalid sha256 or storage_uri" }, 400);
      }
      if (uri.startsWith("r2://") && extractSafeR2Key(uri, jobId) === null) {
        return json({ error: "Invalid or out-of-scope r2 storage_uri" }, 400);
      }
      if (!workerId) {
        return json({ error: "Missing worker_instance_id" }, 400);
      }

      let datasetLen: number | null = null;
      if (body.dataset_len !== undefined && body.dataset_len !== null) {
        datasetLen = parseStrictInt(body.dataset_len, 0, 1000000000000);
        if (datasetLen === null) return json({ error: "Invalid dataset_len" }, 400);
      }
      let datasetSha: string | null = null;
      if (body.dataset_sha256 != null && String(body.dataset_sha256).trim() !== "") {
        const ds = String(body.dataset_sha256).trim();
        if (!SHA256_RE.test(ds)) return json({ error: "Invalid dataset_sha256" }, 400);
        datasetSha = ds;
      }

      let normalizedMetricsJson: string | null = null;
      if (body.metrics_json !== undefined && body.metrics_json !== null) {
        if (typeof body.metrics_json === "string") {
          try {
            const parsedM = JSON.parse(body.metrics_json);
            normalizedMetricsJson = JSON.stringify(parsedM);
          } catch {
            return json({ error: "Invalid metrics_json string" }, 400);
          }
        } else if (typeof body.metrics_json === "object") {
          normalizedMetricsJson = JSON.stringify(body.metrics_json);
        } else {
          return json({ error: "Invalid metrics_json" }, 400);
        }
      }

      const jobRow = await env.DB.prepare(
        `SELECT status, worker_instance_id, running_backend FROM jobs WHERE job_id = ?`
      )
        .bind(jobId)
        .first<{ status: string; worker_instance_id: string | null; running_backend: string | null }>();

      const ckptAllowedStatuses = new Set(["running", "paused", "cancelled", "pruned"]);
      if (!jobRow || jobRow.worker_instance_id !== workerId || !ckptAllowedStatuses.has(jobRow.status)) {
        return json({ ok: false, error: "stale_or_reaped_worker" }, 409);
      }
      const tier = uri.startsWith("r2://") ? "r2" : uri.startsWith("kaggle://") ? "kaggle" : "hf_xet";
      const valLoss = safeFiniteReal(body.val_loss);
      const gradNorm = safeFiniteReal(body.grad_norm);
      const sizeBytes = safeInt(body.size_bytes, 0, 0, 1099511627776);
      const dataCursorSeed = clampSeed(body.data_cursor_seed, 42);
      const dataCursorIdx = safeInt(body.data_cursor_idx, 0, 0, 2147483647);
      const backendUsed = jobRow.running_backend ?? String(body.backend_used ?? "unknown");

      const existingConflict = await env.DB.prepare(
        `SELECT ckpt_id, sha256, is_best, tier FROM checkpoints
         WHERE (job_id = ? AND ckpt_id = ?) OR (job_id = ? AND step = ? AND ckpt_type = ?)
         LIMIT 1`
      )
        .bind(jobId, ckptId, jobId, step, ckptType)
        .first<{ ckpt_id: string; sha256: string; is_best: number; tier: string }>();

      const isPreemptOrFinal = ckptId.endsWith("_preempt") || ckptId.endsWith("_final");
      let idempotentMatch = false;
      let effectiveCkptId = ckptId;

      const writeStmts: D1PreparedStatement[] = [];
      if (existingConflict) {
        if (existingConflict.tier === "deleted" || existingConflict.tier === "deleting") {
          return json({ committed: false, error: "checkpoint_deleted_or_deleting" }, 409);
        }
        if (existingConflict.sha256.toLowerCase() === sha) {
          idempotentMatch = true;
          effectiveCkptId = existingConflict.ckpt_id;
        } else if (isPreemptOrFinal && existingConflict.ckpt_id !== ckptId) {
          effectiveCkptId = existingConflict.ckpt_id;
          writeStmts.push(
            env.DB.prepare(
              `UPDATE checkpoints
               SET tier = ?, storage_uri = ?, sha256 = ?, size_bytes = ?, data_cursor_seed = ?, data_cursor_idx = ?,
                   dataset_len = COALESCE(?, dataset_len), dataset_sha256 = COALESCE(?, dataset_sha256),
                   val_loss = COALESCE(?, val_loss), grad_norm = COALESCE(?, grad_norm),
                   metrics_json = COALESCE(?, metrics_json), backend_used = ?, deleting_at = NULL
               WHERE ckpt_id = ? AND job_id = ?
                 AND EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned'))`
            ).bind(
              tier,
              uri,
              sha,
              sizeBytes,
              dataCursorSeed,
              dataCursorIdx,
              datasetLen,
              datasetSha,
              valLoss,
              gradNorm,
              normalizedMetricsJson,
              backendUsed,
              existingConflict.ckpt_id,
              jobId,
              jobId,
              workerId
            )
          );
        } else {
          return json({ committed: false, error: "checkpoint_conflict_or_stale_worker" }, 409);
        }
      } else {
        writeStmts.push(
          env.DB.prepare(
            `INSERT OR IGNORE INTO checkpoints
               (ckpt_id, job_id, step, ckpt_type, tier, storage_uri, sha256, size_bytes, data_cursor_seed, data_cursor_idx, dataset_len, dataset_sha256, val_loss, grad_norm, is_best, metrics_json, backend_used)
             SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?
             WHERE EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned'))`
          ).bind(
            ckptId,
            jobId,
            step,
            ckptType,
            tier,
            uri,
            sha,
            sizeBytes,
            dataCursorSeed,
            dataCursorIdx,
            datasetLen,
            datasetSha,
            valLoss,
            gradNorm,
            normalizedMetricsJson,
            backendUsed,
            jobId,
            workerId
          )
        );
      }

      writeStmts.push(
        env.DB.prepare(
          `UPDATE checkpoints
           SET is_best = CASE
             WHEN ckpt_id = (
               SELECT c2.ckpt_id FROM checkpoints c2
               WHERE c2.job_id = ? AND c2.ckpt_type = ? AND c2.tier NOT IN ('deleting', 'deleted') AND c2.val_loss IS NOT NULL
               ORDER BY c2.val_loss ASC, c2.step DESC, c2.ckpt_id DESC
               LIMIT 1
             ) THEN 1
             ELSE 0
           END
           WHERE job_id = ? AND ckpt_type = ? AND EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned'))`
        ).bind(jobId, ckptType, jobId, ckptType, jobId, workerId),
        env.DB.prepare(
          `UPDATE jobs
           SET current_step = MAX(current_step, ?),
               best_val_loss = COALESCE(
                 (SELECT MIN(c.val_loss) FROM checkpoints c WHERE c.job_id = ? AND c.ckpt_type = 'full_state' AND c.tier NOT IN ('deleting', 'deleted') AND c.val_loss IS NOT NULL),
                 (SELECT MIN(c.val_loss) FROM checkpoints c WHERE c.job_id = ? AND c.tier NOT IN ('deleting', 'deleted') AND c.val_loss IS NOT NULL),
                 best_val_loss
               ),
               updated_at = unixepoch()
           WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned')`
        ).bind(step, jobId, jobId, jobId, workerId)
      );

      const batchRes = await env.DB.batch(writeStmts);
      if (!idempotentMatch && Number(batchRes[0]?.meta?.changes ?? 0) === 0) {
        const raced = await env.DB.prepare(
          `SELECT ckpt_id, sha256, is_best, tier FROM checkpoints
           WHERE (job_id = ? AND ckpt_id = ?) OR (job_id = ? AND step = ? AND ckpt_type = ?)
           LIMIT 1`
        )
          .bind(jobId, ckptId, jobId, step, ckptType)
          .first<{ ckpt_id: string; sha256: string; is_best: number; tier: string }>();
        if (raced && (raced.tier === "deleted" || raced.tier === "deleting")) {
          return json({ committed: false, error: "checkpoint_deleted_or_deleting" }, 409);
        }
        if (raced && raced.sha256.toLowerCase() === sha) {
          return json({ committed: true, idempotent: true, ckpt_id: raced.ckpt_id, is_best: raced.is_best === 1 });
        }
        return json({ committed: false, error: "checkpoint_conflict_or_stale_worker" }, 409);
      }

      const bestRow = await env.DB.prepare(
        `SELECT is_best FROM checkpoints WHERE job_id = ? AND step = ? AND ckpt_type = ?`
      )
        .bind(jobId, step, ckptType)
        .first<{ is_best: number }>();
      const isBest = bestRow?.is_best === 1 ? 1 : 0;

      const r2Bucket = env.BUCKET ?? env.R2;
      if (r2Bucket && tier === "r2") {
        const oldR2 = await env.DB.prepare(
          `SELECT ckpt_id, storage_uri FROM checkpoints
           WHERE job_id = ? AND ckpt_type = 'full_state' AND tier = 'r2' AND is_best = 0
           ORDER BY step DESC LIMIT 5 OFFSET 2`
        )
          .bind(jobId)
          .all<{ ckpt_id: string; storage_uri: string }>();
        for (const row of oldR2.results ?? []) {
          const key = extractSafeR2Key(row.storage_uri, jobId);
          if (!key) continue;
          try {
            const claimGc = await env.DB.prepare(
              `UPDATE checkpoints
               SET tier = 'deleting', deleting_at = unixepoch()
               WHERE ckpt_id = ?
                 AND is_best = 0
                 AND tier = 'r2'
                 AND NOT EXISTS (
                   SELECT 1 FROM checkpoints c_shared
                   WHERE c_shared.storage_uri = checkpoints.storage_uri
                     AND c_shared.ckpt_id != checkpoints.ckpt_id
                     AND c_shared.tier != 'deleted'
                 )`
            )
              .bind(row.ckpt_id)
              .run();
            if (Number(claimGc.meta?.changes ?? 0) !== 1) continue;
            try {
              await r2Bucket.delete(key);
            } catch (delErr) {
              await env.DB.prepare(
                `UPDATE checkpoints SET tier = 'r2', deleting_at = NULL WHERE ckpt_id = ? AND tier = 'deleting'`
              )
                .bind(row.ckpt_id)
                .run()
                .catch(() => {});
              throw delErr;
            }
            await env.DB.prepare(
              `UPDATE checkpoints SET tier = 'deleted', deleting_at = NULL WHERE ckpt_id = ? AND is_best = 0 AND tier = 'deleting'`
            )
              .bind(row.ckpt_id)
              .run();
          } catch (gcErr) {
            console.error("R2 GC failed:", gcErr instanceof Error ? gcErr.name : "unknown");
          }
        }
      }

      return json({
        committed: true,
        ...(idempotentMatch ? { idempotent: true } : {}),
        ckpt_id: effectiveCkptId,
        is_best: isBest === 1,
      });
    }

    if (request.method === "POST" && path === "/jobs/finish") {
      if (typeof body.job_id !== "string" || typeof body.worker_instance_id !== "string") {
        return json({ error: "Invalid job_id or worker_instance_id" }, 400);
      }
      const jobId = body.job_id;
      const backend = typeof body.backend === "string" ? body.backend : "";
      const workerId = body.worker_instance_id;
      const outcome = body.outcome === undefined ? "failed" : body.outcome;
      if (typeof outcome !== "string" || !VALID_OUTCOMES.has(outcome)) {
        return json({ error: "Invalid outcome" }, 400);
      }
      const costCents = safeInt(body.cost_cents, 0, 0, 500);
      const safeErr = body.error ? sanitizeUntrusted(body.error, 300) : null;
      const maxPreemptErr = (safeErr ? `${safeErr} (max_preempts_exceeded)` : "max_preempts_exceeded").slice(0, 300);
      let evalScore: number | null = null;
      if (body.eval_score !== undefined && body.eval_score !== null) {
        const parsedEval = safeFiniteReal(body.eval_score);
        if (parsedEval === null) {
          return json({ error: "Invalid eval_score (must be finite)" }, 400);
        }
        evalScore = parsedEval;
      }

      await refreshExpiredQuotas(env.DB);
      const job = await env.DB.prepare(`SELECT * FROM jobs WHERE job_id = ?`)
        .bind(jobId)
        .first<any>();
      if (!job) return json({ error: "Job not found" }, 404);

      const prevReported = Number(job.last_reported_sec ?? 0);
      let elapsedDelta = 0;
      let nextReported = prevReported;
      if (body.cumulative_elapsed_sec !== undefined && body.cumulative_elapsed_sec !== null) {
        const cumSec = parseStrictInt(body.cumulative_elapsed_sec, 0, 8640000);
        if (cumSec === null) {
          return json({ error: "Invalid cumulative_elapsed_sec" }, 400);
        }
        elapsedDelta = Math.min(3600, Math.max(0, cumSec - prevReported));
        nextReported = Math.max(prevReported, cumSec);
      } else {
        elapsedDelta = safeInt(body.elapsed_sec, 0, 0, 3600);
        nextReported = prevReported + elapsedDelta;
      }

      const usedBackend = job.running_backend ?? backend;
      const finishStmts: D1PreparedStatement[] = [];
      const hasValidBackend = VALID_BACKENDS.has(usedBackend);
      if (hasValidBackend) {
        finishStmts.push(
          env.DB.prepare(
            `UPDATE backend_quotas
             SET used_sec = used_sec + ?,
                 used_cents = used_cents + ?,
                 updated_at = unixepoch()
             WHERE backend = ?
               AND EXISTS (
                 SELECT 1 FROM jobs
                 WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned')
               )`
          ).bind(elapsedDelta, costCents, usedBackend, jobId, workerId)
        );
      }
      const jobUpdIdx = finishStmts.length;
      finishStmts.push(
        env.DB.prepare(
          `UPDATE jobs
           SET status = CASE
                 WHEN status = 'cancelled' OR ? = 'cancelled' THEN 'cancelled'
                 WHEN status = 'pruned' OR ? = 'pruned' THEN 'pruned'
                 WHEN ? = 'completed' THEN 'completed'
                 WHEN status = 'paused' OR ? = 'paused' THEN 'paused'
                 WHEN ? = 'preempted' THEN CASE WHEN preempt_count + 1 >= ${MAX_PREEMPTS} THEN 'failed' ELSE 'preempted' END
                 ELSE CASE WHEN retry_count + 1 < max_retries THEN 'preempted' ELSE 'failed' END
               END,
               retry_count = CASE
                 WHEN status IN ('cancelled', 'paused', 'pruned') THEN retry_count
                 WHEN ? = 'failed' THEN retry_count + 1
                 ELSE retry_count
               END,
               preempt_count = CASE
                 WHEN status IN ('cancelled', 'paused', 'pruned') THEN preempt_count
                 WHEN ? = 'preempted' THEN preempt_count + 1
                 ELSE preempt_count
               END,
               last_reported_sec = MAX(COALESCE(last_reported_sec, 0), ?),
               eval_score = COALESCE(?, eval_score),
               running_backend = NULL,
               worker_instance_id = NULL,
               last_error = CASE
                 WHEN status NOT IN ('cancelled', 'paused', 'pruned') AND ? = 'preempted' AND preempt_count + 1 >= ${MAX_PREEMPTS} THEN ?
                 ELSE COALESCE(?, last_error)
               END,
               updated_at = unixepoch()
           WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned')
           RETURNING status, retry_count, preempt_count, last_error`
        ).bind(
          outcome,
          outcome,
          outcome,
          outcome,
          outcome,
          outcome,
          outcome,
          nextReported,
          evalScore,
          outcome,
          maxPreemptErr,
          safeErr,
          jobId,
          workerId
        )
      );
      if (hasValidBackend) {
        finishStmts.push(
          env.DB.prepare(
            `UPDATE backend_quotas
             SET active_sessions = (
               SELECT COUNT(*) FROM jobs WHERE running_backend = ? AND worker_instance_id IS NOT NULL
             ),
             updated_at = unixepoch()
             WHERE backend = ?`
          ).bind(usedBackend, usedBackend)
        );
      }

      const finishBatch = await env.DB.batch(finishStmts);
      const updatedRows = (finishBatch[jobUpdIdx]?.results ?? []) as {
        status: string;
        retry_count: number;
        preempt_count: number;
        last_error: string | null;
      }[];
      if (updatedRows.length === 0) {
        return json({ ok: false, reason: "already_finished_or_reaped" }, 409);
      }
      const updatedJob = updatedRows[0];
      const finalStatus = updatedJob.status;
      const finalErr = updatedJob.last_error ?? safeErr;

      if (finalStatus === "failed" || finalStatus === "cancelled" || finalStatus === "pruned") {
        await cascadeFailedDependencies(env.DB);
      }

      if (finalStatus === "completed") {
        ctx.waitUntil(
          sendGeminiAlert(env, `COMPLETED ${jobId} (${job.stage})`, {
            job_id: jobId,
            backend: usedBackend,
            step: job.current_step,
            best_val_loss: job.best_val_loss,
            eval_score: evalScore ?? job.eval_score,
          })
        );
      } else if (finalStatus === "failed") {
        if (finalErr) {
          let derivedModelFamily = "unknown";
          try {
            const parsedCfg = JSON.parse(job.config_json || "{}");
            if (isPlainObject(parsedCfg) && parsedCfg.model_id != null) {
              derivedModelFamily = sanitizeUntrusted(parsedCfg.model_id, 64) || "unknown";
            }
          } catch {
            derivedModelFamily = "unknown";
          }
          const memOutcome = /\b(out of memory|oom|cuda out of memory)\b/i.test(finalErr)
            ? "oom"
            : /\bnan\b/i.test(finalErr)
            ? "nan_spike"
            : /\b(timeout|timed out|deadline|watchdog)\b/i.test(finalErr)
            ? "timeout"
            : "regression";
          await env.DB.batch([
            env.DB.prepare(
              `INSERT OR IGNORE INTO ace_memory (lesson_id, model_family, backend, outcome, config_signature, lesson_summary)
               VALUES (?, ?, ?, ?, ?, ?)`
            ).bind(
              `${jobId}-${crypto.randomUUID()}`,
              derivedModelFamily,
              usedBackend || "unknown",
              memOutcome,
              sanitizeUntrusted(body.config_signature ?? "default", 120),
              finalErr
            ),
            env.DB.prepare(
              `DELETE FROM ace_memory
               WHERE lesson_id NOT IN (
                 SELECT lesson_id FROM ace_memory ORDER BY created_at DESC LIMIT ${MAX_ACE_MEMORY_ROWS}
               )`
            ),
          ]);
        }
        ctx.waitUntil(
          sendGeminiAlert(env, `FATAL ${jobId} on ${usedBackend}`, {
            job_id: jobId,
            backend: usedBackend,
            retries: updatedJob.retry_count,
            preempts: updatedJob.preempt_count,
            untrusted_error_excerpt: finalErr,
          })
        );
      }

      return json({ status: finalStatus, eval_score: evalScore ?? job.eval_score });
    }

    if (request.method === "POST" && path === "/command") {
      if (typeof body.action !== "string" || !isSafeId(body.job_id)) {
        return json({ error: "Invalid action or job_id" }, 400);
      }
      const action = body.action;
      const jobId = body.job_id;
      if (action === "pause" || action === "cancel" || action === "prune") {
        const st = action === "pause" ? "paused" : action === "cancel" ? "cancelled" : "pruned";
        const allowed =
          action === "pause"
            ? "('queued', 'preempted', 'running')"
            : "('queued', 'preempted', 'running', 'paused')";
        const upd = await env.DB.prepare(
          `UPDATE jobs SET status = ?, updated_at = unixepoch() WHERE job_id = ? AND status IN ${allowed}`
        )
          .bind(st, jobId)
          .run();
        if (upd.meta.changes === 0) {
          const exists = await env.DB.prepare(`SELECT status FROM jobs WHERE job_id = ?`)
            .bind(jobId)
            .first<{ status: string }>();
          if (!exists) return json({ error: "Job not found" }, 404);
          return json({ error: `Cannot ${action} job in status ${exists.status}` }, 409);
        }
        if (st === "cancelled" || st === "pruned") {
          await cascadeFailedDependencies(env.DB);
        }
        return json({ ok: true, job_id: jobId, status: st });
      }
      if (action === "retry") {
        let targetBackend: string | null = null;
        if (body.target_backend !== undefined && body.target_backend !== null) {
          if (typeof body.target_backend !== "string" || !VALID_BACKENDS.has(body.target_backend)) {
            return json({ error: "Invalid target_backend" }, 400);
          }
          targetBackend = body.target_backend;
        }
        let hasFallbackUpdate = false;
        let fallbackBackend: string | null = null;
        if (body.fallback_backend !== undefined) {
          hasFallbackUpdate = true;
          if (body.fallback_backend === null) {
            fallbackBackend = null;
          } else if (typeof body.fallback_backend === "string") {
            const trimmed = body.fallback_backend.trim();
            if (trimmed !== "" && !VALID_BACKENDS.has(trimmed)) {
              return json({ error: "Invalid fallback_backend" }, 400);
            }
            fallbackBackend = trimmed !== "" ? trimmed : null;
          } else {
            return json({ error: "Invalid fallback_backend" }, 400);
          }
        }
        if (body.patch !== undefined) {
          if (!isPlainObject(body.patch) || utf8ByteLength(JSON.stringify(body.patch)) > 4096) {
            return json({ error: "Invalid or oversized patch" }, 400);
          }
        }
        const job = await env.DB.prepare(
          `SELECT status, stage, target_backend, fallback_backend, engine, worker_instance_id, config_json FROM jobs WHERE job_id = ?`
        )
          .bind(jobId)
          .first<{
            status: string;
            stage: string;
            target_backend: string;
            fallback_backend: string | null;
            engine: string | null;
            worker_instance_id: string | null;
            config_json: string;
          }>();
        if (!job) return json({ error: "Job not found" }, 404);
        if (job.status === "completed") {
          return json({ error: "Cannot retry completed job" }, 409);
        }
        if (job.status === "running" || job.worker_instance_id !== null) {
          return json({ error: "Cannot retry job with active worker" }, 409);
        }
        let parsedCfg: Record<string, unknown> = {};
        try {
          const rawCfg = JSON.parse(job.config_json || "{}");
          parsedCfg = isPlainObject(rawCfg) ? rawCfg : {};
        } catch {
          parsedCfg = {};
        }
        const cfg = { ...parsedCfg, ...(body.patch ?? {}) };
        const serializedCfg = JSON.stringify(cfg);
        if (utf8ByteLength(serializedCfg) > MAX_CONFIG_JSON_BYTES) {
          return json({ error: "Merged config_json exceeds 32KB limit" }, 400);
        }
        const effectiveBackend = targetBackend ?? job.target_backend;
        const effectiveFallback = hasFallbackUpdate ? fallbackBackend : job.fallback_backend;
        const patchedEngine = typeof cfg.engine === "string" && isSafeId(cfg.engine.trim()) ? cfg.engine.trim() : null;
        const effectiveEngine = patchedEngine ?? job.engine;
        const engineRuleErr = validateEngineRules(effectiveEngine, job.stage, effectiveBackend, effectiveFallback);
        if (engineRuleErr) {
          return json({ error: engineRuleErr }, 400);
        }
        const upd = await env.DB.prepare(
          `UPDATE jobs
           SET status = 'queued',
               retry_count = 0,
               preempt_count = 0,
               worker_instance_id = NULL,
               running_backend = NULL,
               config_json = ?,
               target_backend = COALESCE(?, target_backend),
               fallback_backend = CASE WHEN ? = 1 THEN ? ELSE fallback_backend END,
               engine = COALESCE(?, engine),
               updated_at = unixepoch()
           WHERE job_id = ? AND status != 'running' AND status != 'completed' AND worker_instance_id IS NULL`
        )
          .bind(serializedCfg, targetBackend, hasFallbackUpdate ? 1 : 0, fallbackBackend, patchedEngine, jobId)
          .run();
        if (upd.meta.changes === 0) {
          return json({ error: "Cannot retry running or completed job" }, 409);
        }
        ctx.waitUntil(recordJobEvent(env.DB, jobId, "job_retried", "admin", { target_backend: effectiveBackend }));
        return json({ ok: true, job_id: jobId, status: "queued" });
      }
      if (action === "resume") {
        const upd = await env.DB.prepare(
          `UPDATE jobs SET status = 'queued', updated_at = unixepoch() WHERE job_id = ? AND status = 'paused'`
        )
          .bind(jobId)
          .run();
        if (upd.meta.changes === 0) {
          return json({ error: "Job is not paused" }, 409);
        }
        ctx.waitUntil(recordJobEvent(env.DB, jobId, "job_resumed", "admin", {}));
        return json({ ok: true, job_id: jobId, status: "queued" });
      }
      return json({ error: "Unknown command action" }, 400);
    }

    if (request.method === "GET" && path === "/jobs/active-ids") {
      const rows = await env.DB.prepare(
        `SELECT job_id FROM jobs
         WHERE status IN ('queued', 'preempted', 'running', 'paused')
         ORDER BY updated_at DESC LIMIT 1001`
      ).all<{ job_id: string }>();
      const allIds = (rows.results ?? []).map((r) => r.job_id);
      const truncated = allIds.length > 1000;
      return json({ ok: true, active_job_ids: allIds.slice(0, 1000), truncated }, 200);
    }

    if (request.method === "GET" && path.startsWith("/jobs/")) {
      let jobId: string;
      try {
        jobId = decodeURIComponent(path.slice(6));
      } catch {
        return json({ error: "Invalid job_id encoding" }, 400);
      }
      if (!isSafeId(jobId)) {
        return json({ error: "Invalid job_id" }, 400);
      }
      const job = await env.DB.prepare(`SELECT * FROM jobs WHERE job_id = ?`).bind(jobId).first();
      if (!job) return json({ error: "Job not found" }, 404);
      return json({ job });
    }

    if (request.method === "GET" && path === "/export") {
      const project = url.searchParams.get("project");
      const studyId = url.searchParams.get("study_id");
      const fmt = url.searchParams.get("format") ?? "json";
      const aggregate = url.searchParams.get("aggregate") === "true";

      const where: string[] = [];
      const binds: unknown[] = [];
      if (!studyId) {
        where.push(
          `j.job_id NOT LIKE 'smoke%'`,
          `(j.config_json IS NULL OR NOT json_valid(j.config_json) OR json_extract(j.config_json, '$.model_id') IS NOT 'smoke-test')`
        );
      }
      if (aggregate) {
        where.push(`j.status = 'completed'`);
      }
      if (project) {
        if (!isSafeId(project)) return json({ error: "Invalid project" }, 400);
        where.push(`j.project = ?`);
        binds.push(project);
      }
      if (studyId) {
        if (!isSafeId(studyId)) return json({ error: "Invalid study_id" }, 400);
        where.push(`j.study_id = ?`);
        binds.push(studyId);
      }
      const whereClause = where.length > 0 ? `WHERE ${where.join(" AND ")}` : "";

      const rowLimit = aggregate ? 2000 : 200;
      const sql = aggregate
        ? `
        SELECT j.job_id, j.study_id, j.project, j.stage, j.status, j.target_backend, j.fallback_backend,
               j.current_step, j.max_steps, j.best_val_loss, j.eval_score,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.model_id') END AS model_id,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.seed') END AS seed,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.lr') END AS lr,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.lora_r') END AS lora_r,
               j.updated_at
        FROM jobs j
        ${whereClause}
        ORDER BY j.updated_at DESC, j.job_id ASC
        LIMIT ${rowLimit + 1}`
        : `
        WITH selected_jobs AS (
          SELECT j.job_id, j.study_id, j.project, j.stage, j.status, j.target_backend, j.fallback_backend,
                 j.current_step, j.max_steps, j.best_val_loss, j.eval_score,
                 j.config_json, j.updated_at
          FROM jobs j
          ${whereClause}
          ORDER BY j.updated_at DESC, j.job_id ASC
          LIMIT ${rowLimit + 1}
        )
        SELECT j.job_id, j.study_id, j.project, j.stage, j.status, j.target_backend, j.fallback_backend,
               j.current_step, j.max_steps, j.best_val_loss, j.eval_score,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.model_id') END AS model_id,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.seed') END AS seed,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.lr') END AS lr,
               CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.lora_r') END AS lora_r,
               MAX(t.vram_mb) AS peak_vram_mb,
               ROUND(AVG(t.tokens_per_sec), 2) AS avg_tps,
               j.updated_at
        FROM selected_jobs j
        LEFT JOIN telemetry t ON t.job_id = j.job_id
        GROUP BY j.job_id
        ORDER BY j.updated_at DESC, j.job_id ASC`;

      const res = await env.DB.prepare(sql).bind(...binds).all<Record<string, unknown>>();
      const fetchedRows = res.results ?? [];
      let truncated = fetchedRows.length > rowLimit;
      const rows = truncated ? fetchedRows.slice(0, rowLimit) : fetchedRows;

      if (aggregate) {
        const groups = new Map<string, { trial_id: string; rows: Record<string, unknown>[] }>();
        for (const r of rows) {
          const baseId = String(r.job_id ?? "").replace(/-s\d+$/, "");
          const key = `${String(r.project ?? "")}\0${String(r.study_id ?? "")}\0${String(r.stage ?? "")}\0${baseId}`;
          const entry = groups.get(key) ?? { trial_id: baseId, rows: [] };
          entry.rows.push(r);
          groups.set(key, entry);
        }
        if (groups.size > 200) truncated = true;
        const meanStd = (vals: number[]) => {
          if (!vals.length) return { mean: null, std: null };
          const m = vals.reduce((a, b) => a + b, 0) / vals.length;
          const denom = vals.length > 1 ? vals.length - 1 : 1;
          const v = vals.reduce((a, b) => a + (b - m) ** 2, 0) / denom;
          return { mean: Number(m.toFixed(4)), std: vals.length > 1 ? Number(Math.sqrt(v).toFixed(4)) : 0 };
        };
        const aggRows = Array.from(groups.values())
          .slice(0, 200)
          .map(({ trial_id, rows: grp }) => {
            const losses = grp.map((x) => x.best_val_loss).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
            const evals = grp.map((x) => x.eval_score).filter((v): v is number => typeof v === "number" && Number.isFinite(v));
            const ls = meanStd(losses);
            const es = meanStd(evals);
            return {
              trial_id,
              study_id: grp[0].study_id,
              project: grp[0].project,
              stage: grp[0].stage,
              n_seeds: grp.length,
              lr: grp[0].lr,
              lora_r: grp[0].lora_r,
              mean_val_loss: ls.mean,
              std_val_loss: ls.std,
              mean_eval_score: es.mean,
              std_eval_score: es.std,
            };
          });
        if (fmt === "tex") {
          const lines = [
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "Trial & Seeds & LR & Val Loss & Eval Score \\\\",
            "\\midrule",
          ];
          for (const a of aggRows) {
            const vl = a.mean_val_loss !== null ? `${a.mean_val_loss} $\\pm$ ${a.std_val_loss}` : "-";
            const ev = a.mean_eval_score !== null ? `${a.mean_eval_score} $\\pm$ ${a.std_eval_score}` : "-";
            lines.push(`${texEsc(a.trial_id)} & ${a.n_seeds} & ${texEsc(a.lr)} & ${vl} & ${ev} \\\\`);
          }
          lines.push("\\bottomrule", "\\end{tabular}");
          return textResponse(lines.join("\n"), "text/plain; charset=utf-8");
        }
        if (fmt === "csv") {
          const header = "trial_id,study_id,project,stage,n_seeds,lr,lora_r,mean_val_loss,std_val_loss,mean_eval_score,std_eval_score";
          const lines = aggRows.map((a) =>
            [a.trial_id, a.study_id, a.project, a.stage, a.n_seeds, a.lr, a.lora_r, a.mean_val_loss, a.std_val_loss, a.mean_eval_score, a.std_eval_score].map(csvCell).join(",")
          );
          return textResponse([header, ...lines].join("\n"), "text/csv; charset=utf-8");
        }
        if (fmt === "md") {
          const mdCell = (v: unknown) => String(v ?? "-").replace(/\\/g, "\\\\").replace(/\|/g, "\\|").replace(/[\r\n]+/g, " ");
          const lines = [
            "| Trial | Stage | Seeds | LR | Mean Val Loss | Mean Eval |",
            "|---|---|---|---|---|---|",
            ...aggRows.map((a) => `| ${mdCell(a.trial_id)} | ${mdCell(a.stage)} | ${a.n_seeds} | ${mdCell(a.lr)} | ${a.mean_val_loss ?? "-"} | ${a.mean_eval_score ?? "-"} |`),
          ];
          return textResponse(lines.join("\n"), "text/markdown; charset=utf-8");
        }
        return json({ count: aggRows.length, truncated, rows: aggRows });
      }

      if (fmt === "tex") {
        const lines = [
          "\\begin{tabular}{lccccc}",
          "\\toprule",
          "Job & Stage & Status & Seed & Val Loss & Eval Score \\\\",
          "\\midrule",
        ];
        for (const r of rows) {
          lines.push(`${texEsc(r.job_id)} & ${texEsc(r.stage)} & ${texEsc(r.status)} & ${texEsc(r.seed)} & ${texEsc(r.best_val_loss)} & ${texEsc(r.eval_score)} \\\\`);
        }
        lines.push("\\bottomrule", "\\end{tabular}");
        return textResponse(lines.join("\n"), "text/plain; charset=utf-8");
      }

      if (fmt === "csv") {
        const cols = [
          "job_id", "study_id", "project", "stage", "status", "target_backend", "fallback_backend",
          "model_id", "seed", "lr", "lora_r", "current_step", "max_steps",
          "best_val_loss", "eval_score", "peak_vram_mb", "avg_tps", "updated_at",
        ];
        const lines = [cols.join(",")];
        for (const r of rows) {
          lines.push(cols.map((c) => csvCell(r[c])).join(","));
        }
        return textResponse(lines.join("\n"), "text/csv; charset=utf-8");
      }

      if (fmt === "md") {
        const mdCell = (v: unknown) => String(v ?? "").replace(/\\/g, "\\\\").replace(/\r?\n/g, " ").replace(/\|/g, "\\|");
        const cols = ["job_id", "study_id", "stage", "status", "target_backend", "seed", "lr", "best_val_loss", "eval_score", "peak_vram_mb"];
        const header = `| ${cols.join(" | ")} |`;
        const sep = `| ${cols.map(() => "---").join(" | ")} |`;
        const bodyLines = rows.map((r) => `| ${cols.map((c) => mdCell(r[c])).join(" | ")} |`);
        return textResponse([header, sep, ...bodyLines].join("\n"), "text/markdown; charset=utf-8");
      }

      return json({ count: rows.length, truncated, rows });
    }

    if (request.method === "POST" && path === "/admin/quotas") {
      const backend = typeof body.backend === "string" ? body.backend.trim() : "";
      if (!backend || !VALID_BACKENDS.has(backend)) {
        return json({ error: "Invalid or unsupported backend" }, 400);
      }
      const updates: string[] = [];
      const binds: unknown[] = [];
      for (const col of ["monthly_limit_cents", "weekly_limit_sec", "monthly_limit_sec"] as const) {
        if (body[col] !== undefined) {
          const val = Number(body[col]);
          if (!Number.isInteger(val) || val < 0 || val > 100_000_000) {
            return json({ error: `Invalid ${col}` }, 400);
          }
          updates.push(`${col} = ?`);
          binds.push(val);
        }
      }
      if (body.reset_usage === true) {
        updates.push("used_cents = 0", "used_sec = 0");
      }
      if (updates.length === 0) {
        return json({ error: "No quota fields provided to update" }, 400);
      }
      binds.push(backend);
      const res = await env.DB
        .prepare(`UPDATE backend_quotas SET ${updates.join(", ")} WHERE backend = ?`)
        .bind(...binds)
        .run();
      ctx.waitUntil(
        recordJobEvent(env.DB, `quota:${backend}`, "quota_updated", "admin", {
          updates: updates.length,
          reset_usage: Boolean(body.reset_usage),
        })
      );
      return json({ ok: true, backend, changes: res.meta?.changes ?? 0 }, 200);
    }

    if (request.method === "GET" && path === "/events") {
      const jobId = (url.searchParams.get("job_id") || "").trim();
      if (jobId && !isSafeId(jobId) && !/^quota:[a-z0-9_]{1,40}$/.test(jobId)) {
        return json({ error: "Invalid job_id" }, 400);
      }
      const rawLimit = Number(url.searchParams.get("limit") || "50");
      const limit = Number.isFinite(rawLimit) ? Math.min(100, Math.max(1, Math.trunc(rawLimit))) : 50;
      const cursor = (url.searchParams.get("cursor") || "").trim();
      let cursorTs: number | null = null;
      let cursorId: number | null = null;
      if (cursor && cursor.includes("|")) {
        const [tsStr, idStr] = cursor.split("|", 2);
        const tsNum = Number(tsStr);
        const idNum = Number(idStr);
        if (Number.isInteger(tsNum) && Number.isInteger(idNum)) {
          cursorTs = tsNum;
          cursorId = idNum;
        }
      }

      let stmt: D1PreparedStatement;
      if (jobId && cursorTs !== null && cursorId !== null) {
        stmt = env.DB
          .prepare(
            `SELECT event_id, job_id, event_type, actor, details_json, created_at
             FROM job_events
             WHERE job_id = ? AND (created_at < ? OR (created_at = ? AND event_id < ?))
             ORDER BY created_at DESC, event_id DESC LIMIT ?`
          )
          .bind(jobId, cursorTs, cursorTs, cursorId, limit + 1);
      } else if (jobId) {
        stmt = env.DB
          .prepare(
            `SELECT event_id, job_id, event_type, actor, details_json, created_at
             FROM job_events WHERE job_id = ?
             ORDER BY created_at DESC, event_id DESC LIMIT ?`
          )
          .bind(jobId, limit + 1);
      } else if (cursorTs !== null && cursorId !== null) {
        stmt = env.DB
          .prepare(
            `SELECT event_id, job_id, event_type, actor, details_json, created_at
             FROM job_events
             WHERE (created_at < ? OR (created_at = ? AND event_id < ?))
             ORDER BY created_at DESC, event_id DESC LIMIT ?`
          )
          .bind(cursorTs, cursorTs, cursorId, limit + 1);
      } else {
        stmt = env.DB
          .prepare(
            `SELECT event_id, job_id, event_type, actor, details_json, created_at
             FROM job_events
             ORDER BY created_at DESC, event_id DESC LIMIT ?`
          )
          .bind(limit + 1);
      }
      const rows = await stmt.all<{ event_id: number; created_at: number }>();
      const allEvents = rows.results ?? [];
      const hasMore = allEvents.length > limit;
      const events = hasMore ? allEvents.slice(0, limit) : allEvents;
      const last = events[events.length - 1];
      const nextCursor = hasMore && last ? `${last.created_at}|${last.event_id}` : null;
      const payload = JSON.stringify({ ok: true, events, next_cursor: nextCursor });
      const etag = await computeWeakEtag(payload);
      if (request.headers.get("If-None-Match") === etag) {
        return new Response(null, { status: 304, headers: { ...SECURITY_HEADERS, ETag: etag, "Cache-Control": "private, max-age=5" } });
      }
      return new Response(payload, {
        status: 200,
        headers: { "Content-Type": "application/json; charset=utf-8", ...SECURITY_HEADERS, ETag: etag, "Cache-Control": "private, max-age=5" },
      });
    }

    if (request.method === "GET" && path === "/status") {
      // Batch all 7 read-only queries into a single D1 batch() round-trip (no write on GET /status)
      const [runnableRes, runnableCountRes, recentRes, blockedRes, quotasRes, lessonsRes, statusCountsRes] =
        await env.DB.batch([
          env.DB.prepare(
            `SELECT j.job_id, j.parent_job_id, j.study_id, j.project, j.stage, j.status, j.priority,
                    j.target_backend, j.fallback_backend, j.running_backend, j.current_step, j.max_steps,
                    j.best_val_loss, j.eval_score, p.eval_score AS parent_eval_score,
                    CASE WHEN json_valid(j.config_json) THEN json_object(
                      'engine', COALESCE(NULLIF(j.engine, ''), CASE WHEN json_valid(j.config_json) THEN json_extract(j.config_json, '$.engine') END, 'qlora'),
                      'model_id', json_extract(j.config_json, '$.model_id'),
                      'input_jsonl', json_extract(j.config_json, '$.input_jsonl'),
                      'dataset_path', json_extract(j.config_json, '$.dataset_path'),
                      'min_eval_score', json_extract(j.config_json, '$.min_eval_score')
                    ) ELSE '{}' END AS config_json,
                    j.retry_count, j.preempt_count, j.last_heartbeat_at
             FROM jobs j
             LEFT JOIN jobs p ON j.parent_job_id = p.job_id
             WHERE j.status IN ('queued', 'preempted', 'running')
               AND (j.parent_job_id IS NULL OR p.status = 'completed')
               AND NOT EXISTS (
                 SELECT 1 FROM job_dependencies d
                 JOIN jobs dp ON d.parent_job_id = dp.job_id
                 WHERE d.job_id = j.job_id AND dp.status != 'completed'
               )
             ORDER BY j.priority DESC, j.created_at ASC
             LIMIT 100`
          ),
          env.DB.prepare(
            `SELECT COUNT(*) AS total
             FROM jobs j
             LEFT JOIN jobs p ON j.parent_job_id = p.job_id
             WHERE j.status IN ('queued', 'preempted', 'running')
               AND (j.parent_job_id IS NULL OR p.status = 'completed')
               AND NOT EXISTS (
                 SELECT 1 FROM job_dependencies d
                 JOIN jobs dp ON d.parent_job_id = dp.job_id
                 WHERE d.job_id = j.job_id AND dp.status != 'completed'
               )`
          ),
          env.DB.prepare(
            `SELECT job_id, study_id, project, stage, status, target_backend, fallback_backend,
                    running_backend, current_step, max_steps, best_val_loss, eval_score,
                    retry_count, preempt_count, created_at,
                    CASE WHEN json_valid(config_json) THEN json_object(
                      'engine', COALESCE(NULLIF(engine, ''), CASE WHEN json_valid(config_json) THEN json_extract(config_json, '$.engine') END, 'qlora'),
                      'model_id', json_extract(config_json, '$.model_id')
                    ) ELSE '{}' END AS config_json,
                    updated_at
             FROM jobs ORDER BY updated_at DESC LIMIT 50`
          ),
          env.DB.prepare(
            `SELECT j.job_id, j.parent_job_id, j.status
             FROM jobs j
             WHERE j.status IN ('queued', 'preempted', 'paused')
               AND (
                 EXISTS (SELECT 1 FROM jobs p WHERE p.job_id = j.parent_job_id AND p.status IN ('failed', 'cancelled', 'pruned'))
                 OR EXISTS (SELECT 1 FROM job_dependencies d JOIN jobs dp ON d.parent_job_id = dp.job_id WHERE d.job_id = j.job_id AND dp.status IN ('failed', 'cancelled', 'pruned'))
               )
             LIMIT 50`
          ),
          env.DB.prepare(`SELECT * FROM backend_quotas`),
          env.DB.prepare(`SELECT * FROM ace_memory ORDER BY created_at DESC LIMIT 10`),
          env.DB.prepare(`SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status`),
        ]);
      const countRow = (runnableCountRes.results?.[0] as { total?: number } | undefined);
      const truncated = Number(countRow?.total ?? 0) > 100;
      const counts: Record<string, number> = {
        queued: 0,
        running: 0,
        completed: 0,
        failed: 0,
        paused: 0,
        cancelled: 0,
        preempted: 0,
        pruned: 0,
      };
      for (const row of (statusCountsRes.results ?? []) as Array<{ status?: string; cnt?: number }>) {
        if (row.status) counts[row.status] = Number(row.cnt ?? 0);
      }
      const payload = JSON.stringify({
        runnable: runnableRes.results,
        truncated,
        counts,
        recent_jobs: recentRes.results,
        blocked_jobs: blockedRes.results,
        quotas: quotasRes.results,
        ace_memory: lessonsRes.results,
      });
      const etag = await computeWeakEtag(payload);
      if (request.headers.get("If-None-Match") === etag) {
        return new Response(null, { status: 304, headers: { ...SECURITY_HEADERS, ETag: etag, "Cache-Control": "private, max-age=3" } });
      }
      return new Response(payload, {
        status: 200,
        headers: { "Content-Type": "application/json; charset=utf-8", ...SECURITY_HEADERS, ETag: etag, "Cache-Control": "private, max-age=3" },
      });
    }

    return json({ error: "Not found" }, 404);
  },

  async scheduled(_event: ScheduledEvent, env: Env, _ctx: ExecutionContext): Promise<void> {
    const logErr = (label: string, err: unknown) => {
      console.error(label, redactSecrets(err instanceof Error ? `${err.name}: ${err.message}` : String(err ?? "unknown")));
    };

    try {
      await refreshExpiredQuotas(env.DB);
    } catch (err) {
      logErr("scheduled refreshExpiredQuotas failed:", err);
    }

    let zombieResults: { job_id: string; status: string }[] = [];
    try {
      const preReap = await env.DB.prepare(
        `SELECT job_id, running_backend,
                MAX(60, unixepoch() - COALESCE(last_heartbeat_at, started_at, updated_at)) AS est_sec
         FROM jobs
         WHERE status = 'running'
           AND ((last_heartbeat_at IS NOT NULL AND last_heartbeat_at < unixepoch() - 300)
                OR (last_heartbeat_at IS NULL AND updated_at < unixepoch() - 300))`
      ).all<{ job_id: string; running_backend: string | null; est_sec: number }>();
      const preMap = new Map<string, { backend: string | null; estSec: number }>();
      for (const row of preReap.results ?? []) {
        preMap.set(row.job_id, {
          backend: row.running_backend,
          estSec: Math.min(3600, Math.max(60, Number(row.est_sec ?? 60))),
        });
      }

      const reapIds = Array.from(preMap.keys());
      if (reapIds.length > 0) {
        const batchStmts: D1PreparedStatement[] = [];
        for (const [jid, info] of preMap.entries()) {
          batchStmts.push(
            env.DB.prepare(
              `UPDATE jobs
               SET status = CASE WHEN retry_count + 1 < max_retries THEN 'preempted' ELSE 'failed' END,
                   retry_count = retry_count + 1,
                   running_backend = NULL,
                   worker_instance_id = NULL,
                   last_error = 'heartbeat_timeout_reaped',
                   updated_at = unixepoch()
               WHERE job_id = ? AND status = 'running'
                 AND ((last_heartbeat_at IS NOT NULL AND last_heartbeat_at < unixepoch() - 300)
                      OR (last_heartbeat_at IS NULL AND updated_at < unixepoch() - 300))
               RETURNING job_id, status`
            ).bind(jid)
          );
          if (info.backend && VALID_BACKENDS.has(info.backend)) {
            const estCents = estimateBackendCents(info.backend, info.estSec);
            batchStmts.push(
              env.DB.prepare(
                `UPDATE backend_quotas
                 SET used_sec = used_sec + ?, used_cents = used_cents + ?, updated_at = unixepoch()
                 WHERE backend = ? AND changes() > 0`
              ).bind(info.estSec, estCents, info.backend)
            );
          }
        }
        const batchRes = await env.DB.batch(batchStmts);
        for (const r of batchRes) {
          for (const row of (r.results ?? []) as { job_id?: string; status?: string }[]) {
            if (row && typeof row.job_id === "string" && typeof row.status === "string") {
              zombieResults.push({ job_id: row.job_id, status: row.status });
            }
          }
        }
      }
    } catch (err) {
      logErr("scheduled zombie reap failed:", err);
    }

    if (zombieResults.some((z) => z.status === "failed")) {
      try {
        await cascadeFailedDependencies(env.DB);
      } catch (err) {
        logErr("scheduled DAG cascade failed:", err);
      }
    }

    try {
      await env.DB.prepare(
        `UPDATE jobs
         SET running_backend = NULL,
             worker_instance_id = NULL,
             updated_at = unixepoch()
         WHERE status IN ('paused', 'pruned', 'cancelled')
           AND worker_instance_id IS NOT NULL
           AND MAX(COALESCE(last_heartbeat_at, 0), COALESCE(updated_at, 0)) < unixepoch() - 300`
      ).run();
    } catch (err) {
      logErr("scheduled stale worker cleanup failed:", err);
    }

    try {
      await env.DB.prepare(
        `UPDATE backend_quotas
         SET active_sessions = (
           SELECT COUNT(*) FROM jobs WHERE jobs.running_backend = backend_quotas.backend AND jobs.worker_instance_id IS NOT NULL
         ),
         updated_at = unixepoch()
         WHERE active_sessions != (
           SELECT COUNT(*) FROM jobs WHERE jobs.running_backend = backend_quotas.backend AND jobs.worker_instance_id IS NOT NULL
         )`
      ).run();
    } catch (err) {
      logErr("scheduled active_sessions reconciliation failed:", err);
    }

    try {
      await env.DB.prepare(
        `DELETE FROM telemetry WHERE id IN (SELECT id FROM telemetry WHERE ts < unixepoch() - 604800 LIMIT 5000)`
      ).run();
    } catch (err) {
      logErr("scheduled telemetry prune failed:", err);
    }

    try {
      const r2Bucket = env.BUCKET ?? env.R2;
      if (r2Bucket) {
        const stuckRows = await env.DB.prepare(
          `SELECT ckpt_id, job_id, storage_uri FROM checkpoints
           WHERE tier = 'deleting' AND COALESCE(deleting_at, 0) < unixepoch() - 600
           LIMIT 50`
        ).all<{ ckpt_id: string; job_id: string; storage_uri: string }>();
        for (const row of stuckRows.results ?? []) {
          const key = extractSafeR2Key(row.storage_uri, row.job_id);
          if (!key) {
            await env.DB.prepare(
              `UPDATE checkpoints SET tier = 'deleted', deleting_at = NULL WHERE ckpt_id = ? AND tier = 'deleting'`
            )
              .bind(row.ckpt_id)
              .run();
            continue;
          }
          try {
            const headObj = await r2Bucket.head(key);
            const nextTier = headObj !== null ? "r2" : "deleted";
            await env.DB.prepare(
              `UPDATE checkpoints SET tier = ?, deleting_at = NULL WHERE ckpt_id = ? AND tier = 'deleting'`
            )
              .bind(nextTier, row.ckpt_id)
              .run();
          } catch (headErr) {
            logErr(`scheduled stuck R2 head(${row.ckpt_id}) failed:`, headErr);
          }
        }
      } else {
        await env.DB.prepare(
          `UPDATE checkpoints SET tier = 'r2', deleting_at = NULL WHERE tier = 'deleting' AND COALESCE(deleting_at, 0) < unixepoch() - 600`
        ).run();
      }
    } catch (err) {
      logErr("scheduled stuck R2 GC sweep failed:", err);
    }

    try {
      await env.DB.batch([
        env.DB.prepare(
          `DELETE FROM job_events WHERE event_id IN (
             SELECT event_id FROM job_events WHERE created_at < unixepoch() - 2592000
             ORDER BY created_at ASC LIMIT 1000
           )`
        ),
        env.DB.prepare(`DELETE FROM alert_dedup WHERE last_sent_at < unixepoch() - 604800`),
      ]);
    } catch (err) {
      logErr("scheduled job_events/alert_dedup TTL prune skipped:", err);
    }

    const fatalZombies = zombieResults.filter((z) => z.status === "failed");
    if (fatalZombies.length > 0) {
      if (!env.ALERT_WEBHOOK_URL || !env.ALERT_WEBHOOK_SECRET) {
        console.warn(
          `scheduled zombie alerts skipped (${fatalZombies.length} fatal): ALERT_WEBHOOK_URL or ALERT_WEBHOOK_SECRET missing`
        );
      } else {
        try {
          const title =
            fatalZombies.length === 1
              ? `ZOMBIE FATAL ${fatalZombies[0].job_id}`
              : `ZOMBIE FATAL (${fatalZombies.length} jobs)`;
          await sendGeminiAlert(env, title, {
            ...(fatalZombies.length === 1 ? { job_id: fatalZombies[0].job_id } : {}),
            count: fatalZombies.length,
            job_ids: fatalZombies.slice(0, 20).map((z) => z.job_id),
            truncated: fatalZombies.length > 20,
          });
        } catch (err) {
          logErr("scheduled zombie alert failed:", err);
        }
      }
    }
  },
};
