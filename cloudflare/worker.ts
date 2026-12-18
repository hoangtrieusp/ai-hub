// SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
// SPDX-License-Identifier: Apache-2.0

export interface Env {
  DB: D1Database;
  BUCKET?: R2Bucket;
  HUB_ADMIN_TOKEN: string;
  HUB_WORKER_TOKEN: string;
  ALERT_WEBHOOK_URL?: string;
  ALERT_WEBHOOK_SECRET?: string;
}

const SAFE_ID_RE = /^[a-zA-Z0-9._-]{1,64}$/;
const VALID_CKPT_TYPES = new Set(["lora_only", "full_state", "dataset", "merged", "gguf", "control_vector", "eval"]);

function isSafeId(val: string): boolean {
  return SAFE_ID_RE.test(val) && val !== "." && !val.includes("..");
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
  return String(v ?? "-").replace(/[\\{}^~_%&#$]/g, (c) => map[c] ?? c);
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
  return raw
    .replace(/\x1b\[[0-9;]*m/g, "")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/[<>]/g, "")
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

function safeInt(val: unknown, fallback: number, min: number, max: number): number {
  if (val === null || val === undefined || typeof val === "boolean" || Array.isArray(val) || (typeof val === "string" && val.trim() === "")) {
    return fallback;
  }
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, Math.floor(n)));
}

const VALID_OUTCOMES = new Set(["completed", "cancelled", "paused", "pruned", "preempted", "failed"]);

async function sendGeminiAlert(
  env: Env,
  eventTitle: string,
  details: Record<string, unknown>
): Promise<void> {
  if (!env.ALERT_WEBHOOK_URL || !env.ALERT_WEBHOOK_SECRET) {
    console.warn("sendGeminiAlert skipped: ALERT_WEBHOOK_URL or ALERT_WEBHOOK_SECRET missing");
    return;
  }
  if (!env.ALERT_WEBHOOK_URL.startsWith("https://")) {
    console.error("sendGeminiAlert rejected: ALERT_WEBHOOK_URL must use https://");
    return;
  }
  try {
    const resp = await fetch(env.ALERT_WEBHOOK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        secret: env.ALERT_WEBHOOK_SECRET,
        subject: `[AI-HUB] ${sanitizeUntrusted(eventTitle, 80)}`,
        timestamp: new Date().toISOString(),
        data: details,
      }),
      signal: AbortSignal.timeout(10000),
    });
    const bodyText = await resp.text().catch(() => "");
    if (!resp.ok || /Forbidden|Busy|Rate Limited|Email Error|Quota Reserved|Bad Request|Payload Too Large/i.test(bodyText)) {
      console.error(
        `sendGeminiAlert delivery failure: status=${resp.status} body=${sanitizeUntrusted(bodyText.slice(0, 200), 200)}`
      );
    }
  } catch (err) {
    console.error(
      "sendGeminiAlert error:",
      err instanceof Error ? `${err.name}: ${err.message}` : "unknown"
    );
  }
}

async function refreshExpiredQuotas(db: D1Database): Promise<void> {
  await db
    .prepare(
      `UPDATE backend_quotas
       SET used_sec = 0,
           used_cents = 0,
           reset_at = reset_at + ((unixepoch() - reset_at) / reset_period_sec + 1) * reset_period_sec,
           updated_at = unixepoch()
       WHERE reset_period_sec > 0 AND reset_at > 0 AND unixepoch() >= reset_at`
    )
    .run();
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

function csvCell(val: unknown): string {
  let s = String(val ?? "");
  const isPlainNumber = /^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$/.test(s);
  if (!isPlainNumber && /^[=+\-@\t\r]/.test(s)) {
    s = "'" + s;
  }
  if (/[,"\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    try {
      return await this.handleFetch(request, env);
    } catch (err) {
      console.error("Unhandled worker error:", err instanceof Error ? err.name : "unknown");
      return json({ error: "Internal server error" }, 500);
    }
  },

  async handleFetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;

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
      const jobId = String(body.job_id ?? "");
      const project = String(body.project ?? "");
      const stage = String(body.stage ?? "train");
      const targetBackend = String(body.target_backend ?? "");
      const rawFallback = body.fallback_backend != null ? String(body.fallback_backend).trim() : "";
      const fallbackBackend = rawFallback !== "" ? rawFallback : null;

      if (!isSafeId(jobId) || !isSafeId(project)) {
        return json({ error: "Invalid job_id or project" }, 400);
      }
      if (body.study_id != null && (typeof body.study_id !== "string" || !isSafeId(body.study_id))) {
        return json({ error: "Invalid study_id" }, 400);
      }
      if (body.parent_job_id != null && (typeof body.parent_job_id !== "string" || !isSafeId(body.parent_job_id))) {
        return json({ error: "Invalid parent_job_id" }, 400);
      }
      if (body.parent_job_id === jobId) {
        return json({ error: "Self-dependency not allowed" }, 400);
      }
      if (body.parent_job_ids != null) {
        if (
          !Array.isArray(body.parent_job_ids) ||
          body.parent_job_ids.length > 50 ||
          !body.parent_job_ids.every((id: unknown) => typeof id === "string" && isSafeId(id) && id !== jobId)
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

      if (body.study_id) {
        const existingStudy = await env.DB.prepare(`SELECT project FROM studies WHERE study_id = ?`)
          .bind(body.study_id)
          .first<{ project: string }>();
        if (existingStudy && existingStudy.project !== project) {
          return json({ error: "study_id belongs to another project" }, 409);
        }
      }

      if (body.config !== undefined && !isPlainObject(body.config)) {
        return json({ error: "config must be a JSON object" }, 400);
      }
      const config = (body.config ?? {}) as Record<string, unknown>;
      const modelFamily = sanitizeUntrusted(config.model_id ?? "unknown", 64);

      const lessons = await env.DB.prepare(
        `SELECT outcome, lesson_summary FROM ace_memory
         WHERE model_family = ? AND backend = ?
         ORDER BY helpful_score DESC LIMIT 5`
      )
        .bind(modelFamily, targetBackend)
        .all();

      const stmts: D1PreparedStatement[] = [];
      let reservedTrialStudyId: string | null = null;
      if (body.study_id) {
        const studyId = String(body.study_id);
        if (!isSafeId(studyId)) {
          return json({ error: "Invalid study_id" }, 400);
        }
        await env.DB.prepare(
          `INSERT OR IGNORE INTO studies (study_id, project, base_config_json) VALUES (?, ?, '{}')`
        )
          .bind(studyId, project)
          .run();
        const verifiedStudy = await env.DB.prepare(`SELECT project FROM studies WHERE study_id = ?`)
          .bind(studyId)
          .first<{ project: string }>();
        if (verifiedStudy && verifiedStudy.project !== project) {
          return json({ error: "study_id belongs to another project" }, 409);
        }
        if (stage === "proxy_search") {
          const reserveRes = await env.DB.prepare(
            `UPDATE studies SET trials_spawned = trials_spawned + 1 WHERE study_id = ? AND project = ? AND trials_spawned < max_trials`
          )
            .bind(studyId, project)
            .run();
          if (Number(reserveRes.meta?.changes ?? 0) !== 1) {
            return json({ error: "study_max_trials_reached" }, 409);
          }
          reservedTrialStudyId = studyId;
        }
        if (body.promote_study === true || (stage === "train" && jobId.endsWith("-promoted"))) {
          stmts.push(
            env.DB.prepare(
              `UPDATE studies SET status = 'promoted', promoted_job_id = ? WHERE study_id = ?`
            ).bind(jobId, body.study_id)
          );
        }
      }
      stmts.push(
        env.DB.prepare(
          `INSERT INTO jobs (job_id, parent_job_id, study_id, project, stage, status, priority, target_backend, fallback_backend, config_json, max_steps)
           VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)`
        ).bind(
          jobId,
          body.parent_job_id ?? null,
          body.study_id ?? null,
          project,
          stage,
          safeInt(body.priority, 50, -1000, 1000),
          targetBackend,
          fallbackBackend,
          JSON.stringify(config),
          safeInt(body.max_steps, 1, 1, 10000000)
        )
      );

      if (Array.isArray(body.parent_job_ids)) {
        for (const pid of body.parent_job_ids) {
          stmts.push(
            env.DB.prepare(
              `INSERT OR IGNORE INTO job_dependencies (job_id, parent_job_id) VALUES (?, ?)`
            ).bind(jobId, String(pid))
          );
        }
      }
      try {
        await env.DB.batch(stmts);
      } catch (err: unknown) {
        if (reservedTrialStudyId) {
          try {
            await env.DB.prepare(
              `UPDATE studies SET trials_spawned = MAX(0, trials_spawned - 1) WHERE study_id = ?`
            )
              .bind(reservedTrialStudyId)
              .run();
          } catch (rollbackErr) {
            console.error("Failed to roll back trials_spawned:", rollbackErr instanceof Error ? rollbackErr.name : "unknown");
          }
        }
        const msg = String(err ?? "");
        if (/UNIQUE|PRIMARY KEY/i.test(msg)) {
          return json({ error: "job_id_already_exists" }, 409);
        }
        if (/FOREIGN KEY|CHECK constraint/i.test(msg)) {
          return json({ error: "constraint_violation" }, 400);
        }
        throw err;
      }
      return json({ status: "queued", job_id: jobId, ace_warnings: lessons.results });
    }

    if (request.method === "POST" && path === "/jobs/claim") {
      const backend = String(body.backend ?? "");
      const workerId = sanitizeUntrusted(body.worker_instance_id ?? "", 64);
      const requestedJobId = body.job_id != null && String(body.job_id).trim() !== "" ? String(body.job_id).trim() : null;
      if (!VALID_BACKENDS.has(backend) || !workerId) {
        return json({ error: "Invalid backend or worker_instance_id" }, 400);
      }
      if (requestedJobId !== null && !isSafeId(requestedJobId)) {
        return json({ error: "Invalid job_id" }, 400);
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
      }

      if (
        quota.active_sessions >= quota.max_concurrent ||
        (quota.weekly_limit_sec != null && quota.used_sec >= quota.weekly_limit_sec - 600) ||
        (quota.monthly_limit_sec != null && quota.used_sec >= quota.monthly_limit_sec - 300)
      ) {
        return json({ job: null, reason: "concurrency_or_time_quota" });
      }

      const claimed = await env.DB.prepare(
        `UPDATE jobs
         SET status = 'running',
             running_backend = ?,
             worker_instance_id = ?,
             last_heartbeat_at = unixepoch(),
             updated_at = unixepoch()
         WHERE job_id = (
           SELECT j.job_id FROM jobs j
           LEFT JOIN jobs p ON j.parent_job_id = p.job_id
           WHERE j.status IN ('queued', 'preempted')
             AND (? IS NULL OR j.job_id = ?)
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
               AND (SELECT COUNT(*) FROM jobs r WHERE r.running_backend = q.backend AND r.worker_instance_id IS NOT NULL) < q.max_concurrent
               AND (q.weekly_limit_sec IS NULL OR q.used_sec < q.weekly_limit_sec - 600)
               AND (q.monthly_limit_sec IS NULL OR q.used_sec < q.monthly_limit_sec - 300)
               AND (q.monthly_limit_cents IS NULL OR COALESCE((SELECT SUM(p.used_cents) FROM backend_quotas p WHERE (q.budget_pool IS NOT NULL AND p.budget_pool = q.budget_pool) OR (q.budget_pool IS NULL AND p.backend = q.backend)), 0) < q.monthly_limit_cents)
           )
         RETURNING *`
      )
        .bind(backend, workerId, requestedJobId, requestedJobId, backend, backend, backend)
        .first<Record<string, unknown>>();

      if (!claimed) {
        return json({ job: null, reason: "queue_empty" });
      }

      await env.DB.prepare(
        `UPDATE backend_quotas
         SET active_sessions = (
           SELECT COUNT(*) FROM jobs WHERE running_backend = ? AND worker_instance_id IS NOT NULL
         ),
         updated_at = unixepoch()
         WHERE backend = ?`
      )
        .bind(backend, backend)
        .run();

      const latestCkpt = await env.DB.prepare(
        `SELECT * FROM checkpoints WHERE job_id = ? AND ckpt_type = 'full_state' AND tier NOT IN ('deleting', 'deleted') ORDER BY step DESC, created_at DESC, ckpt_id DESC LIMIT 1`
      )
        .bind(claimed.job_id)
        .first<Record<string, unknown>>();

      return json({ job: claimed, latest_checkpoint: latestCkpt ?? null });
    }

    if (request.method === "POST" && path === "/jobs/heartbeat") {
      const jobId = String(body.job_id ?? "");
      const workerId = String(body.worker_instance_id ?? "");
      const step = safeInt(body.step, 0, 0, 10000000);
      const elapsed = safeInt(body.elapsed_sec, 0, 0, 3600);
      const costCents = safeInt(body.cost_cents, 0, 0, 500);

      await refreshExpiredQuotas(env.DB);

      const jobRow = await env.DB.prepare(
        `SELECT status, worker_instance_id, running_backend FROM jobs WHERE job_id = ?`
      )
        .bind(jobId)
        .first<{ status: string; worker_instance_id: string | null; running_backend: string | null }>();

      if (!jobRow || jobRow.worker_instance_id !== workerId) {
        return json({ ok: false, action: "abort", reason: "stale_or_reaped_worker" }, 409);
      }

      if (jobRow.status === "paused" || jobRow.status === "cancelled" || jobRow.status === "pruned") {
        return json({ ok: true, action: jobRow.status });
      }
      if (jobRow.status !== "running") {
        return json({ ok: false, action: "abort", reason: "job_not_running" }, 409);
      }

      const usedBackend = jobRow.running_backend ?? "";
      if (!VALID_BACKENDS.has(usedBackend)) {
        return json({ ok: false, error: "Missing running_backend" }, 400);
      }

      const stmts: D1PreparedStatement[] = [
        env.DB.prepare(
          `UPDATE jobs SET current_step = MAX(current_step, ?), last_heartbeat_at = unixepoch(), updated_at = unixepoch()
           WHERE job_id = ? AND worker_instance_id = ? AND status = 'running'`
        ).bind(step, jobId, workerId),
        env.DB.prepare(
          `UPDATE backend_quotas SET used_sec = used_sec + ?, used_cents = used_cents + ?, updated_at = unixepoch()
           WHERE backend = ? AND EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status = 'running')`
        ).bind(elapsed, costCents, usedBackend, jobId, workerId),
      ];

      const tLoss = safeFiniteReal(body.loss);
      const tGrad = safeFiniteReal(body.grad_norm);
      const tLr = safeFiniteReal(body.lr);
      const tVram = body.vram_mb != null ? safeInt(body.vram_mb, -1, 0, 1048576) : null;
      const tVramClean = tVram !== null && tVram >= 0 ? tVram : null;
      const tTps = safeFiniteReal(body.tokens_per_sec);
      if (tLoss !== null || tGrad !== null || tLr !== null || tVramClean !== null || tTps !== null) {
        stmts.push(
          env.DB.prepare(
            `INSERT INTO telemetry (job_id, step, loss, grad_norm, lr, vram_mb, tokens_per_sec)
             SELECT ?, ?, ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status = 'running')`
          ).bind(jobId, step, tLoss, tGrad, tLr, tVramClean, tTps, jobId, workerId)
        );
      }
      await env.DB.batch(stmts);

      const quota = await env.DB.prepare(
        `SELECT budget_pool, monthly_limit_cents FROM backend_quotas WHERE backend = ?`
      )
        .bind(usedBackend)
        .first<{ budget_pool: string | null; monthly_limit_cents: number | null }>();
      if (quota?.monthly_limit_cents != null) {
        const poolUsed = await getPoolUsedCents(env.DB, quota.budget_pool, usedBackend);
        if (poolUsed >= quota.monthly_limit_cents) {
          return json({ ok: true, action: "preempt", reason: "monthly_budget_cap" });
        }
      }

      return json({ ok: true, action: "continue" });
    }

    if (request.method === "POST" && path === "/checkpoints") {
      const sha = String(body.sha256 ?? "").toLowerCase();
      const uri = String(body.storage_uri ?? "");
      const step = safeInt(body.step, -1, 0, 100000000);
      const workerId = String(body.worker_instance_id ?? "");
      const ckptId = String(body.ckpt_id ?? "");
      const ckptType = String(body.ckpt_type ?? "full_state");
      const jobId = String(body.job_id ?? "");
      if (step < 0 || !isSafeId(jobId) || !isSafeId(ckptId) || !VALID_CKPT_TYPES.has(ckptType)) {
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
      if (body.dataset_len != null) {
        datasetLen = safeInt(body.dataset_len, -1, 0, 1000000000000);
        if (datasetLen < 0) return json({ error: "Invalid dataset_len" }, 400);
      }
      let datasetSha: string | null = null;
      if (body.dataset_sha256 != null && String(body.dataset_sha256).trim() !== "") {
        const ds = String(body.dataset_sha256).trim();
        if (!SHA256_RE.test(ds)) return json({ error: "Invalid dataset_sha256" }, 400);
        datasetSha = ds;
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

      const insertRes = await env.DB.prepare(
        `INSERT OR IGNORE INTO checkpoints
           (ckpt_id, job_id, step, ckpt_type, tier, storage_uri, sha256, size_bytes, data_cursor_seed, data_cursor_idx, dataset_len, dataset_sha256, val_loss, grad_norm, is_best, metrics_json, backend_used)
         SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?
         WHERE EXISTS (SELECT 1 FROM jobs WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned'))`
      )
        .bind(
          ckptId,
          jobId,
          step,
          ckptType,
          tier,
          uri,
          sha,
          safeInt(body.size_bytes, 0, 0, 1099511627776),
          safeInt(body.data_cursor_seed, 42, 0, 2147483647),
          safeInt(body.data_cursor_idx, 0, 0, 2147483647),
          datasetLen,
          datasetSha,
          valLoss,
          gradNorm,
          body.metrics_json ? JSON.stringify(body.metrics_json) : null,
          jobRow.running_backend ?? String(body.backend_used ?? "unknown"),
          jobId,
          workerId
        )
        .run();
      const insertedRows = Number(insertRes.meta?.changes ?? 0);
      if (insertedRows === 0) {
        const existing = await env.DB.prepare(
          `SELECT sha256, is_best FROM checkpoints WHERE job_id = ? AND ckpt_id = ?`
        )
          .bind(jobId, ckptId)
          .first<{ sha256: string; is_best: number }>();
        if (existing && existing.sha256.toLowerCase() === sha) {
          return json({ committed: true, idempotent: true, ckpt_id: ckptId, is_best: existing.is_best === 1 });
        }
        return json({ committed: false, error: "checkpoint_conflict_or_stale_worker" }, 409);
      }

      await env.DB.batch([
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
                 (SELECT MIN(c.val_loss) FROM checkpoints c WHERE c.job_id = ? AND c.ckpt_type = ? AND c.tier NOT IN ('deleting', 'deleted') AND c.val_loss IS NOT NULL)
               ),
               updated_at = unixepoch()
           WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled', 'pruned')`
        ).bind(step, jobId, jobId, ckptType, jobId, workerId),
      ]);

      const bestRow = await env.DB.prepare(
        `SELECT is_best FROM checkpoints WHERE job_id = ? AND step = ? AND ckpt_type = ?`
      ).bind(jobId, step, ckptType).first<{ is_best: number }>();
      const isBest = bestRow?.is_best === 1 ? 1 : 0;

      if (env.BUCKET && tier === "r2") {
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
               SET tier = 'deleting'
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
              await env.BUCKET.delete(key);
            } catch (delErr) {
              await env.DB.prepare(
                `UPDATE checkpoints SET tier = 'r2' WHERE ckpt_id = ? AND tier = 'deleting'`
              )
                .bind(row.ckpt_id)
                .run()
                .catch(() => {});
              throw delErr;
            }
            await env.DB.prepare(
              `UPDATE checkpoints SET tier = 'deleted' WHERE ckpt_id = ? AND is_best = 0 AND tier = 'deleting'`
            )
              .bind(row.ckpt_id)
              .run();
          } catch (gcErr) {
            console.error("R2 GC failed:", gcErr instanceof Error ? gcErr.name : "unknown");
          }
        }
      }

      return json({ committed: true, ckpt_id: ckptId, is_best: isBest === 1 });
    }

    if (request.method === "POST" && path === "/jobs/finish") {
      const jobId = String(body.job_id ?? "");
      const backend = String(body.backend ?? "");
      const workerId = String(body.worker_instance_id ?? "");
      const outcome = String(body.outcome ?? "failed");
      if (!VALID_OUTCOMES.has(outcome)) {
        return json({ error: "Invalid outcome" }, 400);
      }
      const elapsed = safeInt(body.elapsed_sec, 0, 0, 3600);
      const costCents = safeInt(body.cost_cents, 0, 0, 500);
      const safeErr = body.error ? sanitizeUntrusted(body.error, 300) : null;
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

      let nextStatus: string;
      if (outcome === "cancelled" || job.status === "cancelled") {
        nextStatus = "cancelled";
      } else if (outcome === "paused" || job.status === "paused") {
        nextStatus = "paused";
      } else if (outcome === "pruned" || job.status === "pruned") {
        nextStatus = "pruned";
      } else if (outcome === "completed") {
        nextStatus = "completed";
      } else if (outcome === "preempted") {
        nextStatus = "preempted";
      } else {
        nextStatus = job.retry_count + 1 < job.max_retries ? "preempted" : "failed";
      }

      const shouldIncrementRetry =
        outcome === "failed" &&
        job.status !== "cancelled" &&
        job.status !== "paused" &&
        job.status !== "pruned";
      const nextRetry = shouldIncrementRetry ? job.retry_count + 1 : job.retry_count;
      const nextPreempt = nextStatus === "preempted" && outcome === "preempted" ? job.preempt_count + 1 : job.preempt_count;

      const res = await env.DB.prepare(
        `UPDATE jobs
         SET status = ?,
             retry_count = ?,
             preempt_count = ?,
             eval_score = COALESCE(?, eval_score),
             running_backend = NULL,
             worker_instance_id = NULL,
             last_error = COALESCE(?, last_error),
             updated_at = unixepoch()
         WHERE job_id = ? AND worker_instance_id = ? AND status = ?`
      )
        .bind(nextStatus, nextRetry, nextPreempt, evalScore, safeErr, jobId, workerId, job.status)
        .run();

      if (res.meta.changes === 0) {
        return json({ ok: false, reason: "already_finished_or_reaped" }, 409);
      }

      const usedBackend = job.running_backend ?? backend;
      await env.DB.prepare(
        `UPDATE backend_quotas
         SET active_sessions = (
           SELECT COUNT(*) FROM jobs WHERE running_backend = ? AND worker_instance_id IS NOT NULL
         ),
         used_sec = used_sec + ?,
         used_cents = used_cents + ?,
         updated_at = unixepoch()
         WHERE backend = ?`
      )
        .bind(usedBackend, elapsed, costCents, usedBackend)
        .run();

      if (nextStatus === "completed") {
        await sendGeminiAlert(env, `COMPLETED ${jobId} (${job.stage})`, {
          job_id: jobId,
          backend: usedBackend,
          step: job.current_step,
          best_val_loss: job.best_val_loss,
          eval_score: evalScore ?? job.eval_score,
        });
      } else if (nextStatus === "failed") {
        if (safeErr && body.model_family) {
          const lower = safeErr.toLowerCase();
          const memOutcome = lower.includes("out of memory")
            ? "oom"
            : lower.includes("nan")
            ? "nan_spike"
            : "regression";
          await env.DB.prepare(
            `INSERT OR IGNORE INTO ace_memory (lesson_id, model_family, backend, outcome, config_signature, lesson_summary)
             VALUES (?, ?, ?, ?, ?, ?)`
          )
            .bind(
              `${jobId}-${crypto.randomUUID()}`,
              sanitizeUntrusted(body.model_family, 64),
              usedBackend,
              memOutcome,
              sanitizeUntrusted(body.config_signature ?? "default", 120),
              safeErr
            )
            .run();
        }
        await sendGeminiAlert(env, `FATAL ${jobId} on ${usedBackend}`, {
          job_id: jobId,
          backend: usedBackend,
          retries: nextRetry,
          untrusted_error_excerpt: safeErr,
        });
      }

      return json({ status: nextStatus, eval_score: evalScore ?? job.eval_score });
    }

    if (request.method === "POST" && path === "/command") {
      const action = String(body.action ?? "");
      const jobId = String(body.job_id ?? "");
      if (!isSafeId(jobId)) {
        return json({ error: "Invalid job_id" }, 400);
      }
      if (action === "pause" || action === "cancel") {
        const st = action === "pause" ? "paused" : "cancelled";
        const allowed = action === "pause" ? "('queued', 'preempted', 'running')" : "('queued', 'preempted', 'running', 'paused')";
        const upd = await env.DB.prepare(`UPDATE jobs SET status = ?, updated_at = unixepoch() WHERE job_id = ? AND status IN ${allowed}`)
          .bind(st, jobId)
          .run();
        if (upd.meta.changes === 0) {
          const exists = await env.DB.prepare(`SELECT status FROM jobs WHERE job_id = ?`).bind(jobId).first<{ status: string }>();
          if (!exists) return json({ error: "Job not found" }, 404);
          return json({ error: `Cannot ${action} job in status ${exists.status}` }, 409);
        }
        return json({ ok: true, job_id: jobId, status: st });
      }
      if (action === "retry") {
        const targetBackend = body.target_backend != null ? String(body.target_backend) : null;
        if (targetBackend !== null && !VALID_BACKENDS.has(targetBackend)) {
          return json({ error: "Invalid target_backend" }, 400);
        }
        if (body.patch !== undefined) {
          if (!isPlainObject(body.patch) || JSON.stringify(body.patch).length > 4096) {
            return json({ error: "Invalid or oversized patch" }, 400);
          }
        }
        const job = await env.DB.prepare(`SELECT status, worker_instance_id, config_json FROM jobs WHERE job_id = ?`)
          .bind(jobId)
          .first<{ status: string; worker_instance_id: string | null; config_json: string }>();
        if (!job) return json({ error: "Job not found" }, 404);
        if (job.status === "running" || job.status === "completed" || job.worker_instance_id !== null) {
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
        const upd = await env.DB.prepare(
          `UPDATE jobs
           SET status = 'queued',
               retry_count = 0,
               worker_instance_id = NULL,
               running_backend = NULL,
               config_json = ?,
               target_backend = COALESCE(?, target_backend),
               updated_at = unixepoch()
           WHERE job_id = ? AND status != 'running' AND status != 'completed' AND worker_instance_id IS NULL`
        )
          .bind(JSON.stringify(cfg), targetBackend, jobId)
          .run();
        if (upd.meta.changes === 0) {
          return json({ error: "Cannot retry running job" }, 409);
        }
        return json({ ok: true, job_id: jobId, status: "queued" });
      }
      return json({ error: "Unknown command action" }, 400);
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

      const where: string[] = [
        `j.job_id NOT LIKE 'smoke%'`,
        `(j.config_json IS NULL OR NOT json_valid(j.config_json) OR json_extract(j.config_json, '$.model_id') IS NOT 'smoke-test')`,
      ];
      const binds: unknown[] = [];
      if (project) {
        where.push(`j.project = ?`);
        binds.push(project);
      }
      if (studyId) {
        where.push(`j.study_id = ?`);
        binds.push(studyId);
      }

      const rowLimit = aggregate ? 2000 : 200;
      const sql = `
        WITH selected_jobs AS (
          SELECT j.job_id, j.study_id, j.project, j.stage, j.status, j.target_backend,
                 j.current_step, j.max_steps, j.best_val_loss, j.eval_score,
                 j.config_json, j.updated_at
          FROM jobs j
          WHERE ${where.join(" AND ")}
          ORDER BY j.updated_at DESC, j.job_id ASC
          LIMIT ${rowLimit}
        )
        SELECT j.job_id, j.study_id, j.project, j.stage, j.status, j.target_backend,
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
      const rows = res.results ?? [];

      if (aggregate) {
        const groups = new Map<string, { trial_id: string; rows: Record<string, unknown>[] }>();
        for (const r of rows) {
          const baseId = String(r.job_id ?? "").replace(/-s\d+$/, "");
          const key = `${String(r.project ?? "")}\0${String(r.study_id ?? "")}\0${String(r.stage ?? "")}\0${baseId}`;
          const entry = groups.get(key) ?? { trial_id: baseId, rows: [] };
          entry.rows.push(r);
          groups.set(key, entry);
        }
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
        return json({ count: aggRows.length, rows: aggRows });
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
          "job_id", "study_id", "project", "stage", "status", "target_backend",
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

      return json({ count: rows.length, rows });
    }

    if (request.method === "GET" && path === "/status") {
      await refreshExpiredQuotas(env.DB);
      const [runnable, recent, quotas, lessons] = await Promise.all([
        env.DB.prepare(
          `SELECT j.job_id, j.parent_job_id, j.study_id, j.project, j.stage, j.status, j.priority, j.target_backend, j.fallback_backend, j.running_backend, j.current_step, j.max_steps, j.best_val_loss, j.eval_score, p.eval_score AS parent_eval_score, j.config_json, j.retry_count, j.last_heartbeat_at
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
        ).all(),
        env.DB.prepare(
          `SELECT job_id, study_id, project, stage, status, target_backend, current_step, max_steps, best_val_loss, eval_score, config_json, updated_at
           FROM jobs ORDER BY updated_at DESC LIMIT 20`
        ).all(),
        env.DB.prepare(`SELECT * FROM backend_quotas`).all(),
        env.DB.prepare(`SELECT * FROM ace_memory ORDER BY created_at DESC LIMIT 10`).all(),
      ]);
      return json({
        runnable: runnable.results,
        recent_jobs: recent.results,
        quotas: quotas.results,
        ace_memory: lessons.results,
      });
    }

    return json({ error: "Not found" }, 404);
  },

  async scheduled(_event: ScheduledEvent, env: Env, _ctx: ExecutionContext): Promise<void> {
    try {
      await refreshExpiredQuotas(env.DB);
    } catch (err) {
      console.error("scheduled refreshExpiredQuotas failed:", err);
    }

    let zombieResults: { job_id: string; status: string }[] = [];
    try {
      const zombies = await env.DB.prepare(
        `UPDATE jobs
         SET status = CASE WHEN retry_count + 1 < max_retries THEN 'preempted' ELSE 'failed' END,
             retry_count = retry_count + 1,
             running_backend = NULL,
             worker_instance_id = NULL,
             last_error = 'heartbeat_timeout_reaped',
             updated_at = unixepoch()
         WHERE status = 'running' AND COALESCE(last_heartbeat_at, updated_at) < unixepoch() - 300
         RETURNING job_id, status`
      ).all<{ job_id: string; status: string }>();
      zombieResults = zombies.results ?? [];
    } catch (err) {
      console.error("scheduled zombie reap failed:", err);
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
      console.error("scheduled stale worker cleanup failed:", err);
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
      console.error("scheduled active_sessions reconciliation failed:", err);
    }

    try {
      await env.DB.prepare(
        `DELETE FROM telemetry WHERE id IN (SELECT id FROM telemetry WHERE ts < unixepoch() - 604800 LIMIT 5000)`
      ).run();
    } catch (err) {
      console.error("scheduled telemetry prune failed:", err);
    }

    try {
      await env.DB.prepare(
        `UPDATE checkpoints SET tier = 'r2' WHERE tier = 'deleting' AND created_at < unixepoch() - 600`
      ).run();
    } catch (err) {
      console.error("scheduled stuck R2 GC sweep failed:", err);
    }

    const fatalZombies = zombieResults.filter((z) => z.status === "failed");
    if (fatalZombies.length > 0) {
      if (!env.ALERT_WEBHOOK_URL || !env.ALERT_WEBHOOK_SECRET) {
        console.warn(
          `scheduled zombie alerts skipped (${fatalZombies.length} fatal): ALERT_WEBHOOK_URL or ALERT_WEBHOOK_SECRET missing`
        );
      } else {
        const toAlert = fatalZombies.slice(0, 5);
        for (const z of toAlert) {
          try {
            await sendGeminiAlert(env, `ZOMBIE FATAL ${z.job_id}`, { job_id: z.job_id });
          } catch (err) {
            console.error("scheduled zombie alert failed:", err);
          }
        }
        if (fatalZombies.length > toAlert.length) {
          console.warn(
            `scheduled zombie alerts capped: sent ${toAlert.length}/${fatalZombies.length}`
          );
        }
      }
    }
  },
};
