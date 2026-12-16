/**
 * DIY AI Training Control Plane v2 — Cloudflare Worker (P0-Hardened Reflex Layer)
 * Features:
 *  - Constant-time split auth (HUB_ADMIN_TOKEN vs HUB_WORKER_TOKEN)
 *  - Atomic /jobs/claim with shared modal_pool budget cap & multi-parent DAG
 *  - Fenced /jobs/heartbeat + telemetry logging + remote pause/cancel/budget abort
 *  - Idempotent /checkpoints + is_best tracking + optional R2 auto-GC
 *  - Sanitized [AI-HUB] Gmail alerts (prompt-injection hardened) + /command reverse path
 *  - Cron Trigger scheduled() zombie reaper & automatic quota window rollover
 */

export interface Env {
  DB: D1Database;
  BUCKET?: R2Bucket;
  HUB_ADMIN_TOKEN: string;
  HUB_WORKER_TOKEN: string;
  ALERT_WEBHOOK_URL?: string;
  ALERT_WEBHOOK_SECRET?: string;
}

const SAFE_ID_RE = /^[a-zA-Z0-9._:/-]{1,64}$/;
const SHA256_RE = /^[a-f0-9]{64}$/i;

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

async function constantTimeEqual(a: string, b: string): Promise<boolean> {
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
  if (!auth.startsWith("Bearer ")) return false;
  const token = auth.slice(7);
  if (!token) return false;
  if (await constantTimeEqual(token, env.HUB_ADMIN_TOKEN)) return true;
  if (!requireAdmin && (await constantTimeEqual(token, env.HUB_WORKER_TOKEN))) return true;
  return false;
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

async function sendGeminiAlert(
  env: Env,
  eventTitle: string,
  details: Record<string, unknown>
): Promise<void> {
  if (!env.ALERT_WEBHOOK_URL) return;
  try {
    await fetch(env.ALERT_WEBHOOK_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        secret: env.ALERT_WEBHOOK_SECRET ?? "",
        subject: `[AI-HUB] ${sanitizeUntrusted(eventTitle, 80)}`,
        timestamp: new Date().toISOString(),
        data: details,
      }),
    });
  } catch {
    // Best-effort alert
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

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    const path = url.pathname;

    const adminOnly =
      (request.method === "POST" && (path === "/jobs" || path === "/command")) ||
      (request.method === "GET" && (path === "/status" || path.endsWith("/metrics")));

    if (!(await checkAuth(request, env, adminOnly))) {
      return json({ error: "Unauthorized" }, 401);
    }

    let body: Record<string, any> = {};
    if (request.method === "POST") {
      try {
        body = (await request.json()) as Record<string, any>;
      } catch {
        return json({ error: "Invalid JSON" }, 400);
      }
    }

    // 1. Enqueue job (Admin only)
    if (request.method === "POST" && path === "/jobs") {
      const jobId = String(body.job_id ?? "");
      const project = String(body.project ?? "");
      if (!SAFE_ID_RE.test(jobId) || !SAFE_ID_RE.test(project)) {
        return json({ error: "Invalid job_id or project" }, 400);
      }
      const config = (body.config ?? {}) as Record<string, unknown>;
      const modelFamily = sanitizeUntrusted(config.model_id ?? "unknown", 64);

      const lessons = await env.DB.prepare(
        `SELECT outcome, lesson_summary FROM ace_memory
         WHERE model_family = ? AND backend = ?
         ORDER BY helpful_score DESC LIMIT 5`
      )
        .bind(modelFamily, String(body.target_backend ?? ""))
        .all();

      const stmts: D1PreparedStatement[] = [
        env.DB.prepare(
          `INSERT INTO jobs (job_id, parent_job_id, study_id, project, stage, status, priority, target_backend, fallback_backend, config_json, max_steps)
           VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)`
        ).bind(
          jobId,
          body.parent_job_id ?? null,
          body.study_id ?? null,
          project,
          String(body.stage ?? "train"),
          Number(body.priority ?? 50),
          String(body.target_backend),
          body.fallback_backend ?? null,
          JSON.stringify(config),
          Math.max(1, Number(body.max_steps ?? 1))
        ),
      ];

      if (Array.isArray(body.parent_job_ids)) {
        for (const pid of body.parent_job_ids) {
          stmts.push(
            env.DB.prepare(
              `INSERT OR IGNORE INTO job_dependencies (job_id, parent_job_id) VALUES (?, ?)`
            ).bind(jobId, String(pid))
          );
        }
      }
      await env.DB.batch(stmts);
      return json({ status: "queued", job_id: jobId, ace_warnings: lessons.results });
    }

    // 2. Atomic /jobs/claim
    if (request.method === "POST" && path === "/jobs/claim") {
      const backend = String(body.backend ?? "");
      const workerId = sanitizeUntrusted(body.worker_instance_id ?? "", 64);
      if (!SAFE_ID_RE.test(backend) || !workerId) {
        return json({ error: "Invalid backend or worker_instance_id" }, 400);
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

      const slot = await env.DB.prepare(
        `UPDATE backend_quotas
         SET active_sessions = active_sessions + 1, updated_at = unixepoch()
         WHERE backend = ?
           AND active_sessions < max_concurrent
           AND (weekly_limit_sec IS NULL OR used_sec < weekly_limit_sec - 600)
           AND (monthly_limit_sec IS NULL OR used_sec < monthly_limit_sec - 300)
         RETURNING *`
      )
        .bind(backend)
        .first();

      if (!slot) {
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
         RETURNING *`
      )
        .bind(backend, workerId, backend, backend)
        .first<Record<string, unknown>>();

      if (!claimed) {
        await env.DB.prepare(
          `UPDATE backend_quotas SET active_sessions = MAX(0, active_sessions - 1), updated_at = unixepoch() WHERE backend = ?`
        )
          .bind(backend)
          .run();
        return json({ job: null, reason: "queue_empty" });
      }

      const latestCkpt = await env.DB.prepare(
        `SELECT * FROM checkpoints WHERE job_id = ? AND tier != 'deleted' ORDER BY step DESC LIMIT 1`
      )
        .bind(claimed.job_id)
        .first<Record<string, unknown>>();

      return json({ job: claimed, latest_checkpoint: latestCkpt ?? null });
    }

    // 3. Fenced /jobs/heartbeat + Telemetry + Remote Control Signal
    if (request.method === "POST" && path === "/jobs/heartbeat") {
      const jobId = String(body.job_id ?? "");
      const backend = String(body.backend ?? "");
      const workerId = String(body.worker_instance_id ?? "");
      const step = Math.max(0, Math.floor(Number(body.step ?? 0)));
      const elapsed = Math.min(3600, Math.max(0, Math.floor(Number(body.elapsed_sec ?? 0))));
      const costCents = Math.min(500, Math.max(0, Math.floor(Number(body.cost_cents ?? 0))));

      const jobRow = await env.DB.prepare(
        `SELECT status, worker_instance_id FROM jobs WHERE job_id = ?`
      )
        .bind(jobId)
        .first<{ status: string; worker_instance_id: string | null }>();

      if (!jobRow || jobRow.worker_instance_id !== workerId) {
        return json({ ok: false, action: "abort", reason: "stale_or_reaped_worker" }, 409);
      }

      if (jobRow.status === "paused" || jobRow.status === "cancelled" || jobRow.status === "pruned") {
        return json({ ok: true, action: jobRow.status });
      }

      const stmts: D1PreparedStatement[] = [
        env.DB.prepare(
          `UPDATE jobs SET current_step = MAX(current_step, ?), last_heartbeat_at = unixepoch(), updated_at = unixepoch()
           WHERE job_id = ? AND worker_instance_id = ? AND status = 'running'`
        ).bind(step, jobId, workerId),
        env.DB.prepare(
          `UPDATE backend_quotas SET used_sec = used_sec + ?, used_cents = used_cents + ?, updated_at = unixepoch()
           WHERE backend = ?`
        ).bind(elapsed, costCents, backend),
      ];

      if (body.loss !== undefined || body.vram_mb !== undefined) {
        stmts.push(
          env.DB.prepare(
            `INSERT INTO telemetry (job_id, step, loss, grad_norm, lr, vram_mb, tokens_per_sec)
             VALUES (?, ?, ?, ?, ?, ?, ?)`
          ).bind(
            jobId,
            step,
            body.loss ?? null,
            body.grad_norm ?? null,
            body.lr ?? null,
            body.vram_mb ?? null,
            body.tokens_per_sec ?? null
          )
        );
      }
      await env.DB.batch(stmts);

      // Check shared Modal budget pool live
      const quota = await env.DB.prepare(
        `SELECT budget_pool, monthly_limit_cents FROM backend_quotas WHERE backend = ?`
      )
        .bind(backend)
        .first<{ budget_pool: string | null; monthly_limit_cents: number | null }>();
      if (quota?.monthly_limit_cents != null) {
        const poolUsed = await getPoolUsedCents(env.DB, quota.budget_pool, backend);
        if (poolUsed >= quota.monthly_limit_cents) {
          return json({ ok: true, action: "preempt", reason: "monthly_budget_cap" });
        }
      }

      return json({ ok: true, action: "continue" });
    }

    // 4. Idempotent /checkpoints + is_best + optional R2 GC
    if (request.method === "POST" && path === "/checkpoints") {
      const sha = String(body.sha256 ?? "");
      const uri = String(body.storage_uri ?? "");
      const step = Math.max(0, Math.floor(Number(body.step ?? 0)));
      if (!SHA256_RE.test(sha) || !(uri.startsWith("hf://") || uri.startsWith("r2://") || uri.startsWith("kaggle://"))) {
        return json({ error: "Invalid sha256 or storage_uri" }, 400);
      }

      const jobId = String(body.job_id ?? "");
      const ckptType = String(body.ckpt_type ?? "full_state");
      const tier = uri.startsWith("r2://") ? "r2" : uri.startsWith("kaggle://") ? "kaggle" : "hf_xet";
      const valLoss = typeof body.val_loss === "number" ? body.val_loss : null;

      let isBest = 0;
      if (valLoss !== null) {
        const prev = await env.DB.prepare(
          `SELECT MIN(val_loss) AS best FROM checkpoints WHERE job_id = ? AND val_loss IS NOT NULL`
        )
          .bind(jobId)
          .first<{ best: number | null }>();
        if (prev?.best === null || prev?.best === undefined || valLoss < prev.best) {
          isBest = 1;
          await env.DB.prepare(`UPDATE checkpoints SET is_best = 0 WHERE job_id = ?`).bind(jobId).run();
        }
      }

      await env.DB.batch([
        env.DB.prepare(
          `INSERT INTO checkpoints
             (ckpt_id, job_id, step, ckpt_type, tier, storage_uri, sha256, size_bytes, data_cursor_seed, data_cursor_idx, dataset_len, dataset_sha256, val_loss, grad_norm, is_best, metrics_json, backend_used)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(ckpt_id) DO NOTHING`
        ).bind(
          String(body.ckpt_id),
          jobId,
          step,
          ckptType,
          tier,
          uri,
          sha,
          Math.max(0, Number(body.size_bytes ?? 0)),
          Number(body.data_cursor_seed ?? 42),
          Number(body.data_cursor_idx ?? 0),
          body.dataset_len ?? null,
          body.dataset_sha256 ?? null,
          valLoss,
          body.grad_norm ?? null,
          isBest,
          body.metrics_json ? JSON.stringify(body.metrics_json) : null,
          String(body.backend_used ?? "unknown")
        ),
        env.DB.prepare(
          `UPDATE jobs SET current_step = MAX(current_step, ?), best_val_loss = CASE WHEN ? IS NOT NULL AND (best_val_loss IS NULL OR ? < best_val_loss) THEN ? ELSE best_val_loss END, updated_at = unixepoch() WHERE job_id = ?`
        ).bind(step, valLoss, valLoss, valLoss, jobId),
      ]);

      // Optional R2 GC: keep newest 2 full_state + is_best
      if (env.BUCKET && tier === "r2") {
        const oldR2 = await env.DB.prepare(
          `SELECT ckpt_id, storage_uri FROM checkpoints
           WHERE job_id = ? AND tier = 'r2' AND is_best = 0
           ORDER BY step DESC LIMIT 20 OFFSET 2`
        )
          .bind(jobId)
          .all<{ ckpt_id: string; storage_uri: string }>();
        for (const row of oldR2.results ?? []) {
          const key = row.storage_uri.replace(/^r2:\/\/[^/]+\//, "");
          await env.BUCKET.delete(key);
          await env.DB.prepare(`UPDATE checkpoints SET tier = 'deleted' WHERE ckpt_id = ?`)
            .bind(row.ckpt_id)
            .run();
        }
      }

      return json({ committed: true, ckpt_id: body.ckpt_id, is_best: isBest === 1 });
    }

    // 5. Fenced /jobs/finish
    if (request.method === "POST" && path === "/jobs/finish") {
      const jobId = String(body.job_id ?? "");
      const backend = String(body.backend ?? "");
      const workerId = String(body.worker_instance_id ?? "");
      const outcome = String(body.outcome ?? "failed");
      const elapsed = Math.min(3600, Math.max(0, Math.floor(Number(body.elapsed_sec ?? 0))));
      const costCents = Math.min(500, Math.max(0, Math.floor(Number(body.cost_cents ?? 0))));
      const safeErr = body.error ? sanitizeUntrusted(body.error, 300) : null;

      const job = await env.DB.prepare(`SELECT * FROM jobs WHERE job_id = ?`)
        .bind(jobId)
        .first<any>();
      if (!job) return json({ error: "Job not found" }, 404);

      const nextStatus =
        outcome === "completed"
          ? "completed"
          : outcome === "cancelled"
          ? "cancelled"
          : outcome === "preempted"
          ? "preempted"
          : job.retry_count + 1 < job.max_retries
          ? "preempted"
          : "failed";

      const nextRetry = outcome === "failed" ? job.retry_count + 1 : job.retry_count;
      const nextPreempt = outcome === "preempted" ? job.preempt_count + 1 : job.preempt_count;

      const res = await env.DB.prepare(
        `UPDATE jobs
         SET status = ?,
             retry_count = ?,
             preempt_count = ?,
             running_backend = NULL,
             worker_instance_id = NULL,
             last_error = COALESCE(?, last_error),
             updated_at = unixepoch()
         WHERE job_id = ? AND worker_instance_id = ? AND status IN ('running', 'paused', 'cancelled')`
      )
        .bind(nextStatus, nextRetry, nextPreempt, safeErr, jobId, workerId)
        .run();

      if (res.meta.changes === 0) {
        return json({ ok: false, reason: "already_finished_or_reaped" }, 409);
      }

      const usedBackend = job.running_backend ?? backend;
      await env.DB.prepare(
        `UPDATE backend_quotas
         SET active_sessions = MAX(0, active_sessions - 1),
             used_sec = used_sec + ?,
             used_cents = used_cents + ?,
             updated_at = unixepoch()
         WHERE backend = ?`
      )
        .bind(elapsed, costCents, usedBackend)
        .run();

      if (nextStatus === "completed") {
        await sendGeminiAlert(env, `COMPLETED ${jobId} (${job.stage})`, {
          job_id: jobId,
          backend: usedBackend,
          step: job.current_step,
          best_val_loss: job.best_val_loss,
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
            `INSERT INTO ace_memory (lesson_id, model_family, backend, outcome, config_signature, lesson_summary)
             VALUES (?, ?, ?, ?, ?, ?)`
          )
            .bind(
              `${jobId}-${Date.now()}`,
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

      return json({ status: nextStatus });
    }

    // 6. Reverse Command Path for Gemini / GAS (Admin only)
    if (request.method === "POST" && path === "/command") {
      const action = String(body.action ?? "");
      const jobId = String(body.job_id ?? "");
      if (action === "pause" || action === "cancel") {
        const st = action === "pause" ? "paused" : "cancelled";
        await env.DB.prepare(`UPDATE jobs SET status = ?, updated_at = unixepoch() WHERE job_id = ?`)
          .bind(st, jobId)
          .run();
        return json({ ok: true, job_id: jobId, status: st });
      }
      if (action === "retry") {
        const job = await env.DB.prepare(`SELECT config_json FROM jobs WHERE job_id = ?`)
          .bind(jobId)
          .first<{ config_json: string }>();
        if (!job) return json({ error: "Job not found" }, 404);
        const cfg = { ...JSON.parse(job.config_json), ...(body.patch ?? {}) };
        await env.DB.prepare(
          `UPDATE jobs SET status = 'queued', retry_count = 0, config_json = ?, target_backend = COALESCE(?, target_backend), updated_at = unixepoch()
           WHERE job_id = ?`
        )
          .bind(JSON.stringify(cfg), body.target_backend ?? null, jobId)
          .run();
        return json({ ok: true, job_id: jobId, status: "queued" });
      }
      return json({ error: "Unknown command action" }, 400);
    }

    // 7. Status overview (Admin only; includes all active/queued jobs + fallback/parent)
    if (request.method === "GET" && path === "/status") {
      await refreshExpiredQuotas(env.DB);
      const [runnable, recent, quotas, lessons] = await Promise.all([
        env.DB.prepare(
          `SELECT j.job_id, j.parent_job_id, j.project, j.stage, j.status, j.priority, j.target_backend, j.fallback_backend, j.running_backend, j.current_step, j.max_steps, j.best_val_loss, j.retry_count, j.last_heartbeat_at
           FROM jobs j
           LEFT JOIN jobs p ON j.parent_job_id = p.job_id
           WHERE j.status IN ('queued', 'preempted', 'running')
             AND (j.parent_job_id IS NULL OR p.status = 'completed')
             AND NOT EXISTS (
               SELECT 1 FROM job_dependencies d
               JOIN jobs dp ON d.parent_job_id = dp.job_id
               WHERE d.job_id = j.job_id AND dp.status != 'completed'
             )
           ORDER BY j.priority DESC, j.created_at ASC`
        ).all(),
        env.DB.prepare(
          `SELECT job_id, project, stage, status, target_backend, current_step, max_steps, best_val_loss, updated_at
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

  // Cron Trigger every 2 min: Reap zombie jobs, self-heal active_sessions, prune old telemetry
  async scheduled(_event: ScheduledEvent, env: Env, _ctx: ExecutionContext): Promise<void> {
    await refreshExpiredQuotas(env.DB);

    const zombies = await env.DB.prepare(
      `UPDATE jobs
       SET status = CASE WHEN retry_count + 1 < max_retries THEN 'preempted' ELSE 'failed' END,
           retry_count = retry_count + 1,
           running_backend = NULL,
           worker_instance_id = NULL,
           last_error = 'heartbeat_timeout_reaped',
           updated_at = unixepoch()
       WHERE status = 'running' AND last_heartbeat_at < unixepoch() - 300
       RETURNING job_id, status`
    ).all<{ job_id: string; status: string }>();

    for (const z of zombies.results ?? []) {
      if (z.status === "failed") {
        await sendGeminiAlert(env, `ZOMBIE FATAL ${z.job_id}`, { job_id: z.job_id });
      }
    }

    await env.DB.batch([
      env.DB.prepare(
        `UPDATE backend_quotas
         SET active_sessions = (
           SELECT COUNT(*) FROM jobs WHERE jobs.status = 'running' AND jobs.running_backend = backend_quotas.backend
         ),
         updated_at = unixepoch()`
      ),
      env.DB.prepare(`DELETE FROM telemetry WHERE ts < unixepoch() - 604800`),
    ]);
  },
};
