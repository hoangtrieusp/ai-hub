-- SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
-- SPDX-License-Identifier: Apache-2.0

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS studies (
    study_id TEXT PRIMARY KEY,
    project TEXT NOT NULL,
    base_config_json TEXT NOT NULL,
    asha_rungs_json TEXT NOT NULL DEFAULT '[200, 600, 1800]',
    asha_reduction INTEGER NOT NULL DEFAULT 3,
    eval_gate_json TEXT NOT NULL DEFAULT '{}',
    max_trials INTEGER NOT NULL DEFAULT 12,
    trials_spawned INTEGER NOT NULL DEFAULT 0,
    promoted_job_id TEXT,
    status TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'promoted', 'exhausted')),
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    parent_job_id TEXT REFERENCES jobs(job_id),
    study_id TEXT REFERENCES studies(study_id),
    project TEXT NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('data_prep', 'proxy_search', 'train', 'eval', 'merge', 'steer')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'preempted', 'completed', 'failed', 'paused', 'pruned', 'cancelled')),
    priority INTEGER NOT NULL DEFAULT 50,
    target_backend TEXT NOT NULL CHECK (target_backend IN ('local_4060', 'kaggle_t4', 'kaggle_tpu', 'modal_l4', 'modal_a100', 'molab_96g', 'lightning_t4', 'colab_t4', 'colab_tpu', 'gh_actions')),
    fallback_backend TEXT CHECK (fallback_backend IN ('local_4060', 'kaggle_t4', 'kaggle_tpu', 'modal_l4', 'modal_a100', 'molab_96g', 'lightning_t4', 'colab_t4', 'colab_tpu', 'gh_actions')),
    running_backend TEXT CHECK (running_backend IN ('local_4060', 'kaggle_t4', 'kaggle_tpu', 'modal_l4', 'modal_a100', 'molab_96g', 'lightning_t4', 'colab_t4', 'colab_tpu', 'gh_actions')),
    engine TEXT DEFAULT 'qlora',
    modality TEXT DEFAULT 'text',
    task_type TEXT DEFAULT 'sft_lora',
    config_json TEXT NOT NULL,
    mutation_diff TEXT,
    current_step INTEGER NOT NULL DEFAULT 0,
    max_steps INTEGER NOT NULL,
    best_val_loss REAL,
    eval_score REAL,
    retry_count INTEGER NOT NULL DEFAULT 0,
    preempt_count INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 4,
    started_at INTEGER,
    last_heartbeat_at INTEGER,
    last_reported_sec INTEGER NOT NULL DEFAULT 0,
    worker_instance_id TEXT,
    last_error TEXT,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX IF NOT EXISTS idx_jobs_status_prio ON jobs(status, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_study_loss ON jobs(study_id, best_val_loss ASC);

CREATE TABLE IF NOT EXISTS job_dependencies (
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    parent_job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE RESTRICT,
    PRIMARY KEY (job_id, parent_job_id)
);
CREATE INDEX IF NOT EXISTS idx_job_deps_parent ON job_dependencies(parent_job_id);

CREATE TABLE IF NOT EXISTS checkpoints (
    ckpt_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    step INTEGER NOT NULL,
    ckpt_type TEXT NOT NULL DEFAULT 'full_state' CHECK (ckpt_type IN ('lora_only', 'full_state', 'dataset', 'merged', 'gguf', 'control_vector', 'eval')),
    tier TEXT NOT NULL DEFAULT 'hf_xet' CHECK (tier IN ('r2', 'hf_xet', 'kaggle', 'deleting', 'deleted')),
    storage_uri TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    data_cursor_seed INTEGER NOT NULL DEFAULT 42,
    data_cursor_idx INTEGER NOT NULL DEFAULT 0,
    dataset_len INTEGER,
    dataset_sha256 TEXT,
    val_loss REAL,
    grad_norm REAL,
    is_best INTEGER NOT NULL DEFAULT 0,
    metrics_json TEXT,
    backend_used TEXT NOT NULL,
    deleting_at INTEGER,
    created_at INTEGER NOT NULL DEFAULT (unixepoch()),
    UNIQUE(job_id, step, ckpt_type)
);
CREATE INDEX IF NOT EXISTS idx_ckpt_job_step ON checkpoints(job_id, step DESC);

CREATE TABLE IF NOT EXISTS backend_quotas (
    backend TEXT PRIMARY KEY,
    budget_pool TEXT,
    weekly_limit_sec INTEGER,
    monthly_limit_sec INTEGER,
    monthly_limit_cents INTEGER,
    used_sec INTEGER NOT NULL DEFAULT 0,
    used_cents INTEGER NOT NULL DEFAULT 0,
    active_sessions INTEGER NOT NULL DEFAULT 0,
    max_concurrent INTEGER NOT NULL DEFAULT 1,
    reset_period_sec INTEGER NOT NULL DEFAULT 0,
    -- Calendar UTC boundary timestamp (next Monday 00:00 UTC for weekly, 1st of next month 00:00 UTC for monthly), synced across shared budget_pool rows.
    reset_at INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL DEFAULT (unixepoch())
);

-- Seed backend quotas aligned to calendar UTC boundaries (weekly: next Monday 00:00 UTC; monthly: 1st of next UTC month 00:00 UTC)
INSERT OR IGNORE INTO backend_quotas (backend, budget_pool, weekly_limit_sec, monthly_limit_sec, monthly_limit_cents, max_concurrent, reset_period_sec, reset_at) VALUES
    ('local_4060',   NULL,         NULL,   NULL,   NULL, 1, 0,       0),
    ('kaggle_t4',    NULL,         108000, NULL,   NULL, 1, 604800,  CAST(strftime('%s', date('now', '+1 day', 'weekday 1')) AS INTEGER)),
    ('kaggle_tpu',   NULL,         72000,  NULL,   NULL, 1, 604800,  CAST(strftime('%s', date('now', '+1 day', 'weekday 1')) AS INTEGER)),
    ('modal_l4',     'modal_pool', NULL,   NULL,   2850, 5, 2592000, CAST(strftime('%s', date('now', 'start of month', '+1 month')) AS INTEGER)),
    ('modal_a100',   'modal_pool', NULL,   NULL,   2850, 2, 2592000, CAST(strftime('%s', date('now', 'start of month', '+1 month')) AS INTEGER)),
    ('molab_96g',    NULL,         NULL,   NULL,   NULL, 1, 0,       0),
    ('lightning_t4', NULL,         NULL,   79200,  NULL, 1, 2592000, CAST(strftime('%s', date('now', 'start of month', '+1 month')) AS INTEGER)),
    ('colab_t4',     NULL,         NULL,   NULL,   NULL, 1, 0,       0),
    ('colab_tpu',    NULL,         NULL,   NULL,   NULL, 1, 0,       0),
    ('gh_actions',   NULL,         NULL,   120000, NULL, 4, 2592000, CAST(strftime('%s', date('now', 'start of month', '+1 month')) AS INTEGER));

CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
    step INTEGER NOT NULL,
    loss REAL,
    grad_norm REAL,
    lr REAL,
    vram_mb INTEGER,
    tokens_per_sec REAL,
    throughput REAL,
    throughput_unit TEXT,
    ts INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX IF NOT EXISTS idx_telemetry_job_ts ON telemetry(job_id, ts DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry(ts);

CREATE TABLE IF NOT EXISTS ace_memory (
    lesson_id TEXT PRIMARY KEY,
    model_family TEXT NOT NULL,
    backend TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('success', 'oom', 'nan_spike', 'timeout', 'regression')),
    config_signature TEXT NOT NULL,
    lesson_summary TEXT NOT NULL,
    helpful_score INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL DEFAULT (unixepoch())
);
CREATE INDEX IF NOT EXISTS idx_ace_lookup ON ace_memory(model_family, backend, outcome);

-- Hot-path stability & GC indexes
CREATE INDEX IF NOT EXISTS idx_jobs_running_worker ON jobs(running_backend, worker_instance_id);
CREATE INDEX IF NOT EXISTS idx_jobs_status_hb ON jobs(status, last_heartbeat_at);
CREATE INDEX IF NOT EXISTS idx_jobs_updated_at ON jobs(updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_parent ON jobs(parent_job_id);
CREATE INDEX IF NOT EXISTS idx_ckpt_gc ON checkpoints(job_id, tier, is_best, step DESC);
CREATE INDEX IF NOT EXISTS idx_ckpt_deleting_at ON checkpoints(tier, deleting_at);
CREATE INDEX IF NOT EXISTS idx_ckpt_storage_uri ON checkpoints(storage_uri);
CREATE INDEX IF NOT EXISTS idx_ace_created_at ON ace_memory(created_at DESC);

-- Composite indexes for D1 hot paths
CREATE INDEX IF NOT EXISTS idx_jobs_claim_target ON jobs(status, target_backend, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_claim_fallback ON jobs(status, fallback_backend, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_project_updated ON jobs(project, updated_at DESC, job_id ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_study_status_updated ON jobs(study_id, status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_ckpt_job_type_step ON checkpoints(job_id, ckpt_type, step DESC, created_at DESC, ckpt_id DESC);
CREATE INDEX IF NOT EXISTS idx_ace_family_backend_score ON ace_memory(model_family, backend, helpful_score DESC);
CREATE INDEX IF NOT EXISTS idx_backend_quotas_pool ON backend_quotas(budget_pool, backend);

-- Immutable audit log for job lifecycle & admin actions
CREATE TABLE IF NOT EXISTS job_events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id TEXT NOT NULL,
  event_type TEXT NOT NULL,
  actor TEXT NOT NULL DEFAULT 'system',
  details_json TEXT NOT NULL DEFAULT '{}',
  created_at INTEGER NOT NULL DEFAULT (unixepoch())
);

CREATE INDEX IF NOT EXISTS idx_job_events_job_time ON job_events(job_id, created_at DESC, event_id DESC);
CREATE INDEX IF NOT EXISTS idx_job_events_recent ON job_events(created_at DESC, event_id DESC);

CREATE TABLE IF NOT EXISTS alert_dedup (
    alert_key        TEXT PRIMARY KEY,
    last_sent_at     INTEGER NOT NULL,
    suppressed_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_alert_dedup_last_sent
    ON alert_dedup(last_sent_at);

-- Wave 12: Partial index for stale-worker cleanup cron (D1 Free read-budget protection)
CREATE INDEX IF NOT EXISTS idx_jobs_stale_workers
    ON jobs(status, updated_at)
    WHERE worker_instance_id IS NOT NULL AND status IN ('paused', 'pruned', 'cancelled');
