-- SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
-- SPDX-License-Identifier: Apache-2.0
-- Additive migration: composite indexes for D1 hot paths (claim, export, checkpoint, ACE memory, quota pool)

CREATE INDEX IF NOT EXISTS idx_jobs_claim_target ON jobs(status, target_backend, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_claim_fallback ON jobs(status, fallback_backend, priority DESC, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_project_updated ON jobs(project, updated_at DESC, job_id ASC);
CREATE INDEX IF NOT EXISTS idx_jobs_study_status_updated ON jobs(study_id, status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_ckpt_job_type_step ON checkpoints(job_id, ckpt_type, step DESC, created_at DESC, ckpt_id DESC);
CREATE INDEX IF NOT EXISTS idx_ace_family_backend_score ON ace_memory(model_family, backend, helpful_score DESC);
CREATE INDEX IF NOT EXISTS idx_backend_quotas_pool ON backend_quotas(budget_pool, backend);
