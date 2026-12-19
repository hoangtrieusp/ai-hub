-- Wave 12: Partial index for stale-worker cleanup cron to stay within D1 Free 5M reads/day budget.
CREATE INDEX IF NOT EXISTS idx_jobs_stale_workers
    ON jobs(status, updated_at)
    WHERE worker_instance_id IS NOT NULL AND status IN ('paused', 'pruned', 'cancelled');
