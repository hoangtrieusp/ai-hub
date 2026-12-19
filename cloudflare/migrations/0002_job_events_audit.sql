-- SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
-- SPDX-License-Identifier: Apache-2.0
-- Additive migration: immutable job_events audit log table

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
