-- SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
-- SPDX-License-Identifier: Apache-2.0
-- Additive migration: Gmail alert deduplication/cooldown state table.

CREATE TABLE IF NOT EXISTS alert_dedup (
    alert_key        TEXT PRIMARY KEY,
    last_sent_at     INTEGER NOT NULL,
    suppressed_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_alert_dedup_last_sent
    ON alert_dedup(last_sent_at);
