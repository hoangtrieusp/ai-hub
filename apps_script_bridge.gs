// SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
// SPDX-License-Identifier: Apache-2.0

/**
 * AI-Hub Gmail Bridge (Google Apps Script)
 * Script Properties required:
 *   AI_HUB_URL          : https://<your-worker>.workers.dev
 *   AI_HUB_ADMIN_TOKEN  : Bearer token for admin endpoints
 *   WEBHOOK_SECRET      : Secret for inbound webhook notifications (doPost; matches Cloudflare ALERT_WEBHOOK_SECRET)
 *   CMD_SECRET          : Distinct secret for Gmail [AI-HUB-CMD] commands (must differ from WEBHOOK_SECRET)
 */

var PROCESSED_PROP_PREFIX_ = "processed:";
var MAX_PROCESSED_PROPS_ = 100;
var PRUNE_PROCESSED_TO_ = 80;
var RESERVED_DAILY_QUOTA_ = 10;

var ALLOWED_BACKENDS_ = {
  local_4060: true,
  kaggle_t4: true,
  kaggle_tpu: true,
  modal_l4: true,
  modal_a100: true,
  molab_96g: true,
  lightning_t4: true,
  colab_t4: true,
  colab_tpu: true,
  gh_actions: true
};

var ALLOWED_PATCH_KEYS_ = {
  lr: true,
  effective_lr: true,
  batch_size: true,
  global_batch_size: true,
  micro_batch_size: true,
  grad_accum: true,
  grad_accum_steps: true,
  seq_len: true,
  max_steps: true,
  epochs: true,
  warmup_steps: true,
  warmup_ratio: true,
  weight_decay: true,
  lora_r: true,
  lora_alpha: true,
  lora_dropout: true,
  seed: true,
  eval_steps: true,
  save_steps: true,
  min_eval_score: true,
  precision: true,
  dtype: true,
  model_id: true,
  dataset_path: true,
  input_jsonl: true
};

function validateHubUrl_(rawUrl) {
  if (typeof rawUrl !== "string") return null;
  if (!rawUrl) return null;
  // Reject any whitespace or ASCII control characters.
  if (/[\s\x00-\x1f\x7f]/.test(rawUrl)) return null;
  var url = rawUrl.replace(/\/+$/, "");
  // Require strict https:// scheme.
  if (!/^https:\/\//i.test(url)) return null;
  // Disallow query strings, fragments, or backslashes in the base hub URL.
  if (/[?#\\]/.test(url)) return null;
  var rest = url.slice(8); // after "https://"
  if (!rest) return null;
  var slashIdx = rest.indexOf("/");
  var authority = slashIdx === -1 ? rest : rest.slice(0, slashIdx);
  if (!authority) return null;
  // Disallow embedded credentials (user:pass@ or user@).
  if (authority.indexOf("@") !== -1) return null;
  // Validate host[:port] (DNS hostname, IPv4, or bracketed IPv6).
  if (!/^(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*|\[[0-9A-Fa-f:]+\])(?::[0-9]{1,5})?$/.test(authority)) {
    return null;
  }
  return url;
}

function validatePatch_(rawPatch) {
  if (!rawPatch || typeof rawPatch !== "object" || Array.isArray(rawPatch)) {
    return { ok: false, error: "patch must be a plain JSON object" };
  }
  var cleanPatch = {};
  for (var k in rawPatch) {
    if (!Object.prototype.hasOwnProperty.call(rawPatch, k)) continue;
    if (k === "__proto__" || k === "constructor" || k === "prototype") {
      return { ok: false, error: "forbidden patch key: " + k };
    }
    if (!Object.prototype.hasOwnProperty.call(ALLOWED_PATCH_KEYS_, k)) {
      return { ok: false, error: "disallowed patch key: " + k };
    }
    var val = rawPatch[k];
    var t = typeof val;
    if (val !== null && t !== "string" && t !== "number" && t !== "boolean") {
      return { ok: false, error: "patch value for " + k + " must be a primitive" };
    }
    if (t === "number" && !isFinite(val)) {
      return { ok: false, error: "patch numeric value for " + k + " must be finite" };
    }
    cleanPatch[k] = val;
  }
  if (JSON.stringify(cleanPatch).length > 4096) {
    return { ok: false, error: "patch exceeds 4096 byte limit" };
  }
  return { ok: true, value: cleanPatch };
}

function constantTimeEqual_(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  if (!a || !b) return false;
  var da = Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, a, Utilities.Charset.UTF_8);
  var db = Utilities.computeDigest(Utilities.DigestAlgorithm.SHA_256, b, Utilities.Charset.UTF_8);
  if (da.length !== db.length) return false;
  var diff = 0;
  for (var i = 0; i < da.length; i++) {
    diff |= (da[i] & 0xff) ^ (db[i] & 0xff);
  }
  return diff === 0;
}

function extractEmail_(fromHeader) {
  var s = String(fromHeader || "").trim();
  var m = s.match(/<([^<>\s]+@[^<>\s]+)>\s*$/);
  return (m ? m[1] : s).trim().toLowerCase();
}

function isCriticalAlert_(subject) {
  return /^(?:\[AI-HUB(?:-NOTIFY)?\]\s*)+\[?(?:ZOMBIE\s+)?FATAL\]?\b/i.test(String(subject || "").trim());
}

function canSendEmail_(isCritical) {
  try {
    var remaining = MailApp.getRemainingDailyQuota();
    if (remaining <= 0) {
      console.error("Daily Gmail quota exhausted (remaining=" + remaining + ")");
      return false;
    }
    if (!isCritical && remaining <= RESERVED_DAILY_QUOTA_) {
      console.warn("Skipped non-critical email: remaining Gmail quota=" + remaining + " (reserved " + RESERVED_DAILY_QUOTA_ + " for FATAL alerts)");
      return false;
    }
    return true;
  } catch (e) {
    console.warn("canSendEmail_ quota check failed (isCritical=" + isCritical + "): " + e);
    return Boolean(isCritical);
  }
}

function isMessageProcessed_(msgId, cache, props) {
  if (!msgId) return false;
  var key = PROCESSED_PROP_PREFIX_ + msgId;
  try {
    if (cache.get(key)) return true;
  } catch (e) {
    console.warn("isMessageProcessed_ cache.get failed for " + msgId + ": " + e);
  }
  try {
    if (props.getProperty(key)) {
      try {
        cache.put(key, "1", 21600);
      } catch (ce) {
        console.warn("isMessageProcessed_ cache.put failed for " + msgId + ": " + ce);
      }
      return true;
    }
  } catch (e) {
    console.warn("isMessageProcessed_ props.getProperty failed for " + msgId + ": " + e);
  }
  return false;
}

function markMessageProcessed_(msgId, cache, props) {
  if (!msgId) return;
  var key = PROCESSED_PROP_PREFIX_ + msgId;
  try {
    cache.put(key, "1", 21600);
  } catch (e) {
    console.warn("markMessageProcessed_ cache.put failed for " + msgId + ": " + e);
  }
  var lock = LockService.getScriptLock();
  var gotLock = false;
  try {
    gotLock = lock.tryLock(500);
    if (gotLock) {
      props.setProperty(key, String(Date.now()));
      var all = props.getProperties();
      var entries = [];
      for (var k in all) {
        if (Object.prototype.hasOwnProperty.call(all, k) && k.indexOf(PROCESSED_PROP_PREFIX_) === 0) {
          entries.push({ key: k, ts: parseInt(all[k], 10) || 0 });
        }
      }
      if (entries.length > MAX_PROCESSED_PROPS_) {
        entries.sort(function (x, y) { return x.ts - y.ts; });
        var removeCount = entries.length - PRUNE_PROCESSED_TO_;
        for (var i = 0; i < removeCount; i++) {
          props.deleteProperty(entries[i].key);
        }
      }
    } else {
      console.warn("markMessageProcessed_ could not acquire script lock for " + msgId);
    }
  } catch (e) {
    console.error("markMessageProcessed_ failed for " + msgId + ": " + e);
  } finally {
    if (gotLock) lock.releaseLock();
  }
}

function safeMarkRead_(msg) {
  try {
    msg.markRead();
  } catch (e) {
    console.warn("markRead failed: " + e);
  }
}

function extractCmdJson_(text) {
  var marker = "[AI-HUB-CMD]";
  var s = String(text || "");
  var searchFrom = 0;
  var idx;
  while ((idx = s.indexOf(marker, searchFrom)) !== -1) {
    searchFrom = idx + marker.length;
    var nextIdx = s.indexOf(marker, searchFrom);
    var start = s.indexOf("{", searchFrom);
    if (start === -1) return null;
    if (nextIdx !== -1 && start > nextIdx) continue;
    var depth = 0, inStr = false, esc = false;
    for (var i = start; i < s.length; i++) {
      if (i - start > 4096) break;
      var ch = s.charAt(i);
      if (esc) { esc = false; continue; }
      if (ch === "\\" && inStr) { esc = true; continue; }
      if (ch === '"') { inStr = !inStr; continue; }
      if (!inStr) {
        if (ch === "{") depth++;
        else if (ch === "}") {
          depth--;
          if (depth === 0) {
            var candidate = s.slice(start, i + 1);
            try {
              var parsed = JSON.parse(candidate);
              if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
                return candidate;
              }
            } catch (e) {}
            break;
          }
        }
      }
    }
  }
  return null;
}

function doPost(e) {
  var props = PropertiesService.getScriptProperties();
  var expected = String(props.getProperty("WEBHOOK_SECRET") || "");
  var cmdSecret = String(props.getProperty("CMD_SECRET") || "");
  if (!expected || !e || !e.postData || !e.postData.contents) return ContentService.createTextOutput("Bad Request");
  if (cmdSecret && constantTimeEqual_(cmdSecret, expected)) {
    console.error("doPost rejected: CMD_SECRET must be distinct from WEBHOOK_SECRET");
    return ContentService.createTextOutput("Forbidden");
  }
  if (e.postData.contents.length > 32768) return ContentService.createTextOutput("Payload Too Large");
  var payload;
  try { payload = JSON.parse(e.postData.contents); } catch (err) { return ContentService.createTextOutput("Bad Request"); }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return ContentService.createTextOutput("Bad Request");
  if (!constantTimeEqual_(payload.secret, expected)) return ContentService.createTextOutput("Forbidden");

  var owner = String(Session.getEffectiveUser().getEmail() || "").trim();
  if (!owner) {
    console.error("doPost aborted: unable to resolve effective user email");
    return ContentService.createTextOutput("Config Error");
  }

  var rawSubject;
  if (payload.subject !== undefined && payload.subject !== null) {
    rawSubject = String(payload.subject).replace(/[\x00-\x1f\x7f]+/g, " ").trim().slice(0, 150);
    if (!rawSubject) {
      return ContentService.createTextOutput("Bad Request");
    }
  } else {
    rawSubject = "Notification";
  }
  var subject = rawSubject.indexOf("[AI-HUB-NOTIFY]") === 0 ? rawSubject : "[AI-HUB-NOTIFY] " + rawSubject;
  var dataSeverity = (payload.data && typeof payload.data === "object") ? String(payload.data.severity || "").toUpperCase() : "";
  var isCritical = isCriticalAlert_(subject) || dataSeverity === "FATAL";
  if (!canSendEmail_(isCritical)) {
    return ContentService.createTextOutput("Quota Reserved");
  }

  // Rate-limit both tiers (10/10m for FATAL, 20/10m for non-critical) so alert storms cannot drain daily Gmail quota.
  var rlCap = isCritical ? 10 : 20;
  var rlLock = LockService.getScriptLock();
  var rlKey = (isCritical ? "notify_fatal_rl_" : "notify_rl_") + Math.floor(Date.now() / 600000);
  var cache = CacheService.getScriptCache();
  var gotRl = false;
  try {
    gotRl = rlLock.tryLock(3000);
  } catch (lockErr) {
    console.error("doPost rate-limit lock error: " + lockErr);
    return ContentService.createTextOutput("Busy - Retry");
  }
  if (!gotRl) {
    console.warn("doPost rate-limit lock busy for key=" + rlKey);
    return ContentService.createTextOutput("Busy - Retry");
  }
  try {
    var count = parseInt(cache.get(rlKey) || "0", 10);
    if (count >= rlCap) return ContentService.createTextOutput("Rate Limited");
    cache.put(rlKey, String(count + 1), 660);
  } catch (cacheErr) {
    console.warn("doPost rate-limit cache error (key=" + rlKey + "): " + cacheErr);
  } finally {
    rlLock.releaseLock();
  }

  var tsHeader = payload.timestamp ? ("Timestamp: " + String(payload.timestamp).slice(0, 64) + "\n\n") : "";
  var rawBody = tsHeader + JSON.stringify(payload.data || {}, null, 2);
  var body = (rawBody.length > 8000 ? rawBody.slice(0, 8000) + "\n...[truncated]" : rawBody)
    .replace(/\[AI-HUB-CMD\]/g, "[AI-HUB-CMD-ESCAPED]");
  try {
    GmailApp.sendEmail(owner, subject, body);
  } catch (mailErr) {
    console.error("doPost sendEmail failed: " + mailErr);
    return ContentService.createTextOutput("Email Error");
  }
  return ContentService.createTextOutput("OK");
}

function pollCommands() {
  var props = PropertiesService.getScriptProperties();
  var owner = String(Session.getEffectiveUser().getEmail() || "").trim().toLowerCase();
  if (!owner) {
    console.error("pollCommands disabled: unable to resolve effective user email");
    return;
  }
  var rawHubUrl = props.getProperty("AI_HUB_URL");
  var adminToken = String(props.getProperty("AI_HUB_ADMIN_TOKEN") || "");
  var cmdSecret = String(props.getProperty("CMD_SECRET") || "");
  var webhookSecret = String(props.getProperty("WEBHOOK_SECRET") || "");
  if (!rawHubUrl || !adminToken || !cmdSecret) {
    console.error("pollCommands disabled: missing AI_HUB_URL, AI_HUB_ADMIN_TOKEN, or CMD_SECRET");
    return;
  }
  var hubUrl = validateHubUrl_(String(rawHubUrl));
  if (!hubUrl) {
    console.error("pollCommands disabled: invalid AI_HUB_URL (must be https:// without credentials, whitespace, or control chars)");
    return;
  }
  if (webhookSecret && constantTimeEqual_(cmdSecret, webhookSecret)) {
    console.error("pollCommands disabled: CMD_SECRET must be distinct from WEBHOOK_SECRET");
    return;
  }

  var cache = CacheService.getScriptCache();
  var pollGuardKey = "poll_commands_active";
  var runId = Utilities.getUuid();
  var lock = LockService.getScriptLock();
  var gotLock = false;
  try {
    gotLock = lock.tryLock(1000);
  } catch (lockErr) {
    console.warn("pollCommands lock.tryLock failed: " + lockErr);
    return;
  }
  if (!gotLock) return;
  try {
    if (cache.get(pollGuardKey)) return;
    cache.put(pollGuardKey, runId, 360);
  } catch (cacheErr) {
    console.warn("pollCommands guard cache error: " + cacheErr);
    return;
  } finally {
    lock.releaseLock();
  }

  try {
    var allowedActions = { pause: true, cancel: true, retry: true };
    var startedAt = Date.now(), processed = 0;
    var threads = GmailApp.search('in:inbox from:me "[AI-HUB-CMD]" -subject:"[AI-HUB-ACK]" -subject:"[AI-HUB-NOTIFY]" is:unread', 0, 10);

    for (var t = 0; t < threads.length; t++) {
      if (processed >= 5 || (Date.now() - startedAt) > 240000) break;
      var msgs = threads[t].getMessages();
      for (var m = 0; m < msgs.length; m++) {
        if (processed >= 5 || (Date.now() - startedAt) > 240000) break;
        var msg = msgs[m];
        if (!msg.isUnread()) continue;
        try {
          cache.put(pollGuardKey, runId, 360);
        } catch (guardErr) {
          console.warn("pollCommands guard refresh failed (runId=" + runId + "): " + guardErr);
        }
        var msgId = msg.getId();
        if (isMessageProcessed_(msgId, cache, props)) {
          safeMarkRead_(msg);
          continue;
        }
        var subj = String(msg.getSubject() || "");
        if (subj.indexOf("[AI-HUB-ACK]") !== -1 || subj.indexOf("[AI-HUB-NOTIFY]") !== -1) { safeMarkRead_(msg); continue; }
        if (extractEmail_(msg.getFrom()) !== owner) { safeMarkRead_(msg); continue; }
        var msgAgeMs = Date.now() - msg.getDate().getTime();
        if (msgAgeMs > 30 * 60 * 1000 || msgAgeMs < -5 * 60 * 1000) { console.warn("Dropped expired/future cmd ageMs=" + msgAgeMs); safeMarkRead_(msg); continue; }

        var rawJson = extractCmdJson_(String(msg.getPlainBody() || "").replace(/^>.*$/gm, ""));
        if (!rawJson) { console.warn("Dropped command email: missing or malformed [AI-HUB-CMD] JSON block"); safeMarkRead_(msg); continue; }
        var cmdObj;
        try { cmdObj = JSON.parse(rawJson); } catch (e) { console.warn("Dropped command email: invalid JSON"); safeMarkRead_(msg); continue; }
        if (!cmdObj || typeof cmdObj !== "object" || Array.isArray(cmdObj)) { console.warn("Dropped command email: command JSON is not an object"); safeMarkRead_(msg); continue; }
        if (!constantTimeEqual_(cmdObj.secret, cmdSecret)) { console.warn("Dropped command email: secret mismatch"); safeMarkRead_(msg); continue; }
        var action = String(cmdObj.action || "");
        if (!Object.prototype.hasOwnProperty.call(allowedActions, action)) {
          console.warn("Rejected disallowed command action: " + action + " (supported: pause, cancel, retry)");
          markMessageProcessed_(msgId, cache, props);
          safeMarkRead_(msg);
          processed++;
          if (canSendEmail_(false)) {
            try {
              GmailApp.sendEmail(
                owner,
                "[AI-HUB-ACK] Command Rejected (Unsupported Action)",
                "Action: " + (action || "(empty)") + "\nSupported actions: pause, cancel, retry."
              );
            } catch (mailErr) {
              console.error("ACK sendEmail failed: " + mailErr);
            }
          }
          continue;
        }

        var jid = (cmdObj.job_id === undefined || cmdObj.job_id === null) ? "" : String(cmdObj.job_id).trim();
        if (!jid || jid === "." || jid === ".." || jid.indexOf("..") !== -1 || !/^[A-Za-z0-9._-]{1,64}$/.test(jid)) {
          console.warn("Invalid or missing job_id");
          markMessageProcessed_(msgId, cache, props);
          safeMarkRead_(msg);
          continue;
        }
        var cleanCmd = { action: action, job_id: jid };
        if (action === "retry") {
          if (cmdObj.target_backend !== undefined && cmdObj.target_backend !== null) {
            var tb = typeof cmdObj.target_backend === "string" ? cmdObj.target_backend.trim() : "";
            if (!tb || !Object.prototype.hasOwnProperty.call(ALLOWED_BACKENDS_, tb)) {
              console.warn("Rejected disallowed target_backend: " + String(cmdObj.target_backend));
              markMessageProcessed_(msgId, cache, props);
              safeMarkRead_(msg);
              processed++;
              if (canSendEmail_(false)) {
                try {
                  GmailApp.sendEmail(
                    owner,
                    "[AI-HUB-ACK] Command Rejected (Invalid Backend)",
                    "Job: " + jid + "\nInvalid target_backend: " + String(cmdObj.target_backend || "(empty)")
                  );
                } catch (mailErr) {
                  console.error("ACK sendEmail failed: " + mailErr);
                }
              }
              continue;
            }
            cleanCmd.target_backend = tb;
          }
          if (cmdObj.patch !== undefined && cmdObj.patch !== null) {
            var patchCheck = validatePatch_(cmdObj.patch);
            if (!patchCheck.ok) {
              console.warn("Rejected invalid retry patch: " + patchCheck.error);
              markMessageProcessed_(msgId, cache, props);
              safeMarkRead_(msg);
              processed++;
              if (canSendEmail_(false)) {
                try {
                  GmailApp.sendEmail(
                    owner,
                    "[AI-HUB-ACK] Command Rejected (Invalid Patch)",
                    "Job: " + jid + "\nReason: " + patchCheck.error
                  );
                } catch (mailErr) {
                  console.error("ACK sendEmail failed: " + mailErr);
                }
              }
              continue;
            }
            cleanCmd.patch = patchCheck.value;
          }
        }

        var retryKey = "retry:" + msgId;
        var resp;
        try {
          resp = UrlFetchApp.fetch(hubUrl + "/command", {
            method: "post",
            contentType: "application/json",
            headers: { Authorization: "Bearer " + adminToken },
            payload: JSON.stringify(cleanCmd),
            muteHttpExceptions: true,
            followRedirects: false
          });
        } catch (fetchErr) {
          console.error("UrlFetchApp.fetch failed for msgId=" + msgId + " job=" + jid + ": " + fetchErr);
          processed++;
          var errAttempts = 1;
          try {
            errAttempts = parseInt(cache.get(retryKey) || "0", 10) + 1;
            cache.put(retryKey, String(errAttempts), 3600);
          } catch (cacheErr) {
            console.warn("Retry counter cache error for " + retryKey + ": " + cacheErr);
          }
          if (errAttempts >= 3) {
            markMessageProcessed_(msgId, cache, props);
            safeMarkRead_(msg);
            if (canSendEmail_(false)) {
              try { GmailApp.sendEmail(owner, "[AI-HUB-ACK] Command Failed", "Network error after 3 attempts."); } catch (mailErr) { console.error("ACK sendEmail failed: " + mailErr); }
            }
          }
          continue;
        }
        var code = resp.getResponseCode();
        if (code >= 200 && code < 300) {
          markMessageProcessed_(msgId, cache, props);
          safeMarkRead_(msg);
          processed++;
          if (canSendEmail_(false)) {
            try { GmailApp.sendEmail(owner, "[AI-HUB-ACK] " + cleanCmd.action, "Status: " + code + "\n" + resp.getContentText().slice(0, 2000)); } catch (mailErr) { console.error("ACK sendEmail failed: " + mailErr); }
          }
        } else if (code >= 400 && code < 500 && code !== 429) {
          console.error("Command rejected HTTP " + code + ": " + String(resp.getContentText() || "").slice(0, 200));
          markMessageProcessed_(msgId, cache, props);
          safeMarkRead_(msg);
          processed++;
          if (canSendEmail_(false)) {
            try { GmailApp.sendEmail(owner, "[AI-HUB-ACK] Command Rejected (HTTP " + code + ")", "Action: " + cleanCmd.action + "\nJob: " + cleanCmd.job_id + "\n" + String(resp.getContentText() || "").slice(0, 500)); } catch (mailErr) { console.error("ACK sendEmail failed: " + mailErr); }
          }
        } else {
          console.warn("Command transient HTTP " + code + " for msgId=" + msgId + " job=" + jid);
          processed++;
          var attempts = 1;
          try {
            attempts = parseInt(cache.get(retryKey) || "0", 10) + 1;
            cache.put(retryKey, String(attempts), 3600);
          } catch (cacheErr) {
            console.warn("Retry counter cache error for " + retryKey + ": " + cacheErr);
          }
          if (attempts >= 3) {
            markMessageProcessed_(msgId, cache, props);
            safeMarkRead_(msg);
            if (canSendEmail_(false)) {
              try { GmailApp.sendEmail(owner, "[AI-HUB-ACK] Command Failed", "HTTP " + code + " after 3 attempts."); } catch (mailErr) { console.error("ACK sendEmail failed: " + mailErr); }
            }
          }
        }
      }
    }
  } finally {
    try {
      if (cache.get(pollGuardKey) === runId) {
        cache.remove(pollGuardKey);
      }
    } catch (e) {
      console.warn("pollCommands failed to release guard (runId=" + runId + "): " + e);
    }
  }
}

function checkTriggerSetup() {
  var triggers = ScriptApp.getProjectTriggers();
  var matches = [];
  for (var i = 0; i < triggers.length; i++) {
    var t = triggers[i];
    if (t.getHandlerFunction() === "pollCommands" && t.getEventType() === ScriptApp.EventType.CLOCK) {
      matches.push(t);
    }
  }
  if (matches.length === 0) {
    console.error("Missing time-driven trigger for pollCommands. Add a Time-driven -> Minutes timer -> Every minute trigger.");
    return false;
  }
  if (matches.length > 1) {
    console.warn("Warning: found " + matches.length + " duplicate time-driven pollCommands triggers; consider keeping only one.");
  }
  console.log("OK: found " + matches.length + " time-driven pollCommands trigger(s).");
  return true;
}
