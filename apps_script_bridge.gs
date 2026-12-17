// SPDX-FileCopyrightText: 2026 Hoàng Triều <https://github.com/hoangtrieusp>
// SPDX-License-Identifier: Apache-2.0

/**
 * AI-Hub Gmail Bridge (Google Apps Script)
 * Script Properties required:
 *   AI_HUB_URL          : https://<your-worker>.workers.dev
 *   AI_HUB_ADMIN_TOKEN  : Bearer token for admin endpoints
 *   WEBHOOK_SECRET      : Secret for inbound webhook notifications (doPost)
 *   CMD_SECRET          : Distinct secret for Gmail [AI-HUB-CMD] commands
 */

function constantTimeEqual_(a, b) {
  var sa = String(a || "");
  var sb = String(b || "");
  if (!sa || !sb || sa.length !== sb.length) return false;
  var diff = 0;
  for (var i = 0; i < sa.length; i++) {
    diff |= sa.charCodeAt(i) ^ sb.charCodeAt(i);
  }
  return diff === 0;
}

function extractEmail_(fromHeader) {
  var s = String(fromHeader || "").trim();
  var m = s.match(/<([^<>\s]+@[^<>\s]+)>\s*$/);
  return (m ? m[1] : s).trim().toLowerCase();
}

function extractCmdJson_(text) {
  var s = String(text || "");
  var idx = s.indexOf("[AI-HUB-CMD]");
  if (idx === -1) return null;
  var start = s.indexOf("{", idx);
  if (start === -1) return null;
  var depth = 0, inStr = false, esc = false;
  for (var i = start; i < s.length; i++) {
    if (i - start > 4096) return null;
    var ch = s.charAt(i);
    if (esc) { esc = false; continue; }
    if (ch === "\\" && inStr) { esc = true; continue; }
    if (ch === '"') { inStr = !inStr; continue; }
    if (!inStr) {
      if (ch === "{") depth++;
      else if (ch === "}") {
        depth--;
        if (depth === 0) return s.slice(start, i + 1);
      }
    }
  }
  return null;
}

function doPost(e) {
  var props = PropertiesService.getScriptProperties();
  var expected = String(props.getProperty("WEBHOOK_SECRET") || "");
  if (!expected || !e || !e.postData || !e.postData.contents) return ContentService.createTextOutput("Bad Request");
  if (e.postData.contents.length > 32768) return ContentService.createTextOutput("Payload Too Large");
  var payload;
  try { payload = JSON.parse(e.postData.contents); } catch (err) { return ContentService.createTextOutput("Bad Request"); }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return ContentService.createTextOutput("Bad Request");
  if (!constantTimeEqual_(payload.secret, expected)) return ContentService.createTextOutput("Forbidden");

  var cache = CacheService.getScriptCache();
  var count = parseInt(cache.get("notify_rl_count") || "0", 10);
  if (count >= 20) return ContentService.createTextOutput("Rate Limited");
  cache.put("notify_rl_count", String(count + 1), 600);

  var owner = Session.getEffectiveUser().getEmail();
  var rawSubject = String(payload.subject || "Notification").replace(/[\x00-\x1f\x7f]+/g, " ").slice(0, 150);
  var subject = "[AI-HUB-NOTIFY] " + rawSubject;
  var body = JSON.stringify(payload.data || {}, null, 2).slice(0, 8000).replace(/\[AI-HUB-CMD\]/g, "[AI-HUB-CMD-ESCAPED]");
  GmailApp.sendEmail(owner, subject, body);
  return ContentService.createTextOutput("OK");
}

function pollCommands() {
  var props = PropertiesService.getScriptProperties();
  var owner = Session.getEffectiveUser().getEmail().toLowerCase();
  var hubUrl = String(props.getProperty("AI_HUB_URL") || "").replace(/\/+$/, "");
  var adminToken = String(props.getProperty("AI_HUB_ADMIN_TOKEN") || "");
  var cmdSecret = String(props.getProperty("CMD_SECRET") || "");
  var webhookSecret = String(props.getProperty("WEBHOOK_SECRET") || "");
  if (!hubUrl || !adminToken || !cmdSecret) return;
  if (webhookSecret && constantTimeEqual_(cmdSecret, webhookSecret)) return;

  var allowedActions = { pause: true, resume: true, cancel: true, retry: true, status: true };
  var cache = CacheService.getScriptCache();
  var startedAt = Date.now(), processed = 0;
  var threads = GmailApp.search('in:inbox from:me "[AI-HUB-CMD]" -subject:"[AI-HUB-ACK]" -subject:"[AI-HUB-NOTIFY]" is:unread', 0, 10);

  for (var t = 0; t < threads.length; t++) {
    if (processed >= 5 || (Date.now() - startedAt) > 240000) break;
    var msgs = threads[t].getMessages();
    for (var m = 0; m < msgs.length; m++) {
      if (processed >= 5 || (Date.now() - startedAt) > 240000) break;
      var msg = msgs[m];
      if (!msg.isUnread()) continue;
      var subj = String(msg.getSubject() || "");
      if (subj.indexOf("[AI-HUB-ACK]") !== -1 || subj.indexOf("[AI-HUB-NOTIFY]") !== -1) { msg.markRead(); continue; }
      if (extractEmail_(msg.getFrom()) !== owner) continue;
      if (Date.now() - msg.getDate().getTime() > 30 * 60 * 1000) { msg.markRead(); continue; }

      var rawJson = extractCmdJson_(String(msg.getPlainBody() || "").replace(/^>.*$/gm, ""));
      if (!rawJson) { msg.markRead(); continue; }
      var cmdObj;
      try { cmdObj = JSON.parse(rawJson); } catch (e) { msg.markRead(); continue; }
      if (!cmdObj || typeof cmdObj !== "object" || Array.isArray(cmdObj)) { msg.markRead(); continue; }
      if (!constantTimeEqual_(cmdObj.secret, cmdSecret)) { msg.markRead(); continue; }
      if (!allowedActions[String(cmdObj.action || "")]) { msg.markRead(); continue; }

      var cleanCmd = { action: String(cmdObj.action) };
      if (cmdObj.job_id !== undefined && cmdObj.job_id !== null) {
        var jid = String(cmdObj.job_id).trim();
        if (!/^[A-Za-z0-9._-]{1,64}$/.test(jid)) { msg.markRead(); continue; }
        cleanCmd.job_id = jid;
      }

      var retryKey = "retry:" + msg.getId();
      try {
        var resp = UrlFetchApp.fetch(hubUrl + "/command", {
          method: "post", contentType: "application/json",
          headers: { Authorization: "Bearer " + adminToken },
          payload: JSON.stringify(cleanCmd), muteHttpExceptions: true
        });
        var code = resp.getResponseCode();
        if (code >= 200 && code < 300) {
          msg.markRead(); processed++;
          GmailApp.sendEmail(owner, "[AI-HUB-ACK] " + cleanCmd.action, "Status: " + code + "\n" + resp.getContentText().slice(0, 2000));
        } else if (code >= 400 && code < 500 && code !== 429) {
          msg.markRead(); processed++;
        } else {
          var attempts = parseInt(cache.get(retryKey) || "0", 10) + 1;
          cache.put(retryKey, String(attempts), 3600);
          if (attempts >= 3) { msg.markRead(); GmailApp.sendEmail(owner, "[AI-HUB-ACK] Command Failed", "HTTP " + code + " after 3 attempts."); }
        }
      } catch (fetchErr) {
        var errAttempts = parseInt(cache.get(retryKey) || "0", 10) + 1;
        cache.put(retryKey, String(errAttempts), 3600);
        if (errAttempts >= 3) { msg.markRead(); GmailApp.sendEmail(owner, "[AI-HUB-ACK] Command Failed", "Network error after 3 attempts."); }
      }
    }
  }
}
