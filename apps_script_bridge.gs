function constantTimeEqual_(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  var diff = a.length ^ b.length;
  var len = Math.max(a.length, b.length);
  for (var i = 0; i < len; i++) {
    diff |= (a.charCodeAt(i) || 0) ^ (b.charCodeAt(i) || 0);
  }
  return diff === 0;
}

function extractEmail_(fromHeader) {
  var m = String(fromHeader || "").match(/<([^>]+)>/);
  return (m ? m[1] : String(fromHeader || "")).trim().toLowerCase();
}

function extractCmdJson_(text) {
  var marker = text.indexOf("[AI-HUB-CMD]");
  if (marker === -1) return null;
  var start = text.indexOf("{", marker);
  if (start === -1) return null;
  var depth = 0, inStr = false, esc = false;
  for (var i = start; i < text.length; i++) {
    var ch = text[i];
    if (esc) { esc = false; continue; }
    if (ch === "\\") { esc = true; continue; }
    if (ch === '"') { inStr = !inStr; continue; }
    if (inStr) continue;
    if (ch === "{") depth++;
    else if (ch === "}" && --depth === 0) return text.slice(start, i + 1);
  }
  return null;
}

function doPost(e) {
  var props = PropertiesService.getScriptProperties();
  var expected = props.getProperty("WEBHOOK_SECRET");
  if (!expected || !e || !e.postData || !e.postData.contents) {
    return ContentService.createTextOutput("Forbidden").setMimeType(ContentService.MimeType.TEXT);
  }
  var payload;
  try {
    payload = JSON.parse(e.postData.contents);
  } catch (err) {
    return ContentService.createTextOutput("Bad Request").setMimeType(ContentService.MimeType.TEXT);
  }
  if (!constantTimeEqual_(String(payload.secret || ""), expected)) {
    return ContentService.createTextOutput("Forbidden").setMimeType(ContentService.MimeType.TEXT);
  }
  var owner = Session.getEffectiveUser().getEmail();
  var subject = String(payload.subject || "[AI-HUB] Notification").replace(/[\r\n]+/g, " ").slice(0, 200);
  var body = "Timestamp: " + String(payload.timestamp || "") + "\n\n" + JSON.stringify(payload.data || null, null, 2);
  GmailApp.sendEmail(owner, subject, body);
  return ContentService.createTextOutput("OK").setMimeType(ContentService.MimeType.TEXT);
}

function pollCommands() {
  var lock = LockService.getScriptLock();
  if (!lock.tryLock(10000)) return;
  try {
    var props = PropertiesService.getScriptProperties();
    var owner = Session.getEffectiveUser().getEmail().trim().toLowerCase();
    var hubUrl = String(props.getProperty("AI_HUB_URL") || "").replace(/\/+$/, "");
    var adminToken = String(props.getProperty("AI_HUB_ADMIN_TOKEN") || "");
    var cmdSecret = String(props.getProperty("CMD_SECRET") || props.getProperty("WEBHOOK_SECRET") || "");
    if (hubUrl.indexOf("https://") !== 0 || !adminToken || !cmdSecret) return;

    var allowed = { pause: true, cancel: true, retry: true };
    var threads = GmailApp.search('in:inbox from:me "[AI-HUB-CMD]" -subject:"[AI-HUB-ACK]" is:unread', 0, 10);

    for (var t = 0; t < threads.length; t++) {
      var msgs = threads[t].getMessages();
      for (var m = 0; m < msgs.length; m++) {
        var msg = msgs[m];
        if (!msg.isUnread()) continue;
        if (String(msg.getSubject() || "").indexOf("[AI-HUB-ACK]") !== -1) {
          msg.markRead();
          continue;
        }
        if (extractEmail_(msg.getFrom()) !== owner) continue;

        var rawBody = msg.getPlainBody().split(/\r?\n(?:On .+ wrote:|-----Original Message-----)/)[0];
        var unquoted = rawBody.split(/\r?\n/).filter(function(ln) {
          return ln.trim().indexOf(">") !== 0;
        }).join("\n");

        var rawJson = extractCmdJson_(unquoted);
        if (!rawJson) continue;

        var cmdObj;
        try {
          cmdObj = JSON.parse(rawJson);
        } catch (e1) {
          continue;
        }
        if (!cmdObj || !allowed[cmdObj.action]) continue;
        if (!constantTimeEqual_(String(cmdObj.secret || ""), cmdSecret)) {
          msg.markRead();
          continue;
        }
        delete cmdObj.secret;

        try {
          var resp = UrlFetchApp.fetch(hubUrl + "/command", {
            method: "post",
            contentType: "application/json",
            headers: { Authorization: "Bearer " + adminToken },
            payload: JSON.stringify(cmdObj),
            muteHttpExceptions: true,
          });
          var code = resp.getResponseCode();
          if ((code >= 200 && code < 300) || (code >= 400 && code < 500 && code !== 429)) {
            msg.markRead();
            GmailApp.sendEmail(
              owner,
              "[AI-HUB-ACK] Command Result (" + String(cmdObj.action) + ")",
              "HTTP " + code + "\n" + resp.getContentText().slice(0, 1500)
            );
          }
        } catch (e2) {
          Logger.log("pollCommands fetch error: " + e2);
        }
      }
    }
  } finally {
    lock.releaseLock();
  }
}
