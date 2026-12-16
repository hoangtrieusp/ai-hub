function doPost(e) {
  const props = PropertiesService.getScriptProperties();
  const payload = JSON.parse(e.postData.contents || "{}");
  if (!payload.secret || payload.secret !== props.getProperty("WEBHOOK_SECRET")) {
    return ContentService.createTextOutput("Forbidden").setMimeType(ContentService.MimeType.TEXT);
  }
  const owner = Session.getEffectiveUser().getEmail();
  const body = "Timestamp: " + payload.timestamp + "\n\n" + JSON.stringify(payload.data, null, 2);
  GmailApp.sendEmail(owner, payload.subject || "[AI-HUB] Notification", body);
  return ContentService.createTextOutput("OK").setMimeType(ContentService.MimeType.TEXT);
}

function pollCommands() {
  const props = PropertiesService.getScriptProperties();
  const owner = Session.getEffectiveUser().getEmail().toLowerCase();
  const threads = GmailApp.search('in:inbox subject:"[AI-HUB]" is:unread', 0, 10);

  for (const thread of threads) {
    for (const msg of thread.getMessages()) {
      if (!msg.isUnread()) continue;
      if (msg.getFrom().toLowerCase().indexOf(owner) === -1) continue;
      const text = msg.getPlainBody();
      const match = text.match(/\[AI-HUB-CMD\]\s*(\{[\s\S]*?\})/);
      if (!match) continue;

      const resp = UrlFetchApp.fetch(props.getProperty("AI_HUB_URL") + "/command", {
        method: "post",
        contentType: "application/json",
        headers: { Authorization: "Bearer " + props.getProperty("AI_HUB_ADMIN_TOKEN") },
        payload: match[1],
        muteHttpExceptions: true,
      });
      thread.reply("Executed [AI-HUB-CMD]: " + resp.getContentText());
      msg.markRead();
    }
  }
}
