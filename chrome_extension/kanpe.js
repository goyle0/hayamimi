// Kanpe (reply hints): reads scripts/kanpe.py's local SSE stream on 8834.
// Independent of the caption code in sidepanel.js -- if kanpe.py is not
// running, this box just says so and the captions keep working.
// AI text is always put in with textContent, never innerHTML.
"use strict";

(() => {
  const KANPE = "http://127.0.0.1:8834";
  const KEEP_OLD = 3;
  const RETRY_MS = 5000;

  const box = document.getElementById("kanpe");
  const statusEl = document.getElementById("kanpe-status");
  const textEl = document.getElementById("kanpe-text");
  const timeEl = document.getElementById("kanpe-time");
  const oldEl = document.getElementById("kanpe-old");
  const autoEl = document.getElementById("kanpe-auto");
  const nowBtn = document.getElementById("kanpe-now");

  const DOWN = "カンペは止まっています";
  let es = null;
  let lastAt = null;

  function hhmmss(sec) {
    const d = sec ? new Date(sec * 1000) : new Date();
    return d.toLocaleTimeString("ja-JP", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function setStatus(state, text) {
    box.dataset.state = state;
    statusEl.textContent = text;
  }

  function showHint(ev) {
    if (ev.at && ev.at === lastAt) return;  // same hint replayed on reconnect
    lastAt = ev.at || null;
    if (textEl.textContent) {
      const li = document.createElement("li");
      li.textContent = textEl.textContent;
      li.title = timeEl.textContent;
      oldEl.prepend(li);
      while (oldEl.childElementCount > KEEP_OLD) oldEl.lastElementChild.remove();
    }
    textEl.textContent = ev.text || "";
    timeEl.textContent = hhmmss(ev.at) + " に作成" + (ev.sec != null ? "（" + ev.sec + " 秒）" : "");
  }

  function handle(ev) {
    if (ev.type === "kanpe") {
      showHint(ev);
    } else if (ev.type === "auto") {
      autoEl.checked = !!ev.on;
    } else if (ev.type === "status") {
      setStatus(ev.state || "ready", ev.text || "");
    }
  }

  function connect() {
    es = new EventSource(KANPE + "/events");
    es.onopen = () => {
      // kanpe.py sends its current status right after this
      fetch(KANPE + "/health").then((r) => r.json()).then((h) => {
        autoEl.checked = !!h.auto;
      }).catch(() => {});
    };
    es.onmessage = (e) => {
      try {
        handle(JSON.parse(e.data));
      } catch {
        // ignore a broken line
      }
    };
    es.onerror = () => {
      es.close();
      es = null;
      setStatus("down", DOWN);
      setTimeout(connect, RETRY_MS);
    };
  }

  function post(path, body) {
    return fetch(KANPE + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body ? JSON.stringify(body) : "{}",
    });
  }

  nowBtn.addEventListener("click", () => {
    post("/now").catch(() => setStatus("down", DOWN));
  });

  autoEl.addEventListener("change", () => {
    post("/auto", { on: autoEl.checked })
      .then((r) => r.json())
      .then((j) => { autoEl.checked = !!j.auto; })
      .catch(() => setStatus("down", DOWN));
  });

  setStatus("down", DOWN);
  connect();
})();
