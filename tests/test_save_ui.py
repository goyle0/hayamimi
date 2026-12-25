"""The "save" button in the Chrome extension's side panel
(chrome_extension/sidepanel.js): it writes every line of the shown tab -- the
same text as "copy" -- to a .txt download named after the time and the tab.
Runs the real browser script under node with a tiny fake DOM, so it is skipped
when node is not installed."""
import json
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "chrome_extension", "sidepanel.js")

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
const [, , srcFile, stepsFile] = process.argv;
const els = {};
const clicks = [];
const blobs = {};
class El {
  constructor(tag) { this.tag = tag; this.textContent = ""; this.dataset = {}; this.kids = [];
                     this.on = {}; this.hidden = false; this.className = "";
                     this.scrollTop = 0; this.scrollHeight = 0; this.clientHeight = 0;
                     this.style = { setProperty() {} };
                     this.classList = { add: () => {}, remove: () => {} }; }
  has(cls) { return this.className.split(/\s+/).includes(cls); }
  get childElementCount() { return this.kids.length; }
  get firstElementChild() { const k = this.kids[0]; return k && { remove: () => this.kids.shift() }; }
  appendChild(k) { this.kids.push(k); return k; }
  append(...ks) { ks.forEach((k) => this.kids.push(k)); }
  replaceChildren() { this.kids = []; }
  querySelector(sel) { const k = this.kids.find((x) => x.has && x.has(sel.slice(1)));
                       return k && Object.assign(k, { remove: () => { this.kids = this.kids.filter((x) => x !== k); } }); }
  querySelectorAll(sel) { return this.kids.filter((x) => x.has && x.has(sel.slice(1))); }
  addEventListener(t, f) { this.on[t] = f; }
  setAttribute() {}
  click() { clicks.push({ download: this.download, href: this.href }); }
}
for (const id of ["feed-live", "feed-refined"]) {
  const feed = (els[id] = new El("div"));
  const p = new El("p"); p.className = "empty"; p.textContent = "(empty)";
  feed.appendChild(p);
}
global.document = {
  getElementById: (id) => (els[id] = els[id] || new El("div")),
  createElement: (tag) => new El(tag),
  createTextNode: (t) => ({ textContent: t }),
  documentElement: new El("html"),
};
const sources = [];
global.EventSource = class { constructor(url) { this.url = url; sources.push(this); } close() {} };
global.Blob = class { constructor(parts, opts) { this.text = parts.join(""); this.type = opts.type; } };
let n = 0;
URL.createObjectURL = (b) => { const u = "blob:" + (++n); blobs[u] = b; return u; };
URL.revokeObjectURL = () => {};
global.setTimeout = () => 0;
global.clearTimeout = () => {};
(0, eval)(fs.readFileSync(srcFile, "utf8"));
const out = [];
for (const step of JSON.parse(fs.readFileSync(stepsFile, "utf8"))) {
  if (step === "save") {
    const before = clicks.length;
    els["save"].on.click();
    const c = clicks.length > before ? clicks[clicks.length - 1] : null;
    out.push({ download: c && c.download, text: c && blobs[c.href].text,
               type: c && blobs[c.href].type, toast: els["toast"].textContent });
  } else if (step === "tab-refined") {
    els["tab-refined"].on.click();
  } else {
    sources[sources.length - 1].onmessage({ data: JSON.stringify(step) });
  }
}
console.log(JSON.stringify(out));
"""


@pytest.fixture
def run(tmp_path):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")

    def go(steps):
        steps_file = tmp_path / "steps.json"
        steps_file.write_text(json.dumps(steps, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run([NODE, str(harness), SRC, str(steps_file)],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)
    return go


NAME = r"早耳字幕_\d{{8}}-\d{{6}}_{tab}\.txt"
TIME = r"\[\d{2}:\d{2}:\d{2}\] "


def test_save_writes_every_shown_caption_line_with_its_translation(run):
    got = run([{"type": "final", "text": "来週の打ち合わせは何時ですか", "speaker": "相手"},
               {"type": "translation", "lang": "en", "text": "What time is the meeting?"},
               {"type": "final", "text": "十時でお願いします", "speaker": "自分"},
               "save"])[0]
    assert re.fullmatch(NAME.format(tab="字幕"), got["download"])
    assert got["type"] == "text/plain;charset=utf-8"
    lines = got["text"].split("\n")
    assert re.fullmatch(TIME + "相手: 来週の打ち合わせは何時ですか", lines[0])
    assert lines[1] == "  →en What time is the meeting?"
    assert re.fullmatch(TIME + "自分: 十時でお願いします", lines[2])
    assert lines[3:] == [""]                       # ends with one newline
    assert "保存しました" in got["toast"]


def test_save_on_the_refined_tab_writes_the_refined_lines(run):
    got = run([{"type": "final", "text": "字幕の行"},
               {"type": "refine", "text": "清書の行"},
               "tab-refined", "save"])[0]
    assert re.fullmatch(NAME.format(tab="清書"), got["download"])
    assert "清書の行" in got["text"] and "字幕の行" not in got["text"]


def test_nothing_to_save_downloads_nothing(run):
    got = run(["save"])[0]
    assert got["download"] is None
    assert got["toast"] == "保存する字幕がありません"
