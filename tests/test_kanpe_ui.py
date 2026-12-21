"""The kanpe box on the dashboard (scripts/subtitle_server.py) and in the Chrome
extension (chrome_extension/kanpe.js): how a half-written hint (kanpe_partial)
is shown, confirmed (kanpe) or taken back (kanpe_abort / error / lost
connection).  Runs the real browser script under node with a tiny fake DOM,
so it is skipped when node is not installed."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import subtitle_server  # noqa: E402

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

HARNESS = r"""
const fs = require("fs");
const [, , srcFile, stepsFile] = process.argv;
const els = {};
class El {
  constructor() { this.textContent = ""; this.dataset = {}; this.title = ""; this.checked = true;
                  this.kids = []; this.on = {}; }
  get childElementCount() { return this.kids.length; }
  get lastElementChild() { const k = this.kids[this.kids.length - 1];
                           return k && { remove: () => this.kids.pop() }; }
  prepend(k) { this.kids.unshift(k); }
  addEventListener(t, f) { this.on[t] = f; }
}
const sources = [];
global.document = {
  getElementById: (id) => (els[id] = els[id] || new El()),
  createElement: () => new El(),
};
global.EventSource = class { constructor(url) { this.url = url; sources.push(this); } close() { this.closed = true; } };
global.fetch = () => Promise.reject(new Error("offline"));
const timers = [];
global.setTimeout = (f) => { timers.push(f); return timers.length; };
(0, eval)(fs.readFileSync(srcFile, "utf8"));
const snap = () => ({
  text: els["kanpe-text"].textContent, time: els["kanpe-time"].textContent,
  partial: els["kanpe"].dataset.partial || null, state: els["kanpe"].dataset.state,
  status: els["kanpe-status"].textContent, old: els["kanpe-old"].kids.map((k) => k.textContent),
  sources: sources.length,
});
const out = [];
for (const step of JSON.parse(fs.readFileSync(stepsFile, "utf8"))) {
  const es = sources[sources.length - 1];
  if (step === "error") es.onerror();
  else if (step === "reconnect") timers.splice(0).forEach((f) => f());
  else es.onmessage({ data: JSON.stringify(step) });
  out.push(snap());
}
console.log(JSON.stringify(out));
"""


def _dashboard_kanpe_script():
    scripts = re.findall(r"<script>(.*?)</script>", subtitle_server.DASHBOARD_HTML, re.S)
    mine = [s for s in scripts if "const KANPE =" in s]
    assert len(mine) == 1
    return mine[0]


SOURCES = {
    "extension": lambda: open(os.path.join(ROOT, "chrome_extension", "kanpe.js"),
                              encoding="utf-8").read(),
    "dashboard": _dashboard_kanpe_script,
}


@pytest.fixture(params=sorted(SOURCES))
def run(request, tmp_path):
    src = tmp_path / "script.js"
    src.write_text(SOURCES[request.param](), encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")

    def go(steps):
        steps_file = tmp_path / "steps.json"
        steps_file.write_text(json.dumps(steps, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run([NODE, str(harness), str(src), str(steps_file)],
                           capture_output=True, text=True, encoding="utf-8", timeout=30)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)
    return go


def partial(text, at=1.0):
    return {"type": "kanpe_partial", "text": text, "at": at}


def kanpe(text, at, sec=1.2, first=0.5):
    return {"type": "kanpe", "text": text, "at": at, "sec": sec, "first_sec": first}


def test_partials_stream_into_the_hint_box_and_the_final_confirms_it(run):
    got = run([{"type": "status", "state": "thinking", "text": "カンペを作っています"},
               partial("すぐ: 「"), partial("すぐ: 「確認して"), kanpe("すぐ: 「確認して返します」", 100.0)])
    assert got[0]["text"] == "" and got[0]["partial"] is None
    assert (got[1]["text"], got[1]["partial"]) == ("すぐ: 「", "1")
    assert (got[2]["text"], got[2]["partial"]) == ("すぐ: 「確認して", "1")
    assert "作成中" in got[2]["time"]
    assert got[3]["text"] == "すぐ: 「確認して返します」" and got[3]["partial"] is None
    assert "最初の文字 0.5 秒" in got[3]["time"] and "1.2 秒" in got[3]["time"]
    assert got[3]["old"] == []


def test_a_partial_never_becomes_an_old_hint(run):
    got = run([kanpe("一つ目", 100.0), partial("二つ目の途"), kanpe("二つ目", 101.0)])
    assert got[1]["text"] == "二つ目の途" and got[1]["partial"] == "1"
    assert got[2]["old"] == ["一つ目"]            # the confirmed one, not the half-written one
    assert got[2]["text"] == "二つ目" and got[2]["partial"] is None


@pytest.mark.parametrize("taking_back", [
    {"type": "kanpe_abort", "at": 5.0},
    {"type": "status", "state": "error", "text": "claude が止まりました"},
], ids=["abort", "error-status"])
def test_a_failed_request_gives_the_old_hint_back(run, taking_back):
    got = run([kanpe("前のカンペ", 100.0), partial("書きかけの"), partial("書きかけの文"), taking_back])
    assert got[2]["partial"] == "1"
    assert got[3]["partial"] is None
    assert got[3]["text"] == "前のカンペ"          # nothing half-written is left behind
    assert "前のカンペ" not in got[3]["old"] and got[3]["old"] == []
    assert "作成" in got[3]["time"] and "作成中" not in got[3]["time"]


def test_a_failure_with_no_earlier_hint_leaves_the_box_empty(run):
    got = run([partial("書きかけ"), {"type": "kanpe_abort", "at": 5.0},
               {"type": "status", "state": "error", "text": "claude が止まりました"}])
    assert got[1]["text"] == "" and got[1]["partial"] is None and got[1]["time"] == ""
    assert got[2]["state"] == "error"


def test_lost_connection_drops_the_partial_and_reconnect_does_not_double_the_hint(run):
    got = run([kanpe("確定済み", 100.0), partial("書きかけ"), "error", "reconnect",
               {"type": "status", "state": "ready", "text": "待機中"},
               kanpe("確定済み", 100.0)])        # the server replays its latest hint on connect
    assert got[2]["partial"] is None and got[2]["text"] == "確定済み"
    assert got[2]["state"] == "down"
    assert got[3]["sources"] == 2                  # reconnected
    assert got[5]["old"] == [] and got[5]["text"] == "確定済み"


def test_a_hint_without_first_sec_still_shows_its_time(run):
    got = run([{"type": "kanpe", "text": "古い形", "at": 100.0, "sec": 2.5}])
    assert "（2.5 秒）" in got[0]["time"] and "最初の文字" not in got[0]["time"]


def test_hint_text_is_never_put_in_as_html():
    for name, load in SOURCES.items():
        code = load()
        assert not re.search(r"\.innerHTML|insertAdjacentHTML|document\.write", code), name
