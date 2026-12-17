"""Tests for scripts/kanpe.py (live reply hints).  No real claude, no network
beyond 127.0.0.1: a tiny Python script stands in for the claude CLI."""
import json
import os
import sys
import textwrap
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

import kanpe  # noqa: E402

FAKE_CLAUDE = textwrap.dedent("""
    import json, os, sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    print(json.dumps({"type": "system", "subtype": "init"}), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        text = msg["message"]["content"]
        if mode == "die":
            sys.exit(1)
        if mode == "error":
            print(json.dumps({"type": "result", "is_error": True, "result": "boom"}), flush=True)
            continue
        print("not json", flush=True)
        print(json.dumps({"type": "assistant", "message": {}}), flush=True)
        out = "pid=%d 案: %s" % (os.getpid(), text.splitlines()[-1])
        print(json.dumps({"type": "result", "is_error": False, "result": out},
                         ensure_ascii=False), flush=True)
""")


@pytest.fixture
def fake_claude(tmp_path):
    path = tmp_path / "fake_claude.py"
    path.write_text(FAKE_CLAUDE, encoding="utf-8")

    def command(mode="ok"):
        return [sys.executable, str(path), mode]
    return command


# ---------------------------------------------------------------- trigger
def test_trigger_waits_for_quiet_gap_and_new_caption():
    t = kanpe.Trigger(quiet=2.0, gap=8.0)
    assert not t.due(100.0, 0)            # nothing heard yet
    t.on_final(100.0)
    assert not t.due(101.0, 1)            # still talking (quiet < 2 s)
    assert t.due(102.0, 1)                # 2 s of quiet -> due
    t.mark_request(102.0, 1)
    assert not t.due(120.0, 1)            # no new caption since the request
    t.on_final(104.0)
    assert not t.due(106.5, 2)            # new caption, but < 8 s since request
    assert t.due(110.0, 2)                # gap passed -> due again


def test_trigger_auto_off_never_due():
    t = kanpe.Trigger(quiet=0, gap=0)
    t.on_final(1.0)
    t.auto = False
    assert not t.due(50.0, 1)


# ---------------------------------------------------------------- captions
def test_parse_sse_reads_data_events_and_skips_noise():
    lines = [
        ": comment\n",
        'data: {"type": "partial", "text": "あ"}\n',
        "\n",
        "data: not-json\n",
        "\n",
        'data: {"type": "final",\r\n',
        'data: "text": "こんにちは"}\r\n',
        "\r\n",
        'data: {"type": "final", "text": "末尾"}',
    ]
    events = list(kanpe.parse_sse(lines))
    assert events == [
        {"type": "partial", "text": "あ"},
        {"type": "final", "text": "こんにちは"},
        {"type": "final", "text": "末尾"},
    ]


def test_caption_buffer_keeps_recent_lines_within_limits():
    b = kanpe.CaptionBuffer(max_lines=3, max_chars=10)
    for s in ["", "  ", "aaaa", "bbbb", "cccc", "dddd"]:
        b.add(s)
    seq, text = b.snapshot()
    assert seq == 4                       # blanks are ignored
    assert text == "cccc\ndddd"           # 3 lines would be 12 chars > 10


def test_only_final_captions_are_kept():
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(None), clock=lambda: 5.0)
    app.handle_caption({"type": "partial", "text": "途中"})
    app.handle_caption({"type": "final", "text": "確定"})
    assert app.buffer.snapshot() == (1, "確定")
    assert app.trigger.last_final_at == 5.0


def test_speaker_label_prefixes_caption_lines():
    # --input mix publishes speaker 自分 / 相手; other inputs send "" (or none)
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(None), clock=lambda: 5.0)
    app.handle_caption({"type": "final", "text": "見積もりはいつ出ますか", "speaker": "相手"})
    app.handle_caption({"type": "final", "text": "確認します", "speaker": "自分"})
    app.handle_caption({"type": "final", "text": "印なし", "speaker": ""})
    app.handle_caption({"type": "final", "text": "speaker なし"})
    assert app.buffer.snapshot() == (
        4, "相手: 見積もりはいつ出ますか\n自分: 確認します\n印なし\nspeaker なし")


def test_own_lines_alone_do_not_auto_trigger():
    b = kanpe.CaptionBuffer()
    t = kanpe.Trigger(quiet=0.0, gap=0.0)
    b.add("質問です", "相手")
    t.on_final(1.0)
    assert t.due(2.0, b.other_seq)
    t.mark_request(2.0, b.seq)
    b.add("はい、答えます", "自分")       # only the user spoke since the request
    t.on_final(3.0)
    assert not t.due(4.0, b.other_seq)
    b.add("もう一つ質問です", "相手")
    t.on_final(5.0)
    assert t.due(6.0, b.other_seq)
    t.mark_request(6.0, b.seq)
    b.add("印のない行")                    # unlabeled input: triggers as before
    t.on_final(7.0)
    assert t.due(8.0, b.other_seq)


def test_prompt_explains_self_and_other_labels():
    prompt = kanpe.PROMPT_FILE.read_text(encoding="utf-8")
    assert "自分: " in prompt and "相手: " in prompt
    assert "自分の発言には返事を作りません" in prompt
    assert "印が無い行" in prompt


# ---------------------------------------------------------------- claude worker
def test_worker_returns_result_and_restarts_every_n(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=2, timeout=20)
    try:
        r1 = w.ask("直近の字幕:\n質問1")
        r2 = w.ask("直近の字幕:\n質問2")
        r3 = w.ask("直近の字幕:\n質問3")
    finally:
        w.stop()
    assert r1.endswith("案: 質問1") and r3.endswith("案: 質問3")
    pid = lambda r: r.split()[0]  # noqa: E731
    assert pid(r1) == pid(r2)              # same long-lived process
    assert pid(r3) != pid(r2)              # restarted after 2 asks
    assert w.starts == 2
    assert w.cwd and os.path.isdir(w.cwd)  # runs in its own empty folder


def test_worker_warm_starts_without_asking(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude(), timeout=20)
    try:
        w.warm()
        assert w.starts == 1 and w.asks == 0
        w.ask("x")
        assert w.starts == 1               # the warm process was reused
    finally:
        w.stop()


def test_worker_reports_error_result_and_death(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude("error"), timeout=20)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            w.ask("x")
    finally:
        w.stop()
    w = kanpe.ClaudeWorker(fake_claude("die"), timeout=20)
    with pytest.raises(RuntimeError, match="止まりました"):
        w.ask("x")
    w.stop()


def test_worker_without_claude_says_so(tmp_path):
    w = kanpe.ClaudeWorker(None)
    with pytest.raises(RuntimeError, match="見つかりません"):
        w.ask("x")
    missing = kanpe.ClaudeWorker([str(tmp_path / "no-such-claude.exe")], cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match="起動できませんでした"):
        missing.ask("x")


def test_default_command_uses_absolute_prompt_path(monkeypatch):
    monkeypatch.setattr(kanpe.shutil, "which", lambda name: r"C:\bin\claude.exe")
    cmd = kanpe.default_command(kanpe.Path("scripts") / "kanpe_prompt.txt")
    i = cmd.index("--system-prompt-file")
    assert os.path.isabs(cmd[i + 1])
    assert "--bare" not in cmd
    assert cmd[cmd.index("--input-format") + 1] == "stream-json"
    monkeypatch.setattr(kanpe.shutil, "which", lambda name: None)
    assert kanpe.default_command(kanpe.Path("x")) is None


def test_request_once_publishes_hint_and_status(fake_claude):
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(fake_claude(), timeout=20))
    q = app.hub.subscribe()
    app.handle_caption({"type": "final", "text": "いつ頃できますか"})
    try:
        app.request_once()
    finally:
        app.worker.stop()
    events = [q.get_nowait() for _ in range(q.qsize())]
    kinds = [(e["type"], e.get("state")) for e in events]
    assert ("status", "thinking") in kinds and ("status", "ready") in kinds
    hint = next(e for e in events if e["type"] == "kanpe")
    assert hint["text"].endswith("案: いつ頃できますか")
    assert "at" in hint and "sec" in hint


def test_request_once_without_claude_publishes_error():
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(None))
    app.handle_caption({"type": "final", "text": "質問"})
    app.request_once()
    assert app.hub.status["state"] == "error"
    assert app.hub.latest is None


# ---------------------------------------------------------------- HTTP
@pytest.fixture
def served():
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(None))
    server = ThreadingHTTPServer(("127.0.0.1", 0), kanpe.make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:%d" % server.server_address[1]
    yield app, base
    app.stopping.set()
    server.shutdown()
    server.server_close()


def _post(url, body=None, origin=None):
    data = json.dumps(body).encode() if body is not None else b""
    headers = {"Content-Type": "application/json"}
    if origin:
        headers["Origin"] = origin
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.headers, json.loads(r.read())


def _get(url, origin=None):
    req = urllib.request.Request(url, headers={"Origin": origin} if origin else {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.headers, json.loads(r.read())


def test_http_health_now_auto_and_cors(served):
    app, base = served
    with urllib.request.urlopen(base + "/health", timeout=5) as r:
        assert "Access-Control-Allow-Origin" not in r.headers  # no Origin, no echo
        health = json.loads(r.read())
    assert health["ok"] is True and health["auto"] is True

    headers, body = _post(base + "/now")       # no Origin (curl) -> allowed
    assert body == {"ok": True} and app.manual.is_set()
    assert "Access-Control-Allow-Origin" not in headers

    q = app.hub.subscribe()
    _, body = _post(base + "/auto", {"on": False})
    assert body["auto"] is False and app.trigger.auto is False
    _, body = _post(base + "/auto")            # no body -> toggle
    assert body["auto"] is True
    autos = [e for e in [q.get_nowait() for _ in range(q.qsize())] if e["type"] == "auto"]
    assert [e["on"] for e in autos] == [False, True]
    assert app.hub.status["type"] == "status"  # auto changes do not replace the status

    req = urllib.request.Request(base + "/now", method="OPTIONS")
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 204
        assert "POST" in r.headers["Access-Control-Allow-Methods"]

    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(base + "/nope", timeout=5)
    assert e.value.code == 404


def test_caption_origins_from_caption_url():
    assert kanpe.caption_origins("http://127.0.0.1:8833/events") == {
        "http://127.0.0.1:8833", "http://localhost:8833"}
    assert kanpe.caption_origins("http://localhost:9000/events") == {
        "http://127.0.0.1:9000", "http://localhost:9000"}


@pytest.mark.parametrize("origin", [
    "chrome-extension://abcdefghijklmnopabcdefghijklmnop",
    "http://localhost:8833",
    "http://127.0.0.1:8833",
])
def test_http_allowed_origin_is_echoed(served, origin):
    app, base = served
    headers, health = _get(base + "/health", origin)
    assert health["ok"] is True
    assert headers["Access-Control-Allow-Origin"] == origin
    assert "Origin" in headers["Vary"]

    headers, body = _post(base + "/now", origin=origin)
    assert body == {"ok": True} and app.manual.is_set()
    assert headers["Access-Control-Allow-Origin"] == origin

    req = urllib.request.Request(base + "/now", method="OPTIONS",
                                 headers={"Origin": origin})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 204
        assert r.headers["Access-Control-Allow-Origin"] == origin


@pytest.mark.parametrize("origin", [
    "https://evil.example",
    "http://localhost:8834",       # not the caption server's port
    "http://localhost:88330",
    "null",
])
def test_http_foreign_origin_is_refused(served, origin):
    app, base = served
    headers, _ = _get(base + "/health", origin)
    assert "Access-Control-Allow-Origin" not in headers
    assert "Origin" in headers["Vary"]

    for path, body in (("/now", None), ("/auto", {"on": False})):
        with pytest.raises(urllib.error.HTTPError) as e:
            _post(base + path, body, origin=origin)
        assert e.value.code == 403
        assert "Access-Control-Allow-Origin" not in e.value.headers
    assert not app.manual.is_set()
    assert app.trigger.auto is True

    req = urllib.request.Request(base + "/now", method="OPTIONS",
                                 headers={"Origin": origin})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert "Access-Control-Allow-Origin" not in r.headers


def test_http_events_cors_follows_origin(served):
    app, base = served
    for origin, expect in (("http://localhost:8833", "http://localhost:8833"),
                           ("https://evil.example", None)):
        req = urllib.request.Request(base + "/events", headers={"Origin": origin})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.headers.get("Access-Control-Allow-Origin") == expect


def test_http_events_streams_status_then_latest_hint(served):
    app, base = served
    app.hub.publish({"type": "kanpe", "text": "返事の案", "at": 1.0})
    with urllib.request.urlopen(base + "/events", timeout=5) as r:
        assert r.headers["Content-Type"].startswith("text/event-stream")
        got = []
        for ev in kanpe.parse_sse(b.decode("utf-8") for b in r):
            got.append(ev)
            if len(got) == 2:
                break
    assert got[0]["type"] == "status"
    assert got[1] == {"type": "kanpe", "text": "返事の案", "at": 1.0}


def test_server_binds_localhost_only():
    assert kanpe.HOST == "127.0.0.1"


def test_caption_loop_end_to_end_with_fake_sse(fake_claude):
    """Captions from a fake 8833 -> automatic hint, with short timings."""
    from http.server import BaseHTTPRequestHandler

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in [{"type": "partial", "text": "い"},
                       {"type": "final", "text": "いつ届きますか"}]:
                self.wfile.write(("data: " + json.dumps(ev, ensure_ascii=False) + "\n\n").encode())
                self.wfile.flush()
            time.sleep(5)

    fake = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    fake.daemon_threads = True
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(fake_claude(), timeout=20),
                         caption_url="http://127.0.0.1:%d/events" % fake.server_address[1])
    app.trigger.quiet = 0.2
    app.trigger.gap = 0.2
    threading.Thread(target=app.caption_loop, daemon=True).start()
    threading.Thread(target=app.ask_loop, daemon=True).start()
    try:
        deadline = time.monotonic() + 15
        while app.hub.latest is None and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        app.stopping.set()
        app.worker.stop()
        fake.shutdown()
        fake.server_close()
    assert app.hub.latest is not None
    assert app.hub.latest["text"].endswith("案: いつ届きますか")
