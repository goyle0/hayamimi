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
    import json, os, sys, time
    mode = sys.argv[1] if len(sys.argv) > 1 else "ok"
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    print(json.dumps({"type": "system", "subtype": "init"}), flush=True)
    gated = False
    for line in sys.stdin:
        msg = json.loads(line)
        text = msg["message"]["content"]
        if mode == "gate" and not gated:
            # answer the first message only once the test creates the file argv[2]
            gated = True
            while not os.path.exists(sys.argv[2]):
                time.sleep(0.02)
        if mode == "hang":
            time.sleep(600)
        if mode == "die":
            sys.exit(1)
        if mode == "error":
            print(json.dumps({"type": "result", "is_error": True, "result": "boom"}), flush=True)
            continue
        if mode.startswith("stream"):
            # what `claude --include-partial-messages` prints (shape seen on 2.1.353)
            def ev(e, **kw):
                print(json.dumps(dict({"type": "stream_event", "event": e,
                                       "parent_tool_use_id": None}, **kw),
                                 ensure_ascii=False), flush=True)
            ev({"type": "message_start", "message": {"role": "assistant"}})
            ev({"type": "content_block_start", "index": 0,
                "content_block": {"type": "thinking", "thinking": ""}})
            ev({"type": "content_block_delta", "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "", "estimated_tokens": 50}})
            ev({"type": "content_block_stop", "index": 0})
            ev({"type": "content_block_start", "index": 1,
                "content_block": {"type": "text", "text": ""}})
            last = text.splitlines()[-1]
            for piece in ["案: ", last[:2], last[2:]]:
                ev({"type": "content_block_delta", "index": 1,
                    "delta": {"type": "text_delta", "text": piece}})
                time.sleep(0.05)
            # a sub-agent's text must not leak into the hint
            ev({"type": "content_block_delta", "index": 1,
                "delta": {"type": "text_delta", "text": "余計"}}, parent_tool_use_id="toolu_x")
            if mode == "stream_error":
                print(json.dumps({"type": "result", "is_error": True, "result": "boom"}), flush=True)
                continue
            if mode == "stream_die":
                sys.exit(1)
            ev({"type": "content_block_stop", "index": 1})
            print(json.dumps({"type": "assistant", "message": {}}), flush=True)
            print(json.dumps({"type": "result", "is_error": False,
                              "result": "案: " + last + "\\n"}, ensure_ascii=False), flush=True)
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
def test_worker_returns_result_and_replaces_the_process_at_twice_restart_every(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=2, timeout=20)
    try:
        r = [w.ask("直近の字幕:\n質問%d" % i) for i in range(1, 6)]
    finally:
        w.stop()
    assert r[0].endswith("案: 質問1") and r[4].endswith("案: 質問5")
    pid = lambda x: x.split()[0]  # noqa: E731
    assert len({pid(x) for x in r[:4]}) == 1   # no spare asked for: the same process, up to 2x
    assert pid(r[4]) != pid(r[3])              # the cap: replaced on the spot
    assert w.starts == 2
    assert w.cwd and os.path.isdir(w.cwd)      # runs in its own empty folder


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


# ---------------------------------------------------------------- streaming hint
def _drain(q):
    return [q.get_nowait() for _ in range(q.qsize())]


def test_new_timing_constants_drive_the_default_trigger():
    # answer soon after the other person stops, but not more than every 3 s
    assert kanpe.QUIET_SEC == 0.7 and kanpe.MIN_GAP_SEC == 3.0
    t = kanpe.Trigger()
    t.on_final(100.0)
    assert not t.due(100.5, 1)            # 0.5 s of quiet is not enough
    assert t.due(100.8, 1)                # 0.7 s of quiet -> due
    t.mark_request(100.8, 1)
    t.on_final(101.0)
    assert not t.due(102.9, 2)            # new caption, but < 3 s since request
    assert t.due(103.9, 2)                # 3 s gap passed -> due again


def test_default_command_asks_for_partial_messages(monkeypatch):
    monkeypatch.setattr(kanpe.shutil, "which", lambda name: r"C:\bin\claude.exe")
    cmd = kanpe.default_command(kanpe.Path("kanpe_prompt.txt"))
    assert "--include-partial-messages" in cmd
    assert cmd[cmd.index("--output-format") + 1] == "stream-json"


def test_worker_passes_growing_text_to_on_partial(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude("stream"), timeout=20)
    seen = []
    try:
        result = w.ask("直近の字幕:\nいつ頃できますか", on_partial=seen.append)
    finally:
        w.stop()
    assert seen == ["案: ", "案: いつ", "案: いつ頃できますか"]   # whole text so far, in order
    assert result == "案: いつ頃できますか"                       # the final result, trimmed
    # without a callback the same stream still returns the result
    w = kanpe.ClaudeWorker(fake_claude("stream"), timeout=20)
    try:
        assert w.ask("直近の字幕:\nあ") == "案: あ"
    finally:
        w.stop()


def test_request_once_publishes_partials_then_one_kanpe(fake_claude):
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(fake_claude("stream"), timeout=20))
    app.partial_interval = 0.0            # no thinning here; thinning has its own test
    app.handle_caption({"type": "final", "text": "いつ頃できますか"})
    q = app.hub.subscribe()
    _drain(q)                             # the "starting" status sent on connect
    try:
        app.request_once()
    finally:
        app.worker.stop()
    events = _drain(q)
    types = [e["type"] for e in events]
    assert types.count("kanpe") == 1 and "kanpe_abort" not in types
    partials = [e for e in events if e["type"] == "kanpe_partial"]
    assert [p["text"] for p in partials] == ["案: ", "案: いつ", "案: いつ頃できますか"]
    assert all("at" in p for p in partials)
    # every partial comes after "thinking" and before the confirmed kanpe, which comes before "ready"
    assert types.index("kanpe_partial") > types.index("status")
    assert max(i for i, t in enumerate(types) if t == "kanpe_partial") < types.index("kanpe")
    final = next(e for e in events if e["type"] == "kanpe")
    assert final["text"] == "案: いつ頃できますか"
    assert isinstance(final["first_sec"], float) and 0 <= final["first_sec"] <= final["sec"]
    assert [e["state"] for e in events if e["type"] == "status"] == ["thinking", "ready"]
    assert app.hub.latest is final


def test_partials_are_not_replayed_to_a_screen_opened_later():
    hub = kanpe.Hub()
    hub.publish({"type": "kanpe_partial", "text": "途中の文", "at": 1.0})
    hub.publish({"type": "kanpe", "text": "確定した文", "at": 2.0})
    hub.publish({"type": "kanpe_partial", "text": "次の途中", "at": 3.0})
    late = hub.subscribe()
    got = _drain(late)
    assert [e["type"] for e in got] == ["status", "kanpe"]   # only the confirmed one
    assert got[1]["text"] == "確定した文"


class ScriptedWorker:
    """Stands in for ClaudeWorker: calls on_partial at chosen clock times."""

    def __init__(self, clock, steps, error=None, result="確定"):
        self.clock, self.steps, self.error, self.result = clock, steps, error, result
        self.command = ["x"]

    def ask(self, text, on_partial=None):
        for at, partial in self.steps:
            self.clock[0] = at
            on_partial(partial)
        if self.error:
            raise RuntimeError(self.error)
        return self.result

    def warm(self):
        pass


def test_partials_are_thinned_to_one_per_interval():
    clock = [0.0]
    steps = [(0.00, "a"), (0.03, "ab"), (0.06, "abc"), (0.12, "abcd"),
             (0.15, "abcde"), (0.20, "abcdef"), (0.24, "abcdefg")]
    app = kanpe.KanpeApp(ScriptedWorker(clock, steps))
    app.mono = lambda: clock[0]
    app.partial_interval = 0.12
    app.handle_caption({"type": "final", "text": "質問"})
    q = app.hub.subscribe()
    app.request_once()
    events = _drain(q)
    sent = [e["text"] for e in events if e["type"] == "kanpe_partial"]
    assert sent == ["a", "abcd", "abcdefg"]      # the first at once, then >= 0.12 s apart
    final = next(e for e in events if e["type"] == "kanpe")
    assert final["text"] == "確定"               # the confirmed text is never thinned
    assert final["first_sec"] == 0.0


@pytest.mark.parametrize("error", ["claude がエラーを返しました: boom",
                                   "claude の返事が時間内に来ませんでした",
                                   "claude が止まりました"])
def test_failure_after_partials_leaves_no_confirmed_hint(error):
    clock = [0.0]
    app = kanpe.KanpeApp(ScriptedWorker(clock, [(0.0, "途中まで"), (0.5, "途中までの文")], error=error))
    app.mono = lambda: clock[0]
    app.handle_caption({"type": "final", "text": "質問"})
    q = app.hub.subscribe()
    app.request_once()
    events = _drain(q)
    types = [e["type"] for e in events]
    assert "kanpe" not in types and app.hub.latest is None
    assert types.index("kanpe_partial") < types.index("kanpe_abort")
    assert types.index("kanpe_abort") < len(types) - 1 - types[::-1].index("status")
    assert app.hub.status["state"] == "error" and app.hub.status["text"] == error
    assert app.busy is False


def test_failure_before_any_partial_sends_no_abort():
    app = kanpe.KanpeApp(ScriptedWorker([0.0], [], error="claude が止まりました"))
    app.handle_caption({"type": "final", "text": "質問"})
    q = app.hub.subscribe()
    app.request_once()
    types = [e["type"] for e in _drain(q)]
    assert "kanpe_abort" not in types and "kanpe_partial" not in types
    assert app.hub.status["state"] == "error"


@pytest.mark.parametrize("mode", ["stream_error", "stream_die"])
def test_real_process_failing_midway_publishes_abort_and_error(fake_claude, mode):
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(fake_claude(mode), timeout=20))
    app.partial_interval = 0.0
    app.handle_caption({"type": "final", "text": "いつ頃できますか"})
    q = app.hub.subscribe()
    try:
        app.request_once()
    finally:
        app.worker.stop()
    types = [e["type"] for e in _drain(q)]
    assert "kanpe_partial" in types and "kanpe_abort" in types and "kanpe" not in types
    assert app.hub.status["state"] == "error" and app.hub.latest is None


def test_second_request_after_a_failure_streams_again(fake_claude):
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(fake_claude("stream_die"), timeout=20))
    app.partial_interval = 0.0
    app.handle_caption({"type": "final", "text": "一つ目"})
    app.request_once()
    assert app.hub.status["state"] == "error"
    app.worker.command = fake_claude("stream")      # a fresh, healthy process
    app.handle_caption({"type": "final", "text": "二つ目"})
    q = app.hub.subscribe()
    try:
        app.request_once()
    finally:
        app.worker.stop()
    events = _drain(q)
    assert [e["type"] for e in events].count("kanpe") == 1
    assert app.hub.status["state"] == "ready"


# ---------------------------------------------------------------- spare process
def _pid(answer):
    return answer.split()[0]


def _wait_until(cond, what, sec=15.0):
    end = time.monotonic() + sec
    while not cond():
        assert time.monotonic() < end, what
        time.sleep(0.01)


def test_effort_low_is_in_the_start_command(monkeypatch):
    monkeypatch.setattr(kanpe.shutil, "which", lambda name: r"C:\bin\claude.exe")
    assert kanpe.EFFORT == "low"
    cmd = kanpe.default_command(kanpe.Path("kanpe_prompt.txt"))
    assert cmd[cmd.index("--effort") + 1] == "low"
    assert cmd[cmd.index("--model") + 1] == "haiku"


def test_old_process_answers_until_the_spare_is_ready_then_the_spare_takes_over(fake_claude, tmp_path):
    gate = tmp_path / "gate"
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=2, timeout=20)
    try:
        a1, a2 = w.ask("直近の字幕:\n質問1"), w.ask("直近の字幕:\n質問2")
        old = w.proc
        assert _pid(a1) == _pid(a2) and w.asks == 2
        w.command = fake_claude("gate") + [str(gate)]   # the spare can not answer yet
        w.warm()                                          # time to replace: prepares in the background
        _wait_until(lambda: w.starts == 2, "the spare was not started")
        a3 = w.ask("直近の字幕:\n質問3")                  # still the old process, no waiting
        assert _pid(a3) == _pid(a2) and w.proc is old and w.spare is None
        gate.write_text("go")                             # the spare answers its warm-up now
        w.wait_background()
        assert w.spare is not None and w.proc is old      # ready, but not switched yet
        spare = w.spare[0]
        a4 = w.ask("直近の字幕:\n質問4")                  # the switch happens at the head of this ask
        assert _pid(a4) != _pid(a3) and a4.endswith("案: 質問4")   # warm-up answer not mixed in
        assert w.proc is spare and w.spare is None and w.asks == 1
        w.wait_background()
        assert old.poll() is not None                     # the old process was shut down
        assert w.starts == 2
    finally:
        w.stop()


def test_switching_to_the_spare_does_not_wait_for_the_old_process_to_end(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=1, timeout=20)
    release = threading.Event()
    gave_up = []
    real_shut = w._shut
    try:
        a1 = w.ask("直近の字幕:\n質問1")
        w.warm()
        w.wait_background()
        assert w.spare is not None
        old = w.proc

        def slow_shut(proc):
            if proc is old:                               # the old claude takes its time to end
                gave_up.append(not release.wait(10))
            real_shut(proc)

        w._shut = slow_shut
        a2 = w.ask("直近の字幕:\n質問2")                  # answered while the old one is still ending
        assert _pid(a2) != _pid(a1)
        release.set()
        w.wait_background()
        assert gave_up == [False] and old.poll() is not None
    finally:
        release.set()
        w.stop()


@pytest.mark.parametrize("broken", ["die", "missing"])
def test_failed_spare_is_dropped_and_tried_again_by_the_next_warm(fake_claude, tmp_path, broken):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=1, timeout=20)
    try:
        a1 = w.ask("直近の字幕:\n質問1")
        good = w.command
        w.command = (fake_claude("die") if broken == "die"
                     else [str(tmp_path / "no-such-claude.exe")])
        w.warm()
        w.wait_background()
        assert w.spare is None                           # dropped
        a2 = w.ask("直近の字幕:\n質問2")                  # the current process still answers
        assert _pid(a2) == _pid(a1) and a2.endswith("案: 質問2")
        w.command = good
        w.warm()                                          # a later warm() tries again
        w.wait_background()
        assert w.spare is not None
        a3 = w.ask("直近の字幕:\n質問3")
        assert _pid(a3) != _pid(a2)
    finally:
        w.stop()


def test_cap_replaces_on_the_spot_when_no_spare_came(fake_claude, tmp_path):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=1, timeout=20)
    try:
        a1 = w.ask("直近の字幕:\n質問1")
        w.command = fake_claude("gate") + [str(tmp_path / "never")]   # a spare that never answers
        w.warm()
        a2 = w.ask("直近の字幕:\n質問2")                  # asks == 1 < 2: still the old one
        assert _pid(a2) == _pid(a1)
        w.command = fake_claude()
        a3 = w.ask("直近の字幕:\n質問3")                  # asks == 2 == 2 * restart_every: now
        assert _pid(a3) != _pid(a2) and a3.endswith("案: 質問3")
        assert w.asks == 1
    finally:
        w.stop()


def test_stop_shuts_down_the_current_process_and_a_spare_that_is_waiting(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=1, timeout=20)
    w.ask("直近の字幕:\n質問1")
    w.warm()
    w.wait_background()
    current, waiting = w.proc, w.spare[0]
    assert current.poll() is None and waiting.poll() is None
    w.stop()
    assert current.poll() is not None and waiting.poll() is not None
    assert w.proc is None and w.spare is None


def test_stop_shuts_down_a_spare_that_is_still_warming_up(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude(), restart_every=1, timeout=20)
    w.ask("直近の字幕:\n質問1")
    current = w.proc
    w.command = fake_claude("hang")                       # a spare that never answers its warm-up
    w.warm()
    _wait_until(lambda: w._spare_proc is not None, "the spare did not start")
    warming = w._spare_proc
    assert warming.poll() is None
    w.stop()
    assert current.poll() is not None and warming.poll() is not None
    w.wait_background()                                   # the warm-up thread ended too
    assert w.proc is None and w.spare is None and w._spare_proc is None


def test_warm_after_stop_starts_a_fresh_process_that_stop_shuts_down_again(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude("hang"), restart_every=1, timeout=20)
    w.stop()                          # nothing running: harmless
    w.warm()                          # no live process -> a new one, warmed up in the background
    first = w.proc
    assert first is not None and first.poll() is None and w.starts == 1
    w.stop()
    assert first.poll() is not None and w.proc is None
    w.wait_background()


def test_warm_up_runs_in_the_background_and_a_real_ask_waits_for_it(fake_claude, tmp_path):
    gate = tmp_path / "gate"
    w = kanpe.ClaudeWorker(fake_claude("gate") + [str(gate)], timeout=20)
    got = []
    try:
        w.warm()                                          # returns at once; the warm-up is blocked on the gate
        assert w.starts == 1 and w.asks == 0
        t = threading.Thread(target=lambda: got.append(w.ask("直近の字幕:\n本物の質問")))
        t.start()
        gate.write_text("go")
        t.join(20)
    finally:
        w.stop()
    assert got and got[0].endswith("案: 本物の質問")      # not the warm-up's answer
    assert w.starts == 1                                  # the same process answered


def test_warm_up_answer_is_never_published(fake_claude):
    app = kanpe.KanpeApp(kanpe.ClaudeWorker(fake_claude(), timeout=20))
    q = app.hub.subscribe()
    _drain(q)
    try:
        app.worker.warm()
        app.worker.wait_background()
    finally:
        app.worker.stop()
    assert _drain(q) == [] and app.hub.latest is None


def test_failed_warm_up_of_the_first_process_falls_back_to_a_fresh_start(fake_claude):
    w = kanpe.ClaudeWorker(fake_claude("die"), timeout=20)
    try:
        w.warm()
        w.wait_background()
        assert w.proc.poll() is not None                  # it died answering the warm-up
        w.command = fake_claude()
        assert w.ask("直近の字幕:\n質問").endswith("案: 質問")
        assert w.starts == 2
    finally:
        w.stop()
