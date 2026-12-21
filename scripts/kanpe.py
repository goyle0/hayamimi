"""kanpe.py - live reply hints ("kanpe") from hayamimi captions.

Reads the caption SSE stream (http://127.0.0.1:8833/events), keeps the
recent ``final`` lines, and asks a long-lived ``claude -p`` process
(stream-json in/out) for a short reply hint.  Hints are served on
127.0.0.1:8834 (``GET /events`` SSE, ``GET /health``, ``POST /now``,
``POST /auto``).  Standard library only.

Captions are sent only to the local Claude Code CLI (the user's own
sign-in).  If the CLI is missing or dies, a status event explains it and
captions keep flowing as before.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CAPTION_URL = "http://127.0.0.1:8833/events"
HOST = "127.0.0.1"
PORT = 8834
MAX_LINES = 40
MAX_CHARS = 1500
QUIET_SEC = 0.7      # ask this long after the last caption line
MIN_GAP_SEC = 3.0    # ...but not more often than this
PARTIAL_INTERVAL_SEC = 0.12  # at most one "kanpe_partial" event per this long
RESTART_EVERY = 30
PROMPT_FILE = Path(__file__).with_name("kanpe_prompt.txt")
SELF_LABEL = "自分"  # realtime_transcribe's --input mix label for the mic side


# ---------------------------------------------------------------- captions
class CaptionBuffer:
    """Recent final caption lines, trimmed to MAX_LINES / MAX_CHARS."""

    def __init__(self, max_lines: int = MAX_LINES, max_chars: int = MAX_CHARS):
        self.max_lines = max_lines
        self.max_chars = max_chars
        self.lines: deque[str] = deque()
        self.seq = 0  # bumps on every new final line
        self.last_speaker = ""  # speaker of the newest line ("" = unlabeled)
        # seq of the newest line NOT spoken by the user (unlabeled counts):
        # the auto trigger waits for one, so the user's own talk alone
        # never asks for a reply hint.
        self.other_seq = 0
        self.lock = threading.Lock()

    def add(self, text: str, speaker: str = "") -> None:
        text = (text or "").strip()
        if not text:
            return
        speaker = (speaker or "").strip()
        line = f"{speaker}: {text}" if speaker else text
        with self.lock:
            self.lines.append(line)
            self.last_speaker = speaker
            self.seq += 1
            if speaker != SELF_LABEL:
                self.other_seq = self.seq
            while len(self.lines) > self.max_lines:
                self.lines.popleft()
            while len(self.lines) > 1 and sum(len(s) for s in self.lines) > self.max_chars:
                self.lines.popleft()

    def snapshot(self) -> tuple[int, str]:
        with self.lock:
            return self.seq, "\n".join(self.lines)


def parse_sse(lines):
    """Yield the JSON payload of each SSE ``data:`` event from text lines."""
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if line == "":
            if data:
                payload = "\n".join(data)
                data = []
                try:
                    yield json.loads(payload)
                except ValueError:
                    continue
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        try:
            yield json.loads("\n".join(data))
        except ValueError:
            pass


# ---------------------------------------------------------------- trigger
class Trigger:
    """Decides when an automatic request is due.

    Due when: the last final arrived >= quiet sec ago, the last request
    was >= gap sec ago, and there is a final newer than the last request.
    """

    def __init__(self, quiet: float = QUIET_SEC, gap: float = MIN_GAP_SEC):
        self.quiet = quiet
        self.gap = gap
        self.last_final_at: float | None = None
        self.last_request_at: float | None = None
        self.seq_at_request = 0
        self.auto = True

    def on_final(self, now: float) -> None:
        self.last_final_at = now

    def due(self, now: float, seq: int) -> bool:
        if not self.auto or self.last_final_at is None:
            return False
        if seq <= self.seq_at_request:
            return False
        if now - self.last_final_at < self.quiet:
            return False
        if self.last_request_at is not None and now - self.last_request_at < self.gap:
            return False
        return True

    def mark_request(self, now: float, seq: int) -> None:
        self.last_request_at = now
        self.seq_at_request = seq


# ---------------------------------------------------------------- claude
# --effort low: first character after ~1.8 s against 2.4-3.2 s at the default
# effort, whole hint after ~3 s against ~4.4 s (real haiku, 3 runs each, with
# the hint's shape and content judged the same on 2 pairs; 2026-12-21).
EFFORT = "low"
# A new claude process is slow to answer its first message (2.8 s idle, up to
# 15 s while the speech recognizer keeps the CPU busy); after one throw-away
# message the next real one took 1.6 s.  So a process is warmed up with this
# message before it is used, and its answer is never shown anywhere.
WARMUP_TEXT = "直近の字幕:\n相手: こんにちは"


def default_command(prompt_file: Path) -> list[str] | None:
    exe = shutil.which("claude")
    if not exe:
        return None
    return [
        exe, "-p", "--model", "haiku", "--effort", EFFORT, "--no-session-persistence",
        # absolute: claude runs in a temp folder, not in the repo
        "--strict-mcp-config", "--system-prompt-file", str(Path(prompt_file).resolve()),
        "--input-format", "stream-json", "--output-format", "stream-json",
        "--verbose", "--include-partial-messages",
    ]


class _Gone(RuntimeError):
    """The claude process timed out or ended (it has been shut down)."""


class ClaudeWorker:
    """One long-lived claude process that answers; a spare takes over later.

    The conversation grows with every ask, so after ``restart_every`` asks the
    process is replaced.  The replacement is started on a background thread
    and warmed up with a throw-away message first; asks keep going to the
    current process until the spare has answered, and the next ask after that
    switches over.  If the spare fails it is dropped and the next ``warm()``
    tries again.  At ``2 * restart_every`` asks the switch is made on the spot
    (the conversation must not grow without limit).  A process is only ever
    read by one thread at a time.
    """

    def __init__(self, command: list[str] | None, restart_every: int = RESTART_EVERY,
                 timeout: float = 60.0, cwd: str | None = None):
        self.command = command
        self.restart_every = restart_every
        self.timeout = timeout
        self.cwd = cwd
        self.proc: subprocess.Popen | None = None
        self.out: queue.Queue = queue.Queue()
        self.asks = 0
        self.starts = 0  # processes started (current + spares)
        self.spare: tuple[subprocess.Popen, queue.Queue] | None = None  # warmed up, waiting
        self._lock = threading.RLock()
        self._gen = 0  # bumped by stop(): background work from before it is discarded
        self._prime_thread: threading.Thread | None = None  # warms up self.proc
        self._spare_thread: threading.Thread | None = None  # prepares self.spare
        self._spare_proc: subprocess.Popen | None = None    # the spare while it warms up
        self._retire_thread: threading.Thread | None = None  # shuts a replaced process down

    # ---- processes
    def _spawn(self) -> tuple[subprocess.Popen, queue.Queue]:
        with self._lock:
            if self.cwd is None:
                # An empty folder, so claude does not pick up this repo's
                # CLAUDE.md or project settings.
                self.cwd = tempfile.mkdtemp(prefix="hayamimi-kanpe-")
            cwd = self.cwd
        try:
            proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8",
                errors="replace", bufsize=1, cwd=cwd,
            )
        except OSError as e:
            raise RuntimeError(f"claude を起動できませんでした: {e}") from e
        with self._lock:
            self.starts += 1
        out: queue.Queue = queue.Queue()

        def pump() -> None:
            for line in proc.stdout:
                out.put(line)
            out.put(None)

        threading.Thread(target=pump, daemon=True).start()
        return proc, out

    @staticmethod
    def _shut(proc: subprocess.Popen | None) -> None:
        """Close claude's input and, if it does not end by itself, kill it."""
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass

    def _retire(self, proc: subprocess.Popen | None) -> None:
        """Shut a replaced process down off the asking thread.

        claude can take a second to end after its input is closed; the ask
        that switches to the new process must not wait for that.
        """
        if proc is None or proc.poll() is not None:
            return
        t = threading.Thread(target=self._shut, args=(proc,), daemon=True)
        self._retire_thread = t
        t.start()

    @staticmethod
    def _send(proc: subprocess.Popen, text: str) -> None:
        msg = {"type": "user", "message": {"role": "user", "content": text}}
        try:
            proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except OSError as e:
            raise RuntimeError(f"claude に渡せませんでした: {e}") from e

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _start(self) -> None:
        """Replace the current process with a new one, on the spot."""
        with self._lock:
            old = self.proc
            self.proc, self.out = self._spawn()
            self.asks = 0
        self._retire(old)

    def _swap_in_spare(self) -> None:
        with self._lock:
            old = self.proc
            self.proc, self.out = self.spare
            self.spare = None
            self.asks = 0
        self._retire(old)

    # ---- warming up
    def _warm_up(self, proc: subprocess.Popen, out: queue.Queue) -> None:
        """Send the throw-away message and read its answer (shown nowhere)."""
        self._send(proc, WARMUP_TEXT)
        self._wait_result(proc, out, None)

    def _prime_current(self, proc: subprocess.Popen, out: queue.Queue) -> None:
        try:
            self._warm_up(proc, out)
        except RuntimeError:
            self._shut(proc)  # the next ask sees a dead process and starts a new one

    def _prepare_spare(self, gen: int) -> None:
        proc = None
        try:
            proc, out = self._spawn()
            with self._lock:
                if gen != self._gen:
                    raise RuntimeError("stopped")
                self._spare_proc = proc
            self._warm_up(proc, out)
        except RuntimeError:
            self._shut(proc)
            with self._lock:
                if self._spare_proc is proc:
                    self._spare_proc = None
            return
        with self._lock:
            if self._spare_proc is proc:
                self._spare_proc = None
            if gen == self._gen and self.spare is None:
                self.spare = (proc, out)
                return
        self._shut(proc)

    def warm(self) -> None:
        """Get ready ahead of the next ask (no real message is sent).

        No live process: start one and warm it up in the background.  Time
        to replace it (``restart_every`` asks): prepare the spare in the
        background.  Call it again after a failed spare to try again.
        """
        if not self.command:
            return
        with self._lock:
            if not self._alive():
                if self.spare is not None:
                    self._swap_in_spare()
                else:
                    self._start()
                    t = threading.Thread(target=self._prime_current,
                                         args=(self.proc, self.out), daemon=True)
                    self._prime_thread = t
                    t.start()
            elif (self.asks >= self.restart_every and self.spare is None
                  and not (self._spare_thread and self._spare_thread.is_alive())):
                t = threading.Thread(target=self._prepare_spare, args=(self._gen,),
                                     daemon=True)
                self._spare_thread = t
                t.start()

    def wait_background(self, timeout: float = 60.0) -> None:
        """Wait for a running warm-up (current or spare) and for a replaced
        process to have ended."""
        for t in (self._prime_thread, self._spare_thread, self._retire_thread):
            if t is not None:
                t.join(timeout)

    def stop(self) -> None:
        """Stop the current process, the spare and a spare still warming up."""
        with self._lock:
            self._gen += 1
            procs = [self.proc, self._spare_proc, self.spare[0] if self.spare else None]
            self.proc = None
            self.spare = None
            self._spare_proc = None
        for p in procs:
            self._shut(p)
        if self._retire_thread is not None:
            self._retire_thread.join(timeout=7)  # a replaced process on its way out

    # ---- asking
    def _wait_result(self, proc: subprocess.Popen, out: queue.Queue, on_partial) -> str:
        deadline = time.monotonic() + self.timeout
        so_far = ""
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self._shut(proc)
                raise _Gone("claude の返事が時間内に来ませんでした")
            try:
                line = out.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                self._shut(proc)
                raise _Gone("claude が止まりました")
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("type") == "stream_event":
                so_far = self._stream_text(obj, so_far, on_partial)
            elif obj.get("type") == "result":
                if obj.get("is_error"):
                    raise RuntimeError(f"claude がエラーを返しました: {obj.get('result', '')}")
                return str(obj.get("result", "")).strip()

    @staticmethod
    def _stream_text(obj: dict, so_far: str, on_partial) -> str:
        """Fold one ``stream_event`` line into the text written so far."""
        if obj.get("parent_tool_use_id"):
            return so_far  # a sub-agent's text is not our answer
        ev = obj.get("event")
        if not isinstance(ev, dict):
            return so_far
        if ev.get("type") == "message_start":
            return ""
        delta = ev.get("delta")
        if ev.get("type") == "content_block_delta" and isinstance(delta, dict) \
                and delta.get("type") == "text_delta" and delta.get("text"):
            so_far += str(delta["text"])
            if on_partial:
                on_partial(so_far)
        return so_far

    def ask(self, text: str, on_partial=None) -> str:
        """Return the hint text; raise RuntimeError with a readable message.

        With ``--include-partial-messages`` claude prints ``stream_event``
        lines while it writes.  ``on_partial(text_so_far)`` is called for
        every new piece of the answer (the whole text so far, not just the
        piece); the final text still comes from the ``result`` line.
        """
        if not self.command:
            raise RuntimeError("claude が見つかりません（Claude Code の CLI を入れてサインインしてください）")
        # The current process may still be answering its warm-up message:
        # wait, so that nobody else reads its output meanwhile.
        if self._prime_thread is not None:
            self._prime_thread.join()
        if not self._alive() and self._spare_thread is not None:
            self._spare_thread.join()  # a spare on its way is better than a cold start
        with self._lock:
            if self.spare is not None:
                self._swap_in_spare()
            elif not self._alive() or self.asks >= 2 * self.restart_every:
                self._start()  # no spare came in time (or the current one died)
            proc, out = self.proc, self.out
        try:
            self._send(proc, text)
        except RuntimeError:
            self._drop(proc)
            raise
        self.asks += 1
        try:
            return self._wait_result(proc, out, on_partial)
        except _Gone:
            self._drop(proc)
            raise

    def _drop(self, proc: subprocess.Popen) -> None:
        """Forget ``proc`` (it is dead or unusable); the next ask starts anew."""
        self._shut(proc)
        with self._lock:
            if self.proc is proc:
                self.proc = None


# ---------------------------------------------------------------- hub
class Hub:
    """Fan-out of kanpe events to SSE clients, plus the latest state.

    Only the confirmed ``kanpe`` hint and the ``status`` are kept for a
    screen that connects later.  ``kanpe_partial`` (the answer while it is
    still being written) and ``kanpe_abort`` are sent to the screens that
    are connected now and never replayed, so a half-written hint can not
    show up on a screen opened afterwards.
    """

    def __init__(self):
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()
        self.latest: dict | None = None
        self.status: dict = {"type": "status", "state": "starting", "text": "起動中"}

    def publish(self, event: dict) -> None:
        with self.lock:
            if event.get("type") == "kanpe":
                self.latest = event
            elif event.get("type") == "status":
                self.status = event
            for q in self.clients:
                q.put(event)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.clients.append(q)
            q.put(self.status)
            if self.latest:
                q.put(self.latest)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)


def status(state: str, text: str) -> dict:
    return {"type": "status", "state": state, "text": text, "at": time.time()}


# ---------------------------------------------------------------- app
class KanpeApp:
    def __init__(self, worker: ClaudeWorker, caption_url: str = CAPTION_URL,
                 clock=time.monotonic):
        self.worker = worker
        self.caption_url = caption_url
        self.clock = clock
        self.buffer = CaptionBuffer()
        self.trigger = Trigger()
        self.hub = Hub()
        self.manual = threading.Event()
        self.stopping = threading.Event()
        self.busy = False
        self.mono = time.monotonic  # clock for the partial thinning (tests replace it)
        self.partial_interval = PARTIAL_INTERVAL_SEC

    def handle_caption(self, event: dict) -> None:
        if event.get("type") == "final":
            self.buffer.add(event.get("text", ""), event.get("speaker") or "")
            self.trigger.on_final(self.clock())

    def caption_loop(self) -> None:
        connected = False
        while not self.stopping.is_set():
            try:
                with urllib.request.urlopen(self.caption_url, timeout=60) as resp:
                    if not connected:
                        connected = True
                        self.hub.publish(status("listening", "字幕を読んでいます"))
                    lines = (b.decode("utf-8", "replace") for b in resp)
                    for ev in parse_sse(lines):
                        self.handle_caption(ev)
                        if self.stopping.is_set():
                            return
            except TimeoutError:
                # The caption server sends no keep-alive pings; a quiet
                # minute is normal, so just reconnect without a warning.
                continue
            except Exception:  # caption server not up yet / dropped
                connected = False
                self.hub.publish(status("no-captions", "字幕（8833）につながりません。早耳の起動を待っています"))
            self.stopping.wait(3)

    def request_once(self) -> None:
        seq, text = self.buffer.snapshot()
        self.trigger.mark_request(self.clock(), seq)
        if not text:
            self.hub.publish(status("idle", "まだ字幕がありません"))
            return
        self.busy = True
        self.hub.publish(status("thinking", "カンペを作っています"))
        started = self.mono()
        first_at: list[float] = []   # when the first piece of text arrived
        last_sent: list[float] = []  # when the last kanpe_partial was sent

        def on_partial(text_so_far: str) -> None:
            now = self.mono()
            if not first_at:
                first_at.append(now)
            if last_sent and now - last_sent[0] < self.partial_interval:
                return  # too soon; the next piece (or the final) carries it
            last_sent[:] = [now]
            self.hub.publish({"type": "kanpe_partial", "text": text_so_far,
                              "at": time.time()})

        try:
            hint = self.worker.ask("直近の字幕:\n" + text, on_partial=on_partial)
            done = self.mono()
            self.hub.publish({
                "type": "kanpe", "text": hint, "at": time.time(),
                "sec": round(done - started, 1),
                # seconds until the first character showed up (None: it never streamed)
                "first_sec": round(first_at[0] - started, 1) if first_at else None,
            })
            self.hub.publish(status("ready", "待機中"))
            self.worker.warm()  # restart now (not on the next ask) when due
        except RuntimeError as e:
            if last_sent:  # screens are showing a half-written hint: take it back
                self.hub.publish({"type": "kanpe_abort", "at": time.time()})
            self.hub.publish(status("error", str(e)))
        finally:
            self.busy = False

    def ask_loop(self) -> None:
        try:
            self.worker.warm()
        except RuntimeError as e:
            self.hub.publish(status("error", str(e)))
        while not self.stopping.is_set():
            manual = self.manual.wait(0.25)
            if self.stopping.is_set():
                return
            if manual:
                self.manual.clear()
                self.request_once()
                continue
            # other_seq, not seq: new lines that are all 自分 don't trigger.
            if self.trigger.due(self.clock(), self.buffer.other_seq):
                self.request_once()


def caption_origins(caption_url: str) -> set[str]:
    """Origins of the caption server's own pages (its /dashboard).

    Both localhost and 127.0.0.1 are allowed for the caption server's port,
    since the dashboard may be opened under either name.
    """
    parts = urllib.parse.urlsplit(caption_url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    scheme = parts.scheme or "http"
    hosts = {parts.hostname or "127.0.0.1"}
    if hosts & {"localhost", "127.0.0.1"}:
        hosts |= {"localhost", "127.0.0.1"}
    return {f"{scheme}://{h}:{port}" for h in hosts}


def origin_allowed(origin: str, allowed: set[str]) -> bool:
    """Only the Chrome extension and the caption dashboard may use kanpe."""
    return origin.startswith("chrome-extension://") or origin in allowed


def make_handler(app: KanpeApp):
    allowed = caption_origins(app.caption_url)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep the console quiet
            pass

        def _cors(self) -> None:
            # Echo the Origin back only when it is ours; any other page gets
            # no CORS header, so the browser keeps it from reading replies.
            origin = self.headers.get("Origin")
            if origin and origin_allowed(origin, allowed):
                self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _foreign(self) -> bool:
            """True for a request sent by some other site's page.

            Requests without an Origin header (curl, tests) are let through.
            """
            origin = self.headers.get("Origin")
            return bool(origin) and not origin_allowed(origin, allowed)

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"ok": True, "auto": app.trigger.auto,
                                 "busy": app.busy, "status": app.hub.status})
            elif self.path == "/events":
                self._sse()
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            if self._foreign():
                self._json(403, {"error": "origin not allowed"})
            elif self.path == "/now":
                app.manual.set()
                self._json(200, {"ok": True})
            elif self.path == "/auto":
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                on = body.get("on")
                app.trigger.auto = (not app.trigger.auto) if on is None else bool(on)
                app.hub.publish({"type": "auto", "on": app.trigger.auto})
                self._json(200, {"ok": True, "auto": app.trigger.auto})
            else:
                self._json(404, {"error": "not found"})

        def _sse(self):
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            q = app.hub.subscribe()
            try:
                while not app.stopping.is_set():
                    try:
                        ev = q.get(timeout=15)
                        chunk = "data: " + json.dumps(ev, ensure_ascii=False) + "\n\n"
                    except queue.Empty:
                        chunk = ": ping\n\n"
                    self.wfile.write(chunk.encode("utf-8"))
                    self.wfile.flush()
            except OSError:
                pass
            finally:
                app.hub.unsubscribe(q)
                self.close_connection = True

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live reply hints from hayamimi captions")
    ap.add_argument("--caption-url", default=CAPTION_URL)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--prompt-file", type=Path, default=PROMPT_FILE)
    ap.add_argument("--manual-only", action="store_true", help="start with auto off")
    args = ap.parse_args(argv)

    worker = ClaudeWorker(default_command(args.prompt_file))
    app = KanpeApp(worker, caption_url=args.caption_url)
    if args.manual_only:
        app.trigger.auto = False
    if worker.command is None:
        app.hub.publish(status("error", "claude が見つかりません。カンペは止まっています（字幕はそのまま使えます）"))

    server = ThreadingHTTPServer((HOST, args.port), make_handler(app))
    server.daemon_threads = True
    threading.Thread(target=app.caption_loop, daemon=True).start()
    threading.Thread(target=app.ask_loop, daemon=True).start()
    print(f"kanpe: http://{HOST}:{args.port}/events  (captions: {args.caption_url})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stopping.set()
        worker.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
