"""Hardware-free regression tests for loopback capture and mixed input."""
import builtins
import io
import json
import os
import queue
import sys
import threading
import time
import types
from collections import deque
from contextlib import contextmanager

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "scripts"))

import realtime_transcribe as rt  # noqa: E402


class _RuntimeSys:
    """Keep test overrides local while following pytest's current streams."""

    def __getattr__(self, name):
        return getattr(sys, name)


@pytest.fixture(autouse=True)
def isolated_runtime_sys(monkeypatch):
    # Patching the real sys.platform breaks NumPy's lazy imports on Linux.
    monkeypatch.setattr(rt, "sys", _RuntimeSys())


@pytest.fixture(params=["linux", "win32"])
def fake_mix_backend(monkeypatch, request, isolated_runtime_sys):
    # Fake generators also need a fake caller-thread SoundCard preload.
    monkeypatch.setattr(rt.sys, "platform", request.param)
    monkeypatch.setattr(rt, "_import_soundcard", lambda: None)


@pytest.mark.parametrize("input_mode", ["speaker", "mix"])
def test_cli_rejects_loopback_on_non_windows_before_loading_models(monkeypatch, input_mode):
    monkeypatch.setattr(rt.sys, "platform", "linux")
    monkeypatch.setattr(rt.sys, "argv", ["realtime_transcribe.py", "--input", input_mode])
    output = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(rt.sys, "stdout", output)
    monkeypatch.setattr(rt, "RoutedASR", lambda **kwargs: pytest.fail("loaded ASR"))
    with pytest.raises(SystemExit) as exc:
        rt.main()
    assert exc.value.code == 2


def test_microphone_device_selection_uses_input_only_case_insensitive_match(monkeypatch):
    devices = [
        {"name": "USB output", "max_input_channels": 0},
        {"name": "USB microphone", "max_input_channels": 1},
        {"name": "Other mic", "max_input_channels": 1},
    ]
    fake_sd = types.SimpleNamespace(
        query_devices=lambda: devices,
        default=types.SimpleNamespace(device=[2, 0]),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    assert rt._resolve_mic_device("usb") == 1
    assert rt._resolve_mic_device() == 2
    fake_sd.default.device[0] = -1
    assert rt._resolve_mic_device() == 1
    with pytest.raises(RuntimeError, match="no input device matching"):
        rt._resolve_mic_device("missing")


@pytest.mark.parametrize("shape", [(512,), (512, 1), (511, 2)])
def test_loopback_rejects_corrupt_channel_or_window_shapes(shape):
    with pytest.raises(RuntimeError, match="WASAPI loopback returned"):
        rt._downmix_loopback(np.zeros(shape, dtype=np.float32))


class _FakeOle32:
    def __init__(self, result):
        self.result = result
        self.initialized = []
        self.uninitialized = 0

    def CoInitializeEx(self, reserved, mode):
        self.initialized.append((reserved, mode))
        return self.result

    def CoUninitialize(self):
        self.uninitialized += 1


@pytest.mark.parametrize("result", [0, 1])
def test_windows_com_scope_balances_every_success_result(result):
    ole32 = _FakeOle32(result)
    with rt._windows_com_initialized(ole32):
        assert ole32.initialized == [(None, 0)]
    assert ole32.uninitialized == 1


def test_windows_com_scope_uses_existing_changed_mode_apartment():
    ole32 = _FakeOle32(0x80010106)  # RPC_E_CHANGED_MODE
    with rt._windows_com_initialized(ole32):
        pass
    assert ole32.uninitialized == 0


def test_windows_com_scope_rejects_other_hresult_failures():
    ole32 = _FakeOle32(0x80004005)  # E_FAIL
    with pytest.raises(RuntimeError, match="0x80004005"):
        with rt._windows_com_initialized(ole32):
            pytest.fail("a failed CoInitializeEx must not enter the scope")
    assert ole32.uninitialized == 0


def test_speaker_capture_owns_com_objects_and_downmixes_native_channels(monkeypatch):
    main_thread = threading.get_ident()
    thread_state = threading.local()
    calls = []
    release_second_record = threading.Event()

    def require_com(operation):
        assert getattr(thread_state, "com_active", False), operation
        calls.append((operation, threading.get_ident()))

    @contextmanager
    def fake_com_scope():
        calls.append(("com_enter", threading.get_ident()))
        thread_state.com_active = True
        try:
            yield
        finally:
            require_com("com_exit")
            thread_state.com_active = False

    class Speaker:
        @property
        def id(self):
            require_com("speaker_id")
            return "speaker-id"

        @property
        def name(self):
            require_com("speaker_name")
            return "Fake Speakers"

    class Recorder:
        records = 0

        def __enter__(self):
            require_com("recorder_enter")
            return self

        def __exit__(self, *exc_info):
            require_com("recorder_exit")
            return False

        def record(self, numframes):
            require_com("record")
            assert numframes == rt.WINDOW_SIZE
            self.records += 1
            if self.records > 1:
                release_second_record.wait(timeout=1.0)
            left = np.full(numframes, 0.2, dtype=np.float32)
            right = np.full(numframes, 0.6, dtype=np.float32)
            return np.column_stack([left, right])

    class Microphone:
        @property
        def channels(self):
            require_com("microphone_channels")
            return 2

        def recorder(self, **kwargs):
            require_com("recorder_create")
            calls.append(("recorder_kwargs", kwargs))
            return Recorder()

    def default_speaker():
        require_com("default_speaker")
        return Speaker()

    def get_microphone(*, id, include_loopback):
        require_com("get_microphone")
        assert id == "speaker-id"
        assert include_loopback is True
        return Microphone()

    class FakeWarning(RuntimeWarning):
        pass

    fake_sc = types.SimpleNamespace(
        default_speaker=default_speaker,
        all_speakers=lambda: [Speaker()],
        get_microphone=get_microphone,
        SoundcardRuntimeWarning=FakeWarning,
    )
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(rt, "_windows_com_initialized", fake_com_scope)
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)

    stop = threading.Event()
    chunks = rt.speaker_chunks(stop_event=stop, _timestamped=True)
    packet = next(chunks)
    assert isinstance(packet, rt._CapturedChunk)
    assert packet.end_ns > 0
    chunk = packet.samples
    np.testing.assert_allclose(chunk, np.full(rt.WINDOW_SIZE, 0.4, dtype=np.float32))

    stop.set()
    release_second_record.set()
    with pytest.raises(StopIteration):
        next(chunks)

    worker_ids = {thread_id for operation, thread_id in calls
                  if operation != "recorder_kwargs"}
    assert worker_ids == {next(iter(worker_ids))}
    assert main_thread not in worker_ids
    kwargs = next(value for operation, value in calls if operation == "recorder_kwargs")
    assert kwargs == {
        "samplerate": rt.SAMPLE_RATE,
        "channels": 2,
        "blocksize": rt.LOOPBACK_BLOCK_SIZE,
    }
    assert kwargs["blocksize"] > rt.WINDOW_SIZE
    operations = [operation for operation, _ in calls]
    assert operations.index("com_enter") < operations.index("default_speaker")
    assert operations.index("recorder_exit") < operations.index("com_exit")


def test_speaker_capture_rejects_non_windows_before_import_or_com(monkeypatch):
    monkeypatch.setattr(rt.sys, "platform", "linux")
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "soundcard":
            pytest.fail("the non-Windows guard must run before importing soundcard")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr(
        rt, "_windows_com_initialized",
        lambda: pytest.fail("the non-Windows path must not initialize COM"))

    with pytest.raises(RuntimeError, match="needs Windows"):
        next(rt.speaker_chunks())


def test_mic_timestamp_is_taken_in_the_capture_callback(monkeypatch):
    callback_thread = []

    class Channel:
        def copy(self):
            return np.full(rt.WINDOW_SIZE, 0.25, dtype=np.float32)

    class InputData:
        def __getitem__(self, key):
            assert key == (slice(None), 0)
            return Channel()

    class InputStream:
        def __init__(self, *args, callback=None, **kwargs):
            self.callback = callback

        def __enter__(self):
            callback_thread.append(threading.get_ident())
            self.callback(InputData(), rt.WINDOW_SIZE, None, None)
            return self

        def __exit__(self, *exc_info):
            return False

    fake_sd = types.SimpleNamespace(
        InputStream=InputStream,
        query_devices=lambda *args: ({"name": "fake mic", "max_input_channels": 1}
                                     if args else
                                     [{"name": "fake mic", "max_input_channels": 1}]),
        default=types.SimpleNamespace(device=[0, 0]),
        PortAudioError=RuntimeError,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    stop = threading.Event()
    chunks = rt.mic_chunks(stop_event=stop, _timestamped=True)
    packet = next(chunks)
    stop.set()
    with pytest.raises(StopIteration):
        next(chunks)

    assert isinstance(packet, rt._CapturedChunk)
    assert packet.end_ns > 0
    np.testing.assert_allclose(packet.samples, 0.25)
    assert callback_thread == [threading.get_ident()]


def test_mic_stream_that_goes_silent_is_reopened(monkeypatch, capsys):
    """A mic whose callbacks stop (unplugged / device switched) must not
    freeze captions forever: after MIC_STALL_S the stream is reopened."""
    opens = []

    class InputStream:
        def __init__(self, *args, callback=None, **kwargs):
            self.callback = callback

        def __enter__(self):
            opens.append(len(opens))
            # First stream delivers one chunk then dies silently; the
            # reopened stream works again (a different level to tell apart).
            level = 0.25 if len(opens) == 1 else 0.5
            self.callback(np.full((rt.WINDOW_SIZE, 1), level, dtype=np.float32),
                          rt.WINDOW_SIZE, None, None)
            return self

        def __exit__(self, *exc_info):
            return False

    refreshed = []
    fake_sd = types.SimpleNamespace(
        InputStream=InputStream,
        query_devices=lambda *args: ({"name": "fake mic", "max_input_channels": 1}
                                     if args else
                                     [{"name": "fake mic", "max_input_channels": 1}]),
        default=types.SimpleNamespace(device=[0, 0]),
        PortAudioError=RuntimeError,
        _terminate=lambda: refreshed.append("t"),
        _initialize=lambda: refreshed.append("i"),
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    monkeypatch.setattr(rt, "MIC_STALL_S", 0.2)
    notices = []
    monkeypatch.setattr(rt, "_capture_notice_sink", notices.append)

    stop = threading.Event()
    chunks = rt.mic_chunks(stop_event=stop)
    first = next(chunks)
    second = next(chunks)  # only arrives if the dead stream was reopened
    stop.set()
    with pytest.raises(StopIteration):
        next(chunks)

    np.testing.assert_allclose(first, 0.25)
    np.testing.assert_allclose(second, 0.5)
    assert len(opens) == 2
    assert refreshed == ["t", "i"]
    err = capsys.readouterr().err
    assert "no audio from the microphone" in err
    assert "microphone reopened" in err
    # The same two events reach the dashboard as short Japanese sentences.
    assert [n["type"] for n in notices] == ["capture_notice", "capture_notice"]
    assert "開き直しています" in notices[0]["text"]
    assert "マイクが戻りました" in notices[1]["text"]
    assert all(isinstance(n["at"], float) for n in notices)


def test_speaker_capture_failure_is_reported_with_endpoint_context(monkeypatch):
    @contextmanager
    def fake_com_scope():
        yield

    def default_speaker():
        raise RuntimeError("device vanished")

    fake_sc = types.SimpleNamespace(
        default_speaker=default_speaker,
        all_speakers=lambda: [],
        get_microphone=lambda **kwargs: None,
        SoundcardRuntimeWarning=RuntimeWarning,
    )
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(rt, "_windows_com_initialized", fake_com_scope)
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)

    with pytest.raises(RuntimeError, match="default output device.*device vanished"):
        next(rt.speaker_chunks())


def _packet(end_ns, value):
    return rt._CapturedChunk(
        end_ns, np.full(rt.WINDOW_SIZE, value, dtype=np.float32))


def test_capture_timestamps_keep_audio_spacing_when_backend_returns_a_burst(monkeypatch):
    readings = iter([1_000_000_000, 1_000_000_001, 2_000_000_000])
    monkeypatch.setattr(rt.time, "perf_counter_ns", lambda: next(readings))

    first = rt._next_capture_end_ns(None)
    second = rt._next_capture_end_ns(first)
    third = rt._next_capture_end_ns(second)

    assert first == 1_000_000_000
    assert second == first + rt.CAPTURE_CHUNK_NS
    assert third == max(2_000_000_000, second + rt.CAPTURE_CHUNK_NS)


def test_put_latest_keeps_only_newest_bounded_items():
    items = queue.Queue(maxsize=3)
    for value in range(8):
        rt._put_latest(items, value)
    assert [items.get_nowait() for _ in range(3)] == [5, 6, 7]


def test_aligned_speaker_match_discards_stale_and_retains_future():
    stale = _packet(70, 0.1)
    near = _packet(98, 0.2)
    less_near = _packet(94, 0.3)
    future = _packet(130, 0.4)
    pending = deque([stale, less_near, near, future])

    chosen = rt._pop_aligned_speaker(pending, target_ns=100, tolerance_ns=10)

    assert chosen is near
    assert list(pending) == [future]
    assert rt._pop_aligned_speaker(pending, target_ns=100, tolerance_ns=10) is None
    assert list(pending) == [future], "far-future audio must remain for a later mic frame"


def test_wait_for_speaker_drains_packet_enqueued_as_done_becomes_true():
    target = time.perf_counter_ns()
    packets = queue.Queue()
    pending = deque()
    final_packet = _packet(target, 0.4)

    class Done:
        def is_set(self):
            packets.put_nowait(final_packet)
            return True

    chosen = rt._wait_for_aligned_speaker(
        packets, pending, Done(), target_ns=target)

    assert chosen is final_packet


def test_mix_stall_drops_both_sides_symmetrically_and_keeps_time_alignment(
        monkeypatch, fake_mix_backend):
    gate = threading.Event()
    mic_finished = threading.Event()
    speaker_finished = threading.Event()
    speaker_first_queued = threading.Event()
    base = time.perf_counter_ns()

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        assert _timestamped is True
        assert speaker_first_queued.wait(5.0)
        yield _packet(base, 0.00)
        gate.wait(timeout=5.0)
        for index in range(1, 8):
            yield _packet(base + index * 10_000_000, index * 0.10)
        mic_finished.set()

    def fake_speaker_chunks(*, stop_event, device_name, _timestamped):
        assert _timestamped is True
        yield _packet(base, 0.01)
        # The drain loop put the yielded packet before requesting the next
        # generator value and reaching this line.
        speaker_first_queued.set()
        gate.wait(timeout=5.0)
        for index in range(1, 8):
            yield _packet(base + index * 10_000_000, index * 0.01)
        speaker_finished.set()

    monkeypatch.setattr(rt, "MIX_QUEUE_MAXLEN", 3)
    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", fake_speaker_chunks)

    mixed = rt.mix_chunks()
    first = next(mixed)
    gate.set()
    assert mic_finished.wait(5.0)
    assert speaker_finished.wait(5.0)

    after_stall = [next(mixed) for _ in range(3)]
    with pytest.raises(StopIteration):
        next(mixed)

    np.testing.assert_allclose(first, 0.01)
    for actual, expected in zip(after_stall, [0.55, 0.66, 0.77]):
        np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_mix_waits_for_a_closer_packet_instead_of_consuming_older_candidate(
        monkeypatch, fake_mix_backend):
    target = time.perf_counter_ns() + 10_000_000_000
    old_was_queued = threading.Event()
    release_exact = threading.Event()
    result_ready = threading.Event()
    result = []

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        yield _packet(target, 0.10)

    def fake_speaker_chunks(*, stop_event, device_name, _timestamped):
        yield _packet(target - 20_000_000, 0.20)
        # The drain loop has already put the yielded packet before asking the
        # generator for its next value and reaching this line.
        old_was_queued.set()
        release_exact.wait(timeout=5.0)
        yield _packet(target, 0.40)

    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", fake_speaker_chunks)
    mixed = rt.mix_chunks()

    def consume_one():
        result.append(next(mixed))
        result_ready.set()

    consumer = threading.Thread(target=consume_one, daemon=True)
    consumer.start()
    assert old_was_queued.wait(5.0)
    assert not result_ready.wait(0.05), "mix consumed the older candidate too early"
    release_exact.set()
    assert result_ready.wait(5.0)
    consumer.join(timeout=5.0)
    mixed.close()

    np.testing.assert_allclose(result[0], 0.50, atol=1e-6)


def test_mix_does_not_retry_failed_soundcard_import_on_capture_thread(
        monkeypatch, capsys):
    base = time.perf_counter_ns()

    def failed_import():
        raise RuntimeError("S_FALSE rejected")

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        yield _packet(base, 0.25)

    def speaker_must_not_start(**kwargs):
        pytest.fail("a failed caller-thread import must not be retried")
        yield  # pragma: no cover

    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(rt, "_import_soundcard", failed_import)
    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", speaker_must_not_start)

    assert [float(chunk[0]) for chunk in rt.mix_chunks()] == [0.25]
    err = capsys.readouterr().err
    assert err.count("S_FALSE rejected") == 1


def test_mix_speaker_failure_falls_back_once_to_mic_only(
        monkeypatch, capsys, fake_mix_backend):
    base = time.perf_counter_ns()

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        yield _packet(base, 0.25)
        yield _packet(base + 10_000_000, 0.50)

    def broken_speaker_chunks(*, stop_event, device_name, _timestamped):
        raise RuntimeError("loopback lost")
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", broken_speaker_chunks)

    assert [float(chunk[0]) for chunk in rt.mix_chunks()] == [0.25, 0.5]
    assert capsys.readouterr().err.count("loopback lost") == 1


def test_mix_speaker_failure_is_retried_and_resumes(
        monkeypatch, capsys, fake_mix_backend):
    """A lost loopback (device switched, call app restarted) is retried, so
    the other side's voice comes back without restarting hayamimi."""
    base = time.perf_counter_ns()
    later = base + 1_000_000_000  # far outside the sync window of `base`
    recovered = threading.Event()
    calls = []

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        yield _packet(base, 0.25)
        assert recovered.wait(2.0)
        time.sleep(0.05)  # let the recovered speaker enqueue its packet
        yield _packet(later, 0.25)

    def flaky_speaker_chunks(*, stop_event, device_name, _timestamped):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("loopback lost")
        recovered.set()
        yield _packet(later, 0.5)
        stop_event.wait(2.0)

    monkeypatch.setattr(rt, "SPEAKER_RETRY_S", 0.01)
    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", flaky_speaker_chunks)

    assert [float(chunk[0]) for chunk in rt.mix_chunks()] == [0.25, 0.75]
    err = capsys.readouterr().err
    assert err.count("loopback lost") == 1
    assert "speaker loopback capture resumed" in err
    assert len(calls) == 2


def test_mix_microphone_failure_is_fatal_and_stops_speaker(monkeypatch, fake_mix_backend):
    speaker_stopped = threading.Event()

    def broken_mic_chunks(*, stop_event, device_name, _timestamped):
        raise ValueError("microphone lost")
        yield  # pragma: no cover - makes this a generator

    def waiting_speaker_chunks(*, stop_event, device_name, _timestamped):
        while not stop_event.wait(0.01):
            if False:
                yield None
        speaker_stopped.set()

    monkeypatch.setattr(rt, "mic_chunks", broken_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", waiting_speaker_chunks)

    with pytest.raises(ValueError, match="microphone lost"):
        next(rt.mix_chunks())
    assert speaker_stopped.wait(1.0)


@pytest.mark.parametrize("input_arg, wav_path, platform, expected", [
    (None, None, "win32", "mix"),
    (None, "a.wav", "win32", "wav"),
    (None, None, "linux", "mic"),
    (None, None, "darwin", "mic"),
    ("mic", None, "win32", "mic"),
    ("speaker", None, "win32", "speaker"),
    ("ws", None, "win32", "ws"),
    ("mix", None, "linux", "mix"),
    ("wav", "a.wav", "win32", "wav"),
])
def test_default_input_mode(input_arg, wav_path, platform, expected):
    assert rt._default_input_mode(input_arg, wav_path, platform) == expected


def test_default_mix_hint_passes_chunks_through(capsys):
    assert list(rt._with_default_mix_hint(iter([1, 2]))) == [1, 2]
    assert capsys.readouterr().err == ""


def test_default_mix_hint_points_to_speaker_on_mic_failure(capsys):
    def broken_mix():
        yield 1
        raise RuntimeError("couldn't open microphone")

    hinted = rt._with_default_mix_hint(broken_mix())
    assert next(hinted) == 1
    with pytest.raises(RuntimeError, match="couldn't open microphone"):
        next(hinted)
    err = capsys.readouterr().err
    assert err.count("--input speaker") == 1


# ---- --input mix: 自分 (mic) / 相手 (speaker loopback) labels ---------------

def _chunk(value):
    return np.full(rt.WINDOW_SIZE, value, dtype=np.float32)


def _activity(pairs):
    """SourceActivity with one recorded chunk per (mic, speaker-or-None)."""
    act = rt.SourceActivity(rt.SAMPLE_RATE)
    for mic, spk in pairs:
        act.record(_chunk(mic), None if spk is None else _chunk(spk))
    return act


def test_source_activity_mic_only_is_self():
    act = _activity([(0.1, 0.0)] * 10 + [(0.1, None)] * 10)
    assert act.label(0, 20 * rt.WINDOW_SIZE) == rt.SELF_LABEL == "自分"


def test_source_activity_speaker_audible_is_other():
    act = _activity([(0.0, 0.1)] * 10)
    assert act.label(0, 10 * rt.WINDOW_SIZE) == rt.OTHER_LABEL == "相手"


def test_source_activity_both_sides_is_other():
    # the partner's voice played on the PC and picked up again by the mic
    act = _activity([(0.1, 0.1)] * 10)
    assert act.label(0, 10 * rt.WINDOW_SIZE) == rt.OTHER_LABEL


def test_source_activity_short_speaker_burst_below_fraction_is_self():
    # 1 of 10 chunks (10%) < SOURCE_OTHER_MIN_FRACTION: a notification blip
    act = _activity([(0.1, 0.0)] * 9 + [(0.1, 0.1)])
    assert act.label(0, 10 * rt.WINDOW_SIZE) == rt.SELF_LABEL


def test_source_activity_silence_is_self_and_unknown_range_is_unlabeled():
    act = _activity([(0.0, 0.0)] * 4)
    assert act.label(0, 4 * rt.WINDOW_SIZE) == rt.SELF_LABEL  # PC silent
    assert act.label(100 * rt.WINDOW_SIZE, 200 * rt.WINDOW_SIZE) == ""
    assert rt.SourceActivity().label(0, 1000) == ""


def test_source_activity_without_positions_uses_last_seconds():
    sr = rt.SAMPLE_RATE
    n_old = int(10 * sr / rt.WINDOW_SIZE)  # 10 s of partner speech, long ago
    n_new = int(4 * sr / rt.WINDOW_SIZE)   # then 4 s of the user alone
    act = _activity([(0.0, 0.1)] * n_old + [(0.1, 0.0)] * n_new)
    assert act.label() == rt.SELF_LABEL
    assert act.label(None, None) == rt.SELF_LABEL


def test_source_activity_drops_old_history():
    act = rt.SourceActivity(rt.SAMPLE_RATE, history_s=1.0)
    for _ in range(200):  # ~6.4 s, far more than the 1 s kept
        act.record(_chunk(0.0), _chunk(0.1))
    assert len(act._chunks) == int(rt.SAMPLE_RATE / rt.WINDOW_SIZE)
    assert act.label(0, rt.WINDOW_SIZE) == ""  # the start was dropped


def _mix_with_activity(monkeypatch, mic_values, spk_values):
    """Run the real mix_chunks() over aligned fake packets; return (chunks, activity)."""
    base = time.perf_counter_ns()
    speaker_all_queued = threading.Event()

    def fake_speaker_chunks(*, stop_event, device_name, _timestamped):
        for i, v in enumerate(spk_values):
            yield _packet(base + i * rt.CAPTURE_CHUNK_NS, v)
        speaker_all_queued.set()

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        assert speaker_all_queued.wait(5.0)
        for i, v in enumerate(mic_values):
            yield _packet(base + i * rt.CAPTURE_CHUNK_NS, v)

    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", fake_speaker_chunks)
    act = rt.SourceActivity(rt.SAMPLE_RATE)
    chunks = list(rt.mix_chunks(activity=act))
    return chunks, act


def test_mix_records_source_levels_without_changing_the_mixed_stream(
        monkeypatch, fake_mix_backend):
    n = 20
    mic = [0.1] * n + [0.0] * n   # user talks first
    spk = [0.0] * n + [0.2] * n   # then the partner on the PC
    chunks, act = _mix_with_activity(monkeypatch, mic, spk)

    assert len(chunks) == 2 * n
    assert all(c.shape == (rt.WINDOW_SIZE,) for c in chunks)
    np.testing.assert_allclose(chunks[0], 0.1, atol=1e-6)
    np.testing.assert_allclose(chunks[-1], 0.2, atol=1e-6)
    w = rt.WINDOW_SIZE
    assert act.label(0, n * w) == "自分"
    assert act.label(n * w, 2 * n * w) == "相手"


class _SegVad:
    """Fake VAD holding finished segments for drain_segments()."""

    def __init__(self, segments):
        self._segs = deque(types.SimpleNamespace(start=s, samples=a) for s, a in segments)

    def empty(self):
        return not self._segs

    @property
    def front(self):
        return self._segs[0]

    def pop(self):
        self._segs.popleft()


class _EchoAsr:
    """Text chosen by the buffer's last sample value (fast and refine alike)."""

    forced_lang = "ja"

    def __init__(self, texts):
        self.texts = texts  # {rounded last sample: text}

    def _identify_lang(self, buf, sr):
        return "ja"

    def transcribe(self, samples, sr, known_lang=None, speech_s=None, live=True, **kw):
        text = self.texts[round(float(samples[-1]), 2)]
        return {"text": text, "lang": "ja", "tier": "fake", "lid_ms": 0.0,
                "decode_ms": 0.0}


def _drain_events(q):
    out = []
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return out
        try:
            out.append(json.loads(item) if isinstance(item, (str, bytes)) else item)
        except ValueError:
            continue


@pytest.mark.parametrize("with_activity", [True, False])
def test_mix_finals_and_refines_carry_self_and_other_labels(
        monkeypatch, fake_mix_backend, tmp_path, with_activity):
    n = 20
    w = rt.WINDOW_SIZE
    chunks, act = _mix_with_activity(monkeypatch, [0.1] * n + [0.0] * n,
                                     [0.0] * n + [0.2] * n)
    audio = np.concatenate(chunks)
    sr = rt.SAMPLE_RATE
    history = rt.AudioHistory(sr, keep_s=30.0)
    history.push(audio)
    printer = rt.PartialPrinter(enabled=False)
    events = printer.hub.subscribe()
    asr = _EchoAsr({0.1: "こちらの声です", 0.2: "相手の声です"})
    transcript = tmp_path / "t.txt"
    refiner = rt.Refiner(asr, history, sr, printer, transcript_path=str(transcript))
    refiner.split_on_speaker_change = with_activity
    vad = _SegVad([(0, audio[:n * w]), (n * w, audio[n * w:])])
    try:
        rt.drain_segments(vad, sr, asr, rt.SessionStats(), printer, history,
                          refiner=refiner,
                          source_activity=act if with_activity else None)
        refiner.maybe_refine(0, force=True)
        refiner._task_queue.join()
    finally:
        refiner.close()

    evs = _drain_events(events)
    finals = [(e["speaker"], e["text"]) for e in evs if e["type"] == "final"]
    refines = [(e["speaker"], e["text"]) for e in evs if e["type"] == "refine"]
    if with_activity:
        assert finals == [("自分", "こちらの声です"), ("相手", "相手の声です")]
        # split on the source change: one refine line per side
        assert [s for s, _ in refines] == ["自分", "相手"]
        lines = transcript.read_text(encoding="utf-8").splitlines()
        assert [l for l in lines if l.strip()] == ["自分: こちらの声です", "相手: 相手の声です"]
    else:
        # other inputs (mic/speaker/wav/ws): no label, as before
        assert [s for s, _ in finals] == ["", ""]
        assert all(s == "" for s, _ in refines)


def _run_clock_skew(monkeypatch, delta_ns, packets=60):
    """Mix `packets` mic windows against a speaker whose stamps are `delta_ns`
    away from the mic's.  The speaker window k only arrives after mic window
    k-1 was consumed, so a skewed pair never finds a partner by waiting."""
    base = time.perf_counter_ns() - 60_000_000_000  # deadlines long past
    step = rt.CAPTURE_CHUNK_NS
    speaker_put = [threading.Event() for _ in range(packets)]
    consumed = [threading.Event() for _ in range(packets)]

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        for index in range(packets):
            assert speaker_put[index].wait(5.0)
            yield _packet(base + index * step, 0.25)

    def fake_speaker_chunks(*, stop_event, device_name, _timestamped):
        for index in range(packets):
            if index:
                assert consumed[index - 1].wait(5.0)
            yield _packet(base + index * step + delta_ns, 0.5)
            speaker_put[index].set()
        stop_event.wait(5.0)

    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", fake_speaker_chunks)
    mixed = rt.mix_chunks()
    values = []
    for index in range(packets):
        values.append(round(float(next(mixed)[0]), 3))
        consumed[index].set()
    mixed.close()
    return values


def test_mix_in_sync_speaker_is_never_realigned(monkeypatch, capsys, fake_mix_backend):
    values = _run_clock_skew(monkeypatch, 0)
    assert values == [0.75] * len(values)
    assert "out of sync" not in capsys.readouterr().err


@pytest.mark.parametrize("delta_ns", [
    -500_000_000,    # mic stamps run 0.5s ahead of the speaker's
    3_000_000_000,   # speaker stamps run 3s ahead (a stall burst)
])
def test_mix_realigns_speaker_after_clock_skew(
        monkeypatch, capsys, fake_mix_backend, delta_ns):
    """The other side's voice must come back within ~1.5s of packets (47)
    instead of staying silent for the rest of the meeting."""
    values = _run_clock_skew(monkeypatch, delta_ns)
    assert 0.75 in values[:rt.MIX_RESYNC_AFTER_CHUNKS + 15]
    first = values.index(0.75)
    assert values[first:] == [0.75] * (len(values) - first)
    assert capsys.readouterr().err.count("re-aligned") == 1


def test_mix_without_speaker_packets_is_never_realigned(
        monkeypatch, capsys, fake_mix_backend):
    base = time.perf_counter_ns() - 60_000_000_000

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        for index in range(rt.MIX_RESYNC_AFTER_CHUNKS * 2):
            yield _packet(base + index * rt.CAPTURE_CHUNK_NS, 0.25)

    def silent_speaker_chunks(*, stop_event, device_name, _timestamped):
        stop_event.wait(5.0)
        return
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", silent_speaker_chunks)

    assert [round(float(c[0]), 3) for c in rt.mix_chunks()] == \
        [0.25] * (rt.MIX_RESYNC_AFTER_CHUNKS * 2)
    assert "out of sync" not in capsys.readouterr().err


def _scripted_speaker_capture(monkeypatch, steps, value_at):
    """Run speaker_chunks() over a fake recorder whose record() call number
    `index` advances the fake clock by steps[index] and returns a window
    filled with value_at(index).  Returns (received packets, clock per call)."""
    clock = {"now": 10_000_000_000}
    now_at = []
    done = threading.Event()
    release = threading.Event()

    @contextmanager
    def fake_com_scope():
        yield

    class Speaker:
        id = "speaker-id"
        name = "Fake Speakers"

    class Recorder:
        calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def record(self, numframes):
            index = self.calls
            self.calls += 1
            if index < len(steps):
                clock["now"] += steps[index]
            else:
                done.set()
                release.wait(5.0)
            now_at.append(clock["now"])
            value = np.full(numframes, float(value_at(index)), dtype=np.float32)
            return np.column_stack([value, value])

    class Microphone:
        channels = 2

        def recorder(self, **kwargs):
            return Recorder()

    fake_sc = types.SimpleNamespace(get_microphone=lambda **kwargs: Microphone())
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setattr(rt, "_import_soundcard", lambda: fake_sc)
    monkeypatch.setattr(rt, "_windows_com_initialized", fake_com_scope)
    monkeypatch.setattr(rt, "_resolve_loopback_speaker", lambda name=None: Speaker())
    monkeypatch.setattr(rt.time, "perf_counter_ns", lambda: clock["now"])

    stop = threading.Event()
    received = []

    def consume():
        for packet in rt.speaker_chunks(stop_event=stop, _timestamped=True):
            received.append(packet)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    assert done.wait(5.0)
    time.sleep(0.3)  # let the consumer take the queued packets
    stop.set()
    release.set()
    consumer.join(timeout=5.0)
    return received, now_at


def test_speaker_capture_drops_stale_burst_after_a_stall(monkeypatch, capsys):
    """After a stall SoundCard returns the missed time as a burst of packets.
    Their stamps must not run ahead of the wall clock by more than the lead
    limit, and the capture must be back on the wall clock afterwards."""
    window = rt.CAPTURE_CHUNK_NS
    steps = [window] * 5 + [3_000_000_000] + [0] * 100 + [window] * 20
    # The sample value is the call index, to find each packet's clock.
    received, now_at = _scripted_speaker_capture(monkeypatch, steps, lambda index: index)

    assert len(received) > 20
    for packet in received:
        index = int(packet.samples[0])
        lead = packet.end_ns - now_at[index]
        assert lead <= rt.SPEAKER_MAX_LEAD_NS + rt.CAPTURE_CHUNK_NS, (index, lead)
    # Back on the wall clock once the stall's burst has been dropped.
    tail = [p for p in received if int(p.samples[0]) >= len(steps) - 5
            and int(p.samples[0]) < len(steps)]
    assert tail
    assert all(p.end_ns == now_at[int(p.samples[0])] for p in tail)
    assert len(received) < len(steps)  # some of the burst was dropped
    assert "dropped" in capsys.readouterr().err


def test_speaker_capture_gives_a_small_lead_back_in_silence_not_speech(monkeypatch, capsys):
    """A lead below the drop limit is worked off by leaving out silent
    windows; every window that carries the other side's voice is kept."""
    window = rt.CAPTURE_CHUNK_NS
    # speech, a burst of 4 speech windows (lead 128ms), speech, silence, speech
    steps = [window] * 5 + [0] * 4 + [window] * 2 + [window] * 6 + [window] * 5
    quiet = set(range(11, 17))

    def value_at(index):  # loud: 1 + index; quiet: far below the speech level
        return index * 1e-5 if index in quiet else 1.0 + index

    def index_of(packet):
        value = float(packet.samples[0])
        return int(value) - 1 if value >= 1.0 else round(value * 1e5)

    guarded = []
    real_guard = rt._skip_stall_zero_fill
    monkeypatch.setattr(rt, "_skip_stall_zero_fill",
                        lambda rec: (guarded.append(rec), real_guard(rec)))
    received, now_at = _scripted_speaker_capture(monkeypatch, steps, value_at)

    assert len(guarded) == 1  # the recorder is guarded against stall zeros
    got = [index_of(p) for p in received if index_of(p) < len(steps)]
    assert [i for i in got if i not in quiet] == \
        [i for i in range(len(steps)) if i not in quiet]  # no speech lost
    assert [i for i in got if i in quiet] == [13, 14, 15, 16]  # 2 x 32ms given back
    last = received[got.index(len(steps) - 1)]
    assert last.end_ns - now_at[len(steps) - 1] <= rt.SPEAKER_TRIM_LEAD_NS
    assert "dropped" not in capsys.readouterr().err


def test_stall_zero_fill_is_left_out_only_when_packets_wait():
    """SoundCard's zeros for a stall of our own thread come back with the real
    packets already queued: those zeros go, zeros of true silence stay."""
    zeros = np.zeros(8, dtype=np.float32)
    real = np.ones(8, dtype=np.float32)

    class Recorder:
        _idle_start_time = None
        available = 0
        script = [("zero-fill", zeros, 4), ("packet", real, 0), ("zero-fill", zeros, 0)]

        def _capture_available_frames(self):
            return self.available

        def _record_chunk(self):
            kind, chunk, self.available = self.script.pop(0)
            self._idle_start_time = 123 if kind == "zero-fill" else None
            return chunk

    rec = Recorder()
    rt._skip_stall_zero_fill(rec)
    assert rec._record_chunk() is real   # the stall's zeros were left out
    assert rec._record_chunk() is zeros  # nothing queued behind: real silence

    other = types.SimpleNamespace(record=lambda numframes: None)
    rt._skip_stall_zero_fill(other)      # not SoundCard 0.4.6: left alone
    assert not hasattr(other, "_record_chunk")


@pytest.mark.parametrize("transcript, log, no_log, expected", [
    (None, None, False, None),
    ("C:/t/2026-12-18_1722.txt", None, False, "C:/t/2026-12-18_1722.log"),
    ("C:/t/a.txt", "D:/x/my.log", False, "D:/x/my.log"),
    (None, "D:/x/my.log", False, "D:/x/my.log"),
    ("C:/t/a.txt", None, True, None),
    ("C:/t/a.txt", "D:/x/my.log", True, None),
])
def test_stderr_log_path(transcript, log, no_log, expected):
    assert rt._stderr_log_path(transcript, log, no_log) == expected


def test_stderr_log_copies_lines_with_a_time_stamp(tmp_path, monkeypatch):
    path = tmp_path / "meeting.log"
    console = io.StringIO()
    monkeypatch.setattr(rt.sys, "stderr", console)

    rt._install_stderr_log(str(path))
    print("[mix] speaker loopback capture stopped: lost", file=rt.sys.stderr)
    rt.sys.stderr.write("partial ")
    rt.sys.stderr.write("line\r\n")
    rt.sys.stderr.flush()

    assert console.getvalue() == (
        "[mix] speaker loopback capture stopped: lost\npartial line\r\n")
    lines = path.read_text(encoding="utf-8").splitlines()
    assert "hayamimi started" in lines[0]
    import re
    assert re.fullmatch(r"\d\d:\d\d:\d\d \[mix\] speaker loopback capture stopped: lost",
                        lines[1])
    assert re.fullmatch(r"\d\d:\d\d:\d\d partial line", lines[2])


def test_stderr_log_without_a_path_leaves_stderr_alone(monkeypatch):
    console = io.StringIO()
    monkeypatch.setattr(rt.sys, "stderr", console)
    rt._install_stderr_log(None)
    assert rt.sys.stderr is console


def test_stderr_log_unwritable_path_warns_and_keeps_going(tmp_path, monkeypatch):
    console = io.StringIO()
    monkeypatch.setattr(rt.sys, "stderr", console)
    rt._install_stderr_log(str(tmp_path / "missing-dir" / "x.log"))
    assert "[log] cannot write" in console.getvalue()
    assert rt.sys.stderr is console


def test_capture_notice_goes_to_stderr_and_the_sink(monkeypatch, capsys):
    got = []
    monkeypatch.setattr(rt, "_capture_notice_sink", got.append)
    rt._capture_notice("[mix] something", "日本語の知らせ")
    assert capsys.readouterr().err == "[mix] something\n"
    assert len(got) == 1
    assert got[0]["type"] == "capture_notice" and got[0]["text"] == "日本語の知らせ"


def test_capture_notice_without_a_sink_or_with_a_broken_sink(monkeypatch, capsys):
    monkeypatch.setattr(rt, "_capture_notice_sink", None)
    rt._capture_notice("[mic] a", "あ")

    def broken(event):
        raise RuntimeError("dashboard gone")

    monkeypatch.setattr(rt, "_capture_notice_sink", broken)
    rt._capture_notice("[mic] b", "い")  # must not raise into audio capture
    assert capsys.readouterr().err == "[mic] a\n[mic] b\n"


def test_mix_speaker_notices_reach_the_dashboard(monkeypatch, capsys, fake_mix_backend):
    notices = []
    monkeypatch.setattr(rt, "_capture_notice_sink", notices.append)
    values = _run_clock_skew(monkeypatch, 3_000_000_000)
    assert 0.75 in values
    texts = [n["text"] for n in notices]
    assert any("相手の声の時刻" in t and "合わせ直しました" in t for t in texts)
    assert "re-aligned" in capsys.readouterr().err


def test_mix_speaker_failure_and_recovery_notices(monkeypatch, capsys, fake_mix_backend):
    notices = []
    monkeypatch.setattr(rt, "_capture_notice_sink", notices.append)
    base = time.perf_counter_ns()
    later = base + 1_000_000_000
    recovered = threading.Event()
    calls = []

    def fake_mic_chunks(*, stop_event, device_name, _timestamped):
        yield _packet(base, 0.25)
        assert recovered.wait(2.0)
        time.sleep(0.05)
        yield _packet(later, 0.25)

    def flaky_speaker_chunks(*, stop_event, device_name, _timestamped):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("loopback lost")
        recovered.set()
        yield _packet(later, 0.5)
        stop_event.wait(2.0)

    monkeypatch.setattr(rt, "SPEAKER_RETRY_S", 0.01)
    monkeypatch.setattr(rt, "mic_chunks", fake_mic_chunks)
    monkeypatch.setattr(rt, "speaker_chunks", flaky_speaker_chunks)

    assert [float(chunk[0]) for chunk in rt.mix_chunks()] == [0.25, 0.75]
    texts = [n["text"] for n in notices]
    assert len(texts) == 2
    assert "取り込みに失敗しました" in texts[0] and "試し直しています" in texts[0]
    assert "取り込みが戻りました" in texts[1]
    assert "loopback lost" not in "".join(texts)  # no raw exception text on screen


def test_hub_replays_the_latest_capture_notice_to_a_new_dashboard():
    import json as _json
    from subtitle_server import EventHub

    hub = EventHub()
    hub.publish({"type": "capture_notice", "text": "一つ目", "at": 1.0})
    hub.publish({"type": "capture_notice", "text": "二つ目", "at": 2.0})
    hub.publish({"type": "partial", "text": "字幕"})

    late = hub.subscribe()
    replay = _json.loads(late.get_nowait())
    assert replay["text"] == "二つ目" and replay["type"] == "capture_notice"
    assert late.empty()  # captions and notices are the only live traffic
    hub.unsubscribe(late)

    fresh = EventHub().subscribe()
    assert fresh.empty()


def test_dashboard_has_a_one_line_capture_notice_that_fades():
    from subtitle_server import DASHBOARD_HTML

    assert 'id="capture-notice"' in DASHBOARD_HTML
    assert 'ev.type === "capture_notice"' in DASHBOARD_HTML
    assert "NOTICE_DIM_S" in DASHBOARD_HTML and "NOTICE_HIDE_S" in DASHBOARD_HTML
    # AI/engine text goes in with textContent, never innerHTML
    assert "noticeEl.textContent" in DASHBOARD_HTML
    assert "noticeEl.innerHTML" not in DASHBOARD_HTML


def _capture_over_a_moving_default(monkeypatch, device_name, default_at):
    """Run speaker_chunks() for 100 record() calls of 32ms (fake clock).
    default_at(call) names the default output at that moment (None = there is
    none).  Each device plays its own level, so the packets tell the source."""
    levels = {"Speakers": 0.0, "Headphones": 0.5}
    clock = {"now": 10_000_000_000, "calls": 0}
    opened, notices = [], []
    done, release = threading.Event(), threading.Event()

    @contextmanager
    def fake_com_scope():
        yield

    def speaker(name):
        return types.SimpleNamespace(id="id-" + name, name=name)

    def default_speaker():
        name = default_at(clock["calls"])
        if name is None:
            raise RuntimeError("no default device")
        return speaker(name)

    class Recorder:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            opened.append(self.name)
            return self

        def __exit__(self, *exc_info):
            return False

        def record(self, numframes):
            clock["calls"] += 1
            if clock["calls"] > 100:
                done.set()
                release.wait(5.0)
            clock["now"] += rt.CAPTURE_CHUNK_NS
            return np.full((numframes, 2), levels[self.name], dtype=np.float32)

    def get_microphone(*, id, include_loopback):
        return types.SimpleNamespace(
            channels=2, recorder=lambda **kwargs: Recorder(id.removeprefix("id-")))

    fake_sc = types.SimpleNamespace(
        default_speaker=default_speaker, get_microphone=get_microphone,
        all_speakers=lambda: [speaker(name) for name in levels])
    monkeypatch.setattr(rt.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "soundcard", fake_sc)
    monkeypatch.setattr(rt, "_windows_com_initialized", fake_com_scope)
    monkeypatch.setattr(rt, "_capture_notice_sink", notices.append)
    monkeypatch.setattr(rt.time, "perf_counter_ns", lambda: clock["now"])

    stop = threading.Event()
    received = []

    def consume():
        for packet in rt.speaker_chunks(stop_event=stop, device_name=device_name,
                                        _timestamped=True):
            received.append(packet)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    assert done.wait(5.0)
    time.sleep(0.3)  # let the consumer take the queued packets
    stop.set()
    release.set()
    consumer.join(timeout=5.0)
    return opened, received, notices


def test_speaker_capture_follows_the_default_output(monkeypatch, capsys):
    # Headphones plugged in after the start: the call moves there while the
    # old endpoint stays open and silent.
    opened, received, notices = _capture_over_a_moving_default(
        monkeypatch, None, lambda call: "Speakers" if call < 20 else "Headphones")
    assert opened == ["Speakers", "Headphones"]
    heard = [float(packet.samples[0]) for packet in received]
    assert heard[0] == 0.0
    assert heard.index(0.5) <= 33  # within about a second
    ends = [packet.end_ns for packet in received]
    assert ends == sorted(ends)  # mix relies on it across the switch
    assert len(notices) == 1 and "Headphones" in notices[0]["text"]
    err = capsys.readouterr().err
    assert "[speaker] capturing 'Speakers'" in err
    assert "now capturing 'Headphones'" in err


def test_speaker_capture_with_a_named_device_stays_on_it(monkeypatch):
    opened, _, notices = _capture_over_a_moving_default(
        monkeypatch, "speakers", lambda call: "Headphones")
    assert opened == ["Speakers"]
    assert notices == []


def test_speaker_capture_survives_a_moment_without_a_default_output(monkeypatch):
    opened, _, notices = _capture_over_a_moving_default(
        monkeypatch, None, lambda call: None if 20 < call < 60 else "Speakers")
    assert opened == ["Speakers"]
    assert notices == []
