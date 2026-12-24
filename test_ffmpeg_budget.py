"""FFmpeg must not size its decoder/filter pools from the HOST core count.

The Render free instance allows ~0.1 CPU but the kernel reports many host
cores. FFmpeg's `av_cpu_count()` ignores the cgroup quota, so a plain
`ffmpeg -i clip.mp4 ...` spawns one frame-thread buffer per host core at the
FULL source resolution. Measured locally on a 4K clip rendered to 720p:

  default (4 visible cores): 204 MB RSS, 14 threads
  -threads 8:                283 MB RSS, 31 threads
  -threads 16:               471 MB RSS
  -threads 32:               855 MB RSS, 40 threads

Streamlit + the caption engine already sit at ~250 MB of the 512MiB limit,
so on a many-core host the decoder's frame buffers alone pushed the instance
over the limit (Render `oomKilled {memoryLimit: "512Mi"}`) even for clips
well under 100 MB.

These tests pin the thread budget and verify every server FFmpeg path passes
the caps BEFORE `-i` (input decoder + filter graph), and that only one
server render runs at a time.
"""
import builtins
import io
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from backend import audio_util, ffmpeg_budget, renderer  # noqa: E402


# ------------------------------------------------------------------ budget
def test_cgroup_v2_quota_is_read(monkeypatch):
    real_open = builtins.open

    def fake_open(path, *a, **k):
        if str(path) == "/sys/fs/cgroup/cpu.max":
            return io.StringIO("10000 100000\n")
        if str(path).startswith("/sys/fs/cgroup"):
            raise OSError(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert ffmpeg_budget.cpu_quota() == pytest.approx(0.1)


def test_cgroup_v1_quota_is_read(monkeypatch):
    real_open = builtins.open
    values = {
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "25000\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000\n",
    }

    def fake_open(path, *a, **k):
        key = str(path)
        if key in values:
            return io.StringIO(values[key])
        if key.startswith("/sys/fs/cgroup"):
            raise OSError(path)
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert ffmpeg_budget.cpu_quota() == pytest.approx(0.25)


def test_thread_budget_is_one_on_a_fractional_core_host():
    assert ffmpeg_budget.thread_budget(0.1) == 1
    assert ffmpeg_budget.thread_budget(0.5) == 1
    assert ffmpeg_budget.thread_budget(0.99) == 1


def test_thread_budget_is_capped_at_four_on_big_hosts():
    assert ffmpeg_budget.thread_budget(1.0) == 1
    assert ffmpeg_budget.thread_budget(4.0) == 4
    assert ffmpeg_budget.thread_budget(16.0) == 4
    assert ffmpeg_budget.thread_budget(128.0) == 4


def test_input_thread_caps_shape():
    assert ffmpeg_budget.input_thread_caps(0.1) == [
        "-threads", "1", "-filter_threads", "1", "-filter_complex_threads", "1",
    ]
    assert ffmpeg_budget.input_thread_caps(4.0) == [
        "-threads", "4", "-filter_threads", "4", "-filter_complex_threads", "4",
    ]


# ------------------------------------------------------------- render path
class _FakeProc:
    def __init__(self, cmd, **kw):
        self.cmd = cmd
        self.returncode = 0
        self.stdout = iter([])

    def wait(self):
        return self.returncode


def _assert_caps_before_i(cmd, expected):
    i = cmd.index("-i")
    before = cmd[:i]
    assert before[before.index("-threads") + 1] == expected
    assert before[before.index("-filter_threads") + 1] == expected
    assert before[before.index("-filter_complex_threads") + 1] == expected


def test_render_captions_caps_decoder_and_filter_threads(monkeypatch, tmp_path):
    captured = {}

    def fake_popen(cmd, **kw):
        # The render gate must be held while FFmpeg runs.
        assert renderer._render_gate.locked()
        captured["cmd"] = cmd
        return _FakeProc(cmd, **kw)

    monkeypatch.setattr(renderer, "_cpu_quota", lambda: 0.1)
    monkeypatch.setattr(renderer, "has_video_stream", lambda p: True)
    monkeypatch.setattr(renderer, "probe_duration", lambda p: 4.0)
    monkeypatch.setattr(renderer, "probe_video_size", lambda p: (3840, 2160))
    monkeypatch.setattr(renderer, "detect_encoder", lambda: "libx264")
    monkeypatch.setattr(renderer.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(renderer, "TEMP_DIR", str(tmp_path))

    out = renderer.render_captions(
        "clip.mp4", "1\n00:00:00,000 --> 00:00:01,000\nTest\n\n",
        width=1280, height=720,
    )
    cmd = captured["cmd"]
    _assert_caps_before_i(cmd, "1")
    assert not renderer._render_gate.locked()
    # Output encoder stays single-threaded too (ultrafast on 0.1 CPU).
    after = cmd[cmd.index("-i"):]
    assert after[after.index("-threads") + 1] == "1"
    assert "ultrafast" in cmd
    os.remove(out) if os.path.exists(out) else None


def test_render_preview_caps_decoder_and_filter_threads(monkeypatch, tmp_path):
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        return types.SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(renderer, "_cpu_quota", lambda: 0.1)
    monkeypatch.setattr(renderer, "probe_video_size", lambda p: (3840, 2160))
    monkeypatch.setattr(renderer.subprocess, "run", fake_run)
    monkeypatch.setattr(renderer, "TEMP_DIR", str(tmp_path))

    out = renderer.render_preview("clip.mp4", "1\n00:00:00,000 --> 00:00:01,000\nx\n")
    _assert_caps_before_i(captured["cmd"], "1")
    if os.path.exists(out):
        os.remove(out)


def test_full_core_host_uses_a_bounded_budget_not_the_host_count(monkeypatch):
    captured = {}

    def fake_popen(cmd, **kw):
        captured["cmd"] = cmd
        return _FakeProc(cmd, **kw)

    # 32 visible cores, fractional quota simulated via _cpu_quota is already
    # covered; a 4-core quota must still cap at 4.
    monkeypatch.setattr(renderer, "_cpu_quota", lambda: 32.0)
    monkeypatch.setattr(renderer, "has_video_stream", lambda p: True)
    monkeypatch.setattr(renderer, "probe_duration", lambda p: 4.0)
    monkeypatch.setattr(renderer, "probe_video_size", lambda p: (1920, 1080))
    monkeypatch.setattr(renderer, "detect_encoder", lambda: "libx264")
    monkeypatch.setattr(renderer.subprocess, "Popen", fake_popen)

    out = renderer.render_captions(
        "clip.mp4", "1\n00:00:00,000 --> 00:00:01,000\nx\n")
    _assert_caps_before_i(captured["cmd"], "4")
    if os.path.exists(out):
        os.remove(out)


# --------------------------------------------------------------- audio path
def _fake_run_creating_output(captured):
    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        out = cmd[-1]
        with open(out, "wb") as f:
            f.write(b"RIFF")  # enough for the size>0 check
        return types.SimpleNamespace(returncode=0, stderr=b"")
    return fake_run


def test_ensure_16k_mono_caps_threads_and_skips_video(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(ffmpeg_budget, "cpu_quota", lambda: 0.1)
    monkeypatch.setattr(audio_util.subprocess, "run",
                        _fake_run_creating_output(captured))

    out, owned = audio_util.ensure_16k_mono("clip.mp4", tmp_dir=str(tmp_path))
    cmd = captured["cmd"]
    _assert_caps_before_i(cmd, "1")
    assert "-vn" in cmd
    assert owned is True
    os.remove(out)


def test_extract_audio_caps_threads(monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(ffmpeg_budget, "cpu_quota", lambda: 0.1)
    monkeypatch.setattr(audio_util.subprocess, "run",
                        _fake_run_creating_output(captured))

    out, _dur = audio_util.extract_audio("clip.mp4", tmp_dir=str(tmp_path))
    _assert_caps_before_i(captured["cmd"], "1")
    os.remove(out)


# ----------------------------------------------------------- source guards
def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def test_every_server_ffmpeg_path_uses_the_thread_budget():
    """A new ffmpeg call without caps would bring the OOM back."""
    checks = {
        "backend/renderer.py": [
            "input_thread_caps(_cpu_quota())",
        ],
        "backend/audio_util.py": [
            "input_thread_caps()",
        ],
        "backend/main.py": [
            "input_thread_caps(cpu_quota())",
            "thread_budget()",
        ],
        "backend/aligner.py": [
            "input_thread_caps()",
        ],
        "backend/providers/gemini.py": [
            "input_thread_caps()",
        ],
    }
    for rel, needles in checks.items():
        src = _read(rel)
        for needle in needles:
            assert needle in src, f"{rel} lost {needle!r}"


def test_render_gate_serializes_renders():
    """Two concurrent server renders would sum their frame buffers even
    with thread caps, so render_captions takes a process-wide lock."""
    src = _read("backend/renderer.py")
    assert "_render_gate = threading.Lock()" in src
    assert "with _render_gate:" in src


def test_sync_caches_are_bounded():
    src = _read("backend/main.py")
    assert "_VAD_CACHE_MAX" in src
    assert "if len(_VAD_RUNS_CACHE) >= _VAD_CACHE_MAX" in src
    assert "_SYNC_CACHE_MAX = 4" in src


def test_health_reports_thread_budget_diagnostics():
    src = _read("backend/main.py")
    for key in ("cpu_count", "cpu_quota", "ffmpeg_threads", "rss_mb"):
        assert f'"{key}"' in src
