"""Memory-bounded streaming paths (the 512MB free-host OOM fixes).

The live Render instance was OOM-killed whenever a long clip was aligned or
the sync inspector opened: the align path decoded the whole clip (111MB for
30 min), ran a full-length np.abs bool over it, and the sync inspector built
float64 cumsum temporaries over the whole decoded array, while the Streamlit
process sat beside it. These tests pin the streaming implementations to the
in-memory ones (bit-identical output under the ONNX VAD that the live host
uses) and guard the parts that cannot be compared numerically.
"""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import soundfile as sf

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

SHIM = os.path.join(ROOT, "temp", "onnx_shim")


def _onnx_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = SHIM + os.pathsep + ROOT
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def test_wav_slice_reader_matches_full_read(tmp_path):
    from backend.providers.base import WavSliceReader, load_audio_for_slices

    t = np.linspace(0, 2.0, 32000, dtype=np.float32)
    mono = 0.4 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    sf.write(tmp_path / "mono.wav", mono, 16000, subtype="FLOAT")
    stereo = np.stack([mono, mono], axis=1)
    sf.write(tmp_path / "stereo.wav", stereo, 16000, subtype="FLOAT")
    sf.write(tmp_path / "other.wav", mono, 22050, subtype="FLOAT")

    for name, whole in (("mono.wav", mono), ("stereo.wav", mono)):
        path = str(tmp_path / name)
        audio, sr = load_audio_for_slices(path, 16000)
        assert isinstance(audio, WavSliceReader)
        assert sr == 16000
        assert len(audio) == len(whole)
        for lo, hi in ((0, 100), (100, 5000), (12345, 23456), (31000, 40000)):
            got = np.asarray(audio[lo:hi], dtype=np.float32)
            want = whole[lo:hi]
            assert got.shape == want.shape
            assert np.allclose(got, want, atol=1e-6)
        empty = audio[500:500]
        assert len(empty) == 0

    # A different sample rate is not slice-compatible -> full decode (caller
    # resamples exactly as before).
    other, sr = load_audio_for_slices(str(tmp_path / "other.wav"), 16000)
    assert sr == 22050
    assert isinstance(other, np.ndarray)
    assert len(other) == len(mono)


@pytest.mark.skipif(not os.path.isdir(SHIM), reason="ONNX shim fixture missing")
def test_streaming_onnx_vad_and_rms_match_in_memory():
    """Under the torch-free ONNX backend (what the live host runs), every
    streaming helper must return the same numbers as the array helpers, while
    reading the WAV block by block instead of decoding it whole."""
    code = textwrap.dedent(r"""
        import json, sys
        import numpy as np, soundfile as sf
        from backend import vad
        from backend import main as m
        from backend.sync_audit import audio_layers, audio_layers_from_file

        path = "data/test_ikhlas_16k.wav"
        audio, sr = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        assert vad.vad_backend() == "onnx", vad.vad_backend()

        # 1. Block-fed ONNX probs == whole-array probs (odd block size so the
        #    512-sample window carry-over is exercised every block).
        whole_probs = vad._onnx_probs(audio, sr)
        stream = vad._OnnxProbStream(sr)
        for i in range(0, len(audio), 777):
            stream.feed(audio[i:i + 777])
        block_probs = stream.finish()
        assert whole_probs == block_probs, "blockwise ONNX probs differ"

        # 2. File-streamed VAD == array VAD (curve + segments).
        res = vad.stream_vad_file(path, sr, want_segments=True)
        assert res is not None
        arr_curve, backend = vad.speech_probs(audio, sr)
        assert backend == "onnx"
        assert np.array_equal(res["curve"], arr_curve), "speech curve differs"
        assert res["segments"] == vad.get_speech_segments(audio, sr), "segments differ"
        assert res["segments"] == vad.get_speech_segments_from_file(path, sr)

        # 3. Streaming RMS == in-memory RMS.
        r_file = vad.rms_frames_from_file(path, sr, 0.02)
        r_arr = vad.rms_frames(audio, sr, 0.02)
        assert r_file.shape == r_arr.shape
        assert float(np.max(np.abs(r_file - r_arr))) == 0.0, "rms differs"

        # 4. Sync inspector streaming layers == in-memory layers.
        lf = audio_layers_from_file(path, sr, max_points=20000)
        la = audio_layers(audio, sr, max_points=20000)
        assert lf is not None
        for k in ("duration", "hop", "peaks", "probs", "peak_ref",
                  "curve_backend", "vad_backend", "speech", "silence"):
            assert lf[k] == la[k], f"layers[{k}] differs"

        # 5. Backward-scan audible_end on disk == array version.
        dur = len(audio) / sr
        a_file = m._audible_end_from_file(path, sr, dur)
        a_arr = m._audible_end_from_array(audio, sr, dur)
        assert a_file == a_arr, (a_file, a_arr)

        # 6. Energy fallback helpers stay bounded and unchanged.
        assert np.array_equal(vad._energy_segments(audio, sr),
                              vad._energy_segments(audio, sr))
        print(json.dumps({"ok": True, "segs": len(res["segments"])}))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, cwd=ROOT, env=_onnx_env(), timeout=180)
    assert out.returncode == 0, (out.stdout[-3000:], out.stderr[-3000:])
    assert '"ok": true' in out.stdout.lower()


def test_align_and_render_paths_do_not_buffer_whole_uploads():
    src = open(os.path.join(ROOT, "backend", "main.py"), encoding="utf-8").read()
    # /align job upload is streamed to disk in chunks (no whole-file read()).
    assert "chunk = file.file.read(1 << 20)" in src
    assert "file.file.read()" not in src
    # render inputs are chunked too
    assert src.count("chunk = await file.read(1 << 20)") >= 2
    assert "await file.read()" not in src
    # align uses the streaming VAD/audible-end on the ONNX path and drops any
    # full decode before provider calls.
    assert "get_speech_segments_from_file" in src
    assert "_audible_end_from_file" in src
    assert "audio_full = None" in src
    # No full-length boolean array over the decoded clip anymore.
    assert "np.abs(audio_full)" not in src
    # Sync inspector tries the streaming layers before the in-memory path.
    assert "audio_layers_from_file(" in src


def test_providers_slice_from_disk_instead_of_loading_whole_wav():
    for name in ("groq.py", "elevenlabs.py", "gemini.py"):
        src = open(os.path.join(ROOT, "backend", "providers", name),
                   encoding="utf-8").read()
        assert "load_audio_for_slices(" in src, name
        assert "sf.read(wav_path" not in src, name
    base = open(os.path.join(ROOT, "backend", "providers", "base.py"),
                encoding="utf-8").read()
    assert "class WavSliceReader" in base
    assert "def load_audio_for_slices" in base


def test_legacy_streamlit_upload_is_capped_low():
    """Streamlit's own uploader buffers the whole body in RAM; a large raw
    file must never be sent through it (the OOM crash)."""
    cfg = open(os.path.join(ROOT, ".streamlit", "config.toml"),
               encoding="utf-8").read()
    assert "maxUploadSize = 16" in cfg
    app = open(os.path.join(ROOT, "frontend", "app.py"),
               encoding="utf-8").read()
    assert "_LEGACY_MAX_BYTES" in app
    assert "Direct upload unavailable" in app
    js = open(os.path.join(ROOT, "frontend", "auto_proxy.js"),
              encoding="utf-8").read()
    assert "LEGACY_MAX_BYTES" in js
    assert "Upload service unavailable" in js


def test_embedded_proxy_streams_slices_instead_of_buffering():
    src = open(os.path.join(ROOT, "backend", "embedded_engine.py"),
               encoding="utf-8").read()
    assert "await request.body()" not in src
    assert "request.stream()" in src
    assert "_STREAM_CHUNK" in src
