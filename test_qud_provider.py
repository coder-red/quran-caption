"""QUD³ provider: SSE parsing, stage progress, and the retry policy.

The aligner is a hosted service, so the provider's job is: stream a multipart
POST, turn `progress` events into the UI bar, return the `result` event, and
classify failures so a quota/outage falls back instead of hanging or retrying
forever. Everything here is offline (fake requests module).
"""
import hashlib
import http.server
import json
import os
import sys
import threading
import tracemalloc
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.providers import qud as qud_mod
from backend.providers.qud import QudProvider, QudUnavailable, validate_response


class FakeResp:
    def __init__(self, status=200, lines=None, body=None, text=None):
        self.status_code = status
        self._lines = list(lines or [])
        self._body = body if body is not None else {}
        self.text = text if text is not None else json.dumps(self._body)

    def iter_lines(self, decode_unicode=True):
        yield from self._lines

    def json(self):
        return self._body


class FakeRequests(types.SimpleNamespace):
    RequestException = ConnectionError

    def __init__(self, responses):
        super().__init__()
        self._responses = list(responses)
        self.calls = []
        self.post = self._post

    def _post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        resp = self._responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(b"RIFF....WAVEfmt ")
    return str(path)


def _provider(responses, monkeypatch, sleeps=None):
    fake = FakeRequests(responses)
    monkeypatch.setattr(qud_mod, "requests", fake)
    monkeypatch.setattr(qud_mod.time, "sleep", sleeps.append if sleeps is not None
                        else (lambda s: None))
    return fake, QudProvider(url="https://example.test/api/v1")


def _sse(*lines):
    return list(lines)


RESULT = {"segments": [{"kind": "quran", "ref_from": "59:1:1", "ref_to": "59:1:2",
                        "time_from": 0.3, "time_to": 1.9, "confidence": 0.93,
                        "words": []}]}


def test_stream_parses_stages_and_returns_result(monkeypatch, audio):
    lines = _sse(
        ": keepalive",
        "",
        "event: progress",
        'data: {"stage": "queued_gpu"}',
        "event: progress",
        'data: {"stage": "segmenting"}',
        "event: progress",
        'data: {"stage": "transcribing", "step": 3, "steps": 6}',
        "event: progress",
        'data: {"stage": "matching"}',
        "event: result",
        "data: " + json.dumps(RESULT),
    )
    fake, provider = _provider([FakeResp(lines=lines)], monkeypatch)
    seen = []
    out = provider.align(audio, progress_cb=lambda p, l: seen.append((p, l)))

    assert out == RESULT
    assert [(round(p), l) for p, l in seen][0][0] == 20
    pcts = [round(p) for p, _ in seen]
    assert pcts == [20, 30, 50, 68], pcts  # transcribing: 35 + 30*3/6
    url, kwargs = fake.calls[0]
    assert url == "https://example.test/api/v1/align/audio/stream"
    body = kwargs["data"]
    assert isinstance(body, qud_mod._MultipartBody)
    assert "files" not in kwargs, "files= buffers the whole upload in RAM"
    assert kwargs["headers"] == {"Content-Type": body.content_type}
    assert kwargs["stream"] is True
    raw = b"".join(body)
    assert f'name="device"\r\n\r\n{provider.device}\r\n'.encode() in raw
    assert f'name="model_name"\r\n\r\n{provider.model}\r\n'.encode() in raw
    assert b'name="riwayah"\r\n\r\nhafs\r\n' in raw
    assert b'name="audio"; filename="audio.wav"' in raw


def test_503_is_retried_with_backoff(monkeypatch, audio):
    sleeps = []
    lines = ["event: result", "data: " + json.dumps(RESULT)]
    fake, provider = _provider(
        [FakeResp(status=503, body={"code": "busy", "message": "overloaded"}),
         FakeResp(lines=lines)],
        monkeypatch, sleeps=sleeps)
    out = provider.align(audio)
    assert out == RESULT
    assert len(fake.calls) == 2
    assert sleeps == [3.0], sleeps


def test_402_raises_immediately(monkeypatch, audio):
    sleeps = []
    fake, provider = _provider(
        [FakeResp(status=402, body={"code": "quota", "message": "no GPU quota"})],
        monkeypatch, sleeps=sleeps)
    with pytest.raises(QudUnavailable) as exc:
        provider.align(audio)
    assert "quota" in str(exc.value).lower()
    assert len(fake.calls) == 1
    assert sleeps == []


def test_429_short_retry_after_is_honoured(monkeypatch, audio):
    sleeps = []
    lines = ["event: result", "data: " + json.dumps(RESULT)]
    fake, provider = _provider(
        [FakeResp(status=429, body={"code": "rate_limited",
                                    "message": "slow down",
                                    "detail": {"retry_after_s": 4}}),
         FakeResp(lines=lines)],
        monkeypatch, sleeps=sleeps)
    assert provider.align(audio) == RESULT
    assert sleeps == [4.0], sleeps
    assert len(fake.calls) == 2


def test_429_long_retry_after_fails_fast(monkeypatch, audio):
    sleeps = []
    fake, provider = _provider(
        [FakeResp(status=429, body={"code": "rate_limited", "message": "later",
                                    "detail": {"retry_after_s": 120}})],
        monkeypatch, sleeps=sleeps)
    with pytest.raises(QudUnavailable):
        provider.align(audio)
    assert len(fake.calls) == 1, "a 120 s wait must fall back, not sleep"
    assert sleeps == []


def test_connection_error_retries_then_gives_up(monkeypatch, audio):
    sleeps = []
    fake, provider = _provider(
        [ConnectionError("connection reset")] * 3, monkeypatch, sleeps=sleeps)
    with pytest.raises(QudUnavailable):
        provider.align(audio)
    assert len(fake.calls) == 3
    assert sleeps == [3.0, 6.0], sleeps


def test_stream_without_result_is_transient(monkeypatch, audio):
    sleeps = []
    fake, provider = _provider(
        [FakeResp(lines=["event: progress", 'data: {"stage": "building"}'])] * 3,
        monkeypatch, sleeps=sleeps)
    with pytest.raises(QudUnavailable) as exc:
        provider.align(audio)
    assert exc.value.transient
    assert len(fake.calls) == 3


def test_error_event_raises(monkeypatch, audio):
    lines = ["event: error",
             'data: {"code": "alignment_failed", "message": "no speech", "status": 422}']
    fake, provider = _provider([FakeResp(lines=lines)], monkeypatch)
    with pytest.raises(QudUnavailable) as exc:
        provider.align(audio)
    assert "no speech" in str(exc.value)
    assert len(fake.calls) == 1


def test_validate_response_requires_a_quran_segment():
    with pytest.raises(QudUnavailable):
        validate_response({"segments": []})
    with pytest.raises(QudUnavailable):
        validate_response({"segments": [{"kind": "special", "special_type": "Basmala"}]})
    assert validate_response(RESULT) is RESULT


def test_transcribe_is_not_supported():
    with pytest.raises(QudUnavailable):
        QudProvider().transcribe(audio)


def test_streaming_multipart_body_matches_exact_wire_format(tmp_path):
    payload = b"ID3\x00\xff" * 500  # binary content must pass through untouched
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(payload)
    body = qud_mod._MultipartBody(
        {"device": "GPU", "model_name": "Base", "riwayah": "hafs"},
        "audio", "clip.mp3", "audio/mpeg", str(clip), chunk_size=64)
    boundary = body.content_type.split("boundary=")[1].encode()
    raw = b"".join(body)
    assert len(body) == len(raw)
    expected = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="device"\r\n\r\nGPU\r\n'
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="model_name"\r\n\r\nBase\r\n'
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="riwayah"\r\n\r\nhafs\r\n'
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="audio"; '
        b'filename="clip.mp3"\r\n'
        b"Content-Type: audio/mpeg\r\n\r\n"
        + payload +
        b"\r\n--" + boundary + b"--\r\n"
    )
    assert raw == expected


class _UploadCapture(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.server.content_type = self.headers.get("Content-Type")
        self.server.declared = n
        h = hashlib.sha256()
        got = 0
        head = b""
        tail = b""
        while got < n:
            chunk = self.rfile.read(min(256 * 1024, n - got))
            if not chunk:
                break
            if not head:
                head = chunk[:4096]
            tail = (tail + chunk)[-4096:]
            h.update(chunk)
            got += len(chunk)
        self.server.received = got
        self.server.sha = h.hexdigest()
        self.server.head = head
        self.server.tail = tail
        payload = (b"event: result\ndata: "
                   + json.dumps(RESULT).encode() + b"\n\n")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def test_large_upload_streams_without_buffering(tmp_path):
    """A 32MB source must not add ~64MB to RAM (the live OOM).

    requests' files= path does fp.read() + encode_multipart_formdata, i.e.
    roughly twice the file size. The streaming body reads 256KB chunks; for
    a 32MB file the old path traces ~64MB, the streaming path only a few MB.
    """
    size = 32 * 1024 * 1024
    clip = tmp_path / "large.mp3"
    with open(clip, "wb") as fh:
        block = b"\0" * (1 << 20)
        for _ in range(size // len(block)):
            fh.write(block)
    fields = {"device": "GPU", "model_name": "Base", "riwayah": "hafs"}
    body = qud_mod._MultipartBody(fields, "audio", "large.mp3",
                                  "audio/mpeg", str(clip))
    expected_total = len(body)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _UploadCapture)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        provider = QudProvider(url=f"http://127.0.0.1:{port}/api/v1")
        tracemalloc.start()
        try:
            out = provider._stream(str(clip), None)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    finally:
        srv.shutdown()
        srv.server_close()
    assert out == RESULT
    assert srv.declared == srv.received == expected_total > size
    ct = srv.content_type or ""
    assert ct.startswith("multipart/form-data; boundary=")
    boundary = ct.split("boundary=")[1].encode()
    assert srv.head.startswith(b"--" + boundary + b"\r\n")
    assert b'name="audio"; filename="large.mp3"' in srv.head
    assert b"Content-Type: audio/mpeg" in srv.head
    assert srv.tail.endswith(b"\r\n--" + boundary + b"--\r\n")
    assert peak < 8 * 1024 * 1024, (
        f"upload buffered {peak / 1048576:.1f} MB for a 32MB file")
