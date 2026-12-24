"""Base contract for hosted ASR providers.

`transcribe(audio_path, slices)` returns:
  {
    "transcript": str,      # space-joined <words[].text> (openers kept; detector strips them)
    "words": [{"text", "start", "end"}],   # absolute seconds, sanitized
    "bounds": [(s, e), ...]  # audio segments sent (debug)
  }
Word timestamps are the source of truth for timing (no forced alignment).
"""
import re
import time
from typing import Any


class WavSliceReader:
    """Lazy read-only view over a WAV file with numpy-array-like slicing.

    Providers send the clip to the network in slices; loading the whole
    decoded clip just to cut a 2-4 minute view out of it costs ~110MB for a
    30-minute recording and OOM-killed the 512MB free host on fallback
    providers. This decodes only the requested frame range per slice."""

    def __init__(self, path: str):
        import soundfile as sf

        with sf.SoundFile(path) as f:
            self.path = path
            self.sr = int(f.samplerate)
            self.channels = int(f.channels)
            self.n = int(len(f))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise TypeError("WavSliceReader supports slice indexing only")
        lo, hi, step = key.indices(self.n)
        if step != 1:
            raise ValueError("WavSliceReader slice step must be 1")
        import numpy as np

        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        import soundfile as sf

        with sf.SoundFile(self.path) as f:
            f.seek(lo)
            data = f.read(hi - lo, dtype="float32", always_2d=True)
        if self.channels > 1:
            return data.mean(axis=1).astype(np.float32, copy=False)
        return np.ascontiguousarray(data[:, 0], dtype=np.float32)


def load_audio_for_slices(path: str, sample_rate: int = 16000):
    """(audio, sr) where audio is a lazy WavSliceReader when the file is a
    WAV at `sample_rate`, otherwise a fully decoded float32 mono array
    (same result as sf.read(...).mean(axis=1)) so callers can resample."""
    try:
        import soundfile as sf

        info = sf.info(path)
        sr = int(info.samplerate)
        if sr == int(sample_rate):
            return WavSliceReader(path), sr
    except Exception:
        pass
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32")
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    return audio, sr

_ARABIC_RE = re.compile(r"[^\u0621-\u064a\u0671\u0620]")

# Network-level failures are common on a free tier with a shared, flaky
# uplink: a single dropped connection used to abort a whole multi-minute
# align ("groq transcription failed: Connection error") even though the
# very next request would have succeeded. These helpers classify a failure
# as transient (worth retrying) or permanent (worth failing fast on).
_TRANSIENT_WORDS = (
    "connection", "timeout", "timed out", "temporarily", "unavailable",
    "reset by peer", "broken pipe", "eof occurred", "server error",
    "bad gateway", "gateway timeout", "service unavailable",
    "remote end closed", "incomplete", "rate limit", "too many requests",
)


def is_transient_error(exc: BaseException) -> bool:
    """True when the failure looks like a blip worth retrying.

    Retried: connection resets, timeouts, DNS hiccups, 5xx, 429.
    NOT retried: other 4xx (bad request, bad key) — retrying those just
    burns time and quota.
    """
    name = type(exc).__name__.lower()
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if isinstance(status, int):
        if status == 429:
            return True
        if status >= 500:
            return True
        if 400 <= status < 500:
            return False
    if any(k in name for k in ("connection", "timeout", "serviceunavailable",
                               "internalserver")):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in _TRANSIENT_WORDS)


def retry_with_backoff(fn, attempts: int = 3, base_delay: float = 3.0):
    """Call `fn()`, retrying transient failures with exponential backoff.

    `fn` receives the 0-based attempt number. Raises the last error once
    the attempts are exhausted.
    """
    last = None
    for attempt in range(attempts + 1):
        try:
            return fn(attempt)
        except Exception as exc:
            last = exc
            if not is_transient_error(exc) or attempt >= attempts:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last  # pragma: no cover


def clean_arabic_word(text: str) -> str:
    """Keep only Arabic letter characters (drops punctuation, Latin, etc.)."""
    return _ARABIC_RE.sub("", text or "")


class ASRProvider:
    name = "base"

    def transcribe(self, audio_path: str, slices=None, **kwargs) -> dict[str, Any]:
        raise NotImplementedError