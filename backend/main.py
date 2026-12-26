import os
import re
import uuid
import shutil
import subprocess
import threading
import time
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager

from backend.models import (
    AlignResponse,
    SurahInfo,
    MatchInfo,
    WordTimestamp,
    ChunkTimestamp,
    Segment,
    ErrorResponse,
    SyncRequest,
)
from backend.aligner import ASREngine
from backend.detector import SurahDetector
from backend.renderer import render_captions, render_preview, DEFAULT_STYLES
from backend.config import TEMP_DIR, CONFIDENCE_THRESHOLD, FFMPEG_PATH, QUD_FALLBACK
from backend.audio_util import ensure_16k_mono
from backend.ffmpeg_budget import cpu_quota, input_thread_caps, thread_budget

# Caption-level match gate (lower than CONFIDENCE_THRESHOLD): disjoint rough
# matches (e.g. a slightly misheard Fatihah opening at 0.84) are real and
# must caption; overlapping spurious lanes are already resolved by coverage
# vote in the detector. Minutes-long wrong captions scored ~0.57.
MATCH_GATE = 0.80
from backend.segmenter import (
    build_srt,
    segments_from_word_times,
    segments_from_provider_times,
    segments_from_qud_alignment,
    snap_words_to_silence,
)
from backend.forced_aligner import ForcedAligner
from backend.providers import get_asr_provider
from backend.providers.qud import QudUnavailable
from backend.audio_util import extract_audio, is_16k_mono_wav


asr_engine = ASREngine()
detector = SurahDetector()
forced_aligner = ForcedAligner()


def _surah_info(surah_id: int) -> SurahInfo:
    from data.quran_text import SURAH_NAMES
    if 1 <= surah_id <= len(SURAH_NAMES):
        s = SURAH_NAMES[surah_id - 1]
        return SurahInfo(id=surah_id, name_ar=s["name_ar"], name_en=s["name_en"])
    return SurahInfo(id=surah_id, name_ar="", name_en="")


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(TEMP_DIR, exist_ok=True)
    yield


app = FastAPI(
    title="Quran Caption API",
    version="1.0.0",
    lifespan=lifespan,
)


def _resolve_media_path(media_id: str):
    """MEDIA_FILES first, then the disk. A restart wipes the in-memory map
    while the bytes survive in TEMP_DIR — reusing the disk copy keeps
    uploaded clips playable/renderable instead of forcing a re-upload."""
    path = MEDIA_FILES.get(media_id)
    if path and os.path.exists(path):
        return path
    path = _verified_media_path(media_id)
    if path and os.path.exists(path):
        MEDIA_FILES[media_id] = path
        return path
    return None


def _media_path_or_404(media_id: str) -> str:
    """Resolve a stored /media upload or 404 (engine restarted / unknown id).
    Lets /align and /render reuse the server-side copy so the client uploads
    the file ONCE instead of once per endpoint."""
    path = _resolve_media_path(media_id)
    if not path:
        raise HTTPException(status_code=404, detail="Media not found — re-upload the file")
    return path


@app.post("/align", response_model=AlignResponse | ErrorResponse | dict)
def align_audio(
    file: UploadFile = File(None),
    media_id: str = Form(None),
    duration: float = Form(None),
    fps: float = Form(None),
    width: int = Form(None),
    height: int = Form(None),
    asr_backend: str = Form(None),
    job: int = Form(None),
    key: str = Form(None),
):
    """Sync mode: returns the full result (legacy / simple clients). Job mode
    (job=1): returns {"job_id"} immediately, work runs in a background thread,
    progress via GET /align/status/{id}, result via GET /align/result/{id} —
    mirrors /render so the UI can show a progress bar (long clips take
    minutes).

    Upload once: pass media_id from an earlier POST /media/{id} instead of
    re-uploading the file — the server reuses its stored copy."""
    if job:
        _purge_old_align_jobs()
        if key:
            # Idempotent start: a client that lost the response (or was
            # rerun mid-start) asks again with the same key.
            with ALIGN_JOBS_LOCK:
                existing = ALIGN_KEYS.get(key)
                if existing in ALIGN_JOBS:
                    return {"job_id": existing, "status": ALIGN_JOBS[existing]["status"]}
        upload_path = None
        if file is not None and getattr(file, "filename", None):
            filename = file.filename or "audio"
            ext = os.path.splitext(filename)[1] or ".wav"
            os.makedirs(TEMP_DIR, exist_ok=True)
            upload_path = os.path.join(TEMP_DIR, f"job_{uuid.uuid4().hex}{ext}")
            with open(upload_path, "wb") as fh:
                while True:
                    chunk = file.file.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            media_path = None
        elif media_id:
            media_path = _media_path_or_404(media_id)
            filename = None
        else:
            raise HTTPException(status_code=400, detail="Upload a file or pass media_id of an earlier /media upload")
        jid = uuid.uuid4().hex
        with ALIGN_JOBS_LOCK:
            if key and key in ALIGN_KEYS:
                existing = ALIGN_KEYS[key]
                if existing in ALIGN_JOBS:
                    if upload_path and os.path.exists(upload_path):
                        try:
                            os.remove(upload_path)
                        except OSError:
                            pass
                    return {"job_id": existing,
                            "status": ALIGN_JOBS[existing]["status"]}
            ALIGN_JOBS[jid] = {
                "status": "queued",
                "progress": 0.0,
                "stage": "queued",
                "result": None,
                "error": None,
                "created": time.time(),
            }
            if key:
                ALIGN_KEYS[key] = jid
        try:
            threading.Thread(
                target=_align_job_worker,
                args=(jid, upload_path, filename, media_path, duration, fps,
                      width, height, asr_backend),
                daemon=True,
            ).start()
        except Exception:
            if upload_path and os.path.exists(upload_path):
                try:
                    os.remove(upload_path)
                except OSError:
                    pass
            raise
        return {"job_id": jid, "status": "queued"}
    if file is not None and getattr(file, "filename", None):
        return _align_impl(file, duration, fps, width, height, asr_backend)
    if media_id:
        return _align_impl(None, duration, fps, width, height, asr_backend,
                           media_path=_media_path_or_404(media_id))
    raise HTTPException(status_code=400, detail="Upload a file or pass media_id of an earlier /media upload")


def _audible_end_from_array(audio_full, sr_full: int, dur: float) -> float:
    """How far the audio is actually audible (last sample above -48 dBFS,
    plus a 1 s hold) without building a full-length temporary array."""
    try:
        import numpy as np

        block = 1 << 20
        pos = len(audio_full)
        while pos > 0:
            start = max(0, pos - block)
            seg = audio_full[start:pos]
            loud = np.abs(seg) > 0.004
            if loud.any():
                idx = int(len(loud) - 1 - np.argmax(loud[::-1]))
                return min(dur, (start + idx + 1.0) / sr_full)
            pos = start
    except Exception:
        pass
    return dur


def _audible_end_from_file(path: str, sr_full: int, dur: float):
    """Streamed _audible_end_from_array over a WAV file (scans backward in
    bounded blocks). Returns None on error so the caller can fall back."""
    try:
        import numpy as np
        import soundfile as sf

        if sr_full <= 0:
            return dur
        block = 1 << 20
        with sf.SoundFile(path) as f:
            total = len(f)
            multi = int(f.channels) > 1
            pos = total
            while pos > 0:
                start = max(0, pos - block)
                f.seek(start)
                data = f.read(pos - start, dtype="float32", always_2d=True)
                if data.shape[0] == 0:
                    break
                if multi:
                    data = data.mean(axis=1)
                else:
                    data = data[:, 0]
                loud = np.abs(data) > 0.004
                if loud.any():
                    idx = int(len(loud) - 1 - np.argmax(loud[::-1]))
                    return min(dur, (start + idx + 1.0) / sr_full)
                pos = start
        return dur
    except Exception:
        return None


def _align_impl(
    file,
    duration: float | None = None,
    fps: float | None = None,
    width: int | None = None,
    height: int | None = None,
    asr_backend: str | None = None,
    p=None,
    media_path: str | None = None,
):
    """Shared align pipeline (sync path + background job worker). p: optional
    callable(stage: str, percent: float) for UI progress reporting.
    media_path: reuse a stored /media copy (owned=False — never deleted)."""
    audio_path = None
    source_path = None
    sliced_path = None
    temp_slices = []
    owned = media_path is None
    # True when audio_path points at a temp file WE created (the extracted
    # 16 kHz mono WAV) and must be deleted when the run ends. The stored
    # /media copy is never owned — it has to survive for the render step.
    audio_owned = False
    qud_pool = None
    qud_pre = None
    qud_qbuf = []
    qud_qlock = threading.Lock()
    qud_qready = [False]

    def setp(stage: str, pct: float):
        if p:
            p(stage, pct)

    try:
        if media_path:
            audio_path = media_path
            os.makedirs(TEMP_DIR, exist_ok=True)
        elif file is not None:
            ext = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
            audio_path = os.path.join(TEMP_DIR, f"{uuid.uuid4()}{ext}")
            os.makedirs(TEMP_DIR, exist_ok=True)
            with open(audio_path, "wb") as f:
                while True:
                    chunk = file.file.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        else:
            return ErrorResponse(error="Upload a file or pass media_id")

        # Extract the audio track once. The result is already 16 kHz mono
        # WAV, so the ASR provider reuses it as-is instead of running a
        # second full-file ffmpeg transcode (see backend/audio_util.py).
        source_path = audio_path
        if not is_16k_mono_wav(audio_path):
            old_path = audio_path
            audio_path, _ = extract_audio(old_path)
            audio_owned = True
            # QUD aligns the ORIGINAL compressed file: its extracted 16 kHz
            # WAV is ~6x larger and the upload timed out on a slow uplink
            # (QUD accepts mp3/mp4/ogg — verified). The upload is deleted
            # with the other temp files at the end of the run.
            source_path = old_path

        import soundfile as sf
        from backend import vad as _vad
        from backend.vad import get_speech_segments, merge_segments, chunk_for_whisper, speech_span, silence_runs_from_segments
        from bisect import bisect_right

        # Low-RAM hosts (Render free tier, 512MB) die decoding hour-long
        # audio into float32. Refuse BEFORE the full read (header-only
        # probe) with a clear message instead of an OOM kill. Off by
        # default (local dev keeps unlimited); set QCAP_MAX_MINUTES on host.
        try:
            _max_min = float(os.environ.get("QCAP_MAX_MINUTES", "0") or 0)
        except ValueError:
            _max_min = 0.0
        if _max_min > 0:
            try:
                _dur_probe = sf.info(audio_path).duration
            except Exception:
                _dur_probe = 0.0
            if _dur_probe > _max_min * 60:
                return ErrorResponse(
                    error=f"Audio too long ({_dur_probe / 60:.0f} min — this host "
                          f"allows {_max_min:.0f} min; trim the clip and retry)")

        # Streaming first: on the ONNX-VAD host, never decode the whole clip
        # into memory. A 30-min clip is ~111MB float32 and every full-array
        # temporary (np.abs bool, float64 copies) pushed the 512MB free host
        # over its limit. Header probe gives duration/sample rate; backward
        # block scan gives audible_end; ONNX VAD streams over the file.
        # Torch/local hosts keep the exact in-memory path below.
        audio_full = None
        try:
            info = sf.info(audio_path)
            sr_full = int(info.samplerate) or 16000
            dur = float(info.frames) / float(sr_full)
        except Exception:
            audio_full, sr_full = sf.read(audio_path, dtype="float32")
            if len(audio_full.shape) > 1:
                audio_full = audio_full.mean(axis=1)
            dur = len(audio_full) / sr_full

        # How far the audio is actually AUDIBLE. The last caption is held
        # through a trailing outro (music), but not through trailing digital
        # silence — otherwise the last caption sits on screen for as long as
        # the file happens to be padded (measured: 6.7 s of caption over
        # silence on a clip that ends in silence).
        audible_end = None
        if audio_full is None:
            audible_end = _audible_end_from_file(audio_path, sr_full, dur)
        if audible_end is None:
            if audio_full is None:
                audio_full, sr_full = sf.read(audio_path, dtype="float32")
                if len(audio_full.shape) > 1:
                    audio_full = audio_full.mean(axis=1)
                dur = len(audio_full) / sr_full
            audible_end = _audible_end_from_array(audio_full, sr_full, dur)
        setp("analyzing speech…", 8)

        # QUD aligns the uploaded source remotely (seconds of network + GPU),
        # while the VAD below is local CPU. Start the QUD request NOW so its
        # wall time hides completely behind extraction/VAD instead of adding
        # to them. Its stage labels are buffered until the VAD reports, then
        # released so the progress display stays monotonic.
        provider = get_asr_provider(asr_backend)
        if provider is not None and getattr(provider, "name", "") == "qud" \
                and callable(getattr(provider, "align", None)):
            from concurrent.futures import ThreadPoolExecutor

            def _qprog(pct, label):
                with qud_qlock:
                    if not qud_qready[0]:
                        qud_qbuf.append((label, pct))
                        return
                setp(label, pct)

            qud_pool = ThreadPoolExecutor(max_workers=1)
            qud_pre = qud_pool.submit(_qud_align_raw, provider,
                                      source_path or audio_path, _qprog)

        # Pause ground truth for caption splitting: real audio silence, NOT
        # Whisper word-gap math (those stamps drift 200-500ms and bleed into
        # silence). Derived from the unmerged VAD segments — one pass, both
        # silence data and speech region used.
        raw_segs = None
        if audio_full is None:
            try:
                raw_segs = _vad.get_speech_segments_from_file(audio_path, sr_full)
            except Exception:
                raw_segs = None
        if raw_segs is None:
            if audio_full is None:
                audio_full, sr_full = sf.read(audio_path, dtype="float32")
                if len(audio_full.shape) > 1:
                    audio_full = audio_full.mean(axis=1)
                dur = len(audio_full) / sr_full
            raw_segs = get_speech_segments(audio_full, sr_full)
        # Free the decoded clip before provider calls / file-based ASR: it is
        # not used past this point and would otherwise sit in RAM for the
        # whole multi-minute align.
        audio_full = None
        try:
            # Reused by POST /media/{id}/sync so the inspector does not pay
            # for a second VAD pass over the same file. Bounded: the map used
            # to grow without limit for the life of the process.
            if len(_VAD_RUNS_CACHE) >= _VAD_CACHE_MAX:
                _VAD_RUNS_CACHE.clear()
            _VAD_RUNS_CACHE[_cache_key(media_path or audio_path)] = list(raw_segs)
        except Exception:
            pass
        sil_runs = silence_runs_from_segments(raw_segs)
        segs = merge_segments(raw_segs)
        if not segs:
            return ErrorResponse(error="No speech detected in audio")
        setp("speech segments found", 15)
        if qud_pre is not None:
            with qud_qlock:
                done_already = qud_pre.done()
                buffered = list(qud_qbuf)
                qud_qbuf.clear()
                qud_qready[0] = True
            if not done_already:
                for label, pct in buffered:
                    setp(label, pct)

        # How far the last caption is held. It must cover the voice AND a
        # trailing outro, but not trailing silence: the neural VAD says
        # where the voice stops, and the amplitude says where the audio
        # stops. Holding to the end of the FILE left the last caption on
        # screen for 6.7 s of pure silence on a clip padded with silence.
        try:
            last_speech_end = max(float(e) for _, e in raw_segs)
        except Exception:
            last_speech_end = dur
        _hold_end = min(dur, max(last_speech_end, float(audible_end)))

        if provider is not None and getattr(provider, "name", "") == "qud":
            try:
                return _align_with_qud(provider, source_path or audio_path,
                                       raw_segs, sil_runs, _hold_end, setp,
                                       pre=qud_pre)
            except QudUnavailable as exc:
                fallback = get_asr_provider(QUD_FALLBACK)
                if fallback is None or getattr(fallback, "name", "") == "qud":
                    return ErrorResponse(error=f"QUD aligner failed: {exc}")
                setp(f"QUD unavailable ({exc}) — falling back to "
                     f"{QUD_FALLBACK}…", 20)
                response = _align_with_provider(fallback, audio_path, segs, setp,
                                                sil_runs, raw_segs, _hold_end)
                if isinstance(response, AlignResponse):
                    response.engine_note = f"QUD unavailable: {exc}"
                return response
        if provider is not None:
            return _align_with_provider(provider, audio_path, segs, setp,
                                        sil_runs, raw_segs, _hold_end)

        setp("transcribing (local model)…", 20)
        wchunks = chunk_for_whisper(segs)
        result = asr_engine.transcribe_chunks(audio_path, wchunks)
        asr_engine.unload()
        transcript = result.get("text", "").strip()
        if not transcript:
            return ErrorResponse(error="No speech detected in audio")
        try:
            import json as _json
            with open(os.path.join(TEMP_DIR, "align_stage1.json"), "w", encoding="utf-8") as f:
                _json.dump({
                    "transcript": transcript,
                    "chunk_bounds": result.get("chunk_bounds", []),
                    "chunk_texts": result.get("chunk_texts", []),
                }, f, ensure_ascii=False)
        except Exception:
            pass

        matches = detector.detect_all(transcript)
        if not matches:
            tight = detector.detect_tight(transcript)
            if tight and tight.score >= CONFIDENCE_THRESHOLD:
                matches = [tight]
        if not matches:
            return ErrorResponse(error="Could not identify any surah")
        matches = _gate_matches(matches)
        setp("surah detected, aligning words…", 42)

        chunk_texts = result.get("chunk_texts", [])
        chunk_bounds = result.get("chunk_bounds", [])
        cum = []
        total = 0
        for t in chunk_texts:
            total += len(t.split())
            cum.append(total)

        def _match_bounds(m):
            if not m.word_span or not cum:
                return None
            i0, i1 = m.word_span
            c0 = min(bisect_right(cum, i0), len(chunk_bounds) - 1)
            c1 = min(bisect_right(cum, i1), len(chunk_bounds) - 1)
            return chunk_bounds[c0][0], chunk_bounds[c1][1]

        from data.quran_text import load_ayah_texts, _normalize
        texts_ar = load_ayah_texts()
        all_words = []
        all_segments = []
        match_infos = []
        # Process matches in chronological order (detect_all returns them by
        # chain strength, which can be out of audio order).
        matches_sorted = sorted(matches, key=lambda m: (m.word_span or (0, 0))[0])
        for mi, m in enumerate(matches_sorted):
            start_ayah = min(m.start_ayah, m.end_ayah)
            end_ayah = max(m.start_ayah, m.end_ayah)

            sliced_path = audio_path
            offset = 0.0
            bounds = _match_bounds(m)
            if bounds:
                if mi == 0:
                    s = chunk_bounds[0][0] if chunk_bounds else max(0.0, bounds[0] - 1.0)
                else:
                    s = bounds[0]
                s = max(0.0, s - 1.0)
                e = min(dur, bounds[1] + 1.0)
                if e - s >= 2.0 and e - s < dur - 2.0:
                    sliced_path = asr_engine.slice_audio(audio_path, s, e)
                    offset = s
                    temp_slices.append(sliced_path)

            canon_words = []
            opener_tags: dict[str, int] = {}
            if mi == 0:
                for kind in forced_aligner.detect_leading_openings(sliced_path):
                    tag = {"bismillah": 0, "takbir": -1, "istiadha": -2}[kind]
                    canon_raw = {
                        "bismillah": texts_ar.get("1:1", ""),
                        "takbir": "ٱللَّهُ أَكْبَرُ",
                        "istiadha": "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَٰنِ ٱلرَّجِيمِ",
                    }[kind]
                    for word in _normalize(canon_raw).split():
                        canon_words.append((tag, word))

            # Recite only the canon words actually present in the audio —
            # detect_all's word_off gives the exact range per ayah. Force-
            # aligning the full ayah range breaks mid-ayah clip cuts (the
            # unrecited words have no audio frames -> Viterbi fails) and
            # phantom-stretches captions at mid-ayah starts.
            word_off = getattr(m, "word_off", None) or {}
            for ayah in range(start_ayah, end_ayah + 1):
                words = _normalize(texts_ar.get(f"{m.surah}:{ayah}", "")).split()
                first, last = word_off.get(ayah, (0, len(words)))
                canon_words.extend((ayah, w) for w in words[first:last])

            aligned = forced_aligner.align_words(sliced_path, canon_words)
            if aligned:
                for w in aligned:
                    w["start"] = round(w["start"] + offset, 3)
                    w["end"] = round(w["end"] + offset, 3)
                all_words.extend(w for w in aligned if int(w["ayah"]) > 0)
                all_segments.extend(segments_from_word_times(
                    surah=m.surah, start_ayah=start_ayah, end_ayah=end_ayah,
                    word_times=aligned, word_off=word_off,
                    silence_runs=sil_runs,
                ))
            setp(
                f"aligning ayahs {start_ayah}–{end_ayah}…",
                42 + round(54 * (mi + 1) / max(1, len(matches_sorted))),
            )
            match_infos.append(MatchInfo(
                surah=_surah_info(m.surah),
                start_ayah=start_ayah, end_ayah=end_ayah,
                confidence=round(m.score, 4),
            ))

        if not all_segments:
            return ErrorResponse(error="Could not map recitation to specific ayahs")
        setp("building captions…", 97)

        all_segments.sort(key=lambda s: s["start"])
        if all_segments and all_segments[-1]["end"] < _hold_end:
            all_segments[-1]["end"] = round(_hold_end, 3)
        srt_content = build_srt(all_segments, "ar")
        vtt_content = "WEBVTT\n\n" + srt_content.replace(",", ".")
        words = [WordTimestamp(text=w["text"], start=w["start"], end=w["end"]) for w in all_words]

        first = max(
            match_infos,
            key=lambda mi: (mi.end_ayah - mi.start_ayah, mi.confidence),
        ) if match_infos else None
        response = AlignResponse(
            surah=first.surah,
            start_ayah=first.start_ayah,
            end_ayah=first.end_ayah,
            confidence=first.confidence,
            words=words,
            chunks=[ChunkTimestamp(text=w.text, start=w.start, end=w.end) for w in words],
            segments=[Segment(**seg) for seg in all_segments],
            srt=srt_content,
            vtt=vtt_content,
            matches=match_infos,
            vad_backend=_vad_backend_name(),
            engine="local",
        )
        # Persist a copy so a client timeout / disconnect doesn't lose the
        # (expensive) result — temp/align_result.json survives the cleanup.
        try:
            import json
            with open(os.path.join(TEMP_DIR, "align_result.json"), "w", encoding="utf-8") as f:
                json.dump(response.model_dump(), f, ensure_ascii=False, default=str)
        except Exception:
            pass
        return response
    except Exception as e:
        return ErrorResponse(error=str(e))
    finally:
        if qud_pool is not None:
            qud_pool.shutdown(wait=False)
        forced_aligner.unload()
        for p in temp_slices:
            if p and p != audio_path and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        if owned and source_path and source_path != audio_path and os.path.exists(source_path):
            try:
                os.remove(source_path)
            except OSError:
                pass
        if owned and audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass
        elif audio_owned and audio_path and os.path.exists(audio_path):
            # Our extracted 16 kHz mono WAV (the stored /media copy stays).
            try:
                os.remove(audio_path)
            except OSError:
                pass


ALIGN_JOBS: dict[str, dict] = {}
ALIGN_JOBS_LOCK = threading.Lock()
# Client-chosen key -> job id. A UI rerun while it is starting the job (any
# widget change stops the Streamlit script) re-posts with the same key and
# must get the SAME job instead of starting a duplicate or orphaning it.
ALIGN_KEYS: dict[str, str] = {}

# Only one align pipeline may run at a time. Every job is a daemon thread
# with no other coordination, and the pipeline keeps process-wide state:
# the shared Silero VAD model (vad._VAD_MODEL), plus the whisper /
# wav2vec2 models on the local path — all of which are "one resident at a
# time" by design. Two concurrent /align calls raced on that state and
# hard-crashed the process (STATUS_HEAP_CORRUPTION 0xC0000374). Jobs still
# queue and report progress; they just don't interleave.
ALIGN_PIPELINE_LOCK = threading.Lock()


def _purge_old_align_jobs():
    now = time.time()
    with ALIGN_JOBS_LOCK:
        for jid in list(ALIGN_JOBS):
            job = ALIGN_JOBS[jid]
            if now - job.get("created", 0) > 24 * 3600:
                del ALIGN_JOBS[jid]
        for key, jid in list(ALIGN_KEYS.items()):
            if jid not in ALIGN_JOBS:
                del ALIGN_KEYS[key]


class _JobUpload:
    """Minimal UploadFile stand-in over a temp file on disk so the worker
    never holds the whole uploaded audio in memory."""

    def __init__(self, filename: str, fileobj):
        self.filename = filename
        self.file = fileobj


def _align_job_worker(
    jid: str,
    upload_path: str | None,
    filename: str,
    media_path: str | None,
    duration: float | None,
    fps: float | None,
    width: int | None,
    height: int | None,
    asr_backend: str | None,
):
    job = ALIGN_JOBS[jid]
    job["status"] = "running"

    def p(stage: str, pct: float):
        job["stage"] = stage
        job["progress"] = round(float(pct), 1)

    try:
        # Wait our turn before touching any shared model state. Tell the
        # client it is queued rather than silently parked at 0%.
        if not ALIGN_PIPELINE_LOCK.acquire(blocking=False):
            p("waiting for the previous job…", 1.0)
            ALIGN_PIPELINE_LOCK.acquire()
        try:
            if media_path:
                result = _align_impl(
                    None, duration, fps, width, height,
                    asr_backend, p=p, media_path=media_path,
                )
            else:
                with open(upload_path, "rb") as fh:
                    result = _align_impl(
                        _JobUpload(filename, fh), duration, fps, width, height,
                        asr_backend, p=p,
                    )
        finally:
            ALIGN_PIPELINE_LOCK.release()
        dumps = result.model_dump()
        job["result"] = dumps
        job["status"] = "error" if "error" in dumps else "done"
        job["progress"] = 100.0
        job["stage"] = "done"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
    finally:
        if upload_path:
            try:
                os.remove(upload_path)
            except OSError:
                pass


@app.get("/align/status/{job_id}")
async def align_status(job_id: str):
    job = ALIGN_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "stage": job.get("stage"),
    }


@app.get("/align/result/{job_id}")
async def align_result(job_id: str):
    job = ALIGN_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] not in ("done", "error"):
        raise HTTPException(status_code=409, detail="Align not finished yet")
    if job["status"] == "error":
        # ErrorResponse results land here with status "error" but their
        # message in job["result"] (job["error"] is only set on crashes) —
        # prefer it so clients see e.g. "groq transcription failed: ..."
        # instead of a generic "Align failed".
        result = job.get("result") or {}
        return {"error": job.get("error") or result.get("error") or "Align failed"}
    return job["result"]


def _dump_stage1(transcript: str, words: list[dict]):
    try:
        import json
        with open(os.path.join(TEMP_DIR, "align_stage1.json"), "w", encoding="utf-8") as f:
            json.dump({
                "transcript": transcript,
                "words": words,
                "backend": getattr(asr_engine, "model_name", "provider"),
            }, f, ensure_ascii=False)
    except Exception:
        pass


def _gate_matches(matches):
    """Drop low-confidence matches when a good one exists. On repetition-heavy
    clips the detector DP wanders through wrong-ayah lanes (short repeated
    phrases resemble many canon spots, scoring 0.55-0.8) and those would
    caption WRONG text for minutes. Cross-surah duplicates are already
    resolved by coverage vote in the detector; this gate only removes the
    leftover low-score lanes. When nothing reaches the gate, keep everything
    (legacy recall fallback)."""
    if not matches:
        return matches
    if max(m.score for m in matches) < MATCH_GATE:
        return matches
    return [m for m in matches if m.score >= MATCH_GATE]


def _vad_backend_name() -> str:
    """Active speech detector name, safe to call from any path."""
    try:
        from backend.vad import vad_backend

        return vad_backend()
    except Exception:
        return "unknown"


def _build_align_response(match_infos, words, segments, end_time: float | None = None,
                          engine: str = "") -> AlignResponse | None:
    if not segments:
        return None
    segments.sort(key=lambda s: s["start"])
    # Captions must play to the very end: hold the last caption through any
    # trailing outro audio instead of dropping it a second early.
    if end_time is not None and segments[-1]["end"] < float(end_time):
        segments[-1]["end"] = round(float(end_time), 3)
    all_segments = segments
    srt_content = build_srt(all_segments, "ar")
    vtt_content = "WEBVTT\n\n" + srt_content.replace(",", ".")
    word_ts = [
        WordTimestamp(text=w["text"], start=w["start"], end=w["end"])
        for w in words if w.get("text")
    ]
    first = max(
        match_infos,
        key=lambda mi: (mi.end_ayah - mi.start_ayah, mi.confidence),
    ) if match_infos else None
    if first is None:
        return None
    response = AlignResponse(
        surah=first.surah,
        start_ayah=first.start_ayah,
        end_ayah=first.end_ayah,
        confidence=first.confidence,
        words=word_ts,
        chunks=[ChunkTimestamp(text=w.text, start=w.start, end=w.end) for w in word_ts],
        segments=[Segment(**seg) for seg in all_segments],
        srt=srt_content,
        vtt=vtt_content,
        matches=match_infos,
        vad_backend=_vad_backend_name(),
        engine=engine,
    )
    try:
        import json
        with open(os.path.join(TEMP_DIR, "align_result.json"), "w", encoding="utf-8") as f:
            json.dump(response.model_dump(), f, ensure_ascii=False, default=str)
    except Exception:
        pass
    return response


def _align_with_provider(provider, audio_path: str, segs, p=None, sil_runs=None, raw_segs=None,
                         audible_end: float | None = None) -> AlignResponse | ErrorResponse:
    """Hosted-ASR path (groq/gemini): word timestamps come from the provider,
    so detection + ayah segmentation happen without forced alignment.
    sil_runs: audio-truth silence regions for phrase splitting. raw_segs:
    raw (unmerged) VAD speech segments — per-segment drift anchoring,
    silence-aware request packing, and VAD-clamped phrase bounds."""
    def setp(stage: str, pct: float):
        if p:
            p(stage, pct)

    # Per-slice progress + retry visibility for EVERY provider: a frozen bar
    # is indistinguishable from a hang (an 8-min Gemini clip used to sit at
    # 15% through one giant request plus minutes of silent backoff). last_pct
    # lets retry notices reuse the current bar position instead of resetting.
    last_pct = {"v": 18.0}

    def _prog(frac, label):
        last_pct["v"] = 18 + min(62, round(62 * float(frac) / 100))
        setp(label, last_pct["v"])

    def _retry(msg):
        setp(msg, last_pct["v"])

    try:
        label = f"transcribing via {provider.name.title()}…"
        if provider.name == "groq":
            result = provider.transcribe(
                audio_path, slices=segs,
                anchor_slices=raw_segs or segs,
                speech_segs=raw_segs,
                progress_cb=lambda frac: _prog(frac, label),
            )
        elif provider.name == "gemini":
            result = provider.transcribe(
                audio_path, slices=segs,
                anchor_slices=raw_segs or segs,
                speech_segs=raw_segs,
                progress_cb=lambda frac: _prog(frac, label),
                on_retry=_retry,
            )
        else:
            result = provider.transcribe(
                audio_path, slices=segs,
                anchor_slices=raw_segs or segs,
                speech_segs=raw_segs,
                progress_cb=lambda frac: _prog(frac, label),
            )
        setp("transcription complete", 80)
    except Exception as e:
        return ErrorResponse(error=str(e))
    transcript = result.get("transcript", "").strip()
    words = result.get("words", [])
    if not transcript:
        return ErrorResponse(error="No speech detected in audio")
    _dump_stage1(transcript, words)
    setp("detecting surah…", 84)
    # Snap Whisper word boundaries to the real silence edges (whisper stamps
    # drift 200-500ms and bleed into silence; stable-ts-style correction
    # against the VAD-derived runs).
    if sil_runs:
        words = snap_words_to_silence(words, sil_runs)
    matches = detector.detect_all(transcript)
    if not matches:
        tight = detector.detect_tight(transcript)
        if tight and tight.score >= CONFIDENCE_THRESHOLD:
            matches = [tight]
    if not matches:
        return ErrorResponse(error="Could not identify any surah")

    setp("building captions…", 94)
    matches = _gate_matches(matches)
    segments = segments_from_provider_times(matches, words, sil_runs, raw_segs)
    match_infos = []
    for m in sorted(matches, key=lambda m: (m.chain[0][0] if m.chain else 0)):
        match_infos.append(MatchInfo(
            surah=_surah_info(m.surah),
            start_ayah=min(m.start_ayah, m.end_ayah),
            end_ayah=max(m.start_ayah, m.end_ayah),
            confidence=round(m.score, 4),
        ))
    try:
        import soundfile as sf
        end_time = sf.info(audio_path).duration
        # hold the last caption through the audible outro only
        if audible_end is not None:
            end_time = min(end_time, float(audible_end))
    except Exception:
        end_time = None
    response = _build_align_response(match_infos, words, segments, end_time=end_time,
                                     engine=provider.name)
    if response is None:
        return ErrorResponse(error="Could not map recitation to specific ayahs")
    return response


def _spans_union_len(spans) -> float:
    """Total length covered by a set of possibly overlapping (start, end) spans."""
    clean = []
    for span in spans or ():
        try:
            a, b = float(span[0]), float(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        if b > a:
            clean.append((a, b))
    if not clean:
        return 0.0
    clean.sort()
    total = 0.0
    cur_a, cur_b = clean[0]
    for a, b in clean[1:]:
        if a <= cur_b:
            cur_b = max(cur_b, b)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    return total + (cur_b - cur_a)


def _qud_seg_span(qs: dict) -> tuple[float, float] | None:
    """Absolute (start, end) of one QUD segment, from its reported span or,
    failing that, from the union of its word times."""
    try:
        a = float(qs.get("time_from"))
        b = float(qs.get("time_to"))
        if b > a:
            return a, b
    except (TypeError, ValueError):
        pass
    starts, ends = [], []
    for w in qs.get("words") or []:
        try:
            starts.append(float(qs.get("time_from") or 0.0) + float(w.get("start")))
            ends.append(float(qs.get("time_from") or 0.0) + float(w.get("end")))
        except (TypeError, ValueError):
            continue
    if starts and ends:
        return min(starts), max(ends)
    return None


def _qud_surah_ayah(location) -> tuple[int, int] | None:
    parts = str(location or "").split(":")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _qud_match_infos(quran_segments: list[dict]) -> list[MatchInfo]:
    """One MatchInfo per contiguous surah run. A repeat inside a surah widens
    that run's ayah span instead of creating a duplicate match lane."""
    runs: list[dict] = []
    for qs in sorted(quran_segments, key=lambda s: float(s.get("time_from") or 0.0)):
        ref_from = _qud_surah_ayah(qs.get("ref_from"))
        ref_to = _qud_surah_ayah(qs.get("ref_to")) or ref_from
        if not ref_from or ref_from[0] < 1:
            continue
        surah = ref_from[0]
        lo, hi = ref_from[1], ref_from[1]
        if ref_to and ref_to[0] == surah:
            hi = ref_to[1]
        lo, hi = min(lo, hi), max(lo, hi)
        conf = qs.get("confidence")
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = None
        if runs and runs[-1]["surah"] == surah:
            run = runs[-1]
            run["lo"] = min(run["lo"], lo, hi)
            run["hi"] = max(run["hi"], lo, hi)
            if conf is not None:
                run["confs"].append(conf)
        else:
            runs.append({
                "surah": surah, "lo": min(lo, hi), "hi": max(lo, hi),
                "confs": [conf] if conf is not None else [],
            })
    infos = []
    for run in runs:
        confs = run["confs"]
        infos.append(MatchInfo(
            surah=_surah_info(run["surah"]),
            start_ayah=run["lo"],
            end_ayah=run["hi"],
            confidence=round(sum(confs) / len(confs), 4) if confs else 0.0,
        ))
    return infos


def _qud_align_raw(provider, audio_path: str, progress_cb=None) -> dict:
    """Blocking QUD upload + align, returning the validated raw response."""
    from backend.providers.qud import validate_response

    try:
        return validate_response(provider.align(
            audio_path,
            progress_cb=progress_cb,
        ))
    except QudUnavailable:
        raise
    except Exception as exc:
        raise QudUnavailable(f"QUD aligner failed: {exc}") from exc


def _align_with_qud(provider, audio_path: str, raw_segs, sil_runs,
                    audible_end: float | None = None,
                    p=None, pre=None) -> AlignResponse | ErrorResponse:
    """QUD aligner path: QUD returns ayah-referenced words with phoneme-level
    times, so no ASR transcript, detector or forced alignment is involved.
    The captions are the canon text of exactly the words it heard.
    `pre`: optional Future already running _qud_align_raw (started before the
    local VAD so the remote request hides behind it)."""
    def setp(stage: str, pct: float):
        if p:
            p(stage, pct)

    if pre is not None:
        try:
            result = pre.result()
        except QudUnavailable:
            raise
        except Exception as exc:
            raise QudUnavailable(f"QUD aligner failed: {exc}") from exc
    else:
        result = _qud_align_raw(
            provider, audio_path,
            progress_cb=lambda pct, label: setp(label, pct))

    segments_q = result.get("segments") or []
    quran = [s for s in segments_q if isinstance(s, dict)
             and str(s.get("kind") or "quran").lower() == "quran"]
    quran_words = sum(len(s.get("words") or []) for s in quran)
    if quran_words < 10:
        raise QudUnavailable(
            f"QUD aligned only {quran_words} Quran word(s) — not enough to caption")

    voiced = _spans_union_len(raw_segs)
    aligned = _spans_union_len([_qud_seg_span(s) for s in segments_q])
    if voiced > 0 and aligned / voiced < 0.35:
        raise QudUnavailable(
            f"QUD aligned only {100.0 * aligned / voiced:.0f}% of the voiced audio")

    setp("building captions…", 88)
    segments, words = segments_from_qud_alignment(segments_q, sil_runs, raw_segs)
    match_infos = _qud_match_infos(quran)
    if not match_infos:
        raise QudUnavailable("QUD returned no Quran ayah references")

    try:
        import json
        with open(os.path.join(TEMP_DIR, "align_qud.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, default=str)
    except Exception:
        pass

    response = _build_align_response(
        match_infos, words, segments, end_time=audible_end, engine="qud")
    if response is None:
        raise QudUnavailable("QUD alignment produced no captions")
    return response


MEDIA_FILES: dict[str, str] = {}

_MEDIA_TYPES = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm",
    ".mov": "video/quicktime", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4",
    ".ogg": "audio/ogg", ".opus": "audio/ogg", ".aac": "audio/aac",
    ".flac": "audio/flac",
}


def _media_type(path: str) -> str:
    """Content type for a stored media file (video AND audio)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in _MEDIA_TYPES:
        return _MEDIA_TYPES[ext]
    import mimetypes

    return mimetypes.guess_type(path)[0] or "application/octet-stream"


def _media_path(media_id: str, ext: str) -> str:
    """Storage path for an uploaded clip. The extension comes from the client
    filename, so anything that is not a short alphanumeric suffix is ignored."""
    ext = (ext or "").lower()
    if len(ext) > 9 or not ext.startswith(".") or not ext[1:].isalnum():
        ext = ".mp4"
    return os.path.join(TEMP_DIR, f"media_{media_id}{ext}")


async def _write_upload(file: UploadFile, path: str, offset: int = 0) -> int:
    """Copy an upload to disk in slices — never the whole body at once.
    A 40MB clip read (and multipart-parsed) in one go was enough to OOM the
    512MB free host, which restarted mid-upload."""
    os.makedirs(TEMP_DIR, exist_ok=True)
    _sweep_media_dir(keep=path)
    if offset > 0 and os.path.exists(path):
        fh = open(path, "r+b")
    else:
        fh = open(path, "wb")
        offset = 0
    with fh:
        fh.seek(offset)
        while True:
            buf = await file.read(1 << 20)
            if not buf:
                break
            fh.write(buf)
    return os.path.getsize(path)


# ---------------------------------------------------------------- direct upload
# The browser sends raw slices straight to this engine (the deployed reverse
# proxy forwards only /engine/media/*), so no process ever holds the whole
# clip in RAM. Slices are addressed by absolute offset, which makes the
# client-side retry safe: re-sending slice N just rewrites the same bytes.
MEDIA_DISK_CAP_MB = int(os.environ.get("QCAP_MEDIA_DISK_MB", "768"))
MEDIA_MAX_FILE_MB = int(os.environ.get("QCAP_MEDIA_MAX_FILE_MB", "512"))
_MEDIA_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _qcap_meta_path(media_id: str) -> str:
    # Not a media_ file: the media sweep and the media_* globs ignore it.
    return os.path.join(TEMP_DIR, f"qcapmeta_{media_id}")


def _stored_media_path(media_id: str):
    """Any stored copy of media_<id>.* on disk, whatever its size."""
    try:
        for n in os.listdir(TEMP_DIR):
            if n.startswith(f"media_{media_id}."):
                return os.path.join(TEMP_DIR, n)
    except OSError:
        pass
    return None


def _verified_media_path(media_id: str):
    """A disk copy known to be complete (or a legacy copy with no sidecar).

    Direct uploads write a qcapmeta_<id> sidecar with the declared total;
    a smaller file is still arriving and must not be served for alignment,
    playback or rendering. Entries without a sidecar predate the sidecar
    and are trusted as complete."""
    path = _stored_media_path(media_id)
    if not path:
        return None
    try:
        with open(_qcap_meta_path(media_id), encoding="utf-8") as m:
            total = int(m.read().strip() or "0")
    except Exception:
        return path
    try:
        if total > 0 and os.path.getsize(path) < total:
            return None
    except OSError:
        return None
    return path


def _sweep_media_dir(keep: str | None = None):
    """LRU-evict stored media when TEMP_DIR grows past the cap.

    A public instance has no other bound on how much strangers can store,
    and the free hosts share one small disk. Oldest copies go first, but
    anything younger than 10 minutes is assumed to be part of a live
    session (an align or a render in flight) and is left alone — better
    to exceed the cap than to delete a file someone is using right now.
    The file currently being written (`keep`) is never evicted."""
    cap = MEDIA_DISK_CAP_MB * 1024 * 1024
    now = time.time()
    keep_path = os.path.abspath(keep) if keep else None
    try:
        names = [n for n in os.listdir(TEMP_DIR)
                 if n.startswith("media_") or n.startswith("qcapmeta_")]
        entries, total = [], 0
        for n in names:
            p = os.path.join(TEMP_DIR, n)
            try:
                st = os.stat(p)
                sz = st.st_size
                entries.append((st.st_mtime, p, sz))
                total += sz
            except OSError:
                continue
    except OSError:
        return
    if total <= cap:
        return
    for mtime, path, sz in sorted(entries, key=lambda e: e[0]):
        if keep_path and os.path.abspath(path) == keep_path:
            continue
        if now - mtime < 600:
            continue
        try:
            os.remove(path)
            total -= sz
        except OSError:
            continue
        for k, p in list(MEDIA_FILES.items()):
            if p == path:
                MEDIA_FILES.pop(k, None)
        if total <= cap:
            break


def _valid_media_id(media_id: str) -> bool:
    return bool(_MEDIA_ID_RE.fullmatch(media_id or ""))


@app.get("/media/ping")
def media_ping():
    # Reachability probe for the browser, which can only see the engine
    # through the reverse proxy — the app uses it to decide between the
    # direct upload and the legacy (upload through Streamlit) path.
    return {"ok": True}


@app.post("/media/{media_id}/upload")
async def upload_media_raw(media_id: str, request: Request,
                           offset: int = 0, total: int = 0, ext: str = ".mp4"):
    """One slice of a large upload, raw body. The browser slices the file
    itself in 4MB pieces addressed by absolute offset; a dropped connection
    is retried by re-sending the same bytes at the same offset."""
    if not _valid_media_id(media_id):
        raise HTTPException(status_code=400, detail="bad media id")
    if offset < 0 or total < 0:
        raise HTTPException(status_code=400, detail="bad offset/total")
    if total > MEDIA_MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File too large. Maximum {MEDIA_MAX_FILE_MB}MB")
    path = _media_path(media_id, ext)
    os.makedirs(TEMP_DIR, exist_ok=True)
    _sweep_media_dir(keep=path)
    if offset > 0:
        if not os.path.exists(path):
            raise HTTPException(status_code=409, detail="earlier slices are missing — restart the upload")
        current = os.path.getsize(path)
        if current != offset:
            raise HTTPException(status_code=409,
                                detail=f"offset mismatch: engine has {current} bytes, slice claims {offset}")
        fh = open(path, "r+b")
        fh.seek(offset)
    else:
        fh = open(path, "wb")
    written = offset
    buf = bytearray()
    with fh:
        async for chunk in request.stream():
            if not chunk:
                continue
            buf += chunk
            if len(buf) >= (1 << 20):
                written += fh.write(buf)
                buf.clear()
        if buf:
            written += fh.write(buf)
    try:
        with open(_qcap_meta_path(media_id), "w", encoding="utf-8") as m:
            m.write(str(total or 0))
    except OSError:
        pass
    size = os.path.getsize(path)
    complete = bool(total > 0 and size >= total)
    if complete:
        MEDIA_FILES[media_id] = path
    return {"received": size, "complete": complete}


@app.get("/media/{media_id}/status")
def media_status(media_id: str):
    if not _valid_media_id(media_id):
        raise HTTPException(status_code=400, detail="bad media id")
    path = _stored_media_path(media_id)
    size = os.path.getsize(path) if path else 0
    try:
        with open(_qcap_meta_path(media_id), encoding="utf-8") as m:
            total = int(m.read().strip() or "0")
    except Exception:
        total = 0
    complete = bool(path and total > 0 and size >= total)
    return {"id": media_id, "size": size, "total": total,
            "complete": complete}


@app.post("/media/{media_id}")
async def upload_media(media_id: str, file: UploadFile = File(...)):
    path = _media_path(media_id, os.path.splitext(file.filename or "video.mp4")[1])
    await _write_upload(file, path)
    MEDIA_FILES[media_id] = path
    return {"url": f"/media/{media_id}"}


@app.post("/media/{media_id}/chunk")
async def upload_media_chunk(
    media_id: str,
    offset: int = Form(0),
    total: int = Form(0),
    ext: str = Form(".mp4"),
    file: UploadFile = File(...),
):
    """One slice of a large upload. The client sends 4MB pieces so neither
    process ever holds the whole clip; `total` marks the final size."""
    path = _media_path(media_id, ext)
    size = await _write_upload(file, path, offset)
    if total <= 0 or size >= total:
        MEDIA_FILES[media_id] = path
    return {"received": size}



@app.get("/media/{media_id}")
async def get_media(media_id: str):
    path = _resolve_media_path(media_id)
    if not path:
        raise HTTPException(status_code=404, detail="Media not found")
    # Serve the real content type: the fast-upload path stores an Ogg/Opus
    # audio proxy, and labelling it video/mp4 makes some players refuse it.
    return FileResponse(path, media_type=_media_type(path))


@app.get("/media/{media_id}/preview")
def media_preview(media_id: str):
    """Low-res transcoded preview for embedding as a data URI (browser can't
    reach the API port directly on Spaces, so bytes must be small)."""
    path = _resolve_media_path(media_id)
    if not path:
        raise HTTPException(status_code=404, detail="Media not found")
    out = os.path.join(TEMP_DIR, f"preview_{media_id}.mp4")
    # An audio-only source (the fast-upload proxy) needs no video
    # transcode — re-encoding it to a video container would be pure waste.
    if os.path.splitext(path)[1].lower() in (".ogg", ".opus", ".mp3", ".wav",
                                              ".m4a", ".aac", ".flac"):
        return FileResponse(path, media_type=_media_type(path))
    if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
        # -avoid_negative_ts make_zero normalizes the ~40ms container A/V
        # start offset user MP4s carry (video start 0.04 vs audio 0.0): both
        # streams start at zero in the preview, so the audio-derived caption
        # timestamps line up with what the browser plays frame-for-frame.
        cmd = [
            FFMPEG_PATH, "-y",
            # Decoder/filter threads follow the container quota, not the
            # host core count (see backend/ffmpeg_budget.py).
            *input_thread_caps(cpu_quota()),
            "-i", path,
            "-vf", "scale=320:-2", "-r", "24",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "32",
            "-threads", str(thread_budget()),
            "-c:a", "aac", "-b:a", "32k", "-ac", "1",
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart", out,
        ]
        try:
            r = subprocess.run(
                cmd, capture_output=True, timeout=1200,
                preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None,
            )
        except Exception:
            r = None
        if r is None or r.returncode != 0 or not os.path.exists(out):
            return FileResponse(path, media_type="video/mp4")
    return FileResponse(out, media_type="video/mp4")


# ---------------------------------------------------------------- sync audit
# The sync inspector draws the audio evidence the captions were timed
# against. Both halves are cached: the VAD runs an /align already measured
# are reused (so opening the inspector right after aligning is instant), and
# the computed layers are cached per (media, mtime, resolution).
_VAD_RUNS_CACHE: dict[tuple[str, float], list] = {}
_VAD_CACHE_MAX = 16
_SYNC_LAYERS_CACHE: dict[tuple, dict] = {}
_SYNC_CACHE_LOCK = threading.Lock()
_SYNC_CACHE_MAX = 4


def _cache_key(path: str) -> tuple[str, float]:
    try:
        return (os.path.abspath(path), round(os.path.getmtime(path), 3))
    except OSError:
        return (os.path.abspath(path), 0.0)


def _sync_layers_for(media_id: str, max_points: int) -> dict:
    path = _resolve_media_path(media_id)
    if not path:
        raise HTTPException(status_code=404, detail="Media not found")
    key = (_cache_key(path), int(max_points))
    with _SYNC_CACHE_LOCK:
        hit = _SYNC_LAYERS_CACHE.get(key)
    if hit is not None:
        return hit

    import soundfile as sf
    from backend.sync_audit import audio_layers, audio_layers_from_file

    wav, owned = ensure_16k_mono(path)
    try:
        with _SYNC_CACHE_LOCK:
            runs = _VAD_RUNS_CACHE.get(_cache_key(path))
        # Stream over the 16k WAV on the ONNX-VAD host: no full decode, no
        # float64 RMS blow-up. Falls back to the in-memory path on hosts
        # where streaming is unavailable (torch VAD / no ONNX runtime).
        layers = audio_layers_from_file(
            wav, 16000, max_points=int(max_points), speech_runs=runs)
        if layers is None:
            audio, sr = sf.read(wav, dtype="float32")
            if getattr(audio, "ndim", 1) > 1:
                audio = audio.mean(axis=1)
            layers = audio_layers(audio, sr, max_points=int(max_points),
                                  speech_runs=runs)
    finally:
        if owned:
            try:
                os.remove(wav)
            except OSError:
                pass

    with _SYNC_CACHE_LOCK:
        if len(_SYNC_LAYERS_CACHE) >= _SYNC_CACHE_MAX:
            _SYNC_LAYERS_CACHE.clear()
        _SYNC_LAYERS_CACHE[key] = layers
    return layers


@app.post("/media/{media_id}/sync")
def media_sync(media_id: str, req: SyncRequest):
    """Audit captions against the media's own audio (sync inspector data).

    Returns peaks, the Silero probability curve, measured speech/silence
    runs, word stamps and a list of concrete defects. Window-agnostic: the
    browser zooms client-side, so one payload serves every zoom level.
    """
    from backend.sync_audit import analyze

    max_points = max(2000, min(int(req.max_points or 20000), 40000))
    try:
        layers = _sync_layers_for(media_id, max_points)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"audio analysis failed: {e}")
    return analyze(None, 16000,
                   [s.model_dump() for s in req.segments],
                   [w.model_dump() for w in req.words],
                   layers=layers)


RENDER_JOBS: dict[str, dict] = {}
RENDER_JOBS_LOCK = threading.Lock()


def _parse_style_form(
    font_size: int = 48,
    font_family: str = "Segoe UI",
    font_color: str = "#FFFFFF",
    outline_color: str = "#000000",
    outline_size: int = 2,
    shadow_size: int = 0,
    bold: bool = False,
    box: bool = False,
    position: str = "bottom",
) -> dict:
    return {
        "font_size": max(16, min(int(font_size), 160)),
        "font_family": font_family or "Segoe UI",
        "font_color": font_color or "#FFFFFF",
        "outline_color": outline_color or "#000000",
        "outline_size": max(0, min(int(outline_size), 8)),
        "shadow_size": max(0, min(int(shadow_size), 8)),
        "bold": bool(bold),
        "box": bool(box),
        "position": position if position in ("top", "middle", "bottom") else "bottom",
    }


def _render_job_worker(
    job_id: str,
    video_path: str,
    srt_content: str,
    styles: dict,
    width: int | None,
    height: int | None,
    cleanup_input: bool = True,
):
    job = RENDER_JOBS[job_id]
    try:
        job["status"] = "rendering"
        job["encoder"] = "detecting..."
        from backend.renderer import detect_encoder
        job["encoder"] = detect_encoder()

        def on_progress(p: float):
            job["progress"] = p

        output_path = render_captions(
            video_path=video_path,
            srt_content=srt_content,
            styles=styles,
            width=width,
            height=height,
            progress_cb=on_progress,
        )
        job["status"] = "done"
        job["progress"] = 100.0
        job["output_path"] = output_path
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
    finally:
        if cleanup_input:
            try:
                if os.path.exists(video_path):
                    os.remove(video_path)
            except OSError:
                pass


def _purge_old_jobs():
    now = time.time()
    with RENDER_JOBS_LOCK:
        for jid in list(RENDER_JOBS):
            job = RENDER_JOBS[jid]
            if now - job.get("created", 0) > 12 * 3600:
                if job.get("output_path") and os.path.exists(job["output_path"]):
                    try:
                        os.remove(job["output_path"])
                    except OSError:
                        pass
                del RENDER_JOBS[jid]


@app.post("/render")
async def render_video(
    file: UploadFile = File(None),
    media_id: str = Form(None),
    srt: str = Form(...),
    width: int = Form(None),
    height: int = Form(None),
    font_size: int = Form(48),
    font_family: str = Form("Segoe UI"),
    font_color: str = Form("#FFFFFF"),
    outline_color: str = Form("#000000"),
    outline_size: int = Form(2),
    shadow_size: int = Form(0),
    bold: bool = Form(False),
    box: bool = Form(False),
    position: str = Form("bottom"),
):
    _purge_old_jobs()
    video_path = None
    cleanup_input = True
    try:
        if file is not None and getattr(file, "filename", None):
            ext = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
            video_path = os.path.join(TEMP_DIR, f"input_{uuid.uuid4()}{ext}")
            os.makedirs(TEMP_DIR, exist_ok=True)
            with open(video_path, "wb") as f:
                while True:
                    chunk = await file.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
        elif media_id:
            video_path = _media_path_or_404(media_id)
            cleanup_input = False
        else:
            raise HTTPException(status_code=400, detail="Upload a file or pass media_id of an earlier /media upload")

        styles = _parse_style_form(
            font_size=font_size,
            font_family=font_family,
            font_color=font_color,
            outline_color=outline_color,
            outline_size=outline_size,
            shadow_size=shadow_size,
            bold=bold,
            box=box,
            position=position,
        )

        job_id = uuid.uuid4().hex
        RENDER_JOBS[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "error": None,
            "output_path": None,
            "encoder": None,
            "created": time.time(),
        }

        thread = threading.Thread(
            target=_render_job_worker,
            args=(job_id, video_path, srt, styles, width, height, cleanup_input),
            daemon=True,
        )
        thread.start()

        return {"job_id": job_id, "status": "queued"}
    except HTTPException:
        raise
    except Exception as e:
        if cleanup_input and video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/render/status/{job_id}")
async def render_status(job_id: str):
    job = RENDER_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": round(job["progress"], 1),
        "error": job["error"],
        "encoder": job.get("encoder"),
    }


@app.get("/render/result/{job_id}")
async def render_result(job_id: str):
    job = RENDER_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] == "error":
        raise HTTPException(status_code=500, detail=job["error"] or "Render failed")
    if job["status"] != "done" or not job.get("output_path"):
        raise HTTPException(status_code=409, detail="Render not finished yet")
    output_path = job["output_path"]
    if not os.path.exists(output_path):
        raise HTTPException(status_code=404, detail="Output file missing")
    filename = f"captioned_{job_id[:8]}.mp4"
    return FileResponse(
        output_path,
        media_type="video/mp4",
        filename=filename,
    )


@app.post("/render/preview")
async def render_preview_frame(
    file: UploadFile = File(...),
    srt: str = Form(...),
    frame_time: float = Form(1.0),
    font_size: int = Form(48),
    font_family: str = Form("Segoe UI"),
    font_color: str = Form("#FFFFFF"),
    outline_color: str = Form("#000000"),
    outline_size: int = Form(2),
    shadow_size: int = Form(0),
    bold: bool = Form(False),
    box: bool = Form(False),
    position: str = Form("bottom"),
):
    video_path = None
    try:
        ext = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
        video_path = os.path.join(TEMP_DIR, f"preview_{uuid.uuid4()}{ext}")
        os.makedirs(TEMP_DIR, exist_ok=True)
        with open(video_path, "wb") as f:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)

        styles = _parse_style_form(
            font_size=font_size,
            font_family=font_family,
            font_color=font_color,
            outline_color=outline_color,
            outline_size=outline_size,
            shadow_size=shadow_size,
            bold=bold,
            box=box,
            position=position,
        )

        png_path = render_preview(video_path, srt, styles, frame_time)
        return FileResponse(
            png_path,
            media_type="image/png",
            filename="caption_preview.png",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass


@app.get("/health")
async def health():
    """Liveness + which engines are actually active.

    `vad_backend` is the one that matters for sync: the caption split
    points come from the detected pauses, and the dependency-free 'energy'
    fallback finds different pauses than Silero — so a host that silently
    fell back would cut captions at different places than a host that did
    not. That is exactly the "sync varies per clip" symptom, so it is
    reported instead of hidden."""
    from backend.vad import vad_backend

    try:
        backend = vad_backend()
    except Exception:
        backend = "unknown"
    from backend.config import ASR_BACKEND

    # Thread budget / RSS diagnostics: the free host allows 0.1 CPU while the
    # kernel reports many host cores, and FFmpeg sizes decoder pools from the
    # host count unless capped (backend/ffmpeg_budget.py). Seeing what the
    # container actually reports makes an OOM report diagnosable from outside.
    try:
        quota = float(cpu_quota())
        threads = int(thread_budget(quota))
    except Exception:
        quota, threads = 0.0, 0
    rss_mb = None
    try:
        with open("/proc/self/statm", encoding="utf-8") as f:
            pages = int(f.read().split()[1])
        rss_mb = round(pages * os.sysconf("SC_PAGE_SIZE") / 1048576, 1)
    except Exception:
        pass

    return {
        "status": "ok",
        "asr_backend": ASR_BACKEND,
        "vad_backend": backend,
        "vad_ok": backend != "energy",
        "cpu_count": os.cpu_count(),
        "cpu_quota": round(quota, 3),
        "ffmpeg_threads": threads,
        "rss_mb": rss_mb,
    }
