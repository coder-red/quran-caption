import html
import json
import os
import sys
import time
import uuid

import requests
import streamlit as st

# Sibling modules are imported by directory (not as a package): the app runs
# as `streamlit run frontend/app.py` both here and on the Space, so the
# script dir is the only stable anchor.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from sync_inspector import inspector_html as sync_inspector_html  # noqa: E402
import media_store  # noqa: E402

API_URL = os.environ.get("QCAP_API_URL", "http://localhost:8000")
PUBLIC_URL = os.environ.get("QCAP_PUBLIC_URL", API_URL)
DEPLOYED = bool(os.environ.get("SPACE_ID"))
if DEPLOYED:
    API_URL = "http://127.0.0.1:8000"
    PUBLIC_URL = ""

_MAX_UPLOAD_BYTES = int(os.environ.get("QCAP_MAX_MB", "400")) * 1024 * 1024
# Streamlit's own uploader buffers the whole body in this process's RAM, so
# clips without a direct-upload carrier are capped low (local dev still
# works; deployed clips stream straight to the engine via /engine/media).
_LEGACY_MAX_BYTES = int(os.environ.get("QCAP_LEGACY_MAX_MB", "8")) * 1024 * 1024

# Direct-to-engine upload: the browser slices the picked clip and streams it
# to the caption engine over same-origin /engine/media/... routes (a small
# reverse proxy forwards only those three routes). Streamlit never holds the
# bytes — it only gets a tiny .qcap carrier with the ids (see
# frontend/auto_proxy.js and deploy/render/proxy.py). When there is no engine
# route on this origin (plain local dev), the JS falls back to uploading the
# file through Streamlit exactly as before.
def _read_asset(name: str) -> str:
    try:
        with open(os.path.join(_HERE, name), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


_PROXY_JS = (
    f"window.__qcapMaxBytes={_MAX_UPLOAD_BYTES};\n"
    + _read_asset("local_render.js") + "\n"
    + _read_asset("opus_proxy.js") + "\n" + _read_asset("auto_proxy.js")
)

# Deployed browsers cannot reach the API port, so clips cross this process:
# frontend/media_store.py sends them in 4MB slices and publishes the previews
# into Streamlit's static dir (range-request streaming from disk). A single
# 40MB multipart body plus inlined base64 previews OOM-killed the 512MB host.
_TEMP_DIR = os.path.abspath(os.environ.get("TEMP_DIR") or "temp")
_STATIC_DIR = os.path.join(_HERE, "static")


def post_media(media_id: str, name: str, source, ctype: str = ""):
    return media_store.post_media(API_URL, media_id, name, source, ctype)


def publish_media(media_id: str):
    if not DEPLOYED:
        return None
    return media_store.publish_media(_TEMP_DIR, _STATIC_DIR, media_id)


def prune_static(media_ids):
    media_store.prune_static(_STATIC_DIR, media_ids)


def publish_render(job_id: str):
    # The rendered MP4 goes to disk and is streamed by Streamlit's static
    # server: bytes in the app (r.content + download_button copies) were what
    # OOM-killed the 512MB host after a render.
    return media_store.publish_render(API_URL, _STATIC_DIR, job_id)


def prune_renders(job_ids):
    media_store.prune_renders(_STATIC_DIR, job_ids)


def source_is_video() -> bool:
    """The picked clip was a video (a direct-upload carrier or legacy .audio.ogg)."""
    meta = ss.get("file_meta") or {}
    if meta.get("carrier"):
        return bool(meta.get("is_video"))
    return media_store.is_audio_proxy(meta.get("name") or "")


def source_video_name() -> str:
    meta = ss.get("file_meta") or {}
    if meta.get("carrier"):
        return meta.get("name") or "video"
    return media_store.proxy_source_name(meta.get("name") or "") or (meta.get("name") or "video")


def poll_align_job(jid: str, status=None, on_progress=None):
    """Poll a running align job; the result dict, or None after an error.

    Lives on the (job id) instead of a single script run: the burn-in video
    landing mid-align stops the running script (Streamlit reruns on any
    widget change), and without this the finished job was orphaned and the
    page fell back to "Generate captions". on_progress(pct, stage) paints the
    filled Generate button instead of a separate progress widget."""
    misses, started, last_pct = 0, time.time(), 0

    def paint(pct, stage):
        if on_progress:
            on_progress(pct, stage)
        if status:
            status.update(label=stage)

    while True:
        time.sleep(0.6)
        try:
            job = requests.get(f"{API_URL}/align/status/{jid}", timeout=15).json()
            misses = 0
        except (requests.RequestException, ValueError):
            misses += 1
            elapsed = int(time.time() - started)
            paint(last_pct, f"Reconnecting… {elapsed}s")
            if misses >= 5:
                st.error("Caption engine unreachable — press Generate again.")
                return None
            continue
        if not isinstance(job, dict) or "status" not in job:
            st.error("Align job lost — press Generate again.")
            return None
        pct = job.get("progress", 0)
        last_pct = min(99, int(pct))
        paint(last_pct, job.get("stage", "Working…"))
        if job.get("status") == "error":
            # /align/status carries no message — fetch it from the result
            # endpoint (now surfaces the real job error).
            msg = None
            try:
                msg = requests.get(f"{API_URL}/align/result/{jid}", timeout=30).json().get("error")
            except (requests.RequestException, ValueError):
                msg = None
            st.error(f"Align failed: {msg or 'unknown error'}")
            return None
        if job.get("status") == "done":
            break
    try:
        data = requests.get(f"{API_URL}/align/result/{jid}", timeout=60).json()
    except (requests.RequestException, ValueError) as e:
        st.error(f"Could not fetch the result: {e}")
        return None
    if "error" in data:
        st.error(f"Could not identify the surah: {data['error']}")
        return None
    paint(100, "Complete")
    if status:
        status.update(label="Captions ready", state="complete")
    return data


def ensure_render_video(vfile) -> str | None:
    """Put the picked video on the engine once; None on success.

    This is the LAST-RESORT path: the browser streams the picked video
    straight to the engine on its own (that is what runs in parallel with
    the align), so this only fires when that direct transfer never landed
    and the user picks the file again in the export card."""
    if vfile is None:
        return None
    file_id = getattr(vfile, "file_id", None)
    if (ss.get("video_uploaded") and ss.get("video_media_id")
            and (ss.get("video_meta") or {}).get("file_id") == file_id):
        return None
    if ss.get("video_media_id") is None or (ss.get("video_meta") or {}).get("file_id") != file_id:
        ss["video_media_id"] = uuid.uuid4().hex[:10]
        ss["video_meta"] = {"name": vfile.name, "file_id": file_id}
        ss["preview_video_uri"] = None
        ss["preview_video_tried"] = False
        ss["video_uploaded"] = False
    try:
        with st.spinner("Sending the original video to the engine…"):
            up = post_media(ss["video_media_id"], vfile.name, vfile, vfile.type)
    except requests.RequestException as e:
        return f"Video upload failed: {e}"
    if up.status_code != 200:
        return f"Video upload failed: {api_error(up)}"
    ss["video_uploaded"] = True
    return None


@st.cache_resource
def _ensure_backend():
    """On Spaces: start the FastAPI child process and return at once.

    Waiting here for /health kept the whole first script run (and therefore
    the uploader / page) blocked while the engine imported its stack on the
    slow host. The child boots in parallel with the now-interactive page;
    the browser's /engine/media ping retries until it answers."""
    if not DEPLOYED:
        return
    import urllib.request

    try:
        urllib.request.urlopen(f"{API_URL}/health", timeout=3)
        return
    except Exception:
        pass

    import subprocess

    os.makedirs("temp", exist_ok=True)
    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app",
         "--host", "127.0.0.1", "--port", "8000"],
        stdout=open(os.path.join("temp", "uvicorn.log"), "ab"),
        stderr=open(os.path.join("temp", "uvicorn.err.log"), "ab"),
    )

st.set_page_config(
    page_title="Quran Caption",
    page_icon=":material/menu_book:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_ensure_backend()

st.markdown("""
<style>
:root {
  --gold: #D4AF37;
  --emerald: #10B981;
  --emerald-2: #34D399;
  --emerald-soft: rgba(16, 185, 129, 0.12);
  --bg: #0B1220;
  --card: #131D31;
  --card-2: #17233B;
  --border: #24314D;
  --border-soft: #1C2842;
  --text: #E8ECF4;
  --text-dim: #8B95AB;
}

html, body, [data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none; }

.block-container { padding-top: 1.2rem; padding-bottom: 3.5rem; max-width: 1080px; }

/* ---------- Hero ---------- */
.hero { text-align: center; padding: 1.6rem 0 1.1rem; }
.hero .title {
  font-size: 2.9rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.05;
  background: linear-gradient(115deg, #34D399 0%, #D4AF37 62%, #F5C77E 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
}

/* ---------- Cards (st.container(key="card_*")) ---------- */
div[data-testid="stVerticalBlock"]:is([class*="st-key-card_"]) {
  background: linear-gradient(180deg, #131D31 0%, #111A2C 100%);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 1.15rem 1.2rem 1.1rem;
  box-shadow: 0 18px 44px rgba(0, 0, 0, 0.26);
}

/* ---------- Card section headers ---------- */
.sec { display: flex; align-items: center; gap: 0.7rem; margin: 0 0 0.85rem; }
.sec .n {
  width: 1.85rem; height: 1.85rem; flex: none;
  display: grid; place-items: center;
  border-radius: 0.62rem;
  font-size: 0.85rem; font-weight: 800; color: #04160F;
  background: linear-gradient(150deg, #34D399, #10B981);
  box-shadow: 0 0 0 1px rgba(16,185,129,0.4), 0 6px 16px rgba(16,185,129,0.2);
}
.sec .txt { min-width: 0; }
.sec .txt .h { font-size: 1.06rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.25; }

/* ---------- Detection summary ---------- */
.det-head {
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 1rem; flex-wrap: wrap;
}
.det-sura-ar { font-size: 2rem; font-weight: 700; line-height: 1.35; direction: rtl; }
.det-sura-en { color: var(--text-dim); font-size: 0.88rem; margin-top: 0.1rem; }
.det-side { display: flex; flex-direction: column; align-items: flex-end; gap: 0.35rem; }
.det-ok {
  font-size: 0.64rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--text-dim);
}
.engine-chip {
  font-size: 0.64rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--emerald-2);
  background: var(--emerald-soft);
  border: 1px solid rgba(16, 185, 129, 0.35);
  border-radius: 999px;
  padding: 0.22rem 0.6rem;
}
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.55rem; margin: 1rem 0 0.85rem; }
.stat {
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid var(--border-soft);
  border-radius: 12px;
  padding: 0.6rem 0.4rem;
  text-align: center;
}
.stat .v { font-size: 1.22rem; font-weight: 750; line-height: 1.2; }
.stat .l {
  font-size: 0.6rem; letter-spacing: 0.09em; text-transform: uppercase;
  color: var(--text-dim); margin-top: 0.18rem;
}
.conf-bar {
  height: 6px; border-radius: 999px; background: var(--border);
  overflow: hidden;
}
.conf-fill {
  height: 100%; border-radius: 999px;
  background: linear-gradient(90deg, var(--emerald), var(--gold));
}

/* ---------- Uploader ---------- */
section[data-testid="stFileUploaderDropzone"] {
  background: rgba(255, 255, 255, 0.015);
  border: 1.5px dashed #33436199;
  border-radius: 14px;
  padding: 1.4rem 1.1rem;
  transition: border-color 120ms ease, background 120ms ease;
}
section[data-testid="stFileUploaderDropzone"]:hover {
  border-color: rgba(16, 185, 129, 0.65);
  background: rgba(16, 185, 129, 0.04);
}
section[data-testid="stFileUploaderDropzone"] button {
  background: var(--emerald);
  color: #04160F;
  font-weight: 700;
  border: none;
  border-radius: 9px;
  padding: 0.5rem 1rem;
}
section[data-testid="stFileUploaderDropzone"] button:hover { background: var(--emerald-2); }
div[data-testid="stFileUploaderDropzoneInstructions"] div { color: var(--text-dim); }
div[data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--text); }
/* Streamlit's own uploader caption says "16MB per file" (server.maxUploadSize),
   but that cap only protects its fallback uploader: real clips are intercepted
   in the browser and streamed straight to the engine (/engine/media/*) up to
   QCAP_MAX_MB. Hide the misleading text and show the real limit. */
div[data-testid="stFileUploaderDropzoneInstructions"] > div > span:last-child {
  display: none !important;
}
div[data-testid="stFileUploaderDropzoneInstructions"] > div::after {
  content: "Video or audio · up to 400 MB · MP4, MOV, MKV, MP3, WAV, …";
  color: var(--text-dim);
  font-size: 0.82rem;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 10px;
  font-weight: 650;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.02);
  transition: border-color 120ms ease, background 120ms ease, transform 60ms ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: rgba(16, 185, 129, 0.6);
  background: rgba(16, 185, 129, 0.07);
}
.stButton > button:active, .stDownloadButton > button:active { transform: translateY(1px); }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #34D399, #10B981);
  color: #04160F;
  font-weight: 800;
  border: none;
  padding: 0.55rem 1.2rem;
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
  background: linear-gradient(135deg, #6EE7B7, #34D399);
  color: #04160F;
}

/* The Generate button becomes its own progress bar: one click starts the
   upload wait and the align, and the fill runs from 0 to 100. */
.genbar {
  position: relative; overflow: hidden; width: 100%; min-height: 46px;
  display: flex; align-items: center; justify-content: center;
  border-radius: 10px; background: rgba(255,255,255,0.04);
  border: 1px solid var(--border); font-weight: 800;
}
.genbar-fill {
  position: absolute; left: 0; top: 0; bottom: 0;
  background: linear-gradient(90deg, #0E7C5A, #10B981);
  transition: width 300ms ease;
}
.genbar.done .genbar-fill { background: linear-gradient(90deg, #10B981, #D4AF37); }
.genbar-label {
  position: relative; z-index: 1; color: #F4FFFB;
  text-shadow: 0 1px 4px rgba(0,0,0,0.75); font-size: 0.92rem;
}

/* Download link for the burned MP4: Streamlit's download_button needs the
   whole video in RAM, which OOM-kills the 512MB host, so the file is served
   from the static dir and this is a plain link with a download attribute. */
a.dl-btn {
  display: block;
  margin-top: 0.5rem;
  text-align: center;
  text-decoration: none !important;
  font-weight: 800;
  padding: 0.62rem 1.2rem;
  border-radius: 10px;
  background: linear-gradient(135deg, #34D399, #10B981);
  color: #04160F !important;
}
a.dl-btn:hover { filter: brightness(1.07); }
a.dl-btn:active { transform: translateY(1px); }

/* Local browser render: frontend/local_render.js drives this block in place
   (status, progress, preview, download). The server fallback stays hidden
   until a local render fails (body.lr-fallback-on). */
.lr-status { font-size: 0.86rem; color: #cbd5e1; margin-top: 0.45rem; min-height: 1.2em; }
.lr-status.lr-ok { color: #34D399; }
.lr-status.lr-err { color: #F87171; }
.lr-bar { height: 8px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; margin-top: 0.35rem; display: none; }
.lr-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #10B981, #D4AF37); transition: width 120ms linear; }
div[data-testid="stVerticalBlock"]:is([class*="st-key-lr_fallback_box"]) { display: none; }
body.lr-fallback-on div[data-testid="stVerticalBlock"]:is([class*="st-key-lr_fallback_box"]) { display: block !important; }

/* Streamlit renders a chip for the uploaded (carrier) file; the app shows the
   real file's name and size itself, so the chip is hidden. */
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFileName"] { display: none !important; }

/* ---------- Selectable chips ---------- */
button[data-testid^="stBaseButton-segmented_control"],
button[data-testid^="stBaseButton-pills"] {
  border-radius: 999px !important;
  border: 1px solid var(--border) !important;
  background: transparent !important;
  color: var(--text) !important;
  font-weight: 600 !important;
}
button[data-testid="stBaseButton-segmented_controlActive"],
button[data-testid="stBaseButton-pillsActive"] {
  background: var(--emerald-soft) !important;
  border-color: rgba(16, 185, 129, 0.55) !important;
  color: var(--emerald-2) !important;
}
div[data-testid="stPills"] { flex-wrap: wrap; }

/* ---------- Progress / expanders / tables ---------- */
div[data-testid="stProgressBar"] > div > div {
  background: linear-gradient(90deg, var(--emerald), var(--gold));
}
div[data-testid="stExpander"] details {
  background: var(--card-2);
  border: 1px solid var(--border-soft);
  border-radius: 12px;
}
div[data-testid="stExpander"] summary { border-radius: 12px; }
div[data-testid="stDataFrame"] { border-radius: 10px; overflow-x: auto; }

/* ---------- Caption player ---------- */
#capwrap { box-shadow: 0 18px 44px rgba(0, 0, 0, 0.4); }
#fsbtn { min-height: 44px; min-width: 44px; }

/* ---------- Mobile ---------- */
div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
div[data-testid="stHorizontalBlock"] > div[data-testid="column"] { min-width: 240px; flex: 1 1 240px; }

@media (max-width: 768px) {
  .block-container { padding: 0.8rem 0.8rem 3rem; }
  .hero { padding: 0.9rem 0 0.6rem; }
  .hero .title { font-size: 2.15rem; }
  div[data-testid="stVerticalBlock"]:is([class*="st-key-card_"]) {
    padding: 0.95rem 0.9rem 0.95rem;
    border-radius: 15px;
  }
  .sec { gap: 0.55rem; }
  .sec .txt .h { font-size: 1rem; }
  .stats { gap: 0.4rem; }
  .stat { padding: 0.5rem 0.25rem; }
  .stat .v { font-size: 1.02rem; }
  .stat .l { font-size: 0.55rem; }
  .det-sura-ar { font-size: 1.6rem; }
  .det-side { align-items: flex-start; }
  div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
    min-width: 100%; flex-basis: 100%;
  }
  .stButton > button, .stDownloadButton > button { min-height: 46px; }
  section[data-testid="stFileUploaderDropzone"] { padding: 1rem 0.8rem; }
  /* Only on phones: pin the player while scrolling the controls below it.
     The element container is the right sticky box — a keyed card wrapper is
     exactly as tall as its content and gives sticky no scroll room. */
  div[data-testid="stElementContainer"]:has(#capwrap) {
    position: sticky;
    top: 0;
    z-index: 40;
    padding: 0.3rem 0;
    background: var(--bg);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55);
  }
  div[data-testid="stSlider"] { padding: 0.35rem 0; }
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><div class="title">Quran Caption</div></div>',
            unsafe_allow_html=True)

MAX_SIZE = _MAX_UPLOAD_BYTES

PRESETS = {
    "Classic": {"font_size": 48, "font_family": "Segoe UI", "font_color": "#FFFFFF",
                "outline_color": "#000000", "outline_size": 2, "shadow_size": 0,
                "bold": False, "box": False, "position": "bottom"},
    "Elegant Gold": {"font_size": 52, "font_family": "Segoe UI", "font_color": "#FFD700",
                     "outline_color": "#1F2937", "outline_size": 3, "shadow_size": 1,
                     "bold": False, "box": False, "position": "bottom"},
    "Emerald": {"font_size": 48, "font_family": "Segoe UI", "font_color": "#A7F3D0",
                "outline_color": "#064E3B", "outline_size": 3, "shadow_size": 0,
                "bold": True, "box": False, "position": "bottom"},
    "Bold & Clear": {"font_size": 56, "font_family": "Segoe UI", "font_color": "#FFFFFF",
                     "outline_color": "#000000", "outline_size": 4, "shadow_size": 0,
                     "bold": True, "box": False, "position": "bottom"},
    "Minimal": {"font_size": 40, "font_family": "Segoe UI", "font_color": "#FFFFFF",
                "outline_color": "#000000", "outline_size": 1, "shadow_size": 0,
                "bold": False, "box": False, "position": "bottom"},
    "Boxed": {"font_size": 48, "font_family": "Segoe UI", "font_color": "#FFFFFF",
              "outline_color": "#000000", "outline_size": 1, "shadow_size": 0,
              "bold": False, "box": True, "position": "bottom"},
    "Top Aligned": {"font_size": 48, "font_family": "Segoe UI", "font_color": "#FFFFFF",
                    "outline_color": "#000000", "outline_size": 2, "shadow_size": 0,
                    "bold": False, "box": False, "position": "top"},
}

RESOLUTIONS = {
    "Original": (None, None),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
    "480p": (854, 480),
}


def _host_cpu_quota() -> float:
    """CPU quota of this container (>=1.0 on a normal host).

    The free deploy host reports many host cores but allows 0.1 CPU; there a
    1080p x264 encode peaks at 327MB RSS (measured on the 8-min Hashr clip)
    before Streamlit and the API are counted — that is what OOM-killed it.
    The backend clamps to 720p on such hosts too, so the UI must not offer
    what cannot run."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as f:  # cgroup v2
            quota, period = f.read().split()[:2]
        if quota != "max":
            return float(quota) / float(period)
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as f:
            quota = float(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as f:
            period = float(f.read().strip())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 1)


_LOW_CPU = _host_cpu_quota() < 1.0

LANGS = {
    "ar": "Arabic",
    "en": "English",
    "both": "Arabic + English",
}

ss = st.session_state
ss.setdefault("file_bytes", None)
ss.setdefault("file_meta", None)
ss.setdefault("align_result", None)
# An in-flight align. `align_key` is the idempotency key the engine started the
# job under, `align_job_id` the job to poll; both survive reruns so a widget
# change during the align (the burn-in video landing) resumes the job instead
# of orphaning it.
ss.setdefault("align_key", None)
ss.setdefault("align_job_id", None)
ss.setdefault("segments", None)
ss.setdefault("lang", "ar")
ss.setdefault("styles", dict(PRESETS["Classic"]))
ss.setdefault("preset", "Classic")
ss.setdefault("media_id", None)
ss.setdefault("media_url", None)
ss.setdefault("media_uploaded", False)
ss.setdefault("render_job_id", None)
ss.setdefault("render_started", None)
ss.setdefault("render_url", None)
ss.setdefault("render_name", None)
ss.setdefault("render_file", None)
# Local (in-browser) burn-in: the nonce starts one render, the name labels
# the downloaded MP4. Both stay in session_state so a rerun re-emits the
# same panel and frontend/local_render.js re-populates it without restarting.
ss.setdefault("local_render_nonce", None)
ss.setdefault("local_render_name", None)
# media_id of the video, uploaded separately at the burn-in step when the
# recitation itself was an audio file (captions still need something to burn
# into).
ss.setdefault("video_media_id", None)
ss.setdefault("video_uploaded", False)
ss.setdefault("video_meta", None)
# Preview of the burn-in video, fetched once it is on the server: the fast
# upload only sends the audio, so the picture arrives later.
ss.setdefault("preview_video_uri", None)
ss.setdefault("preview_video_tried", False)
ss.setdefault("media_upload_pct", None)


def api_error(resp: requests.Response):
    try:
        detail = resp.json()
        if isinstance(detail, dict):
            return detail.get("detail") or detail.get("error") or str(detail)
        return str(detail)
    except Exception:
        return resp.text[:400]


def fmt_ts(seconds: float) -> str:
    ms = int(round(float(seconds) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt_from_segments(segments: list[dict], language: str) -> str:
    lines = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(f"{fmt_ts(seg['start'])} --> {fmt_ts(seg['end'])}")
        if language == "en":
            lines.append(seg.get("text_en") or seg.get("text_ar") or "")
        elif language == "both":
            if seg.get("text_ar"):
                lines.append(seg["text_ar"])
            if seg.get("text_en"):
                lines.append(seg["text_en"])
        else:
            lines.append(seg.get("text_ar") or "")
        lines.append("")
    return "\n".join(lines)


def style_payload(extra: dict | None = None) -> dict:
    s = ss["styles"]
    payload = {
        "font_size": str(s["font_size"]),
        "font_family": s["font_family"],
        "font_color": s["font_color"],
        "outline_color": s["outline_color"],
        "outline_size": str(s["outline_size"]),
        "shadow_size": str(s["shadow_size"]),
        "bold": "true" if s["bold"] else "false",
        "box": "true" if s["box"] else "false",
        "position": s["position"],
    }
    if extra:
        payload.update(extra)
    return payload


def player_html(media_url: str, segments: list[dict], lang: str, styles: dict, player_key: str = "player") -> str:
    import base64 as _b64
    seg_json = json.dumps(segments, ensure_ascii=True).replace("<", "\\u003c").replace("&", "\\u0026")
    style_json = json.dumps(styles, ensure_ascii=True).replace("<", "\\u003c").replace("&", "\\u0026")
    seg_b64 = _b64.b64encode(seg_json.encode()).decode()
    sty_b64 = _b64.b64encode(style_json.encode()).decode()
    return f"""
<div id="capwrap" data-segs="{seg_b64}" data-st="{sty_b64}" data-lang="{lang}" data-key="{player_key}"
     style="position:relative;width:100%;aspect-ratio:16/9;background:#000;border-radius:14px;overflow:hidden;">
  <video id="vid" src="{media_url}" controls preload="metadata" playsinline style="width:100%;height:100%;display:block;"></video>
  <div id="cap" style="position:absolute;left:3%;right:3%;bottom:7%;text-align:center;pointer-events:none;color:#fff;">
    <div id="ar" dir="rtl" style="line-height:1.5;"></div>
    <div id="en" dir="ltr" style="line-height:1.35;"></div>
  </div>
  <button id="fsbtn" title="Fullscreen" style="position:absolute;top:10px;right:12px;z-index:5;background:rgba(0,0,0,0.55);border:1px solid rgba(255,255,255,0.35);color:#fff;border-radius:8px;padding:4px 10px;font-size:13px;cursor:pointer;">Fullscreen</button>
</div>
<script>
// Streamlit st.html does NOT re-run this script when it re-renders the block
// (style/language edits rerun the app and emit a fresh player). So the whole
// caption engine binds ONCE at the document level (event delegation) and reads
// segs/styles/lang from data-* attributes set on each render. Reruns then just
// swap the data attributes — captions keep working without re-execution.
if (!window.__qcap) {{
  window.__qcap = {{}};

  // Cache keyed on the attribute value: Streamlit reruns swap data-segs /
  // data-st on the SAME DOM node when segments are re-aligned or styles
  // edited, so a parse-once cache would keep showing stale timings. Re-parse
  // whenever the attribute changes.
  function parseWrap(w) {{
    try {{
      if (w.__segsKey !== w.dataset.segs) {{
        w.__segs = JSON.parse(atob(w.dataset.segs || ''));
        w.__segsKey = w.dataset.segs;
      }}
      if (w.__stKey !== w.dataset.st) {{
        w.__st = JSON.parse(atob(w.dataset.st || ''));
        w.__stKey = w.dataset.st;
      }}
    }} catch (e) {{ w.__segs = w.__segs || []; w.__st = w.__st || {{}}; }}
    return w;
  }}

  // The video element uses object-fit:contain, so a source whose aspect differs
  // from the 16:9 player box is LETTERBOXED: the picture occupies only the
  // middle of the element and the rest is black bar. A caption sized to the
  // ELEMENT therefore runs out over the bars and gets clipped by the frame.
  // Fit the caption box to the actual PICTURE area instead.
  function pictureBox(w) {{
    var vid = w.querySelector('video');
    if (!vid) return null;
    var vw = vid.videoWidth, vh = vid.videoHeight;
    var ew = vid.clientWidth, eh = vid.clientHeight;
    if (!vw || !vh || !ew || !eh) return null;
    var scale = Math.min(ew / vw, eh / vh);
    var pw = vw * scale, ph = vh * scale;
    return {{ side: Math.max(0, (ew - pw) / 2), top: Math.max(0, (eh - ph) / 2),
             w: pw, h: ph }};
  }}

  function fitCaptionBox(w) {{
    var cap = w.querySelector('#cap');
    if (!cap) return;
    var pb = pictureBox(w);
    if (!pb) return;
    var st = w.__st || {{}};
    var pos = st.position || 'bottom';
    cap.style.left = pb.side + 'px';
    cap.style.right = pb.side + 'px';
    if (pos === 'bottom') {{
      cap.style.top = 'auto';
      cap.style.bottom = (pb.top + pb.h * 0.07) + 'px';
      cap.style.transform = 'none';
    }} else if (pos === 'middle') {{
      cap.style.top = (pb.top + pb.h / 2) + 'px';
      cap.style.bottom = 'auto';
      cap.style.transform = 'translateY(-50%)';
    }} else {{
      cap.style.top = (pb.top + pb.h * 0.05) + 'px';
      cap.style.bottom = 'auto';
      cap.style.transform = 'none';
    }}
    return pb;
  }}

  function applyStyleTo(w) {{
    if (!w) return;
    var cap = w.querySelector('#cap');
    var elAr = w.querySelector('#ar');
    if (!cap) return;
    parseWrap(w);
    var st = w.__st;
    var pb = fitCaptionBox(w);
    // Scale with the PICTURE width (not the element width) so the text is
    // sized against the part of the frame the viewer actually sees, and
    // clamp: on a 360px phone the raw scale (48 * 360/1280 = 13.5px) is
    // unreadable for Arabic, so floor at 17px.
    var picW = (pb && pb.w) || (cap.parentElement.clientWidth || 800);
    var fs = Math.max(17, (st.font_size || 48) * (picW / 1280));
    cap.style.fontSize = fs + 'px';
    cap.style.fontFamily = "'" + (st.font_family || 'Segoe UI') + "', sans-serif";
    cap.style.fontWeight = st.bold ? 700 : 400;
    cap.style.color = st.font_color || '#FFFFFF';
    var o = st.outline_size || 0;
    var shadows = [];
    for (var dx = -1; dx <= 1; dx++) for (var dy = -1; dy <= 1; dy++) {{
      if (!dx && !dy) continue;
      shadows.push((o*dx)+'px '+(o*dy)+'px 0 '+(st.outline_color || '#000000'));
    }}
    if (st.shadow_size > 0) shadows.push('0 0 '+(st.shadow_size*5)+'px rgba(0,0,0,0.85)');
    cap.style.textShadow = shadows.join(',');
    // position is handled by fitCaptionBox() (it is picture-relative)
    cap.style.background = st.box ? 'rgba(0,0,0,0.62)' : 'none';
    cap.style.padding = st.box ? '0.15em 0.6em' : '0';
    cap.style.borderRadius = st.box ? '0.35em' : '0';
    var elEn = w.querySelector('#en');
    if (elEn) elEn.style.fontSize = '0.72em';
  }}

  function upd(w, t) {{
    if (!w) return;
    parseWrap(w);
    var elAr = w.querySelector('#ar');
    var elEn = w.querySelector('#en');
    if (elAr) elAr.textContent = '';
    if (elEn) elEn.textContent = '';
    var lang = w.dataset.lang || 'ar';
    var segs = w.__segs || [];
    for (var i = 0; i < segs.length; i++) {{
      var s = segs[i];
      if (t >= s.start && t < s.end) {{
        if (lang !== 'en' && s.text_ar && elAr) elAr.textContent = s.text_ar;
        if (lang !== 'ar' && s.text_en && elEn) elEn.textContent = s.text_en;
        break;
      }}
    }}
  }}

  function curWrap() {{
    var w = document.getElementById('capwrap');
    return w || null;
  }}

  // The fast upload sends only the soundtrack, so the player would sit on a
  // black frame until the full video transfer lands. The browser already
  // holds the picked file (auto_proxy keeps it on window.__qcapSource), so
  // play THAT copy via a Blob URL: the picture appears with the captions and
  // the background upload keeps running for the burn-in render.
  function localBlob() {{
    var f = window.__qcapSource;
    if (!f) return null;
    // Only a real picture goes into the video tag — an audio pick keeps the
    // engine's static URL (playing mp3 from a Blob into a video element is
    // not reliably supported).
    if (window.__qcapSourceIsVideo === false) return null;
    try {{
      if (window.__qcapBlobSrc && window.__qcapBlobFor === f) return window.__qcapBlobSrc;
      if (window.__qcapBlobSrc) {{ try {{ URL.revokeObjectURL(window.__qcapBlobSrc); }} catch (e) {{}} }}
      window.__qcapBlobSrc = URL.createObjectURL(f);
      window.__qcapBlobFor = f;
      return window.__qcapBlobSrc;
    }} catch (e) {{ return null; }}
  }}

  function useLocalVideo() {{
    var w = curWrap();
    if (!w) return;
    var v = w.querySelector('video');
    if (!v) return;
    var b = localBlob();
    if (!b || v.getAttribute('src') === b) return;
    var t = v.currentTime || 0;
    var playing = !v.paused && t > 0;
    v.src = b;
    if (t > 0) {{
      v.addEventListener('loadedmetadata', function once() {{
        v.removeEventListener('loadedmetadata', once);
        try {{ v.currentTime = t; }} catch (e) {{}}
        if (playing) v.play().catch(function () {{}});
      }});
    }}
  }}
  window.__qcap.useLocalVideo = useLocalVideo;

  function syncPos() {{
    try {{
      var w = curWrap();
      if (!w) return;
      var v = w.querySelector('video');
      if (!v || v.readyState < 1) return;
      var t = v.currentTime || 0;
      var d = v.duration || 0;
      if (t <= 0 || (d > 0 && t >= d - 0.2)) return;
      sessionStorage.setItem('qcap_pos_' + (w.dataset.key || 'player'),
        JSON.stringify({{ t: t, playing: !v.paused }}));
    }} catch (e) {{}}
  }}

  function restorePos() {{
    try {{
      var w = curWrap();
      if (!w) return;
      var v = w.querySelector('video');
      if (!v) return;
      var saved = JSON.parse(sessionStorage.getItem('qcap_pos_' + (w.dataset.key || 'player')) || 'null');
      if (saved && saved.t > 0 && saved.t < (v.duration || 0) - 0.5) {{
        v.currentTime = saved.t;
        upd(w, saved.t);
        if (saved.playing) v.play().catch(function(){{}});
      }}
    }} catch (e) {{}}
  }}

  document.addEventListener('loadedmetadata', function (e) {{
    if (e.target && e.target.tagName === 'VIDEO' && e.target.closest('#capwrap')) {{
      applyStyleTo(e.target.closest('#capwrap'));
      restorePos();
    }}
  }}, true);
  // The picture area changes when the player is resized (and the video's
  // intrinsic size is only known after metadata loads), so the caption box
  // is re-fitted on both.
  var fitTimer = null;
  window.addEventListener('resize', function () {{
    if (fitTimer) clearTimeout(fitTimer);
    fitTimer = setTimeout(function () {{
      var w = curWrap();
      if (!w) return;
      fitCaptionBox(w);
      applyStyleTo(w);
    }}, 120);
  }});
  document.addEventListener('seeked', function (e) {{
    if (e.target && e.target.tagName === 'VIDEO' && e.target.closest('#capwrap')) {{
      upd(e.target.closest('#capwrap'), e.target.currentTime);
    }}
  }}, true);
  document.addEventListener('canplay', function (e) {{
    if (e.target && e.target.tagName === 'VIDEO' && e.target.closest('#capwrap')) {{
      var w = e.target.closest('#capwrap');
      applyStyleTo(w);
      upd(w, e.target.currentTime);
    }}
  }}, true);
  document.addEventListener('timeupdate', function (e) {{
    if (e.target && e.target.tagName === 'VIDEO' && e.target.closest('#capwrap')) {{
      var w = e.target.closest('#capwrap');
      upd(w, e.target.currentTime);
      syncPos();
    }}
  }}, true);
  document.addEventListener('ended', function (e) {{
    if (e.target && e.target.tagName === 'VIDEO' && e.target.closest('#capwrap')) {{
      try {{ sessionStorage.removeItem('qcap_pos_' + (e.target.closest('#capwrap').dataset.key || 'player')); }} catch (err) {{}}
    }}
  }}, true);
  // Frame-accurate caption sync: 'timeupdate' only fires ~4x/sec (up to
  // 250ms late blanking a caption when the reciter pauses), so a rAF loop
  // re-evaluates the overlay every frame while playing. timeupdate listeners
  // stay as the fallback (e.g. background tabs throttle rAF).
  function tick() {{
    try {{
      var w = curWrap();
      if (w) {{
        var v = w.querySelector('video');
        if (v && !v.paused && !v.seeking && v.readyState >= 1) upd(w, v.currentTime);
      }}
    }} catch (e) {{}}
    requestAnimationFrame(tick);
  }}
  requestAnimationFrame(tick);
  document.addEventListener('pause', function (e) {{
    if (e.target && e.target.tagName === 'VIDEO' && e.target.closest('#capwrap')) {{
      upd(e.target.closest('#capwrap'), e.target.currentTime);
    }}
  }}, true);
  window.addEventListener('resize', function () {{
    var w = curWrap();
    if (w) applyStyleTo(w);
  }});
  setInterval(function () {{ var w = curWrap(); if (w) syncPos(); }}, 250);
  // Streamlit reruns can re-emit the block with the server (audio) source, so
  // the local picture is re-applied whenever the element shows a different
  // source; the Blob itself is created once per picked file.
  setInterval(useLocalVideo, 250);

  document.addEventListener('click', function (e) {{
    var b = e.target.closest ? e.target.closest('#fsbtn') : null;
    if (!b) return;
    var w = curWrap();
    if (!w) return;
    var v = w.querySelector('video');
    if (!v) return;
    if (document.fullscreenElement) {{
      document.exitFullscreen();
      return;
    }}
    var tryNative = function () {{
      try {{
        if (v.webkitEnterFullscreen) {{ v.webkitEnterFullscreen(); return true; }}
      }} catch (err) {{}}
      return false;
    }};
    if (w.requestFullscreen) w.requestFullscreen().catch(function () {{ tryNative(); }});
    else tryNative();
  }}, true);
}}

// run on mount for the element streamlit just injected (document may already
// have the element; delegation covers subsequent events)
var wrap = document.getElementById('capwrap');
if (wrap) {{
  parseWrap(wrap);
  applyStyleTo(wrap);
  var v0 = wrap.querySelector('video');
  if (v0) {{
    if (!window.__qcapSource && v0.getAttribute('src') && v0.getAttribute('src').startsWith('data:')) {{
      (async function() {{
        try {{
          var blob = await (await fetch(v0.getAttribute('src'))).blob();
          v0.src = URL.createObjectURL(blob);
        }} catch (e) {{}}
      }})();
    }}
    if (window.__qcap && window.__qcap.useLocalVideo) window.__qcap.useLocalVideo();
    v0.addEventListener('loadedmetadata', restorePos);
    upd(wrap, v0.currentTime || 0);
  }}
}}
</script>
"""


def sync_payload(segments: list[dict], words: list[dict]) -> dict | None:
    """Fetch (and cache) the audio-vs-caption audit for the current media.

    Cached on a signature of the caption timing, so a style/language rerun is
    free and a timing edit refetches. The audio half of the analysis is
    cached server-side per media file, so an edit is cheap there too.
    """
    mid = ss.get("media_id")
    if not mid or not segments:
        return None
    sig = (mid, len(segments),
           round(sum(float(s["start"]) for s in segments), 2),
           round(sum(float(s["end"]) for s in segments), 2),
           len(words or []))
    if ss.get("sync_sig") == sig and ss.get("sync_payload"):
        return ss["sync_payload"]
    with st.spinner("Reading the audio (first time for this clip takes a moment)…"):
        try:
            resp = requests.post(
                f"{API_URL}/media/{mid}/sync",
                json={"segments": segments, "words": words or [],
                      "max_points": 20000},
                timeout=1800,
            )
        except Exception as e:
            st.warning(f"Sync inspector unavailable: {e}")
            return None
    if resp.status_code != 200:
        st.warning(f"Sync inspector unavailable: {api_error(resp)}")
        return None
    try:
        pay = resp.json()
    except Exception as e:
        st.warning(f"Sync inspector unavailable: {e}")
        return None
    ss["sync_sig"] = sig
    ss["sync_payload"] = pay
    return pay


def media_bytes():
    """File bytes for a (re-)upload to /media.

    Session bytes are dropped right after the first successful upload (they
    would otherwise pin the whole file in RAM forever — a 400MB clip plus
    Streamlit plus the API child does not fit a 512MB host). Re-reads from
    the uploader widget when needed (engine restart / legacy session).
    Carrier sessions never hold bytes."""
    if carrier_mode():
        return None
    if ss.get("file_bytes") is not None:
        return ss["file_bytes"]
    up = st.session_state.get("file_uploader")
    if up is None:
        return None
    try:
        return up.getvalue()
    except Exception:
        return None


def drop_media_bytes():
    """Free the session file copy after /media accepted it."""
    ss["file_bytes"] = None


def local_render_mode() -> bool:
    """The picked video can be burned in by the browser (WebCodecs)."""
    return bool((ss.get("file_meta") or {}).get("local_render"))


def local_render_html(segments, lang, styles, width, height, filename) -> str:
    """Config block for frontend/local_render.js (one nonce = one render)."""
    import base64 as _b64
    nonce = ss.get("local_render_nonce") or ""
    cfg = {
        "segs": [
            {"start": float(s["start"]), "end": float(s["end"]),
             "text_ar": s.get("text_ar") or "", "text_en": s.get("text_en") or ""}
            for s in segments
        ],
        "lang": lang,
        "style": dict(styles),
        "width": width,
        "height": height,
        "filename": filename,
    }
    raw = json.dumps(cfg, ensure_ascii=True, separators=(",", ":"))
    cfg_b64 = _b64.b64encode(raw.encode()).decode()
    return (
        f'<div id="qcap-lr" data-nonce="{html.escape(nonce)}" data-cfg="{cfg_b64}">'
        '<div id="qcap-lr-status" class="lr-status">Ready</div>'
        '<div id="qcap-lr-bar" class="lr-bar"><div id="qcap-lr-fill" class="lr-fill"></div></div>'
        '<div id="qcap-lr-result"></div>'
        '</div>'
    )


def carrier_mode() -> bool:
    return bool((ss.get("file_meta") or {}).get("carrier"))


def align_src_ready() -> bool:
    """For carrier clips the engine already holds (or is receiving) the
    bytes — wait until the copy is complete before aligning by media_id,
    or the engine would read a truncated file. Legacy clips upload
    through the app at Generate time and are handled there instead."""
    if not carrier_mode():
        return True
    mid = ss.get("media_id")
    if not mid:
        return False
    st_ = media_store.engine_media_status(API_URL, mid, timeout=5)
    if st_ is None:
        ss["media_upload_pct"] = None  # engine unreachable — retry on click
        return False
    total = st_["total"] or 0
    ss["media_upload_pct"] = int(min(100, (100 * st_["size"] / total))) if total else 0
    if st_["complete"]:
        ss["media_uploaded"] = True
        return True
    return False


@st.fragment(run_every=2.0)
def _video_upload_watch():
    """Live progress of the direct-to-engine video upload (the picture).

    Kept tiny on purpose: only it re-runs every 2s, not the whole app.
    On completion the preview swaps to the real picture and the render
    unlocks (via one full rerun)."""
    mid = ss.get("video_media_id")
    if not mid or ss.get("video_uploaded"):
        return
    st_ = media_store.engine_media_status(API_URL, mid, timeout=5)
    if st_ is None:
        return
    total = st_["total"] or 0
    size = st_["size"]
    if not total and not st_["complete"]:
        # No transfer has started for this id (local-render clips keep the
        # picture in the browser until a fallback needs it).
        return
    if st_["complete"] or (total and size >= total):
        ss["video_uploaded"] = True
        try:
            url = publish_media(mid)
        except Exception:
            url = None
        if url:
            ss["preview_video_uri"] = url
            ss["preview_video_tried"] = True
        st.rerun()
        return
    pct = (size / total) if total else 0.0
    txt = f"Video {size / 1e6:.0f}/{total / 1e6:.0f} MB"
    now = time.time()
    prev_t = ss.get("_vup_t")
    prev_b = ss.get("_vup_b")
    if total and prev_t and prev_b is not None and size > prev_b:
        dt = now - prev_t
        if 0.2 <= dt <= 15:
            speed = (size - prev_b) / dt
            if speed > 0:
                txt += (f" · {speed / 1e6:.2f} MB/s · "
                        f"{_fmt_eta((total - size) / speed)} left")
    ss["_vup_t"] = now
    ss["_vup_b"] = size
    st.progress(min(max(pct, 0.0), 0.99), text=txt)


def ensure_media():
    """Resolve a playable preview for the server-side media copy.

    The file is uploaded ONCE (at Generate time); this only resolves the
    URL, falling back to a one-time upload for legacy sessions
    or after an engine restart wiped the server copy."""
    if ss["media_url"] is not None:
        return
    if ss["media_id"] is None:
        return
    if not ss.get("media_uploaded"):
        if carrier_mode():
            # The bytes live in the browser's direct upload; this process
            # has nothing to re-send — ask the user to pick the file again.
            st.warning("File lost — pick it again.")
            return
        payload = media_bytes()
        if payload is None:
            st.warning("Pick the file again.")
            return
        try:
            resp = post_media(
                ss["media_id"], ss["file_meta"]["name"], payload,
                ss["file_meta"]["type"],
            )
            if resp.status_code != 200:
                st.warning(f"Video preview unavailable: {api_error(resp)}")
                return
            ss["media_uploaded"] = True
            drop_media_bytes()
        except requests.RequestException as e:
            st.warning(f"Video preview unavailable: {e}")
            return
    if DEPLOYED:
        url = publish_media(ss["media_id"])
        if url:
            ss["media_url"] = url
        else:
            # Engine restarted and lost the copy — re-upload next run.
            ss["media_uploaded"] = False
            st.warning("Engine restarted — press Generate again.")
    else:
        ss["media_url"] = PUBLIC_URL + f"/media/{ss['media_id']}"


def ensure_video_preview():
    """Swap in the real picture once the burn-in video is on the server.

    The fast upload only sends the audio, so the player starts on a black
    frame; the video the user picked is uploaded for the burn-in and its
    file replaces the audio one as soon as it has arrived."""
    if not ss.get("video_uploaded") or not ss.get("video_media_id"):
        return
    if ss.get("preview_video_uri") or ss.get("preview_video_tried"):
        return
    if not DEPLOYED:
        ss["preview_video_uri"] = PUBLIC_URL + f"/media/{ss['video_media_id']}"
    else:
        ss["preview_video_tried"] = True
        url = publish_media(ss["video_media_id"])
        if url:
            ss["preview_video_uri"] = url


def _fmt_eta(sec: float) -> str:
    sec = int(max(0, round(sec)))
    if sec < 60:
        return f"{sec}s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m"


def generate_button_html(pct: int, label: str, done: bool = False) -> str:
    """The Generate button while it is working: a filled bar, not a spinner
    plus a second button to press when the upload happens to finish first."""
    pct = max(0, min(100, int(pct)))
    cls = "genbar done" if done else "genbar"
    return (
        f'<div class="{cls}" role="progressbar" aria-valuenow="{pct}" '
        f'aria-valuemin="0" aria-valuemax="100">'
        f'<div class="genbar-fill" style="width:{pct}%"></div>'
        f'<span class="genbar-label">{html.escape(label)} · {pct}%</span></div>'
    )


def section_header(num: str, title: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="n">{num}</span>'
        f'<div class="txt"><div class="h">{title}</div></div></div>',
        unsafe_allow_html=True,
    )


def show_detection(result: dict):
    surah = result["surah"]
    conf = float(result["confidence"])
    n_ayahs = max(0, result["end_ayah"] - result["start_ayah"] + 1)
    engine = (result.get("engine") or "").upper()
    chip = f'<span class="engine-chip">{engine}</span>' if engine else ""
    with st.container(border=True, key="card_detected"):
        st.markdown(
            f"""
            <div class="det">
              <div class="det-head">
                <div>
                  <div class="det-sura-ar" dir="rtl">{surah['name_ar']}</div>
                  <div class="det-sura-en">{surah['name_en']} · Surah {surah['id']}</div>
                </div>
                <div class="det-side">{chip}<div class="det-ok">Captions ready</div></div>
              </div>
              <div class="stats">
                <div class="stat"><div class="v">{result['start_ayah']}–{result['end_ayah']}</div><div class="l">{n_ayahs} ayahs</div></div>
                <div class="stat"><div class="v">{len(result['segments'])}</div><div class="l">Cues</div></div>
                <div class="stat"><div class="v">{conf:.0%}</div><div class="l">Confidence</div></div>
              </div>
              <div class="conf-bar"><div class="conf-fill" style="width:{max(0.0, min(100.0, conf * 100)):.0f}%"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result.get("engine_note"):
            st.caption(f"Engine note — {result['engine_note']}")


# ---------------------------------------------------------------- Step 1: upload
if ss["align_result"] is None:
    with st.container(border=True, key="card_upload"):
        section_header("1", "Upload")

        uploaded = st.file_uploader(
            "Choose a video — or an audio file",
            # "qcap" is the tiny carrier the browser hands over (it never
            # carries media bytes); real picks use the media extensions.
            type=["mp4", "webm", "mov", "avi", "mkv", "mp3", "wav", "m4a", "ogg", "qcap"],
            label_visibility="collapsed",
            key="file_uploader",
        )
        if _PROXY_JS.strip():
            st.html(f"<script>{_PROXY_JS}</script>", unsafe_allow_javascript=True)

        if uploaded is not None:
            # A direct-upload carrier (JSON, produced by frontend/auto_proxy.js)
            # means the browser is streaming the real file straight to the
            # engine — Streamlit only ever holds this ~200-byte document.
            carrier = (media_store.parse_carrier(uploaded.getvalue())
                       if media_store.is_carrier(uploaded.name or "") else None)
            if media_store.is_carrier(uploaded.name or "") and carrier is None:
                st.error("Pick the file again.")
                st.stop()
            if carrier and carrier.get("too_large"):
                st.error(carrier.get("error") or f"Max {MAX_SIZE // (1024 * 1024)}MB.")
                st.stop()
            carrier = carrier if (carrier and not carrier.get("too_large")) else None
            if carrier is None and uploaded.size > _LEGACY_MAX_BYTES:
                st.error(
                    "Direct upload unavailable — this clip is too large for "
                    f"the fallback uploader (max {_LEGACY_MAX_BYTES // (1024 * 1024)} MB). "
                    "Try again in a moment."
                )
                st.stop()
            big = carrier["size"] if carrier else uploaded.size
            # A locally-rendered video never uploads its picture — only the
            # extracted soundtrack goes to the engine — so the raw-upload cap
            # does not apply to it.
            keep_local = bool(carrier and carrier.get("local_render"))
            if big > MAX_SIZE and not keep_local:
                st.error(f"Max {MAX_SIZE // (1024 * 1024)}MB.")
                st.stop()
            meta_name = carrier["name"] if carrier else uploaded.name
            meta_type = carrier["type"] if carrier else (uploaded.type or "")
            meta_file_id = getattr(uploaded, "file_id", None)
            is_new = (
                ss["file_meta"] is None
                or meta_name != ss["file_meta"].get("name")
                or getattr(uploaded, "file_id", None) != ss["file_meta"].get("file_id")
            )
            if is_new:
                prune_static([ss.get("media_id"), ss.get("video_media_id")])
                prune_renders([ss.get("render_file")])
                ss["render_file"] = None
                if carrier:
                    # The engine (not this process) holds the bytes.
                    ss["file_bytes"] = None
                    ss["media_id"] = carrier["media_id"]
                    ss["media_uploaded"] = True
                    ss["video_media_id"] = carrier.get("video_media_id")
                    ss["video_uploaded"] = False
                    ss["video_meta"] = (
                        {"name": carrier["name"], "size": carrier["size"], "file_id": None}
                        if carrier["is_video"] else None
                    )
                else:
                    ss["file_bytes"] = uploaded.getvalue()
                    ss["media_id"] = uuid.uuid4().hex[:10]
                    ss["media_uploaded"] = False
                    ss["video_media_id"] = None
                    ss["video_uploaded"] = False
                    ss["video_meta"] = None
                ss["file_meta"] = {
                    "name": meta_name,
                    "type": meta_type,
                    "file_id": meta_file_id,
                    "size": big,
                    "is_video": bool(carrier["is_video"]) if carrier else (
                        (meta_type or "").startswith("video/")
                        or meta_name.lower().endswith((".mp4", ".webm", ".mov", ".avi", ".mkv"))
                    ),
                    "carrier": bool(carrier),
                    "local_render": bool(carrier.get("local_render")) if carrier else False,
                }
                ss["align_result"] = None
                ss["align_key"] = None
                ss["align_job_id"] = None
                ss["gen_wait_start"] = None
                ss["segments"] = None
                ss["sync_live"] = False
                ss["sync_payload"] = None
                ss["sync_sig"] = None
                ss["lang"] = "ar"
                ss["render_job_id"] = None
                ss["render_url"] = None
                ss["render_name"] = None
                ss["local_render_nonce"] = None
                ss["local_render_name"] = None
                ss["media_url"] = None
                ss["preview_video_uri"] = None
                ss["preview_video_tried"] = False
                ss["media_upload_pct"] = None
                ss["_vup_t"] = None
                ss["_vup_b"] = None
            if source_is_video():
                st.caption(source_video_name())
            elif carrier and not carrier.get("is_video"):
                _size = ss["file_meta"].get("size") or carrier["size"]
                st.caption(f"{meta_name} · {_size / 1e6:.1f} MB")

        has_file = ss["file_bytes"] is not None or ss.get("media_uploaded")
        if has_file:
            # No pre-caption media preview: the caption player below is the
            # preview, and holding bytes here only costs memory.
            # One click is enough: the Generate button turns into its own
            # progress bar and waits for the upload to land before aligning.
            generate = False
            if not ss.get("align_key"):
                generate = st.button(
                    "Generate captions", type="primary", width="stretch",
                    icon=":material/auto_awesome:",
                )
            # An align is a multi-minute job, and ANY widget change (e.g. the
            # burn-in video landing mid-align) restarts this script. So the
            # job lives in session state: `align_key` makes the start
            # idempotent (the engine returns the job it already started) and
            # `align_job_id` resumes polling after a rerun.
            if generate:
                if not ss.get("media_id"):
                    ss["media_id"] = uuid.uuid4().hex[:10]
                ss["align_key"] = uuid.uuid4().hex
                ss["gen_wait_start"] = time.time()

            if ss.get("align_key"):
                gen_slot = st.empty()

                def paint(pct, label, done=False):
                    gen_slot.html(
                        generate_button_html(pct, label, done),
                        unsafe_allow_javascript=True,
                    )

                try:
                    # Legacy (non-carrier) clips still upload through the app;
                    # direct clips are already streaming into the engine.
                    if not ss.get("media_uploaded") and not carrier_mode():
                        paint(4, "Uploading…")
                        payload = media_bytes()
                        if payload is None:
                            st.error("Pick the file again.")
                            ss["align_key"] = None
                            st.stop()
                        up = post_media(
                            ss["media_id"], ss["file_meta"]["name"], payload,
                            ss["file_meta"]["type"],
                        )
                        if up.status_code != 200:
                            st.error(f"Upload failed: {api_error(up)}")
                            ss["align_key"] = None
                            st.stop()
                        ss["media_uploaded"] = True
                        drop_media_bytes()

                    # The browser streams the file itself; aligning before the
                    # last slice lands would read a truncated file. Wait here
                    # instead of asking for a second click.
                    started = ss.get("gen_wait_start") or time.time()
                    while carrier_mode() and not align_src_ready():
                        pct = ss.get("media_upload_pct")
                        paint(int(45 * (pct or 0) / 100), "Uploading audio…")
                        elapsed = time.time() - started
                        if pct is None and elapsed > 30:
                            st.error("Caption engine unreachable — press Generate again.")
                            ss["align_key"] = None
                            st.stop()
                        if elapsed > 600:
                            st.error("Upload stalled — pick the file again.")
                            ss["align_key"] = None
                            st.stop()
                        time.sleep(0.5)

                    if not ss.get("align_job_id"):
                        paint(45, "Starting…")
                        resp = requests.post(
                            f"{API_URL}/align",
                            # Engine is chosen server-side (ASR_BACKEND env)
                            # — no UI override, so that field is omitted.
                            data={"job": "1", "media_id": ss["media_id"],
                                  "key": ss["align_key"]},
                            timeout=120,
                        )
                        if resp.status_code != 200:
                            st.error(f"API error {resp.status_code}: {api_error(resp)}")
                            ss["align_key"] = None
                            st.stop()
                        ss["align_job_id"] = resp.json()["job_id"]

                    data = poll_align_job(
                        ss["align_job_id"],
                        on_progress=lambda p, stage: paint(45 + int(0.55 * p), stage),
                    )
                except requests.RequestException as e:
                    st.error(f"Could not reach the caption engine: {e}")
                    ss["align_key"] = None
                    st.stop()
                ss["align_job_id"] = None
                ss["align_key"] = None
                if data is None:
                    st.stop()
                paint(100, "Complete", done=True)
                time.sleep(0.4)
                ss["align_result"] = data
                ss["segments"] = [dict(s) for s in data["segments"]]
                # A new align means new evidence: drop the old inspector payload.
                ss["sync_live"] = False
                ss["sync_payload"] = None
                ss["sync_sig"] = None
                # The upload card belongs to the pre-align state; rerun so the
                # result view replaces it instead of stacking below it.
                st.rerun()



# ---------------------------------------------------------------- Step 2: preview & style
if ss["align_result"] is not None and ss["segments"]:
    show_detection(ss["align_result"])
    ensure_media()
    ensure_video_preview()

    with st.container(border=True, key="card_preview"):
        section_header("2", "Preview & style")
        lang = st.segmented_control(
            "Caption language",
            options=["ar", "en", "both"],
            format_func=lambda x: LANGS[x],
            default=ss["lang"] or "ar",
            key="lang_control",
            width="stretch",
        )
        if lang and lang != ss["lang"]:
            ss["lang"] = lang

        chosen = st.pills(
            "Style preset",
            options=list(PRESETS.keys()),
            default=ss["preset"],
            key="preset_pills",
            width="stretch",
        )
        if chosen and chosen != ss["preset"]:
            ss["preset"] = chosen
            ss["styles"] = dict(PRESETS[chosen])

        with st.expander("Fine-tune style", icon=":material/tune:", key="exp_style"):
            # Widget keys include the preset: picking a preset must remount
            # the controls with the preset's values (widget state otherwise
            # outlives a changed default).
            _pk = ss["preset"].replace(" ", "_").lower()
            c1, c2 = st.columns(2)
            with c1:
                ss["styles"]["font_size"] = st.slider(
                    "Font size", 24, 120, ss["styles"]["font_size"], 2,
                    key=f"style_fs_{_pk}",
                )
                ss["styles"]["font_color"] = st.color_picker(
                    "Text color", ss["styles"]["font_color"], key=f"style_fc_{_pk}",
                )
                ss["styles"]["outline_color"] = st.color_picker(
                    "Outline color", ss["styles"]["outline_color"], key=f"style_oc_{_pk}",
                )
                ss["styles"]["bold"] = st.toggle(
                    "Bold", ss["styles"]["bold"], key=f"style_bold_{_pk}",
                )
            with c2:
                ss["styles"]["font_family"] = st.selectbox(
                    "Font family",
                    ["Segoe UI", "Tahoma", "Arial", "Times New Roman", "Calibri"],
                    index=["Segoe UI", "Tahoma", "Arial", "Times New Roman", "Calibri"].index(
                        ss["styles"]["font_family"]
                    ),
                    key=f"style_ff_{_pk}",
                )
                ss["styles"]["outline_size"] = st.slider(
                    "Outline width", 0, 6, ss["styles"]["outline_size"],
                    key=f"style_ow_{_pk}",
                )
                ss["styles"]["shadow_size"] = st.slider(
                    "Shadow", 0, 5, ss["styles"]["shadow_size"],
                    key=f"style_sh_{_pk}",
                )
                ss["styles"]["box"] = st.toggle(
                    "Solid background box", ss["styles"]["box"], key=f"style_box_{_pk}",
                )
                ss["styles"]["position"] = st.segmented_control(
                    "Position", ["bottom", "middle", "top"],
                    default=ss["styles"]["position"],
                    key=f"style_pos_{_pk}",
                ) or ss["styles"]["position"]

    src = ss.get("preview_video_uri") or ss["media_url"]
    if src:
        st.html(
            player_html(
                src, ss["segments"], ss["lang"], ss["styles"],
                player_key=ss["media_id"] or "player",
            ),
            unsafe_allow_javascript=True,
        )

    # ---------------------------------------------------------------- Step 3: export
    with st.container(border=True, key="card_export"):
        section_header("3", "Export")
        # Subtitles are burned into the MP4; no separate SRT/VTT downloads.
        srt_content = srt_from_segments(ss["segments"], ss["lang"])

        _meta = ss.get("file_meta") or {}
        _local = local_render_mode()
        _choices = list(RESOLUTIONS.keys())
        if _LOW_CPU and not _local:
            _choices = [k for k in _choices if (RESOLUTIONS[k][1] or 0) <= 720]
        res_label = st.selectbox(
            "Output resolution", _choices,
            index=_choices.index("720p") if _LOW_CPU and not _local and "720p" in _choices else 0,
        )
        if _LOW_CPU and not _local:
            st.caption("Up to 720p on this host.")
        res_w, res_h = RESOLUTIONS[res_label]

        # A video picked in step 1 streams straight to the engine (never
        # through Streamlit); the MP4 burns into THAT upload. An audio pick
        # has no picture, so the video is asked for here (once, at render
        # time).
        _from_video = source_is_video()
        _vup = bool(ss.get("video_uploaded"))
        # Without the picture there is nothing to burn into, so the render
        # stays locked instead of failing in FFmpeg (it needs a video stream).
        _needs_video = not ss.get("video_uploaded")
        render_clicked = False
        if _local:
            # The picked video never left this browser: the MP4 is burned in
            # locally (frontend/local_render.js, WebCodecs) at full
            # resolution — the free host's 720p clamp does not apply.
            if st.button(
                "Render MP4 with captions", type="primary", width="stretch",
                icon=":material/movie:",
            ):
                _nonce = uuid.uuid4().hex
                ss["local_render_nonce"] = _nonce
                ss["local_render_name"] = f"quran_captions_{_nonce[:8]}.mp4"
                prune_renders([ss.get("render_file")])
                ss["render_file"] = None
                ss["render_url"] = None
                ss["render_name"] = None
                ss["render_job_id"] = None
            if ss.get("local_render_nonce"):
                st.html(
                    local_render_html(
                        ss["segments"], ss["lang"], ss["styles"],
                        res_w, res_h,
                        ss.get("local_render_name") or "quran_captions.mp4",
                    ),
                    unsafe_allow_javascript=True,
                )
            # Last resort when the browser cannot render: shown by JS once
            # the local render fails, so the picture streams to the engine
            # and the server burns it exactly as before.
            with st.container(key="lr_fallback_box"):
                if _from_video and not _vup:
                    _video_upload_watch()
                    _vfile = st.file_uploader(
                        "Pick video again",
                        type=["mp4", "webm", "mov", "avi", "mkv"],
                        label_visibility="collapsed",
                        key=f"video_uploader_lr_{ss['media_id']}",
                    )
                    if _vfile is not None:
                        _verr = ensure_render_video(_vfile)
                        if _verr:
                            st.error(_verr)
                        else:
                            st.rerun()
                render_clicked = st.button(
                    "Render on the server", width="stretch",
                    disabled=_needs_video, icon=":material/cloud_upload:",
                )
        else:
            if _from_video:
                if not _vup:
                    # Live progress of the direct-to-engine transfer; the host
                    # must not stream it a second time for the render.
                    _video_upload_watch()
                    _vfile = st.file_uploader(
                        "Pick video again",
                        type=["mp4", "webm", "mov", "avi", "mkv"],
                        label_visibility="collapsed",
                        key=f"video_uploader_fallback_{ss['media_id']}",
                    )
                    if _vfile is not None:
                        _verr = ensure_render_video(_vfile)
                        if _verr:
                            st.error(_verr)
                        else:
                            st.rerun()
            else:
                # The uploader is only rendered until the video is on the
                # engine: Streamlit keeps every uploaded file in memory
                # (BytesIO) for as long as its widget exists, and a 40MB+
                # video held for the rest of the session is part of what
                # OOM-killed the 512MB host.
                if not _vup:
                    _vfile = st.file_uploader(
                        "Video for the burned-in MP4",
                        type=["mp4", "webm", "mov", "avi", "mkv"],
                        label_visibility="collapsed",
                        # A new clip gets a fresh widget, so the previous
                        # clip's video can never be rendered under the new
                        # captions.
                        key=f"video_uploader_{ss['media_id']}",
                    )
                    if _vfile is not None:
                        _verr = ensure_render_video(_vfile)
                        if _verr:
                            st.error(_verr)
                        else:
                            # Drop the uploader (and with it the in-memory
                            # file) and swap the preview to the real picture.
                            st.rerun()
            render_clicked = st.button(
                "Render MP4 with captions", type="primary", width="stretch",
                disabled=_needs_video, icon=":material/movie:",
            )
        if render_clicked:
            if _needs_video:
                st.stop()
            # The burn-in uses the ORIGINAL video when one was supplied, else
            # the media the captions were made from.
            _render_media_id = ss.get("video_media_id") or ss["media_id"]
            # After a local-render fallback the picture streams in the
            # background: the engine's real byte count decides, not just the
            # session flag, so FFmpeg never opens a half-written file.
            if ss.get("video_media_id"):
                _vst = media_store.engine_media_status(API_URL, ss["video_media_id"], timeout=5)
                if _vst is not None and _vst["total"] and _vst["size"] < _vst["total"]:
                    st.info("The video is still uploading to the engine.")
                    st.stop()
            # Render reuses the server-side copy (uploaded once at Generate
            # time) — no second upload. If the engine restarted since, upload
            # once more first.
            if not ss.get("media_uploaded") and not ss.get("video_media_id"):
                payload = media_bytes()
                if payload is None:
                    st.error("Pick the file again.")
                    st.stop()
                try:
                    up = post_media(
                        ss["media_id"], ss["file_meta"]["name"], payload,
                        ss["file_meta"]["type"],
                    )
                    if up.status_code != 200:
                        st.error(f"Upload failed: {api_error(up)}")
                        st.stop()
                    ss["media_uploaded"] = True
                    drop_media_bytes()
                except requests.RequestException as e:
                    st.error(f"Could not upload for render: {e}")
                    st.stop()
            try:
                _render_body = ({"media_id": _render_media_id, "srt": srt_content,
                                  "width": res_w, "height": res_h} if res_w
                                else {"media_id": _render_media_id, "srt": srt_content})
                resp = requests.post(
                    f"{API_URL}/render",
                    data=style_payload(_render_body),
                    timeout=180,
                )
            except requests.RequestException as e:
                st.error(f"Could not start render: {e}")
            else:
                if resp.status_code == 404:
                    ss["media_uploaded"] = False
                    st.error("Press Render again to re-upload.")
                elif resp.status_code != 200:
                    st.error(f"Render failed to start: {api_error(resp)}")
                else:
                    # A previous render from this session is replaced, not kept.
                    prune_renders([ss.get("render_file")])
                    ss["render_file"] = None
                    ss["render_job_id"] = resp.json()["job_id"]
                    ss["render_started"] = time.time()
                    ss["render_url"] = None
                    ss["render_name"] = None

        if ss["render_job_id"]:
            try:
                status_resp = requests.get(f"{API_URL}/render/status/{ss['render_job_id']}", timeout=30)
            except requests.RequestException:
                status_resp = None

            if status_resp is not None and status_resp.status_code == 200:
                job = status_resp.json()
                prog = st.progress(0, text="Starting…")
                _elapsed = int(time.time() - ss.get("render_started", time.time()))
                prog.progress(min(100, int(job["progress"])),
                              text=f"{job['status'].title()} · {job['progress']:.0f}%"
                                   + (f" · {job['encoder']}" if job.get("encoder") else "")
                                   + (f" · {_elapsed // 60} min {_elapsed % 60:02d}s" if _elapsed >= 60 else ""))
                if job["status"] == "error":
                    st.error(f"Render failed: {job['error']}")
                    ss["render_job_id"] = None
                elif job["status"] == "done":
                    _job = ss["render_job_id"]
                    ss["render_name"] = f"quran_captions_{_job}.mp4"
                    url = publish_render(_job)
                    ss["render_job_id"] = None
                    if url:
                        ss["render_url"] = url
                        ss["render_file"] = _job
                    else:
                        st.error("Could not fetch the rendered video.")
                else:
                    # Polling re-executes this whole script, and on the free
                    # tier that rerun competes with FFmpeg for the same 0.1
                    # CPU — a 1.5s poll starved the encoder and a 70s clip
                    # took >12 min.
                    time.sleep(6)
                    st.rerun()

        # The finished render stays available: a download click reruns the
        # script, so the result must outlive the single poll that produced it.
        # It lives in the static dir (streamed from disk with range support),
        # never in this process's memory.
        if ss.get("render_url") and not ss["render_job_id"]:
            st.video(ss["render_url"])
            st.markdown(
                f'<a class="dl-btn" href="{ss["render_url"]}" '
                f'download="{ss.get("render_name") or "quran_captions.mp4"}">'
                '<span>Download MP4</span></a>',
                unsafe_allow_html=True,
            )

    # ---------------------------------------------------------------- Sync inspector
    _words = (ss.get("align_result") or {}).get("words") or []
    with st.expander("Sync inspector", icon=":material/graphic_eq:", key="exp_inspector"):
        st.caption("Wheel = zoom · drag = pan · click = seek")
        # Building the chart reads the whole audio, so it only runs on demand.
        if st.button("Build the sync chart", key="sync_build", icon=":material/analytics:"):
            ss["sync_live"] = True

    # The chart itself lives OUTSIDE the expander: clicking Build reruns the
    # app, and Streamlit re-renders an expander collapsed (its `expanded` flag
    # only applies when the element first mounts), so a chart inside would be
    # hidden the moment it finished building.
    if ss.get("sync_live"):
        _pay = sync_payload(ss["segments"], _words)
        if _pay:
            st.html(
                sync_inspector_html(_pay, ss["segments"]),
                unsafe_allow_javascript=True,
            )

    # ---------------------------------------------------------------- Timing editor
    def on_segment_edit():
        edits = st.session_state.get("seg_editor", {})
        edited = edits.get("edited_rows", {})
        if not edited:
            return
        segs = ss["segments"]
        for row_idx, changes in edited.items():
            seg = segs[int(row_idx)]
            for k, v in changes.items():
                if k in ("start", "end"):
                    seg[k] = max(0.0, float(v))
                else:
                    seg[k] = str(v)
        # keep chronological + non-overlapping after manual edits
        segs.sort(key=lambda s: s["start"])
        for a, b in zip(segs, segs[1:]):
            if b["start"] < a["end"]:
                b["start"] = a["end"]
        # no st.rerun() here: Streamlit reruns automatically after on_change
        # (an explicit rerun causes a double-rerun that can drop edits).

    with st.expander("Edit timings & text", icon=":material/table_chart:", key="exp_timing"):
        ayahs = sorted({s["ayah"] for s in ss["segments"]})
        jump = st.selectbox(
            "Jump to ayah",
            options=["All"] + [str(a) for a in ayahs],
            help="Filter the table to one ayah. Switch back to All to edit.",
        )
        import pandas as pd

        full_df = pd.DataFrame(ss["segments"])[["ayah", "start", "end", "text_ar", "text_en"]]
        if jump == "All":
            df, editable = full_df, True
        else:
            df = full_df[full_df["ayah"] == int(jump)]
            editable = False
        st.data_editor(
            df,
            key="seg_editor",
            num_rows="fixed",
            hide_index=True,
            width="stretch",
            disabled=not editable,
            on_change=on_segment_edit if editable else None,
            column_config={
                "ayah": st.column_config.NumberColumn("Ayah", min_value=1, step=1, width="small"),
                "start": st.column_config.NumberColumn("Start (s)", min_value=0.0, format="%.2f", width="small"),
                "end": st.column_config.NumberColumn("End (s)", min_value=0.0, format="%.2f", width="small"),
                "text_ar": st.column_config.TextColumn("Arabic text", width="medium"),
                "text_en": st.column_config.TextColumn("English text", width="medium"),
            },
        )

    # ---------------------------------------------------------------- Start over
    with st.container(horizontal=True, horizontal_alignment="center"):
        if st.button(
            "Start over",
            icon=":material/restart_alt:",
            type="tertiary",
            key="start_over",
        ):
            prune_static([ss.get("media_id"), ss.get("video_media_id")])
            prune_renders([ss.get("render_file")])
            ss.clear()
            st.rerun()
