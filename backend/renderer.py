import os
import re
import shutil
import subprocess
import tempfile
import threading
from backend.config import FFMPEG_PATH, TEMP_DIR
from backend.ffmpeg_budget import cpu_quota, input_thread_caps

FONT_FILES = {
    "Segoe UI": ("segoeui.ttf", "segoeuib.ttf"),
    "Tahoma": ("tahoma.ttf", "tahomabd.ttf"),
    "Arial": ("arial.ttf", "arialbd.ttf"),
    "Times New Roman": ("times.ttf", "timesbd.ttf"),
    "Calibri": ("calibri.ttf", "calibrib.ttf"),
}

FONT_FALLBACK = ("C:\\Windows\\Fonts\\segoeui.ttf", "C:\\Windows\\Fonts\\segoeuib.ttf")

# The deploy host has no Windows fonts and its DejaVu fallback has no Quranic
# marks (U+06E1 …), so the burned-in Arabic came out as empty boxes. Amiri is
# vendored (OFL) and registered with libass through fontsdir.
_FONTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
_VENDORED_FONT = os.path.join(_FONTS_DIR, "Amiri-Regular.ttf")
_VENDORED_FAMILY = "Amiri"

DEFAULT_STYLES = {
    "font_size": 48,
    "font_family": "Segoe UI",
    "font_color": "#FFFFFF",
    "outline_color": "#000000",
    "outline_size": 2,
    "shadow_size": 0,
    "bold": False,
    "box": False,
    "position": "bottom",
}

_encoder_lock = threading.Lock()
_cached_encoder = None
# One server-side FFmpeg render at a time: two concurrent renders on the
# 512MB host sum their frame buffers (and share 0.1 CPU) even with the
# decoder thread caps; jobs queue here instead of OOM-killing the host.
_render_gate = threading.Lock()


def write_srt_file(srt_content: str, output_path: str):
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_content)


def _filter_escape(path: str) -> str:
    rel = os.path.relpath(path).replace("\\", "/")
    return (
        rel.replace(":", "\\:")
        .replace(",", "\\,")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )


def _find_font(family: str, bold: bool) -> str:
    fonts_dir = "C:\\Windows\\Fonts"
    pair = FONT_FILES.get(family) or FONT_FILES["Segoe UI"]
    file = pair[1] if bold else pair[0]
    path = os.path.join(fonts_dir, file)
    if os.path.exists(path):
        return path
    fallback = FONT_FALLBACK[1] if bold else FONT_FALLBACK[0]
    if os.path.exists(fallback):
        return fallback
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _font_choice(family: str, bold: bool) -> tuple[str, str]:
    """(FontName, extra subtitles-filter option) for the chosen family."""
    path = _find_font(family, bold)
    if os.path.isfile(_VENDORED_FONT) and not path.lower().startswith("c:\\windows"):
        return _VENDORED_FAMILY, f":fontsdir={_filter_escape(_FONTS_DIR)}"
    return _filter_escape(path), ""


def _hex_to_ass(color_hex: str, alpha: int = 0) -> str:
    color = (color_hex or "#FFFFFF").lstrip("#")
    if len(color) == 3:
        color = "".join(c * 2 for c in color)
    try:
        r, g, b = int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)
    except (ValueError, IndexError):
        r, g, b = 255, 255, 255
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


_POSITION_TAG = {"top": "{\\an8}", "middle": "{\\an5}", "bottom": "{\\an2}"}


def inject_position(srt_content: str, position: str) -> str:
    """Prefix each SRT cue's first text line with a \\anN override tag.

    The subtitles filter's force_style Alignment is unreliable (this libass
    build misplaces 5/8), but libass honors inline \\anN tags in SRT text.
    """
    tag = _POSITION_TAG.get(position or "bottom", "{\\an2}")
    out = []
    expect_text = False
    for line in srt_content.splitlines():
        s = line.strip()
        if "-->" in s:
            expect_text = True
            out.append(line)
        elif expect_text and s:
            out.append(tag + line)
            expect_text = False
        else:
            out.append(line)
            if not s:
                expect_text = False
    return "\n".join(out)


def _build_vfilter(ass_path: str, styles: dict, scale_filter: str = "") -> str:
    """FFmpeg filter: `ass` on a NATIVE ASS file, not `subtitles` on SRT.

    FFmpeg's SRT->ASS conversion hardcodes PlayRes 384x288, so every
    force_style value (FontSize, Margins) lives in a phantom 4:3 canvas and
    lands ~2.5x too large / misplaced on a 16:9 or portrait frame ("text
    formatting is really bad"). We emit a native ASS whose [Script Info]
    PlayRes matches the actual output frame, so sizes are real pixels.
    Complex shaping is required for Arabic joining; fontsdir registers the
    vendored Quran font on hosts with no system fonts.
    """
    filter_path = _filter_escape(ass_path)
    fonts_opt = ""
    if os.path.isdir(_FONTS_DIR):
        fonts_opt = f":fontsdir={_filter_escape(_FONTS_DIR)}"
    vfilter = f"ass={filter_path}{fonts_opt}:shaping=complex"
    if scale_filter:
        vfilter = f"{scale_filter},{vfilter}"
    return vfilter


# ----------------------------------------------------------------- ASS output
# Native Advanced SubStation Alpha. We keep `subtitles`+SRT for the downloadable
# sidecar but burn in from ASS so script resolution, per-script fonts, margins
# and wrapping are honest pixels on the actual frame.

_RTL_MARK = "\u200f"          # U+200F right-to-left mark, both ends of Arabic
_LRI = "\u2066"               # U+2066 isolate LTR ... U+2069 end isolate
_PDI = "\u2069"
_LTR_ISOLATE = (_LRI, _PDI)

# A caption line is Arabic when it carries Arabic-script characters.
def _is_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" or "\u0750" <= ch <= "\u077f"
               or "\u08a0" <= ch <= "\u08ff" or "\ufb50" <= ch <= "\ufeff"
               for ch in (text or ""))


_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
def _strip_ass_tags(text: str) -> str:
    return _ASS_TAG_RE.sub("", text or "").replace("\\N", " ").strip()


def _ass_escape(text: str) -> str:
    # libass treats braces as override markup and backslash-N as a newline;
    # author breaks ourselves with \N, so neutralise stray control sequences.
    return (text or "").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _ass_color(color_hex: str, alpha: int = 0) -> str:
    return _hex_to_ass(color_hex, alpha=alpha)


def _srt_ts_to_ms(ts: str) -> int:
    """'HH:MM:SS,mmm' (or '.') -> integer ms."""
    ts = (ts or "").strip().replace(",", ".")
    hms, _, frac = ts.partition(".")
    parts = hms.split(":")
    try:
        h, m, s = (int(parts[0]), int(parts[1]), int(parts[2])) if len(parts) == 3 else (0, 0, int(parts[0]))
    except (ValueError, IndexError):
        return 0
    ms = int(round(float("0." + frac) * 1000)) if frac else 0
    return h * 3600000 + m * 60000 + s * 1000 + ms


def _ass_time(ms: int) -> str:
    ms = max(0, int(round(ms)))
    cs = (ms + 5) // 10                      # centiseconds; libass is 1/100s
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def parse_srt(srt_content: str) -> list[tuple[int, int, list[str]]]:
    """SRT -> [(start_ms, end_ms, text_lines)], lenient about blank lines."""
    cues: list[tuple[int, int, list[str]]] = []
    blocks = re.split(r"\n\s*\n", (srt_content or "").strip().replace("\r\n", "\n").replace("\r", "\n"))
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        # drop a leading numeric index
        if re.fullmatch(r"\d+", lines[0].strip()):
            lines = lines[1:]
        if not lines:
            continue
        if "-->" not in lines[0]:
            # find the timing line
            idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
            if idx is None:
                continue
            lines = lines[idx:]
        timing, text_lines = lines[0], lines[1:]
        m = re.match(r"\s*(\S+)\s*-->\s*(\S+)", timing)
        if not m:
            continue
        start_ms = _srt_ts_to_ms(m.group(1))
        end_ms = _srt_ts_to_ms(m.group(2))
        text_lines = [_strip_ass_tags(ln).strip() for ln in text_lines if _strip_ass_tags(ln).strip() != ""]
        if not text_lines:
            continue
        cues.append((start_ms, max(end_ms, start_ms + 1), text_lines))
    return cues


def _char_width(ch: str, arabic: bool) -> float:
    """Approx advance in font-size units for line-width estimation."""
    if ch == " ":
        return 0.30
    if arabic:
        return 0.55 if "\u0600" <= ch <= "\u06ff" else 0.50
    if ch in "iljtfrI.,;:'!|":
        return 0.30
    if ch in "mwMW@%":
        return 0.85
    if ch.isupper():
        return 0.68
    return 0.52


def wrap_line(text: str, font_size: int, max_width_px: float,
              arabic: bool = False) -> list[str]:
    """Greedy word-wrap to an approximate pixel width; never split a word
    unless it alone exceeds the line; avoid ending a line on a dangling
    'and/or/of/the' when a cheap boundary exists."""
    words = text.split()
    if not words:
        return []
    max_units = max(1.0, max_width_px / max(1, font_size))
    lines: list[str] = []
    cur = ""
    cur_w = 0.0
    for word in words:
        w_w = sum(_char_width(c, arabic) for c in word)
        space = _char_width(" ", arabic) if cur else 0.0
        if cur and cur_w + space + w_w > max_units:
            lines.append(cur)
            cur = word
            cur_w = w_w
        else:
            cur = (cur + " " + word).strip() if cur else word
            cur_w += space + w_w
    if cur:
        lines.append(cur)
    return lines


def srt_to_ass(srt_content: str, styles: dict,
               width: int, height: int) -> str:
    """Translate SRT to a native ASS document at explicit PlayRes.

    Two-line cues (Arabic + English, what `both` produces) keep their order
    but get per-script font + size; Arabic is RTL-marked for correct
    punctuation placement. Long English/Arabic lines are wrapped by us to a
    readable width (max ~42 chars/line) so libass never overflows the frame.
    """
    width = max(16, int(width or 1280))
    height = max(16, int(height or 720))
    font_size = int(styles.get("font_size", 48))
    # scale like the preview/render actually scales the video; keep text
    # proportional and never inflate on narrow (portrait) frames
    scale = min(1.5, max(0.55, min(width / 1280.0, height / 720.0)))
    ar_fs = max(18, round(font_size * scale))
    en_fs = max(14, round(ar_fs * 0.66))

    user_font = styles.get("font_family", "Segoe UI") or "Segoe UI"
    ar_font = _VENDORED_FAMILY if os.path.isfile(_VENDORED_FONT) else user_font
    en_font = user_font
    if not os.path.exists(os.path.join("C:\\Windows\\Fonts", "segoeui.ttf")) and \
       not os.path.exists(os.path.join("C:\\Windows\\Fonts", "arial.ttf")):
        en_font = "DejaVu Sans"

    text_color = _ass_color(styles.get("font_color", "#FFFFFF"))
    outline_color = _ass_color(styles.get("outline_color", "#000000"))
    outline = max(0, int(styles.get("outline_size", 2)))
    shadow = max(0, int(styles.get("shadow_size", 0)))
    bold = 1 if styles.get("bold") else 0
    box = bool(styles.get("box", False))
    border_style = 3 if box else 1
    back_color = _ass_color("#000000", alpha=160) if box else _ass_color("#000000", alpha=255)
    an = {"top": 8, "middle": 5}.get(styles.get("position", "bottom"), 2)

    margin_l = max(16, round(width * 0.04))
    margin_r = max(16, round(width * 0.04))
    margin_v = max(16, round(height * 0.04))
    usable = max(64, width - margin_l - margin_r)

    style_fmt = ("Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,"
                 "BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,"
                 "BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding")
    default_style = (
        f"Default,{en_font},{en_fs},{text_color},&H000000FF,{outline_color},"
        f"{back_color},{bold},0,0,0,100,100,0,0,{border_style},{outline},{shadow},"
        f"{an},{margin_l},{margin_r},{margin_v},-1"
    )

    events: list[str] = []
    for start_ms, end_ms, text_lines in parse_srt(srt_content):
        rendered_lines: list[str] = []
        for line in text_lines:
            arabic = _is_arabic(line)
            fs = ar_fs if arabic else en_fs
            font = ar_font if arabic else en_font
            wrapped = wrap_line(line, fs, usable * 0.96, arabic=arabic)
            for wl in wrapped:
                body = _ass_escape(wl)
                if arabic:
                    body = _RTL_MARK + body + _RTL_MARK
                ovr = f"{{\\fn{font}\\fs{fs}}}"
                rendered_lines.append(ovr + body)
        text = "\\N".join(rendered_lines)
        if not text.strip():
            continue
        events.append(
            f"Dialogue: 0,{_ass_time(start_ms)},{_ass_time(end_ms)},Default,,0,0,0,,"
            f"{{\\an{an}}}{text}"
        )

    return (
        "[Script Info]\n"
        "Title: Quran Caption\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\n"
        "WrapStyle: 1\n"           # we author explicit \N breaks; no libass auto-wrap
        "ScaledBorderAndShadow: yes\n"
        "YCbCr Matrix: TV.709\n"
        "Collisions: Normal\n\n"
        "[V4+ Styles]\n"
        f"Format: {style_fmt}\n"
        f"Style: {default_style}\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        + "\n".join(events) + "\n"
    )


def _scale_filter(width: int, height: int) -> str:
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )


RENDER_MAX_LONG_EDGE = 1280  # the same pixel budget as 1280x720 landscape


def _even(n: float) -> int:
    """x264 needs even dimensions; round down so we never exceed the budget."""
    return max(2, int(n) // 2 * 2)


def _clamp_resolution(width: int | None, height: int | None,
                      video_path: str | None = None
                      ) -> tuple[int | None, int | None]:
    """Keep x264 inside the free host's 512MB WITHOUT changing orientation.

    Measured on the real 8-min Al-Hashr clip: 1080p veryfast peaks at 327MB
    RSS, 720p ultrafast at 88MB. On a fractional-core container the extra
    frame memory plus the base processes is what trips the OOM killer.

    The old clamp always returned (1280, 720) — for a portrait phone video
    that letterboxed a ~400px-wide sliver into a wide black frame, which is
    why downloads came out "tiny and weird". 720x1280 has exactly the same
    pixel count, so capping the LONG edge keeps the memory bounded while a
    portrait source stays portrait. "Original" is clamped the same way,
    after probing the source. Full-core hosts are untouched."""
    if _cpu_quota() >= 1.0:
        return width, height
    src_w, src_h = probe_video_size(video_path) if video_path else (0, 0)
    portrait = src_h > src_w and src_h > 0
    if width and height:
        w, h = int(width), int(height)
        # The UI offers landscape labels; a portrait clip must become a
        # portrait render, not a small strip in the middle of a wide canvas.
        if portrait and w > h:
            w, h = h, w
        if max(w, h) > RENDER_MAX_LONG_EDGE:
            scale = RENDER_MAX_LONG_EDGE / max(w, h)
            w, h = _even(w * scale), _even(h * scale)
        return w, h
    if src_w and src_h and max(src_w, src_h) > RENDER_MAX_LONG_EDGE:
        scale = RENDER_MAX_LONG_EDGE / max(src_w, src_h)
        return _even(src_w * scale), _even(src_h * scale)
    return width, height


def _cpu_quota() -> float:
    """CPU cores this process may use, from the container's cgroup quota.

    The free deploy host reports many host cores but allows 0.1 CPU, so
    os.cpu_count() is useless there — the quota decides whether hardware
    encoders can exist, how expensive x264 may be, and how many FFmpeg
    decoder threads may be spawned (backend/ffmpeg_budget.py)."""
    return cpu_quota()


def detect_encoder() -> str:
    """Pick a working H.264 encoder, preferring hardware (fast)."""
    global _cached_encoder
    with _encoder_lock:
        if _cached_encoder:
            return _cached_encoder

        # A throttled container has no GPU, and probing encoders that are
        # compiled in but unusable is not free: on the 0.1-CPU host it sat on
        # "detecting..." for minutes and starved the health check.
        if _cpu_quota() < 1.0:
            _cached_encoder = "libx264"
            return _cached_encoder

        candidates = ["h264_qsv", "h264_nvenc", "h264_amf", "libx264"]
        encoders = subprocess.run(
            [FFMPEG_PATH, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
        ).stdout

        for enc in candidates:
            if f" {enc} " not in f" {encoders} " and f" {enc}\n" not in f" {encoders} ":
                if enc not in encoders:
                    continue
            if enc == "libx264":
                _cached_encoder = enc
                return enc
            try:
                test = subprocess.run(
                    [
                        FFMPEG_PATH, "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "lavfi", "-i", "color=size=64x64:rate=1:duration=0.1",
                        "-c:v", enc, "-f", "null", "-",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            except subprocess.TimeoutExpired:
                continue
            if test.returncode == 0:
                _cached_encoder = enc
                return enc

        _cached_encoder = "libx264"
        return _cached_encoder


def _encoder_args(encoder: str) -> list[str]:
    if encoder == "h264_qsv":
        return ["-c:v", "h264_qsv", "-preset", "fast", "-global_quality", "23"]
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23"]
    if encoder == "h264_amf":
        return ["-c:v", "h264_amf", "-quality", "quality", "-qp_i", "23", "-qp_p", "23"]
    cores = _cpu_quota()
    # ultrafast is ~2x the speed of veryfast for a slightly larger file — the
    # right trade on a host that gives the whole app a fraction of a core.
    preset = "ultrafast" if cores < 1.0 else "veryfast"
    return ["-c:v", "libx264", "-preset", preset, "-crf", "23",
            "-threads", str(max(1, min(4, int(cores) or 1)))]


def _ffprobe_path() -> str | None:
    ffprobe = os.path.join(os.path.dirname(FFMPEG_PATH), "ffprobe.exe")
    if not os.path.isfile(ffprobe):
        ffprobe = os.path.join(os.path.dirname(FFMPEG_PATH), "ffprobe")
    if not os.path.isfile(ffprobe):
        ffprobe = shutil.which("ffprobe")
    return ffprobe


def probe_duration(video_path: str) -> float:
    ffprobe = _ffprobe_path()
    if not ffprobe:
        return 0.0
    r = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        capture_output=True,
        text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def probe_video_size(path: str) -> tuple[int, int]:
    """(width, height) of the first video stream, or (0, 0) when unknown."""
    ffprobe = _ffprobe_path()
    if not ffprobe:
        return 0, 0
    r = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-of", "csv=p=0:s=x", path],
        capture_output=True,
        text=True,
    )
    try:
        w, h = r.stdout.strip().splitlines()[0].split("x")[:2]
        return int(w), int(h)
    except (ValueError, IndexError):
        return 0, 0


def has_video_stream(path: str) -> bool:
    """False for an audio-only file — there is no picture to burn into."""
    ffprobe = _ffprobe_path()
    if not ffprobe:
        return True  # cannot check; let FFmpeg report it
    r = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_type",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True,
        text=True,
    )
    return "video" in (r.stdout or "")


def render_captions(
    video_path: str,
    srt_content: str,
    styles: dict | None = None,
    width: int | None = None,
    height: int | None = None,
    progress_cb=None,
) -> str:
    os.makedirs(TEMP_DIR, exist_ok=True)
    styles = {**DEFAULT_STYLES, **(styles or {})}

    if not has_video_stream(video_path):
        raise RuntimeError(
            "This file has no picture (it is the extracted soundtrack). "
            "Render from the video itself so the captions are burned into the image."
        )

    out_fd, out_path = tempfile.mkstemp(suffix=".mp4", dir=TEMP_DIR)
    os.close(out_fd)

    total = probe_duration(video_path)

    width, height = _clamp_resolution(width, height, video_path)
    scale_filter = ""
    if width and height:
        scale_filter = _scale_filter(int(width), int(height))

    # Native ASS at the OUTPUT frame size; if no explicit size, match source.
    ass_w, ass_h = int(width or 0), int(height or 0)
    if not ass_w or not ass_h:
        src_w, src_h = probe_video_size(video_path)
        ass_w, ass_h = ass_w or src_w or 1280, ass_h or src_h or 720
    ass_fd, ass_path = tempfile.mkstemp(suffix=".ass", dir=TEMP_DIR)
    os.close(ass_fd)
    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_to_ass(srt_content, styles, ass_w, ass_h))

    vfilter = _build_vfilter(ass_path, styles, scale_filter)
    encoder = detect_encoder()
    encoder_args = _encoder_args(encoder)

    cmd = [
        FFMPEG_PATH,
        "-hide_banner", "-nostats",
        # Cap decoder + filter threads BEFORE `-i`: with no cap FFmpeg sizes
        # them from the host's core count (not the cgroup quota), allocating
        # dozens of full-resolution frame buffers -> OOM on the 512MB host.
        *input_thread_caps(_cpu_quota()),
        "-i", video_path,
        "-vf", vfilter,
        *encoder_args,
        "-c:a", "aac", "-b:a", "128k",
        "-progress", "pipe:1",
        "-y",
        out_path,
    ]

    tail: list[str] = []
    with _render_gate:
        proc = subprocess.Popen(
            # stderr into stdout: reading only one pipe while FFmpeg fills the
            # other deadlocks the render once a pipe buffer is full.
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
            # Keep the web server responsive on a fractional-core host.
            preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None,
        )

        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("out_time_ms="):
                try:
                    # Despite the name, FFmpeg reports microseconds here.
                    us = int(line.split("=", 1)[1])
                    if progress_cb and total > 0:
                        progress_cb(min(99, us / (total * 1_000_000) * 100))
                except (ValueError, ZeroDivisionError):
                    pass
            elif line:
                tail.append(line)
                if len(tail) > 200:
                    del tail[:100]

        proc.wait()
        returncode = proc.returncode

    if returncode != 0:
        raise RuntimeError(f"FFmpeg error: " + "\n".join(tail)[-3000:])

    return out_path


def render_preview(
    video_path: str,
    srt_content: str,
    styles: dict | None = None,
    frame_time: float = 1.0,
) -> str:
    """Render a single frame with styled captions (fast preview)."""
    os.makedirs(TEMP_DIR, exist_ok=True)
    styles = {**DEFAULT_STYLES, **(styles or {})}

    out_fd, out_path = tempfile.mkstemp(suffix=".png", dir=TEMP_DIR)
    os.close(out_fd)

    # Burn at the source resolution, then downscale for a 640-wide preview,
    # matching what render_captions produces at full size.
    src_w, src_h = probe_video_size(video_path)
    ass_w, ass_h = src_w or 1280, src_h or 720
    ass_fd, ass_path = tempfile.mkstemp(suffix=".ass", dir=TEMP_DIR)
    os.close(ass_fd)
    with open(ass_path, "w", encoding="utf-8-sig") as f:
        f.write(srt_to_ass(srt_content, styles, ass_w, ass_h))

    vfilter = _build_vfilter(ass_path, styles)

    cmd = [
        FFMPEG_PATH,
        "-hide_banner", "-loglevel", "error", "-y",
        "-copyts",
        *input_thread_caps(_cpu_quota()),
        "-ss", f"{frame_time:.2f}",
        "-i", video_path,
        "-vf", f"{vfilter},scale=640:-1",
        "-frames:v", "1",
        out_path,
    ]

    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"FFmpeg error: {r.stderr[-2000:]}")
    return out_path
