"""FFmpeg thread budget for a throttled container.

FFmpeg sizes its decoder and filter thread pools from the HOST core count,
not from the container's cgroup CPU quota. On the free Render host the app
is allowed ~0.1 CPU but the machine exposes many cores, so a plain
`ffmpeg -i clip.mp4` decodes with dozens of frame-thread buffers at the FULL
source resolution. Measured locally on a 4K clip (render to 720p + ASS):

  * default threads (4 visible cores): 204 MB RSS, 14 threads
  * -threads 8:                        283 MB RSS, 31 threads
  * -threads 16:                       471 MB RSS
  * -threads 32:                       855 MB RSS, 40 threads

1080p goes from 91 MB (4 cores) to 258 MB at 32 threads, and a single
4K preview frame peaks at 191 MB. Streamlit + the caption engine already
sit at ~250 MB of the 512MiB limit, so the decoder's thread fan-out alone
decided whether a server-side render was OOM-killed — even for a small
file, because frame buffers scale with resolution x threads, not bytes.

`input_thread_caps()` returns the options that belong BEFORE `-i`
(decoder threads + filter graph threads): 1 thread on a fractional-core
container (the quota can't run more in parallel anyway), otherwise at most
4. The output encoder keeps its own `-threads` in renderer._encoder_args.
"""
from __future__ import annotations

import os


def cpu_quota() -> float:
    """CPU cores this process may use, from the container's cgroup quota.

    The free deploy host reports many host cores but allows 0.1 CPU, so
    os.cpu_count() is useless there — the quota decides the thread budget."""
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as f:  # cgroup v2
            quota, period = f.read().split()[:2]
        if quota != "max":
            return float(quota) / float(period)
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", encoding="utf-8") as f:
            quota = int(f.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", encoding="utf-8") as f:
            period = int(f.read().strip())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return float(os.cpu_count() or 1)


def thread_budget(quota: float | None = None) -> int:
    """Decode/filter threads a host may use: 1 on a fractional-core
    container, otherwise at most min(4, quota)."""
    q = cpu_quota() if quota is None else float(quota)
    if q < 1.0:
        return 1
    return max(1, min(4, int(q)))


def input_thread_caps(quota: float | None = None) -> list[str]:
    """FFmpeg options for BEFORE `-i`: input decoder + filter graph threads."""
    n = str(thread_budget(quota))
    return ["-threads", n, "-filter_threads", n, "-filter_complex_threads", n]
