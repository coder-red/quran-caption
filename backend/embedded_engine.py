"""In-process /engine routes for the dashboard-pinned start command.

The free Render service runs `streamlit run frontend/app.py` with a command
the workspace owner cannot change through the API, and only Streamlit's own
port is reachable from the browser — so every uploaded byte used to cross
Streamlit's file uploader (whole body in RAM) and OOM-kill the 512MB host.

`sitecustomize.py` mounts these routes INSIDE Streamlit's starlette app
(additive only; everything else is untouched). They forward the same paths
as the standalone proxy (deploy/render/proxy.py) to the caption engine on
127.0.0.1:8000, which does the disk writes:

  GET  /engine/media/ping            -> engine reachability probe
  POST /engine/media/<id>/upload    -> raw slice (query: offset, total, ext)
  GET  /engine/media/<id>/status    -> size/complete for the render unlock

Everything else (pages, /app/static, /_stcore/*, the websocket) stays with
Streamlit. If this module or Streamlit's internals change, the mount fails
silently and the browser's JSON preflight falls back to the legacy path —
the app keeps working exactly as before, just slower.
"""
import asyncio
import os
import queue
import re

import requests
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

ENGINE_URL = os.environ.get("QCAP_ENGINE_URL", "http://127.0.0.1:8000")
_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Bounded hand-off between the incoming request stream and the engine POST:
# 8 x 64KB in flight at most, so proxying a 16MB slice never buffers 16MB in
# the Streamlit process (which shares the 512MB free host with the engine).
_STREAM_CHUNK = 1 << 16
_QUEUE_DEPTH = 8


class _UpstreamClosed(Exception):
    """The engine POST finished/failed while the browser was still sending."""


async def _ping(request: Request) -> Response:
    try:
        # Sync requests calls run in a threadpool: a blocking call (up to a
        # 3 s ping timeout, or a whole 16MB slice POST) otherwise freezes
        # this process's event loop — every other upload/read stalls behind
        # it and concurrent slices crawl (measured live 2026-12-09: 144 s
        # for one 2.5MB slice through the blocking proxy).
        r = await run_in_threadpool(requests.get, f"{ENGINE_URL}/media/ping", timeout=3)
        return Response(content=r.content, status_code=r.status_code,
                        media_type=r.headers.get("content-type", "application/json"))
    except Exception:
        return JSONResponse({"ok": False}, status_code=502)


async def _upload(request: Request) -> Response:
    media_id = request.path_params.get("media_id", "")
    if not _ID.fullmatch(media_id):
        return JSONResponse({"detail": "bad media id"}, status_code=400)
    offset = request.query_params.get("offset", "0")
    total = request.query_params.get("total", "0")
    ext = request.query_params.get("ext", ".mp4")
    url = (f"{ENGINE_URL}/media/{media_id}/upload"
           f"?offset={int(offset)}&total={int(total)}&ext={ext}")
    q: "queue.Queue" = queue.Queue(maxsize=_QUEUE_DEPTH)
    sentinel = object()

    def body_iter():
        while True:
            item = q.get()
            if item is sentinel:
                return
            yield item

    def _post():
        # Generator body -> requests streams the slice with chunked encoding;
        # the engine writes each chunk to disk as it arrives (request.stream),
        # so neither process ever holds the whole slice in memory.
        return requests.post(
            url,
            data=body_iter(),
            headers={"Content-Type": "application/octet-stream"},
            timeout=(10, 600),
        )

    task = asyncio.ensure_future(run_in_threadpool(_post))

    async def put(item):
        while True:
            try:
                q.put_nowait(item)
                return
            except queue.Full:
                if task.done():
                    raise _UpstreamClosed()
                await asyncio.sleep(0.01)

    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            for i in range(0, len(chunk), _STREAM_CHUNK):
                await put(chunk[i:i + _STREAM_CHUNK])
    except _UpstreamClosed:
        pass
    except Exception:
        # Browser aborted mid-slice; let the worker finish so no thread or
        # connection hangs on the half-read body.
        pass
    finally:
        try:
            q.put_nowait(sentinel)
        except queue.Full:
            # Queue is full while the engine is still draining; deliver the
            # sentinel asynchronously as soon as a slot frees (the event loop
            # is free while `await task` waits on the worker thread).
            if not task.done():
                async def _finish():
                    try:
                        await put(sentinel)
                    except Exception:
                        pass
                asyncio.ensure_future(_finish())
    try:
        r = await task
    except Exception as e:
        return JSONResponse({"detail": f"caption engine unreachable: {e}"},
                            status_code=502)
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type", "application/json"))


async def _status(request: Request) -> Response:
    media_id = request.path_params.get("media_id", "")
    if not _ID.fullmatch(media_id):
        return JSONResponse({"detail": "bad media id"}, status_code=400)
    try:
        r = await run_in_threadpool(
            requests.get, f"{ENGINE_URL}/media/{media_id}/status", timeout=5)
    except Exception as e:
        return JSONResponse({"detail": f"caption engine unreachable: {e}"},
                            status_code=502)
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type", "application/json"))


def extra_routes():
    return [
        Route("/engine/media/ping", _ping, methods=["GET"]),
        Route("/engine/media/{media_id}/upload", _upload, methods=["POST"]),
        Route("/engine/media/{media_id}/status", _status, methods=["GET"]),
    ]
