/* Direct-to-engine upload.
 *
 * Browsers used to hand the whole clip to Streamlit's own file uploader,
 * which reads the entire body into RAM on the caption host and OOM-killed the
 * free 512MB instance mid-upload — "the upload takes forever and crashes".
 *
 * Now the picked file goes straight to the caption engine over the same
 * origin (/engine/media/..., a small reverse proxy forwards only those
 * routes), sliced into 16MB pieces addressed by absolute offset. Streamlit
 * only ever receives a tiny .qcap carrier (JSON) describing the file, so
 * neither process ever holds the clip in memory and the upload is limited
 * only by the user's connection.
 *
 * A small Opus soundtrack (opus_proxy.js) is extracted and uploaded FIRST
 * (one network stream at a time — overlapping streams measured far slower
 * through the embedded proxy), so captions can start before the picture
 * lands; the raw picture upload follows in the background. If extraction
 * fails, the engine aligns on the raw upload instead.
 *
 * Fallback: if the /engine route answers 404/fails (plain local dev without
 * the proxy), the picked file goes through Streamlit's uploader exactly as
 * before, so the app keeps working everywhere.
 */
(function () {
  'use strict';
  if (window.__qcapAutoBound) { return; }
  window.__qcapAutoBound = true;

  // Soundtrack extraction is only worth it above this size; below it the
  // decode would cost more than the upload saves.
  var MIN_PROXY_BYTES = 4 * 1024 * 1024;
  // Decoding holds the whole clip as PCM; 40 minutes stereo at 16 kHz is
  // ~300 MB, past which mobile browsers start to die.
  var MAX_PROXY_SECONDS = 2400;
  var CHUNK_BYTES = 16 * 1024 * 1024;
  // A free host can restart the engine child mid-transfer (OOM / deploy). The
  // embedded proxy then answers 502/503 while it comes back, and the engine's
  // partial file is gone — the uploader must retry the slice long enough for
  // the restart, get a 409 on the next slice, and start over from offset 0.
  // Four fast attempts (the old behaviour) gave up and left the user staring
  // at "The upload stopped — please pick the file again" on the live site.
  var BOOT_RETRIES = 20;
  var BOOT_STATUSES = { 502: true, 503: true, 504: true };
  // Server-side cap is authoritative (Python enforces it too, and the engine
  // answers 413); the app tells us its configured cap via this global.
  var DEFAULT_MAX_BYTES = 512 * 1024 * 1024;

  function fmtSize(n) {
    if (n >= 1048576) { return (n / 1048576).toFixed(1) + ' MB'; }
    return Math.max(1, Math.round(n / 1024)) + ' KB';
  }

  function maxBytes() {
    var v = Number(window.__qcapMaxBytes);
    return (v > 0 ? v : DEFAULT_MAX_BYTES);
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  function uploaderInput() {
    var host = document.querySelector('[class*="st-key-file_uploader"]');
    if (!host || !host.querySelector) { return null; }
    return host.querySelector('input[type=file]');
  }

  function note(msg, bad) {
    var el = document.getElementById('qcap-proxy-note');
    if (!el) {
      el = document.createElement('div');
      el.id = 'qcap-proxy-note';
      el.style.cssText = 'font-size:0.82rem;margin:-0.3rem 0 0.6rem;color:#34d399;';
      var host = document.querySelector('[data-testid="stFileUploader"]');
      if (host && host.parentNode) {
        host.parentNode.insertBefore(el, host.nextSibling);
      } else {
        document.body.appendChild(el);
      }
    }
    el.style.color = bad ? '#f87171' : '#34d399';
    el.textContent = msg;
  }

  function isVideo(f) {
    if (/^video\//.test(f.type || '')) { return true; }
    return /\.(mp4|webm|mov|avi|mkv|m4v|ogv)$/i.test(f.name || '');
  }

  function isAudio(f) {
    if (/^audio\//.test(f.type || '')) { return true; }
    return /\.(mp3|wav|m4a|ogg|aac|flac|opus)$/i.test(f.name || '');
  }

  function extOf(name) {
    var m = /\.([A-Za-z0-9]{1,8})$/.exec(name || '');
    return m ? '.' + m[1].toLowerCase() : '';
  }

  function baseOf(name) {
    return String(name || 'clip').replace(/\.[^.]+$/, '');
  }

  function uid() {
    if (window.crypto && crypto.randomUUID) { return crypto.randomUUID().replace(/-/g, ''); }
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
  }

  // Stream a file to the engine in CHUNK_BYTES slices addressed by absolute
  // offset. Each slice is retried a few times; a dropped connection just
  // re-sends that slice at the same offset, never corrupts the file.
  async function streamToEngine(file, mediaId, ext, onProgress, onBoot) {
    var total = file.size;
    var offset = 0;
    var restarts = 0;
    var boot = 0;
    while (offset < total) {
      var end = Math.min(total, offset + CHUNK_BYTES);
      var slice = file.slice(offset, end);
      var attempt = 0;
      for (;;) {
        try {
          var resp = await fetch('/engine/media/' + mediaId + '/upload?offset=' + offset
              + '&total=' + total + '&ext=' + encodeURIComponent(ext), {
            method: 'POST',
            headers: { 'Content-Type': 'application/octet-stream' },
            body: slice,
          });
          if (resp.ok) {
            boot = 0;  // a healthy slice closes the previous outage budget
            break;
          }
          if (resp.status === 413) { throw new Error('file exceeds the server limit'); }
          // 409 means the engine's copy is behind or ahead of us;
          // restart the whole transfer from zero.
          if (resp.status === 409) {
            restarts += 1;
            if (restarts > 2) { throw new Error('the server rejected the upload'); }
            boot = 0;  // the engine answered, so it is back; start fresh
            offset = -1;
            break;
          }
          if (BOOT_STATUSES[resp.status]) {
            boot += 1;
            if (boot > BOOT_RETRIES) {
              var err = new Error('caption engine is still starting (HTTP ' + resp.status + ')');
              err.__qcapBoot = true;
              throw err;
            }
            if (onBoot) { onBoot(boot); }
            await sleep(2000);
            continue;
          }
          attempt += 1;
          if (attempt >= 4) { throw new Error('upload failed (HTTP ' + resp.status + ')'); }
        } catch (e) {
          if (e && e.__qcapBoot) { throw e; }
          attempt += 1;
          if (attempt >= 4) { throw e; }
        }
        await sleep(1000 * attempt);
      }
      if (offset === -1) { offset = 0; continue; }
      offset = end;
      if (onProgress) { onProgress(offset, total); }
    }
  }

  function engineAvailable() {
    // The engine answers with JSON; a host without the embedded routes
    // answers with the app's HTML page (HTTP 200 as well), which must NOT
    // pass here — otherwise uploads would 404 instead of falling back to
    // the legacy path. A fresh instance spawns the engine lazily, so the
    // first pings may fail while it boots; allow a short retry window.
    // A cold engine needs longer than 10 s to import the caption stack on a
    // 0.1-core host; the old 4-ping window dropped picks into the legacy
    // whole-file upload (slow/OOM) on the live service.
    var tries = Number(window.__qcapEnginePingRetries != null
                       ? window.__qcapEnginePingRetries : 12) + 1;
    function ping() {
      return fetch('/engine/media/ping', { method: 'GET' })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) { return !!(d && d.ok === true); })
        .catch(function () { return false; });
    }
    function attempt(left) {
      return ping().then(function (ok) {
        if (ok || left <= 1) { return ok; }
        return sleep(2500).then(function () { return attempt(left - 1); });
      });
    }
    return attempt(tries);
  }

  function hand(input, file) {
    var dt = new DataTransfer();
    dt.items.add(file);
    input.files = dt.files;
    try { window.__qcapInjecting = true; } catch (e) {}
    try {
      input.dispatchEvent(new Event('change', { bubbles: true }));
    } finally {
      setTimeout(function () { window.__qcapInjecting = false; }, 0);
    }
  }

  function makeCarrier(doc) {
    var bytes = new TextEncoder().encode(JSON.stringify(doc));
    return new File([bytes], 'caption_carrier.qcap', { type: 'application/qcap' });
  }

  function probeDuration(file) {
    return new Promise(function (resolve) {
      var url = URL.createObjectURL(file);
      var v = document.createElement('video');
      var done = false;
      function finish(sec) {
        if (done) { return; }
        done = true;
        try {
          v.removeAttribute('src');
          v.load();
          URL.revokeObjectURL(url);
        } catch (e) {}
        resolve(sec);
      }
      v.preload = 'metadata';
      v.onloadedmetadata = function () {
        finish(isFinite(v.duration) ? v.duration : 0);
      };
      v.onerror = function () { finish(0); };
      setTimeout(function () { finish(0); }, 8000);
      v.src = url;
    });
  }

  var pickSeq = 0;

  // Capture phase: Streamlit's own change handler sits on the React root, so
  // stopping propagation here keeps the raw clip out of Streamlit entirely.
  document.addEventListener('change', function (ev) {
    var input = ev.target;
    if (!input || input.type !== 'file' || window.__qcapInjecting) { return; }
    var uploader = uploaderInput();
    if (!uploader || input !== uploader) { return; }
    var f = input.files && input.files[0];
    if (!f) { return; }
    if (/\.qcap$/i.test(f.name || '')) { return; }

    ev.stopPropagation();
    ev.stopImmediatePropagation();

    var seq = ++pickSeq;
    var isVid = isVideo(f);
    window.__qcapSource = f;
    window.__qcapSourceIsVideo = isVid;

    if (f.size > maxBytes()) {
      window.__qcapSource = null;
      note('Max ' + fmtSize(maxBytes()), true);
      hand(input, makeCarrier({
        media_id: uid(), name: f.name || 'clip', type: f.type || '',
        size: f.size, is_video: isVid, too_large: true,
      }));
      return;
    }

    note('Uploading…');

    engineAvailable().then(function (ok) {
      if (!ok) {
        // Plain local dev (no proxy in front): the only path that works is
        // Streamlit's own uploader, exactly as before.
        note('Standard upload', true);
        window.__qcapSource = f;
        hand(input, f);
        return;
      }

      var rawId = uid();
      var rawExt = extOf(f.name) || (isVid ? '.mp4' : '.mp3');
      var rawStarted = false;
      var carrierHanded = false;

      // ONE network stream at a time. Overlapping the soundtrack and raw
      // uploads (the Nov-2025 layout) measured 5-10x SLOWER live: the two
      // slice streams contend on the uplink and serialize through the
      // embedded proxy, and the soundtrack — the small file Generate waits
      // on — crawls behind the 40MB picture (144 s for a 2.5MB slice,
      // measured 2026-12-09). Serialized, the same bytes move at full
      // uplink speed and captions unlock as early as possible; the raw
      // picture transfer then runs in the background while styles are
      // edited, exactly as before. (Extraction still overlaps the ping
      // and the user's reading time, just not another upload.)
      var rawPromise = null;
      function startRaw() {
        if (rawStarted) { return rawPromise; }
        rawStarted = true;
        rawPromise = streamToEngine(f, rawId, rawExt, function (o, t) {
          if (seq !== pickSeq) { return; }
          if (o >= t) {
            note('Video ready');
            return;
          }
          note('Video ' + Math.floor((o * 100) / t) + '%');
        }, function () {
          if (seq === pickSeq) { note('Reconnecting…'); }
        }).catch(function () {
          if (seq === pickSeq) {
            note('Upload failed — pick again', true);
          }
        });
        return rawPromise;
      }

      function deliverCarrier(alignId) {
        if (seq !== pickSeq || carrierHanded) { return; }
        carrierHanded = true;
        var carrier = makeCarrier({
          name: f.name || 'clip', type: f.type || 'application/octet-stream',
          size: f.size, is_video: isVid, media_id: alignId,
          video_media_id: isVid ? rawId : null,
        });
        hand(input, carrier);
      }

      var extractable = (isVid || isAudio(f))
        && f.size >= MIN_PROXY_BYTES
        && window.QcapProxy;

      if (!extractable) {
        startRaw();
        deliverCarrier(rawId);
        return;
      }

      probeDuration(f).then(function (sec) {
        if (sec > MAX_PROXY_SECONDS) { throw new Error('clip too long to extract'); }
        return window.QcapProxy.buildAudioProxy(f, { bitrate: 32000, format: 'ogg_opus' });
      }).then(function (res) {
        var aid = uid();
        var pf = new File([res.file], baseOf(f.name) + '.audio.ogg', { type: 'audio/ogg' });
        return streamToEngine(pf, aid, '.ogg', function (o, t) {
          if (seq === pickSeq) {
            note('Audio ' + Math.floor((o * 100) / t) + '%');
          }
        }, function () {
          if (seq === pickSeq) { note('Reconnecting…'); }
        }).then(function () { return aid; });
      }).then(function (aid) {
        if (seq !== pickSeq) { return; }
        note('Audio ready');
        deliverCarrier(aid);
        startRaw();
      }).catch(function () {
        if (seq !== pickSeq) { return; }
        note('Using the file', true);
        startRaw();
        deliverCarrier(rawId);
      });
    });
  }, true);
})();
