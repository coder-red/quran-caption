/* Direct-to-engine upload.
 *
 * Browsers used to hand the whole clip to Streamlit's own file uploader,
 * which reads the entire body into RAM on the caption host and OOM-killed the
 * free 512MB instance mid-upload — "the upload takes forever and crashes".
 *
 * Now the picked file goes straight to the caption engine over the same
 * origin (/engine/media/..., a small reverse proxy forwards only those
 * routes), sliced into pieces addressed by absolute offset. Streamlit only
 * ever receives a tiny .qcap carrier (JSON) describing the file, so neither
 * process ever holds the clip in memory and the upload is limited only by
 * the user's connection.
 *
 * The picture starts moving the moment the pick lands — the network is idle
 * while the browser extracts the Opus soundtrack (opus_proxy.js), so small
 * raw slices (sized to about two seconds of measured bandwidth) stream during
 * extraction. When the soundtrack is ready the raw stream pauses at the next
 * slice boundary, the small soundtrack goes first (captions can start before
 * the picture lands), and the raw picture then resumes in the background in
 * 16MB slices. One network stream at a time: overlapping streams measured
 * slower through the embedded proxy.
 *
 * Progress is per byte (XMLHttpRequest upload events) with live speed and
 * ETA. A dropped connection resumes from the engine's actual file size
 * instead of restarting a 40MB transfer from zero, and the ids are kept in
 * sessionStorage so re-picking the same file after a reload resumes (or
 * skips) the upload.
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
  // Without the engine routes the picked file goes through Streamlit's own
  // uploader, which buffers the entire body in the caption process's RAM.
  // On the 512MB free host that is exactly the OOM crash, so only small
  // clips may use that legacy path (plain local dev keeps working).
  var LEGACY_MAX_BYTES = 8 * 1024 * 1024;
  // While the soundtrack is being extracted, raw slices are kept short so
  // the soundtrack can preempt the picture within a couple of seconds.
  var PREEMPT_SECONDS = 2;
  var PREEMPT_MIN_BYTES = 512 * 1024;
  var PREEMPT_MAX_BYTES = 4 * 1024 * 1024;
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
  var MIB = 1048576;

  function fmtSize(n) {
    if (n >= MIB) { return (n / MIB).toFixed(1) + ' MB'; }
    return Math.max(1, Math.round(n / 1024)) + ' KB';
  }

  function fmtDuration(sec) {
    if (!isFinite(sec) || sec < 0) { return ''; }
    sec = Math.round(sec);
    if (sec < 60) { return sec + 's'; }
    var m = Math.floor(sec / 60), s = sec % 60;
    if (m < 60) { return m + 'm ' + (s < 10 ? '0' : '') + s + 's'; }
    var h = Math.floor(m / 60);
    return h + 'h ' + (m % 60) + 'm';
  }

  function fmtRate(bps) {
    if (bps >= 10 * MIB) { return (bps / MIB).toFixed(0) + ' MB/s'; }
    if (bps >= MIB) { return (bps / MIB).toFixed(2) + ' MB/s'; }
    return Math.max(0, Math.round(bps / 1024)) + ' KB/s';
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
      // Only the upload card owns the note; once the result view replaces it
      // the export card's progress poll shows the transfer instead.
      if (!document.querySelector('[class*="st-key-file_uploader"]')) { return; }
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
    if (el.textContent !== msg) { el.textContent = msg; }
  }

  function isVideo(f) {
    if (/^video\//.test(f.type || '')) { return true; }
    return /\.(mp4|webm|mov|avi|mkv|m4v|ogv)$/i.test(f.name || '');
  }

  // Can this browser burn a video's captions in locally? When it can, the
  // picture never leaves the machine — only the tiny extracted soundtrack is
  // uploaded — so the raw-upload size cap must not reject the pick. Calls
  // back synchronously when there is nothing to probe (audio, no WebCodecs).
  function whenLocalChecked(isVid, cb) {
    if (!isVid) { cb(false); return; }
    var LR = window.QcapLocalRender;
    if (!LR || typeof LR.check !== 'function') { cb(false); return; }
    var p;
    try { p = LR.check(); } catch (e) { cb(false); return; }
    if (!p || typeof p.then !== 'function') { cb(!!p); return; }
    p.then(function (ok) { cb(!!ok); }, function () { cb(false); });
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

  // Per-file upload state survives a page reload so the same pick resumes a
  // partial transfer (or reuses a finished copy) instead of starting over.
  function savedKey(file) {
    var s = (file.name || '') + '|' + file.size + '|' + (file.lastModified || 0);
    var h = 5381;
    for (var i = 0; i < s.length; i++) {
      h = ((h * 33) ^ s.charCodeAt(i)) >>> 0;
    }
    return 'qcap_up_' + h.toString(36);
  }

  function loadSaved(key) {
    try {
      var v = JSON.parse(sessionStorage.getItem(key) || 'null');
      return (v && typeof v === 'object') ? v : null;
    } catch (e) { return null; }
  }

  function storeSaved(key, val) {
    try { sessionStorage.setItem(key, JSON.stringify(val)); } catch (e) {}
  }

  // Rolling ~5 s throughput meter. Emits e.g. "Video 42% · 0.35 MB/s · 1m 20s left"
  // on every byte progress event.
  function makeMeter(label, total, onText) {
    var samples = [];
    var last = 0;
    function speed() {
      if (samples.length < 2) { return 0; }
      var a = samples[0], b = samples[samples.length - 1];
      var dt = (b.t - a.t) / 1000;
      if (dt <= 0.1) { return 0; }
      var db = b.b - a.b;
      return db > 0 ? db / dt : 0;
    }
    function push(bytes) {
      if (bytes < last) { samples = []; }  // restarted from an earlier offset
      last = bytes;
      var now = Date.now();
      samples.push({ t: now, b: bytes });
      while (samples.length > 2 && now - samples[0].t > 5000) { samples.shift(); }
      if (bytes >= total) { return; }
      var pct = Math.max(0, Math.min(99, Math.floor((bytes * 100) / total)));
      var txt = label + ' ' + pct + '%';
      var sp = speed();
      if (sp > 0) {
        txt += ' · ' + fmtRate(sp) + ' · ' + fmtDuration((total - bytes) / sp) + ' left';
      }
      onText(txt);
    }
    function reset(bytes) {
      samples = [{ t: Date.now(), b: bytes || 0 }];
      last = bytes || 0;
    }
    return { push: push, speed: speed, reset: reset };
  }

  function uploadUrl(mediaId, offset, total, ext) {
    return '/engine/media/' + mediaId + '/upload?offset=' + offset
      + '&total=' + total + '&ext=' + encodeURIComponent(ext);
  }

  function engineStatus(mediaId) {
    return fetch('/engine/media/' + mediaId + '/status', { method: 'GET', cache: 'no-store' })
      .then(function (r) { return r.ok ? r.json() : null; })
      .catch(function () { return null; });
  }

  // One slice via XMLHttpRequest so the browser reports per-byte progress
  // (fetch has no upload progress events). Resolves null on a network error.
  function postSlice(url, slice, onBytes) {
    return new Promise(function (resolve) {
      if (typeof XMLHttpRequest === 'undefined') {
        fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/octet-stream' },
          body: slice,
        }).then(function (r) { resolve({ ok: r.ok, status: r.status }); })
          .catch(function () { resolve(null); });
        return;
      }
      var xhr = new XMLHttpRequest();
      var settled = false;
      function done(v) {
        if (settled) { return; }
        settled = true;
        resolve(v);
      }
      xhr.open('POST', url, true);
      xhr.setRequestHeader('Content-Type', 'application/octet-stream');
      if (xhr.upload && onBytes) {
        xhr.upload.onprogress = function (e) {
          if (e && e.lengthComputable) { onBytes(e.loaded); }
        };
      }
      xhr.onload = function () {
        done({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status });
      };
      xhr.onerror = function () { done(null); };
      xhr.onabort = function () { done(null); };
      xhr.ontimeout = function () { done(null); };
      try {
        xhr.send(slice);
      } catch (e) {
        done(null);
      }
    });
  }

  // Stream a file to the engine in slices addressed by absolute offset. One
  // slice at a time; a dropped connection retries the slice, and if the
  // engine already holds part of it (409) the stream resumes at the engine's
  // real size instead of starting the whole file over.
  async function streamToEngine(file, mediaId, ext, o) {
    o = o || {};
    var total = file.size;
    var offset = o.start || 0;
    var restarts = 0;
    var boot = 0;
    function report(bytes) {
      if (o.onProgress) { o.onProgress(Math.max(0, Math.min(total, bytes))); }
    }
    while (offset < total) {
      if (o.shouldPause && o.shouldPause()) {
        return { paused: true, offset: offset };
      }
      var want = typeof o.chunk === 'function' ? o.chunk() : (o.chunk || CHUNK_BYTES);
      var end = Math.min(total, offset + Math.max(1, want));
      var slice = file.slice(offset, end);
      var attempt = 0;
      var advanced = false;
      for (;;) {
        report(offset);
        var res = await postSlice(uploadUrl(mediaId, offset, total, ext), slice, function (loaded) {
          report(offset + Math.min(loaded, end - offset));
        });
        if (res && res.ok) {
          boot = 0;
          offset = end;
          report(offset);
          advanced = true;
          break;
        }
        var status = res ? res.status : 0;
        if (status === 413) { throw new Error('file exceeds the server limit'); }
        // 409 means the engine's copy is behind or ahead of us. It may also
        // hold part of THIS slice from a connection that dropped mid-body —
        // ask it where it is and continue from there.
        if (status === 409) {
          restarts += 1;
          if (restarts > 8) { throw new Error('the server rejected the upload'); }
          boot = 0;
          var st = await engineStatus(mediaId);
          var size = (st && typeof st.size === 'number') ? st.size : -1;
          if (total > 0 && size >= total) {
            offset = total;
            report(total);
            break;
          }
          offset = (size > 0 && size < total) ? size : 0;
          report(offset);
          break;
        }
        if (BOOT_STATUSES[status]) {
          boot += 1;
          if (boot > BOOT_RETRIES) {
            var err = new Error('caption engine is still starting (HTTP ' + status + ')');
            err.__qcapBoot = true;
            throw err;
          }
          if (o.onBoot) { o.onBoot(boot); }
          await sleep(2000);
          continue;
        }
        attempt += 1;
        if (attempt >= 4) {
          throw new Error('upload failed' + (status ? ' (HTTP ' + status + ')' : ''));
        }
        await sleep(1000 * attempt);
      }
      if (!advanced && offset >= total) { break; }
    }
    return { paused: false, offset: offset };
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
    // The embedded proxy answers 502 {"ok":false} while the child engine is
    // still booting (the page now loads before the engine is ready), so that
    // case gets a longer window than a host that simply has no engine route.
    var downTries = Number(window.__qcapEnginePingRetries != null
                           ? window.__qcapEnginePingRetries : 12) + 1;
    var bootTries = Number(window.__qcapEngineBootRetries != null
                           ? window.__qcapEngineBootRetries : 24) + 1;
    function ping() {
      return fetch('/engine/media/ping', { method: 'GET' })
        .then(function (r) {
          return r.json().then(function (d) {
            if (d && d.ok === true) { return 'ok'; }
            if (d && d.ok === false && r.status === 502) { return 'booting'; }
            return 'down';
          }, function () { return 'down'; });
        })
        .catch(function () { return 'down'; });
    }
    function attempt(leftDown, leftBoot) {
      return ping().then(function (st) {
        if (st === 'ok') { return true; }
        if (st === 'booting') {
          if (leftBoot <= 1) { return false; }
          return sleep(2500).then(function () { return attempt(leftDown, leftBoot - 1); });
        }
        if (leftDown <= 1) { return false; }
        return sleep(2500).then(function () { return attempt(leftDown - 1, leftBoot); });
      });
    }
    return attempt(downTries, bootTries);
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

  function oversized(input, f, isVid, msg, errText) {
    window.__qcapSource = null;
    note(msg || ('Max ' + fmtSize(maxBytes())), true);
    var doc = {
      media_id: uid(), name: f.name || 'clip', type: f.type || '',
      size: f.size, is_video: isVid, too_large: true,
    };
    if (errText) { doc.error = errText; }
    hand(input, makeCarrier(doc));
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
    window.__qcapStartRawUpload = null;

    whenLocalChecked(isVid, function (localCapable) {
      if (seq !== pickSeq) { return; }
      var extractable = (isVid || isAudio(f))
        && f.size >= MIN_PROXY_BYTES
        && !!window.QcapProxy;
      // A big video the browser can render locally only uploads its extracted
      // soundtrack (a few MB), so its raw size must not hit the server upload
      // cap. Audio files and videos without local rendering still stream raw.
      var rawStaysLocal = isVid && localCapable && extractable;
      if (!rawStaysLocal && f.size > maxBytes()) {
        oversized(input, f, isVid);
        return;
      }

      note('Uploading…');

      var rawExt = extOf(f.name) || (isVid ? '.mp4' : '.mp3');
      var key = savedKey(f);
      var saved = loadSaved(key);
      if (saved && (saved.total !== f.size || saved.ext !== rawExt)) { saved = null; }
      var savedAudio = !!(saved && typeof saved.audio === 'string' && saved.audio);

      function startExtraction() {
        return probeDuration(f).then(function (sec) {
          if (sec > MAX_PROXY_SECONDS) { throw new Error('clip too long to extract'); }
          return window.QcapProxy.buildAudioProxy(f, { bitrate: 32000, format: 'ogg_opus' });
        });
      }

      // Decode/encode the soundtrack right away, in parallel with the engine
      // ping: on a cold host the ping retries while the engine boots, and the
      // upload then starts as soon as both are ready.
      var preExtracting = null;
      if (extractable && !savedAudio) {
        preExtracting = startExtraction();
        preExtracting.catch(function () {});
      }

      return engineAvailable().then(async function (ok) {
      if (seq !== pickSeq) { return; }
      if (!ok) {
        // No engine route: the only fallback is Streamlit's own uploader,
        // which buffers the whole file in RAM. Refuse big clips with a
        // clear message instead of OOM-killing the host; small clips still
        // go through in plain local dev.
        if (f.size > Math.min(maxBytes(), LEGACY_MAX_BYTES)) {
          oversized(input, f, isVid,
            'Upload service unavailable — try again in a moment.',
            'Upload service unavailable — this clip is too large for the fallback uploader. Try again in a moment.');
          return;
        }
        note('Standard upload', true);
        window.__qcapSource = f;
        hand(input, f);
        return;
      }

      var rawId = (saved && typeof saved.rawId === 'string' && saved.rawId) ? saved.rawId : uid();
      var audioId = savedAudio ? saved.audio : null;
      var savedRaw = !!(saved && saved.rawId === rawId && saved.total === f.size);

      function persist() {
        storeSaved(key, { rawId: rawId, ext: rawExt, total: f.size, audio: audioId });
      }
      persist();

      var carrierHanded = false;
      var localFlag = !!(isVid && localCapable);
      function deliverCarrier(alignId) {
        if (seq !== pickSeq || carrierHanded) { return; }
        carrierHanded = true;
        var carrier = makeCarrier({
          name: f.name || 'clip', type: f.type || 'application/octet-stream',
          size: f.size, is_video: isVid, media_id: alignId,
          video_media_id: isVid ? rawId : null,
          local_render: !!(isVid && localFlag),
        });
        hand(input, carrier);
      }

      // Local burn-in: when the browser has WebCodecs, the picture never has
      // to leave this computer — only the tiny soundtrack goes to the engine
      // (captions), and frontend/local_render.js burns the MP4 in place.
      var raw = {
        id: rawId, ext: rawExt, pos: 0, paused: false, running: false,
        done: false, failed: false, small: extractable && !savedAudio, waiters: [],
      };
      var rawMeter = makeMeter('Video', f.size, function (txt) {
        if (seq === pickSeq && !raw.paused) { note(txt); }
      });

      function rawIdle() {
        if (!raw.running) { return Promise.resolve(); }
        return new Promise(function (res) { raw.waiters.push(res); });
      }

      function rawChunk() {
        if (!raw.small) { return CHUNK_BYTES; }
        var sp = rawMeter.speed();
        var want = sp > 0 ? Math.round(sp * PREEMPT_SECONDS) : 1024 * 1024;
        return Math.max(PREEMPT_MIN_BYTES, Math.min(PREEMPT_MAX_BYTES, want));
      }

      async function pumpRaw() {
        if (raw.running || raw.done || raw.failed || seq !== pickSeq) { return; }
        raw.running = true;
        try {
          var res = await streamToEngine(f, raw.id, raw.ext, {
            start: raw.pos,
            chunk: rawChunk,
            shouldPause: function () { return raw.paused || seq !== pickSeq; },
            onProgress: function (bytes) { rawMeter.push(bytes); },
            onBoot: function () { if (seq === pickSeq) { note('Reconnecting…'); } },
          });
          raw.pos = res.offset;
          if (!res.paused) {
            raw.done = true;
            persist();
            if (seq === pickSeq) { note('Video ready'); }
          }
        } catch (e) {
          raw.failed = true;
          if (seq === pickSeq) {
            var tooBig = /server limit/.test(String((e && e.message) || ''));
            note(tooBig ? 'Too large for server render' : 'Upload failed — pick again', true);
          }
        }
        raw.running = false;
        var ws = raw.waiters;
        raw.waiters = [];
        for (var i = 0; i < ws.length; i++) { ws[i](); }
      }

      function pauseRaw() {
        raw.paused = true;
        raw.small = false;
        return rawIdle();
      }

      function rawGo() {
        raw.paused = false;
        raw.small = false;
        if (raw.running) { return; }
        rawMeter.reset(raw.pos);
        if (!raw.done && !raw.failed && seq === pickSeq) { pumpRaw(); }
      }

      // Kick the picture upload off; a saved partial copy on the engine is
      // resumed from its real size instead of re-sending finished bytes.
      function bootRaw() {
        if (!savedRaw) {
          rawMeter.reset(0);
          pumpRaw();
          return;
        }
        engineStatus(raw.id).then(function (st) {
          if (seq !== pickSeq) { return; }
          var size = (st && typeof st.size === 'number') ? st.size : 0;
          if ((st && st.complete) || (f.size > 0 && size >= f.size)) {
            raw.pos = f.size;
            raw.done = true;
            if (seq === pickSeq) { note('Video ready'); }
            return;
          }
          if (size > 0 && size < f.size) { raw.pos = size; }
          rawMeter.reset(raw.pos);
          pumpRaw();
        });
      }

      // The local renderer failed (or the source is gone): the server can
      // still burn the captions if the picture is uploaded to the engine.
      window.__qcapStartRawUpload = function () {
        if (seq !== pickSeq) { return; }
        raw.paused = false;
        raw.small = false;
        if (raw.done || raw.running) { return; }
        raw.failed = false;
        bootRaw();
      };

      if (!extractable) {
        bootRaw();
        deliverCarrier(raw.id);
        return;
      }

      function checkSavedAudio() {
        if (!savedAudio) { return Promise.resolve(false); }
        return engineStatus(audioId).then(function (st) {
          return !!(st && st.complete);
        });
      }

      checkSavedAudio().then(function (haveAudio) {
        if (seq !== pickSeq) { return; }
        if (haveAudio) {
          raw.small = false;
          note('Audio ready');
          deliverCarrier(audioId);
          if (!localFlag) { bootRaw(); }
          return;
        }
        // Start moving the picture right away: the network was idle while
        // the soundtrack was being extracted in the browser. With local
        // render the picture stays in the browser entirely.
        if (!localFlag) { bootRaw(); }
        var extracting = preExtracting || startExtraction();
        extracting.then(function (res) {
          if (seq !== pickSeq) { return null; }
          // Give the small soundtrack priority at the next slice boundary.
          return pauseRaw().then(function () {
            if (seq !== pickSeq) { return null; }
            var aid = uid();
            var pf = new File([res.file], baseOf(f.name) + '.audio.ogg', { type: 'audio/ogg' });
            var audioMeter = makeMeter('Audio', pf.size, function (txt) {
              if (seq === pickSeq) { note(txt); }
            });
            audioMeter.reset(0);
            return streamToEngine(pf, aid, '.ogg', {
              start: 0,
              chunk: CHUNK_BYTES,
              onProgress: function (bytes) { audioMeter.push(bytes); },
              onBoot: function () { if (seq === pickSeq) { note('Reconnecting…'); } },
            }).then(function () { return aid; });
          });
        }).then(function (aid) {
          if (seq !== pickSeq) { return; }
          if (aid) {
            audioId = aid;
            persist();
            note('Audio ready');
            deliverCarrier(aid);
          }
          if (!localFlag) { rawGo(); }
        }).catch(function () {
          if (seq !== pickSeq) { return; }
          if (f.size > maxBytes()) {
            // The picture stayed local and the raw upload would exceed the
            // server cap — refuse instead of streaming it anyway.
            raw.failed = true;
            carrierHanded = true;
            oversized(input, f, isVid,
              'Could not read the audio from this clip.',
              'Could not extract the audio in the browser — the clip may be too long.');
            return;
          }
          note('Using the file', true);
          localFlag = false;
          deliverCarrier(raw.id);
          rawGo();
        });
      });
      });
    });
  }, true);
})();
