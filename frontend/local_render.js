/* Local burn-in render: the captions are burned into the picked clip inside
 * the browser.
 *
 * The fast upload sends only the soundtrack (~2.5MB Opus) to the caption
 * engine; the original picture never leaves this computer. Rendering the MP4
 * happens here with WebCodecs + Mediabunny (browser decode/encode of H.264 and
 * AAC) and a 2D canvas that mirrors backend/renderer.py's ASS style rules.
 *
 * This file binds ONCE (window.__qcapLocalBound): Streamlit re-emits st.html
 * blocks on every rerun without re-executing their scripts, so a 250ms
 * watcher reads the latest #qcap-lr config element and drives the status,
 * progress and result DOM. A new data-nonce starts a new render (cancelling
 * the previous one); the same nonce re-populates the DOM after a rerun.
 *
 * When the browser cannot render (no WebCodecs, unsupported codec, missing
 * source, any error), the hidden server-render button is revealed and the raw
 * clip is streamed to the engine so the existing server fallback can run.
 */
(function (global) {
  'use strict';
  if (global.__qcapLocalBound) { return; }
  global.__qcapLocalBound = true;

  var MB_URLS = ['/app/static/vendor/mediabunny.min.mjs', 'static/vendor/mediabunny.min.mjs'];
  var FONT_URL = '/app/static/fonts/Amiri-Regular.ttf';

  function supported() {
    try {
      return typeof global.VideoEncoder !== 'undefined'
        && typeof global.VideoDecoder !== 'undefined'
        && typeof global.AudioEncoder !== 'undefined'
        && typeof global.AudioDecoder !== 'undefined'
        && typeof global.OffscreenCanvas !== 'undefined'
        && typeof global.FontFace !== 'undefined'
        && typeof global.Blob !== 'undefined'
        && typeof global.URL !== 'undefined'
        && typeof global.URL.createObjectURL === 'function';
    } catch (e) { return false; }
  }

  var modulePromise = null;
  function loadModule() {
    if (modulePromise) { return modulePromise; }
    modulePromise = import(MB_URLS[0]).catch(function () {
      return import(MB_URLS[1]);
    });
    return modulePromise;
  }

  // Resolves true only when this browser has the WebCodecs stack to decode
  // and encode H.264. auto_proxy.js asks before it decides to skip the raw
  // upload. The Mediabunny module itself is loaded lazily at render time.
  var checkPromise = null;
  function check() {
    if (checkPromise) { return checkPromise; }
    if (!supported()) {
      checkPromise = Promise.resolve(false);
      return checkPromise;
    }
    checkPromise = Promise.resolve().then(function () {
      return global.VideoEncoder.isConfigSupported({
        codec: 'avc1.640028', width: 1280, height: 720,
        bitrate: 2000000, bitrateMode: 'quantizer'
      });
    }).then(function (res) {
      return !!(res && res.supported);
    }).catch(function () { return false; });
    return checkPromise;
  }

  var fontPromise = null;
  function loadFont() {
    if (fontPromise) { return fontPromise; }
    fontPromise = new Promise(function (resolve) {
      var done = false;
      function fin() { if (!done) { done = true; resolve(); } }
      try {
        var ff = new global.FontFace('Amiri', 'url(' + FONT_URL + ')');
        ff.load().then(function (f) {
          try { document.fonts.add(f); } catch (e) {}
          fin();
        }).catch(fin);
        setTimeout(fin, 4000);
      } catch (e) { fin(); }
    });
    return fontPromise;
  }

  function hexColor(hex, alpha) {
    var h = String(hex || '#FFFFFF').replace('#', '');
    if (h.length === 3) { h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2]; }
    var r = parseInt(h.slice(0, 2), 16) || 0;
    var g = parseInt(h.slice(2, 4), 16) || 0;
    var b = parseInt(h.slice(4, 6), 16) || 0;
    if (alpha === undefined) { return 'rgb(' + r + ',' + g + ',' + b + ')'; }
    return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
  }

  function durationText(sec) {
    if (!isFinite(sec) || sec < 0) { return ''; }
    sec = Math.round(sec);
    if (sec < 60) { return sec + 's'; }
    var m = Math.floor(sec / 60), s = sec % 60;
    if (m < 60) { return m + 'm ' + (s < 10 ? '0' : '') + s + 's'; }
    var h = Math.floor(m / 60);
    return h + 'h ' + (m % 60) + 'm';
  }

  // Canvas painter mirroring backend/renderer.py::srt_to_ass: same scale,
  // font sizes, margins, wrapping width, outline, shadow, box and alignment.
  function makePainter(cfg, W, H) {
    var st = cfg.style || {};
    var segs = cfg.segs || [];
    var lang = cfg.lang || 'ar';
    var arFam = "'Amiri', serif";
    var enFam = "'" + (st.font_family || 'Segoe UI') + "', sans-serif";
    var scale = Math.min(1.5, Math.max(0.55, Math.min(W / 1280, H / 720)));
    var arFs = Math.max(18, Math.round((st.font_size || 48) * scale));
    var enFs = Math.max(14, Math.round(arFs * 0.66));
    var marginH = Math.max(16, Math.round(W * 0.04));
    var marginV = Math.max(16, Math.round(H * 0.04));
    var usable = Math.max(64, W - marginH * 2) * 0.96;
    var weight = st.bold ? '700' : '400';
    var arFont = weight + ' ' + arFs + 'px ' + arFam;
    var enFont = weight + ' ' + enFs + 'px ' + enFam;
    var canvas = new global.OffscreenCanvas(W, H);
    var ctx = canvas.getContext('2d', { alpha: false });
    var wrapCache = new Map();
    var layoutCache = new Map();

    function wrap(text, font, isAr) {
      var key = font + '|' + text;
      if (wrapCache.has(key)) { return wrapCache.get(key); }
      ctx.font = font;
      ctx.direction = isAr ? 'rtl' : 'ltr';
      var words = String(text || '').split(/\s+/).filter(Boolean);
      var lines = [];
      var cur = '';
      for (var i = 0; i < words.length; i++) {
        var w = words[i];
        var cand = cur ? cur + ' ' + w : w;
        if (cur && ctx.measureText(cand).width > usable) {
          lines.push(cur);
          cur = w;
        } else {
          cur = cand;
        }
      }
      if (cur) { lines.push(cur); }
      wrapCache.set(key, lines);
      return lines;
    }

    var fillCol = hexColor(st.font_color, undefined);
    var outCol = hexColor(st.outline_color, undefined);
    var outline = Math.max(0, st.outline_size | 0);
    var shadow = Math.max(0, st.shadow_size | 0);
    var pos = st.position || 'bottom';

    function segIndexAt(t) {
      for (var i = 0; i < segs.length; i++) {
        var s = segs[i];
        if (t >= s.start && t < s.end) { return i; }
      }
      return -1;
    }

    function layoutFor(idx) {
      if (layoutCache.has(idx)) { return layoutCache.get(idx); }
      var seg = segs[idx];
      var lines = [];
      var i, j;
      if (lang !== 'en' && seg.text_ar) {
        var ars = wrap(seg.text_ar, arFont, true);
        for (i = 0; i < ars.length; i++) {
          lines.push({ tx: ars[i], font: arFont, rtl: true, h: arFs * 1.5 });
        }
      }
      if (lang !== 'ar' && seg.text_en) {
        var ens = wrap(seg.text_en, enFont, false);
        for (i = 0; i < ens.length; i++) {
          lines.push({ tx: ens[i], font: enFont, rtl: false, h: enFs * 1.35 });
        }
      }
      if (!lines.length) {
        layoutCache.set(idx, null);
        return null;
      }
      var maxW = 0;
      for (i = 0; i < lines.length; i++) {
        var ln = lines[i];
        ctx.font = ln.font;
        ctx.direction = ln.rtl ? 'rtl' : 'ltr';
        ln.w = ctx.measureText(ln.tx).width;
        if (ln.w > maxW) { maxW = ln.w; }
      }
      var totalH = 0;
      for (i = 0; i < lines.length; i++) { totalH += lines[i].h; }
      var yTop;
      if (pos === 'top') { yTop = marginV; }
      else if (pos === 'middle') { yTop = (H - totalH) / 2; }
      else { yTop = H - marginV - totalH; }
      var y = yTop;
      for (j = 0; j < lines.length; j++) {
        lines[j].y = y + lines[j].h / 2;
        y += lines[j].h;
      }
      var lay = { lines: lines, maxW: maxW, totalH: totalH, yTop: yTop };
      layoutCache.set(idx, lay);
      return lay;
    }

    function draw(t) {
      var idx = segIndexAt(t);
      if (idx < 0) { return; }
      var lay = layoutFor(idx);
      if (!lay) { return; }
      var lines = lay.lines;
      var cx = W / 2;
      ctx.save();
      if (st.box) {
        var padX = arFs * 0.6, padY = arFs * 0.15, rad = arFs * 0.35;
        var bx = cx - lay.maxW / 2 - padX, by = lay.yTop - padY;
        var bw = lay.maxW + padX * 2, bh = lay.totalH + padY * 2;
        var r = Math.min(rad, bh / 2, bw / 2);
        ctx.fillStyle = 'rgba(0,0,0,0.62)';
        ctx.beginPath();
        ctx.moveTo(bx + r, by);
        ctx.arcTo(bx + bw, by, bx + bw, by + bh, r);
        ctx.arcTo(bx + bw, by + bh, bx, by + bh, r);
        ctx.arcTo(bx, by + bh, bx, by, r);
        ctx.arcTo(bx, by, bx + bw, by, r);
        ctx.closePath();
        ctx.fill();
      }
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      var i;
      if (shadow > 0) {
        ctx.fillStyle = 'rgba(0,0,0,0.85)';
        for (i = 0; i < lines.length; i++) {
          var sl = lines[i];
          ctx.font = sl.font;
          ctx.direction = sl.rtl ? 'rtl' : 'ltr';
          ctx.fillText(sl.tx, cx + shadow, sl.y + shadow);
        }
      }
      if (outline > 0) {
        ctx.strokeStyle = outCol;
        ctx.lineWidth = outline * 2;
        ctx.lineJoin = 'round';
        ctx.miterLimit = 2;
        for (i = 0; i < lines.length; i++) {
          var ol = lines[i];
          ctx.font = ol.font;
          ctx.direction = ol.rtl ? 'rtl' : 'ltr';
          ctx.strokeText(ol.tx, cx, ol.y);
        }
      }
      ctx.fillStyle = fillCol;
      for (i = 0; i < lines.length; i++) {
        var fl = lines[i];
        ctx.font = fl.font;
        ctx.direction = fl.rtl ? 'rtl' : 'ltr';
        ctx.fillText(fl.tx, cx, fl.y);
      }
      ctx.restore();
    }

    return {
      canvas: canvas, ctx: ctx, draw: draw,
      clear: function () {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, W, H);
      }
    };
  }

  async function renderOne(mb, cfg, job, onSize, onProgress) {
    await loadFont();
    if (job.cancelled) { return null; }
    var file = global.__qcapSource;
    if (!file) { throw new Error('source clip is not in memory'); }
    var input = new mb.Input({ source: new mb.BlobSource(file), formats: mb.ALL_FORMATS });
    var vt = await input.getPrimaryVideoTrack();
    if (!vt) { throw new Error('no video track'); }
    var sw = Math.floor((await vt.getDisplayWidth()) / 2) * 2;
    var sh = Math.floor((await vt.getDisplayHeight()) / 2) * 2;
    if (sw < 2 || sh < 2) { throw new Error('bad video size'); }
    var W = sw, H = sh;
    if (cfg.width && cfg.height) {
      // Resolution labels are landscape (1920x1080); a portrait clip gets the
      // same label as its swapped portrait frame, like backend/renderer.py.
      if (sh > sw) { W = cfg.height; H = cfg.width; }
      else { W = cfg.width; H = cfg.height; }
    }
    W = Math.max(2, Math.floor(W / 2) * 2);
    H = Math.max(2, Math.floor(H / 2) * 2);
    onSize(W, H);
    var painter = makePainter(cfg, W, H);
    var output = new mb.Output({
      format: new mb.Mp4OutputFormat({ fastStart: 'in-memory' }),
      target: new mb.BufferTarget()
    });
    var frames = 0;
    var conv = await mb.Conversion.init({
      input: input, output: output,
      video: {
        width: W, height: H, fit: 'contain',
        codec: 'avc',
        quality: new mb.Quality('high'),
        hardwareAcceleration: 'prefer-hardware',
        process: function (sample) {
          if (job.cancelled) { return null; }
          frames++;
          painter.clear();
          sample.drawWithFit(painter.ctx, { fit: 'contain' });
          painter.draw(sample.timestamp);
          return painter.canvas;
        },
        processedWidth: W, processedHeight: H
      }
    });
    if (!conv.isValid) {
      var why = (conv.discardedTracks || []).map(function (d) {
        return (d.reason || '') + (d.track && d.track.type ? ':' + d.track.type : '');
      }).join(',');
      throw new Error('conversion is not valid' + (why ? ' (' + why + ')' : ''));
    }
    job.conv = conv;
    var t0 = performance.now();
    var lastPaint = 0;
    conv.onProgress = function (p) {
      if (job.cancelled) { return; }
      var now = performance.now();
      var frac = Math.max(0, Math.min(1, p));
      if (now - lastPaint > 150 || frac >= 1) {
        lastPaint = now;
        onProgress(frac, now - t0);
      }
    };
    await conv.execute();
    if (job.cancelled) { return null; }
    var buf = output.target.buffer;
    if (!buf) { throw new Error('no output produced'); }
    var blob = new Blob([buf], { type: 'video/mp4' });
    return {
      blob: blob, width: W, height: H, frames: frames,
      ms: Math.round(performance.now() - t0)
    };
  }

  // ------------------------------------------------------------- UI glue
  var activeJob = null;
  var lastNonce = null;
  var lastResult = null;
  var lastFailure = null;
  var missingTicks = 0;

  function applyPaint(frac, text, kind) {
    var el = document.getElementById('qcap-lr-status');
    if (el) {
      el.textContent = text || '';
      el.className = kind ? ('lr-' + kind) : '';
    }
    var bar = document.getElementById('qcap-lr-bar');
    var fill = document.getElementById('qcap-lr-fill');
    if (bar && fill) {
      if (frac === null || frac === undefined) {
        bar.style.display = 'none';
      } else {
        bar.style.display = 'block';
        fill.style.width = Math.round(Math.max(0, Math.min(1, frac)) * 100) + '%';
      }
    }
  }

  function paint(job, frac, text, kind) {
    job.lastFrac = frac;
    job.lastText = text;
    job.lastKind = kind || '';
    if (job.nonce === lastNonce) { applyPaint(frac, text, kind); }
  }

  function showResult(res) {
    var box = document.getElementById('qcap-lr-result');
    if (!box || !res) { return; }
    if (box.getAttribute('data-nonce') === res.nonce) { return; }
    box.setAttribute('data-nonce', res.nonce);
    while (box.firstChild) { box.removeChild(box.firstChild); }
    var v = document.createElement('video');
    v.controls = true;
    v.playsInline = true;
    v.src = res.url;
    v.style.cssText = 'width:100%;border-radius:12px;margin-top:10px;display:block;background:#000;';
    box.appendChild(v);
    var row = document.createElement('div');
    row.style.cssText = 'margin-top:2px;';
    var a = document.createElement('a');
    a.className = 'dl-btn';
    a.href = res.url;
    a.download = res.name || 'quran_captions.mp4';
    var sp = document.createElement('span');
    sp.textContent = 'Download MP4';
    a.appendChild(sp);
    row.appendChild(a);
    box.appendChild(row);
  }

  function cancelActive() {
    if (!activeJob) { return; }
    var job = activeJob;
    job.cancelled = true;
    activeJob = null;
    if (job.conv) { try { job.conv.cancel(); } catch (e) {} }
  }

  async function startJob(cfg, nonce) {
    cancelActive();
    lastFailure = null;
    if (lastResult) {
      try { URL.revokeObjectURL(lastResult.url); } catch (e) {}
      lastResult = null;
    }
    var box = document.getElementById('qcap-lr-result');
    if (box) {
      while (box.firstChild) { box.removeChild(box.firstChild); }
      box.removeAttribute('data-nonce');
    }
    try { document.body.classList.remove('lr-fallback-on'); } catch (e) {}
    var job = { nonce: nonce, cancelled: false, conv: null };
    activeJob = job;
    paint(job, 0, 'Preparing…', '');
    try {
      var mb = await loadModule();
      if (job.cancelled || job.nonce !== lastNonce) { return; }
      var res = await renderOne(mb, cfg, job,
        function (W, H) {
          if (!job.cancelled) { paint(job, 0, 'Rendering ' + W + '×' + H + '…', ''); }
        },
        function (p, elapsedMs) {
          if (job.cancelled) { return; }
          var elapsed = elapsedMs / 1000;
          var eta = p > 0.01 ? (elapsed * (1 - p) / p) : 0;
          var txt = 'Rendering ' + Math.round(p * 100) + '%'
            + (p > 0.02 ? ' · ' + durationText(eta) + ' left' : '');
          paint(job, p, txt, '');
        });
      if (!res || job.cancelled || job.nonce !== lastNonce || activeJob !== job) { return; }
      var url = URL.createObjectURL(res.blob);
      var secs = res.ms / 1000;
      var summary = 'Done · ' + (res.blob.size / 1048576).toFixed(1) + ' MB · ' + durationText(secs);
      lastResult = {
        nonce: nonce, url: url, blob: res.blob,
        name: cfg.filename || 'quran_captions.mp4',
        size: res.blob.size, summary: summary
      };
      activeJob = null;
      paint(job, 1, summary, 'ok');
      showResult(lastResult);
    } catch (e) {
      if (job.cancelled || job.nonce !== lastNonce || activeJob !== job) { return; }
      activeJob = null;
      var failText = 'Local render failed — use the server render.';
      lastFailure = { nonce: nonce, text: failText };
      paint(job, null, failText, 'err');
      try { console.warn('local render failed', e); } catch (err) {}
      try { document.body.classList.add('lr-fallback-on'); } catch (err) {}
      try {
        if (typeof global.__qcapStartRawUpload === 'function') {
          global.__qcapStartRawUpload();
        }
      } catch (err2) {}
    }
  }

  function readCfg(panel) {
    try {
      var raw = atob(panel.getAttribute('data-cfg') || '');
      return JSON.parse(raw);
    } catch (e) { return null; }
  }

  function tick() {
    try {
      var panel = document.getElementById('qcap-lr');
      if (!panel) {
        missingTicks++;
        if (missingTicks > 16) {
          cancelActive();
          lastFailure = null;
          lastNonce = null;
          if (lastResult) {
            try { URL.revokeObjectURL(lastResult.url); } catch (e) {}
            lastResult = null;
          }
        }
        return;
      }
      missingTicks = 0;
      var nonce = panel.getAttribute('data-nonce') || '';
      if (!nonce) { return; }
      if (nonce !== lastNonce) {
        var cfg = readCfg(panel);
        if (!cfg) { return; }
        lastNonce = nonce;
        startJob(cfg, nonce);
        return;
      }
      if (lastResult && lastResult.nonce === nonce) {
        showResult(lastResult);
        var el = document.getElementById('qcap-lr-status');
        if (el && (el.textContent === 'Ready' || el.textContent === '')) {
          applyPaint(1, lastResult.summary, 'ok');
        }
      } else if (activeJob && activeJob.nonce === nonce) {
        if (activeJob.lastText !== undefined) {
          var el2 = document.getElementById('qcap-lr-status');
          if (el2 && el2.textContent !== activeJob.lastText) {
            applyPaint(activeJob.lastFrac, activeJob.lastText, activeJob.lastKind);
          }
        }
      } else if (lastFailure && lastFailure.nonce === nonce) {
        try { document.body.classList.add('lr-fallback-on'); } catch (e) {}
        var el3 = document.getElementById('qcap-lr-status');
        if (el3 && el3.textContent !== lastFailure.text) {
          applyPaint(null, lastFailure.text, 'err');
        }
      }
    } catch (e) {}
  }

  setInterval(tick, 250);
  try { setTimeout(tick, 0); } catch (e) {}

  global.QcapLocalRender = {
    supported: supported,
    check: check,
    version: 1
  };
})(typeof window !== 'undefined' ? window : this);
