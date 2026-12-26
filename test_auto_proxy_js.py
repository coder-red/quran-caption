"""The browser must hand Streamlit a tiny carrier and stream the real clip
straight to the engine.

This is a runtime bug class a string scan cannot catch. It lifts the shipped
frontend/auto_proxy.js, runs it in Node against a stubbed DOM/fetch, feeds it
a change event the way the browser would, and checks what reached the
uploader versus what went to /engine/media/....
"""
import json
import os
import shutil
import subprocess
import textwrap

import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))

# The stub models: the step-1 uploader (st-key-file_uploader container),
# the fetch calls the script makes (ping + slice uploads), and the file
# objects the DataTransfer path carries.
STUB = textwrap.dedent("""
    var __inputs = [];
    var __changeHandler = null;
    var __created = [];
    var __notes = [];
    var __fetchCalls = [];
    var __fetchBehavior = function (url, opts) {
      return { ok: true, status: 200, json: { ok: true } };
    };
    var __seq = 0;

    function __el(tag) {
      return {
        tagName: tag, style: {}, className: '', id: '', textContent: '',
        type: '', files: null, lastEvent: null, attrs: {},
        parentNode: null, children: [],
        appendChild: function (c) { this.children.push(c); },
        insertBefore: function (c) { this.children.push(c); },
        setAttribute: function (k, v) { this.attrs[k] = v; },
        getAttribute: function (k) { return this.attrs[k] || null; },
        dispatchEvent: function (ev) { this.lastEvent = ev; },
        querySelector: function () { return null; },
        contains: function () { return false; },
        closest: function () { return null; }
      };
    }

    function __input() {
      var e = __el('input');
      e.type = 'file';
      __inputs.push(e);
      return e;
    }

    function __makeFile(name, type, size, parts) {
      var body = parts || new Uint8Array(size);
      return {
        name: name, type: type || 'application/octet-stream', size: size,
        slice: function (a, b) {
          return { name: name, type: this.type, size: b - a, __range: [a, b] };
        },
        text: function () {
          return Promise.resolve(
            typeof body === 'string' ? body : Buffer.from(body).toString('utf8'));
        },
        __parts: body
      };
    }

    var __host = __el('div');
    __host.parentNode = __el('div');
    // The uploader container holds exactly the one step-1 input.
    var __uploaderHost = __el('div');
    __uploaderHost.querySelector = function (sel) {
      if (String(sel).indexOf('input') >= 0) { return __inputs[0] || null; }
      return null;
    };

    var document = {
      addEventListener: function (t, f) { if (t === 'change') { __changeHandler = f; } },
      createElement: function (tag) {
        var e = __el(tag);
        if (tag === 'video') {
          e.removeAttribute = function (k) { delete this.src; };
          e.load = function () {};
          Object.defineProperty(e, 'src', {
            set: function () {
              setTimeout(function () {
                e.duration = 480;
                if (e.onloadedmetadata) { e.onloadedmetadata(); }
              }, 0);
            }
          });
        }
        __created.push(e);
        return e;
      },
      getElementById: function (id) {
        for (var i = 0; i < __created.length; i++) {
          if (__created[i].id === id) { return __created[i]; }
        }
        return null;
      },
      querySelector: function (sel) {
        var s = String(sel);
        if (s.indexOf('st-key-file_uploader') >= 0) { return __uploaderHost; }
        if (s.indexOf('stFileUploader') >= 0) { return __host; }
        return null;
      },
      querySelectorAll: function () { return []; },
      body: __el('body')
    };

    var window = globalThis;
    var URL = {
      createObjectURL: function () { return 'blob:fake'; },
      revokeObjectURL: function () {}
    };
    var TextEncoder = require('util').TextEncoder;
    function File(parts, name, opts) {
      var body = (parts && parts[0]) || '';
      this.name = name;
      this.type = (opts || {}).type || 'application/octet-stream';
      if (body && body.byteLength != null) { this.size = body.byteLength; }
      else if (body && body.size != null) { this.size = body.size; }
      else { this.size = Buffer.byteLength(String(body)); }
      this.__body = body;
    }
    File.prototype.slice = function (a, b) {
      return { name: this.name, type: this.type, size: Math.max(0, b - a), __range: [a, b] };
    };
    File.prototype.text = function () {
      var b = this.__body;
      if (b && typeof b === 'object' && b.__range) { return Promise.resolve(''); }
      if (b instanceof Uint8Array) { return Promise.resolve(Buffer.from(b).toString('utf8')); }
      return Promise.resolve(String(b));
    };
    function DataTransfer() {
      var self = this;
      this.__list = [];
      this.items = { add: function (f) { self.__list.push(f); } };
      Object.defineProperty(this, 'files', { get: function () { return self.__list; } });
    }
    function Event(type, opts) { this.type = type; this.bubbles = !!(opts && opts.bubbles); }
    var setTimeout = require('timers').setTimeout;
    var setInterval = require('timers').setInterval;
    // Poll-until pattern for the async upload chain (fetch -> extraction ->
    // carrier handoff); a fixed sleep races it on slow machines.
    function waitFor(pred, cb, tries) {
      tries = tries === undefined ? 200 : tries;
      if (pred() || tries <= 0) { cb(); return; }
      setTimeout(function () { waitFor(pred, cb, tries - 1); }, 15);
    }
    var fetch = function (url, opts) {
      __fetchCalls.push({ url: String(url), opts: opts || {} });
      var r = __fetchBehavior(String(url), opts || {});
      if (r instanceof Error) { return Promise.reject(r); }
      return Promise.resolve({ ok: !!r.ok, status: r.status || 200,
                               json: function () {
                                 if (typeof r.json === 'function') { return r.json(); }
                                 return Promise.resolve(r.json || {});
                               } });
    };
    var crypto = { randomUUID: function () {
      return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function (c) {
        var r = Math.random() * 16 | 0;
        return (c === 'x' ? r : (r & 0x3 | 0x8)).toString(16);
      });
    } };
""")

VIDEO_DRIVE = textwrap.dedent("""
    function assert(c, msg) {
      if (!c) { console.error('FAIL: ' + msg); process.exit(1); }
    }

    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];

    var encodeCalls = 0;
    window.QcapProxy = {
      buildAudioProxy: function (f, o) {
        encodeCalls++;
        assert(o && o.format === 'ogg_opus', 'opus format');
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'recitation_audio.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: 40000000, ratio: 0.05,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });

    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      var pings = __fetchCalls.filter(function (c) { return /\\/engine\\/media\\/ping/.test(c.url); });
      assert(pings.length === 1, 'exactly one reachability probe');
      var uploads = __fetchCalls.filter(function (c) { return /\\/engine\\/media\\/.+\\/upload/.test(c.url); });
      assert(uploads.length >= 2, 'soundtrack + raw slices must reach the engine, got ' + uploads.length);
      var carrier = MAIN.files && MAIN.files[0];
      assert(carrier && carrier.name === 'caption_carrier.qcap',
             'the uploader must receive the carrier, got ' + (carrier && carrier.name));
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.name === 'recitation.mp4', 'carrier keeps the picked file name');
        assert(doc.is_video === true, 'carrier marks the pick as a video');
        assert(doc.size === 40000000, 'carrier keeps the size');
        assert(doc.media_id && doc.video_media_id, 'carrier carries both engine ids');
        assert(doc.media_id !== doc.video_media_id, 'soundtrack and raw copies are separate ids');
        // the soundtrack id (align) must be the one whose slices finished FIRST
        var aid = doc.media_id;
        var aidCalls = uploads.filter(function (c) { return c.url.indexOf('/media/' + aid + '/') >= 0; });
        var rawCalls = uploads.filter(function (c) { return c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        assert(aidCalls.length >= 1, 'the soundtrack was streamed to the engine');
        assert(rawCalls.length >= 1, 'the raw video was streamed to the engine');
        // The picture moves while the soundtrack is extracted in the browser
        // (the network used to sit idle for the whole extraction); the
        // soundtrack preempts it at a slice boundary, never overlapping it.
        assert(window.__qcapSource && window.__qcapSource.name === 'recitation.mp4',
               'the picked file stays in memory for the Blob preview');
        console.log(JSON.stringify({ ok: true, align: doc.media_id, raw: doc.video_media_id,
                                     slices: uploads.length }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

PREEMPT_DRIVE = textwrap.dedent("""
    // The network must move from the moment of the pick: raw picture slices
    // run while the browser extracts the soundtrack, then the soundtrack
    // preempts at the next slice boundary, and the picture resumes after.
    // Never two uploads in flight. Progress carries speed and ETA.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var __active = 0, __maxActive = 0, __calls = [], __noteSnaps = [];
    var __proxyDoneAt = 0, __firstUploadAt = 0;
    function XMLHttpRequest() {
      this.upload = {};
      this.status = 0;
      this._headers = {};
    }
    XMLHttpRequest.prototype.open = function (method, url) {
      this._method = method; this._url = String(url);
    };
    XMLHttpRequest.prototype.setRequestHeader = function (k, v) { this._headers[k] = v; };
    XMLHttpRequest.prototype.send = function (body) {
      var self = this;
      if (!__firstUploadAt) { __firstUploadAt = Date.now(); }
      __calls.push({ url: self._url, body: body, t: Date.now() });
      __active++;
      if (__active > __maxActive) { __maxActive = __active; }
      var total = (body && body.size) || 0;
      setTimeout(function () {
        if (self.upload && self.upload.onprogress) {
          self.upload.onprogress({ lengthComputable: true, loaded: Math.floor(total / 2), total: total });
          var n = document.getElementById('qcap-proxy-note');
          __noteSnaps.push(n ? n.textContent : '');
        }
      }, 60);
      setTimeout(function () {
        if (self.upload && self.upload.onprogress) {
          self.upload.onprogress({ lengthComputable: true, loaded: total, total: total });
          var n = document.getElementById('qcap-proxy-note');
          __noteSnaps.push(n ? n.textContent : '');
        }
        __active--;
        self.status = 200;
        if (self.onload) { self.onload(); }
      }, 120);
    };
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    window.QcapProxy = {
      buildAudioProxy: function (f, o) {
        return new Promise(function (res) {
          setTimeout(function () {
            __proxyDoneAt = Date.now();
            res({
              file: new File([new Uint8Array(500000)], 'recitation.ogg', { type: 'audio/ogg' }),
              bytes: 500000, originalBytes: 40000000, ratio: 0.0125,
              format: 'ogg_opus', durationSec: 480
            });
          }, 250);
        });
      }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      var n = document.getElementById('qcap-proxy-note');
      return n && /Video ready/.test(n.textContent || '');
    }, function () {
      var carrier = MAIN.files && MAIN.files[0];
      assert(carrier && carrier.name === 'caption_carrier.qcap', 'carrier handed over');
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.media_id !== doc.video_media_id, 'separate soundtrack and raw ids');
        var raw = __calls.filter(function (c) { return c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        var aud = __calls.filter(function (c) { return c.url.indexOf('/media/' + doc.media_id + '/') >= 0; });
        assert(raw.length >= 2, 'raw picture slices must stream, got ' + raw.length);
        assert(aud.length === 1, 'one soundtrack slice, got ' + aud.length);
        assert(__maxActive === 1, 'never two uploads in flight, max=' + __maxActive);
        assert(__firstUploadAt && __firstUploadAt <= __proxyDoneAt,
               'picture upload must start before the soundtrack extraction finishes');
        var audIdx = __calls.indexOf(aud[0]);
        var rawBefore = __calls.slice(0, audIdx).filter(function (c) {
          return c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        var rawAfter = __calls.slice(audIdx + 1).filter(function (c) {
          return c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        assert(rawBefore.length >= 1, 'picture moved during extraction');
        assert(rawAfter.length >= 1, 'picture resumed after the soundtrack');
        // The raw slices must cover every byte exactly once, in order.
        var pos = 0;
        raw.forEach(function (c) {
          var off = Number((/offset=(\\d+)/.exec(c.url) || [])[1]);
          assert(off === pos, 'raw slices contiguous: expected ' + pos + ', got ' + off);
          pos += c.body.size;
        });
        assert(pos === 40000000, 'raw slices cover the whole file, got ' + pos);
        var shown = __noteSnaps.filter(function (t) { return /MB\\/s|KB\\/s/.test(t) && /left/.test(t); });
        assert(shown.length >= 1, 'progress note must show speed and ETA, saw ' + JSON.stringify(__noteSnaps.slice(0, 8)));
        console.log(JSON.stringify({ ok: true, calls: __calls.length, raw: raw.length }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    }, 4000);
""")

RESUME_ON_409_DRIVE = textwrap.dedent("""
    // A slice that dropped mid-body leaves partial bytes on the engine; the
    // 409 answer must resume from the engine's real size, not from zero.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('clip.mp3', 'audio/mpeg', 3000000)];
    var uploads = [];
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) { return { ok: true, status: 200, json: { ok: true } }; }
      if (/\\/status$/.test(url)) {
        return { ok: true, status: 200, json: { size: 1500000, total: 3000000, complete: false } };
      }
      if (/\\/upload/.test(url)) {
        uploads.push(url);
        if (uploads.length === 1) { return { ok: false, status: 409 }; }
        return { ok: true, status: 200 };
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () { return uploads.length >= 2; }, function () {
      setTimeout(function () {
        var offs = uploads.map(function (u) { return Number((/offset=(\\d+)/.exec(u) || [])[1]); });
        assert(offs.length === 2, 'exactly one resume slice, got ' + JSON.stringify(offs));
        assert(offs[0] === 0 && offs[1] === 1500000,
               'must resume at the engine size after 409, got ' + JSON.stringify(offs));
        var ups = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        var body = ups[ups.length - 1].opts.body;
        assert(body && body.size === 1500000, 'resumed slice covers the rest of the file');
        console.log(JSON.stringify({ ok: true, offs: offs }));
      }, 60);
    }, 4000);
""")

SAVED_STATE_DRIVE = textwrap.dedent("""
    // Re-picking the same file after a reload must reuse the finished engine
    // copy (same id, zero bytes re-sent) instead of uploading it again.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var __store = {};
    var sessionStorage = {
      getItem: function (k) { return Object.prototype.hasOwnProperty.call(__store, k) ? __store[k] : null; },
      setItem: function (k, v) { __store[k] = String(v); },
      removeItem: function (k) { delete __store[k]; }
    };
    var MAIN = __input();
    MAIN.files = [__makeFile('lecture.mp3', 'audio/mpeg', 3000000)];
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap'
        && __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); }).length >= 1;
    }, function () {
      var carrier1 = MAIN.files[0];
      carrier1.text().then(function (txt1) {
        var doc1 = JSON.parse(txt1);
        assert(doc1.media_id, 'first pick got an engine id');
        var uploads1 = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); }).length;
        var FILE2 = __makeFile('lecture.mp3', 'audio/mpeg', 3000000);
        MAIN.files = [FILE2];
        __fetchBehavior = function (url) {
          if (/\\/engine\\/media\\/ping/.test(url)) { return { ok: true, status: 200, json: { ok: true } }; }
          if (/\\/status$/.test(url)) {
            return { ok: true, status: 200, json: { size: 3000000, total: 3000000, complete: true } };
          }
          return { ok: true, status: 200 };
        };
        __changeHandler({ target: MAIN, stopPropagation: function () {},
                          stopImmediatePropagation: function () {} });
        waitFor(function () {
          return MAIN.files && MAIN.files[0] && MAIN.files[0] !== carrier1
            && MAIN.files[0].name === 'caption_carrier.qcap';
        }, function () {
          MAIN.files[0].text().then(function (txt2) {
            var doc2 = JSON.parse(txt2);
            assert(doc2.media_id === doc1.media_id,
                   'second pick must reuse the saved engine id: ' + doc2.media_id + ' vs ' + doc1.media_id);
            var uploads2 = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); }).length;
            assert(uploads2 === uploads1,
                   'finished copy must not be re-sent, got ' + uploads2 + ' vs ' + uploads1);
            var statuses = __fetchCalls.filter(function (c) { return /\\/status$/.test(c.url); });
            assert(statuses.length >= 1 && statuses[statuses.length - 1].url.indexOf(doc1.media_id) >= 0,
                   'the saved id was checked on the engine');
            console.log(JSON.stringify({ ok: true, id: doc1.media_id }));
          }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
        });
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

EXTRACTION_FAILURE_DRIVE = textwrap.dedent("""
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('broken.mp4', 'video/mp4', 40000000)];
    window.QcapProxy = {
      buildAudioProxy: function () { return Promise.reject(new Error('no WebCodecs')); }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      var carrier = MAIN.files && MAIN.files[0];
      assert(carrier && carrier.name === 'caption_carrier.qcap', 'carrier handed over');
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.media_id === doc.video_media_id,
               'without extraction the captions align on the raw upload');
        var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        assert(uploads.length >= 1, 'raw bytes were streamed');
        console.log(JSON.stringify({ ok: true, align: doc.media_id }));
      });
    });
""")

ENGINE_DOWN_DRIVE = textwrap.dedent("""
    // A big clip must NOT be handed to Streamlit's uploader when the engine is
    // down: Streamlit buffers the whole body in the 512MB host's RAM (OOM).
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    window.__qcapEnginePingRetries = 0;
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) { return new Error('connection refused'); }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      var handed = MAIN.files && MAIN.files[0];
      assert(handed && handed.name === 'caption_carrier.qcap',
             'big clip with no engine must be refused via carrier, not handed to Streamlit');
      handed.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.too_large === true, 'refusal carrier must be flagged too_large');
        assert(/unavailable/i.test(doc.error || ''),
               'carrier carries a clear error, got ' + doc.error);
        var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        assert(uploads.length === 0, 'no bytes may stream when the engine is down');
        console.log(JSON.stringify({ ok: true, refused: true }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

SMALL_ENGINE_DOWN_DRIVE = textwrap.dedent("""
    // Small files still work through Streamlit's uploader in plain local dev.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('small.mp4', 'video/mp4', 3000000)];
    window.__qcapEnginePingRetries = 0;
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) { return new Error('connection refused'); }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      var n = document.getElementById('qcap-proxy-note');
      return __fetchCalls.length >= 1 && MAIN.files[0] && n
        && /Standard upload/.test(n.textContent || '');
    }, function () {
      var handed = MAIN.files && MAIN.files[0];
      assert(handed && handed.name === 'small.mp4',
             'a small clip with no engine still goes through Streamlit in local dev');
      var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
      assert(uploads.length === 0, 'no bytes may stream when the engine is down');
      console.log(JSON.stringify({ ok: true, handed: handed.name }));
    });
""")

ENGINE_HTML_DRIVE = textwrap.dedent("""
    // A host without the proxy answers /engine/media/ping with the app's
    // HTML page (HTTP 200). It must NOT pass the probe — that would send
    // uploads to a route that does not exist, and handing big files to
    // Streamlit's uploader is the OOM.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    window.__qcapEnginePingRetries = 0;
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) {
        return { ok: true, status: 200,
                 json: function () { return Promise.reject(new Error('Unexpected token <')); } };
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      var handed = MAIN.files && MAIN.files[0];
      assert(handed && handed.name === 'caption_carrier.qcap',
             'big clip on a proxyless host must be refused, not handed to Streamlit');
      handed.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.too_large === true, 'refusal carrier must be flagged too_large');
        var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        assert(uploads.length === 0, 'no bytes may stream without the engine route');
        console.log(JSON.stringify({ ok: true, refused: true }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

AUDIO_DRIVE = textwrap.dedent("""
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('lecture.mp3', 'audio/mpeg', 3000000)];
    var proxied = false;
    window.QcapProxy = { buildAudioProxy: function () { proxied = true;
      return Promise.resolve({ file: MAIN.files[0], bytes: 3000000 }); } };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      assert(!proxied, 'small audio skips the soundtrack detour');
      var carrier = MAIN.files && MAIN.files[0];
      assert(carrier && carrier.name === 'caption_carrier.qcap', 'carrier handed over');
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.is_video === false, 'audio is not a video');
        assert(doc.video_media_id === null, 'audio has no picture for the burn-in');
        assert(doc.media_id, 'the raw stream id is the align id');
        var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        assert(uploads.length === 1, 'one slice for 3MB, got ' + uploads.length);
        console.log(JSON.stringify({ ok: true, align: doc.media_id }));
      });
    });
""")

TOO_LARGE_DRIVE = textwrap.dedent("""
    var MAIN = __input();
    MAIN.files = [__makeFile('huge.mp4', 'video/mp4', 900 * 1024 * 1024)];
    window.__qcapMaxBytes = 100 * 1024 * 1024;
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () { return MAIN.files && MAIN.files[0]; }, function () {
      var carrier = MAIN.files && MAIN.files[0];
      var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        if (!doc.too_large) { console.error('FAIL: oversized pick must be flagged'); process.exit(1); }
        if (uploads.length !== 0) { console.error('FAIL: nothing may stream past the cap'); process.exit(1); }
        console.log(JSON.stringify({ ok: true }));
      });
    });
""")

BIG_LOCAL_VIDEO_DRIVE = textwrap.dedent("""
    // A video over the raw-upload cap must NOT be rejected when the browser
    // renders it locally: the picture stays on this machine and only the
    // small extracted soundtrack is uploaded to the engine.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    var BIG = 150 * 1024 * 1024;
    MAIN.files = [__makeFile('huge.mp4', 'video/mp4', BIG)];
    window.__qcapMaxBytes = 100 * 1024 * 1024;
    window.QcapLocalRender = { check: function () { return Promise.resolve(true); } };
    window.QcapProxy = {
      buildAudioProxy: function (f, o) {
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'a.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: BIG, ratio: 0.013,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      var n = document.getElementById('qcap-proxy-note');
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap'
        && n && /Audio ready/.test(n.textContent || '');
    }, function () {
      var carrier = MAIN.files && MAIN.files[0];
      assert(carrier && carrier.name === 'caption_carrier.qcap',
             'big locally-rendered video must reach the uploader as a carrier');
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(!doc.too_large, 'big local-render video must not be flagged too_large');
        assert(doc.local_render === true, 'carrier asks for local rendering');
        assert(doc.size === BIG, 'carrier keeps the real size');
        var uploads = __fetchCalls.filter(function (c) { return c.url.indexOf('/upload') >= 0; });
        var raw = uploads.filter(function (c) { return c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        var aud = uploads.filter(function (c) { return c.url.indexOf('/media/' + doc.media_id + '/') >= 0; });
        assert(aud.length === 1, 'only the soundtrack was uploaded, got ' + aud.length);
        assert(raw.length === 0, 'the raw picture must stay local, got ' + raw.length + ' slices');
        console.log(JSON.stringify({ ok: true, aud: aud.length }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    }, 4000);
""")

BIG_AUDIO_DRIVE = textwrap.dedent("""
    // Audio always streams raw for alignment, so the cap still applies.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('lecture.mp3', 'audio/mpeg', 2 * 1024 * 1024)];
    window.__qcapMaxBytes = 1024 * 1024;
    window.QcapLocalRender = { check: function () { return Promise.resolve(true); } };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () { return MAIN.files && MAIN.files[0]; }, function () {
      var carrier = MAIN.files && MAIN.files[0];
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.too_large === true, 'oversized audio must be flagged too_large');
        var uploads = __fetchCalls.filter(function (c) { return c.url.indexOf('/upload') >= 0; });
        assert(uploads.length === 0, 'nothing may stream past the cap');
        console.log(JSON.stringify({ ok: true }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

BIG_LOCAL_EXTRACT_FAIL_DRIVE = textwrap.dedent("""
    // A big local-render video whose soundtrack cannot be extracted must
    // show a clear error instead of streaming the huge raw file.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    var BIG = 150 * 1024 * 1024;
    MAIN.files = [__makeFile('huge.mp4', 'video/mp4', BIG)];
    window.__qcapMaxBytes = 100 * 1024 * 1024;
    window.QcapLocalRender = { check: function () { return Promise.resolve(true); } };
    window.QcapProxy = {
      buildAudioProxy: function () { return Promise.reject(new Error('clip too long to extract')); }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      MAIN.files[0].text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.too_large === true, 'must not hand over an oversized raw fallback');
        assert(/extract/i.test(doc.error || ''), 'carrier carries a clear error, got ' + doc.error);
        var uploads = __fetchCalls.filter(function (c) { return c.url.indexOf('/upload') >= 0; });
        assert(uploads.length === 0, 'no raw bytes may stream past the cap');
        console.log(JSON.stringify({ ok: true, error: doc.error }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

BIG_LOCAL_ENGINE_DOWN_DRIVE = textwrap.dedent("""
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('huge.mp4', 'video/mp4', 150 * 1024 * 1024)];
    window.__qcapMaxBytes = 100 * 1024 * 1024;
    window.__qcapEnginePingRetries = 0;
    window.QcapLocalRender = { check: function () { return Promise.resolve(true); } };
    window.QcapProxy = { buildAudioProxy: function () { return Promise.reject(new Error('x')); } };
    __fetchBehavior = function (url) {
      if (url.indexOf('/engine/media/ping') >= 0) { return new Error('connection refused'); }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () { return __fetchCalls.length >= 1 && MAIN.files[0]; }, function () {
      var handed = MAIN.files && MAIN.files[0];
      handed.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.too_large === true,
               'an oversized clip must not be handed to the legacy uploader when the engine is down');
        console.log(JSON.stringify({ ok: true }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

RESTART_ON_409_DRIVE = textwrap.dedent("""
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('clip.mp3', 'audio/mpeg', 3000000)];
    var seen409 = 0;
    __fetchBehavior = function (url, opts) {
      if (/\\/engine\\/media\\/ping/.test(url)) { return { ok: true, status: 200, json: { ok: true } }; }
      if (/\\/upload/.test(url) && url.indexOf('offset=0') >= 0 && seen409 < 2) {
        seen409++;
        return { ok: false, status: 409 };
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return seen409 >= 2 && __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); }).length >= 3;
    }, function () {
      assert(seen409 >= 2, 'the two 409s were answered');
      var offsets = __fetchCalls
        .filter(function (c) { return /\\/upload/.test(c.url); })
        .map(function (c) { return (/offset=(\\d+)/.exec(c.url) || [])[1]; });
      assert(offsets[offsets.length - 1] === '0', 'after 409s the stream restarts at 0');
      console.log(JSON.stringify({ ok: true, calls: offsets.length }));
    });
""")


PING_LATE_DRIVE = textwrap.dedent("""
    // The engine boots lazily on a cold instance; the first pings fail.
    // The retry window must still land the pick in direct mode.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    var PING = 0;
    window.QcapProxy = {
      buildAudioProxy: function () {
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'a.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: 40000000, ratio: 0.05,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) {
        PING++;
        if (PING < 3) { return new Error('engine not up yet'); }
        return { ok: true, status: 200, json: { ok: true } };
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      assert(PING >= 3, 'the preflight must retry the engine, pings=' + PING);
      var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
      assert(uploads.length >= 1, 'the direct stream must run after the engine comes up');
      console.log(JSON.stringify({ ok: true, pings: PING }));
    }, 4000);
""")

EXTRACT_BEFORE_PING_DRIVE = textwrap.dedent("""
    // On a cold host the engine ping retries while it boots. The browser must
    // decode/encode the soundtrack during that wait instead of sitting idle
    // until the engine answers.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    var PING = 0, pingOkAt = 0, proxyAt = 0;
    window.QcapProxy = {
      buildAudioProxy: function () {
        proxyAt = Date.now();
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'a.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: 40000000, ratio: 0.05,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) {
        PING++;
        if (PING < 2) { return new Error('engine not up yet'); }
        pingOkAt = Date.now();
        return { ok: true, status: 200, json: { ok: true } };
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      assert(PING >= 2, 'the preflight must retry the engine, pings=' + PING);
      assert(proxyAt > 0, 'the soundtrack extraction must run');
      assert(proxyAt < pingOkAt,
             'extraction must start before the engine ping resolves: ' + proxyAt + ' vs ' + pingOkAt);
      console.log(JSON.stringify({ ok: true, pings: PING }));
    }, 4000);
""")

ENGINE_BOOTING_PING_DRIVE = textwrap.dedent("""
    // The page now loads before the child engine finishes booting: the
    // embedded proxy answers 502 {"ok":false} until it is up. That must be
    // retried even when the generic ping-retry budget is zero, so an early
    // pick still lands in direct mode instead of the legacy uploader.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    window.__qcapEnginePingRetries = 0;
    window.__qcapEngineBootRetries = 2;
    var PING = 0;
    window.QcapProxy = {
      buildAudioProxy: function () {
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'a.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: 40000000, ratio: 0.05,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) {
        PING++;
        if (PING < 3) { return { ok: false, status: 502, json: { ok: false } }; }
        return { ok: true, status: 200, json: { ok: true } };
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      assert(PING >= 3, 'the booting engine must be retried, pings=' + PING);
      var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
      assert(uploads.length >= 1, 'the direct stream must run once the engine boots');
      console.log(JSON.stringify({ ok: true, pings: PING }));
    }, 4000);
""")

BOOT_RETRY_DRIVE = textwrap.dedent("""
    // The free host restarts the engine child mid-transfer: the embedded
    // proxy answers 502 while it boots. The slice must be retried, not
    // abandoned with "please pick the file again".
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('clip.mp3', 'audio/mpeg', 3000000)];
    var boot = 0;
    __fetchBehavior = function (url) {
      if (/\\/engine\\/media\\/ping/.test(url)) { return { ok: true, status: 200, json: { ok: true } }; }
      if (/\\/upload/.test(url)) {
        boot++;
        if (boot <= 3) { return { ok: false, status: 502 }; }
      }
      return { ok: true, status: 200 };
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () { return boot >= 4; }, function () {
      assert(boot >= 4, 'the 502s must be retried, got ' + boot);
      var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
      var offsets = uploads.map(function (c) { return (/offset=(\\d+)/.exec(c.url) || [])[1]; });
      assert(new Set(offsets).size === 1 && offsets[0] === '0',
             'a boot retry resends the SAME slice at the same offset: ' + offsets);
      assert(uploads[uploads.length - 1].opts.body !== undefined, 'the slice was retried with its body');
      console.log(JSON.stringify({ ok: true, attempts: boot }));
    }, 4000);
""")


LOCAL_RENDER_DRIVE = textwrap.dedent("""
    // With WebCodecs available the picture stays in the browser: only the
    // soundtrack is uploaded, the carrier asks for local rendering, and the
    // raw upload is deferred until the local renderer fails and asks for it.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    window.QcapLocalRender = { check: function () { return Promise.resolve(true); } };
    window.QcapProxy = {
      buildAudioProxy: function (f, o) {
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'a.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: 40000000, ratio: 0.05,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      var carrier = MAIN.files[0];
      carrier.text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.local_render === true, 'carrier asks for local rendering');
        assert(doc.media_id && doc.video_media_id && doc.media_id !== doc.video_media_id,
               'audio id aligns, raw id is reserved for fallback');
        var uploads = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        var rawBefore = uploads.filter(function (c) {
          return c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        var aud = uploads.filter(function (c) {
          return c.url.indexOf('/media/' + doc.media_id + '/') >= 0; });
        assert(aud.length === 1, 'the soundtrack was uploaded, got ' + aud.length);
        assert(rawBefore.length === 0, 'the raw picture must NOT upload, got ' + rawBefore.length);
        assert(typeof window.__qcapStartRawUpload === 'function', 'fallback trigger exists');
        // The server fallback pulls the raw clip only when asked.
        window.__qcapStartRawUpload();
        waitFor(function () {
          return __fetchCalls.filter(function (c) {
            return /\\/upload/.test(c.url) && c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0;
          }).length >= 3;
        }, function () {
          var raw = __fetchCalls.filter(function (c) {
            return /\\/upload/.test(c.url) && c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0;
          });
          var pos = 0;
          raw.forEach(function (c) {
            var off = Number((/offset=(\\d+)/.exec(c.url) || [])[1]);
            assert(off === pos, 'fallback slices contiguous: expected ' + pos + ', got ' + off);
            pos += c.opts.body.size;
          });
          assert(pos === 40000000, 'fallback covers the whole file, got ' + pos);
          console.log(JSON.stringify({ ok: true, audio: aud.length, fallback: raw.length }));
        });
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

LOCAL_RENDER_UNSUPPORTED_DRIVE = textwrap.dedent("""
    // A browser without WebCodecs keeps the old behaviour: raw + soundtrack
    // upload, no local_render flag, no deferred fallback.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('recitation.mp4', 'video/mp4', 40000000)];
    window.QcapLocalRender = { check: function () { return Promise.reject(new Error('nope')); } };
    window.QcapProxy = {
      buildAudioProxy: function () {
        return Promise.resolve({
          file: new File([new Uint8Array(2000000)], 'a.ogg', { type: 'audio/ogg' }),
          bytes: 2000000, originalBytes: 40000000, ratio: 0.05,
          format: 'ogg_opus', durationSec: 480
        });
      }
    };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      MAIN.files[0].text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.local_render === false, 'unsupported browser must not skip the raw upload');
        var raw = __fetchCalls.filter(function (c) {
          return /\\/upload/.test(c.url) && c.url.indexOf('/media/' + doc.video_media_id + '/') >= 0; });
        assert(raw.length >= 1, 'raw picture still streams for the server render');
        console.log(JSON.stringify({ ok: true, raw: raw.length }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")

LOCAL_RENDER_SMALL_VIDEO_DRIVE = textwrap.dedent("""
    // A small video (no audio extraction) still uploads for alignment, but
    // the browser can burn the MP4 locally at full resolution.
    function assert(c, msg) { if (!c) { console.error('FAIL: ' + msg); process.exit(1); } }
    var MAIN = __input();
    MAIN.files = [__makeFile('small.mp4', 'video/mp4', 2000000)];
    window.QcapLocalRender = { check: function () { return Promise.resolve(true); } };
    __changeHandler({ target: MAIN, stopPropagation: function () {},
                      stopImmediatePropagation: function () {} });
    waitFor(function () {
      return MAIN.files && MAIN.files[0] && MAIN.files[0].name === 'caption_carrier.qcap';
    }, function () {
      MAIN.files[0].text().then(function (txt) {
        var doc = JSON.parse(txt);
        assert(doc.local_render === true, 'small video still gets local render');
        assert(doc.media_id === doc.video_media_id, 'alignment uses the raw upload');
        var ups = __fetchCalls.filter(function (c) { return /\\/upload/.test(c.url); });
        assert(ups.length === 1, 'small video uploaded for alignment, got ' + ups.length);
        console.log(JSON.stringify({ ok: true }));
      }).catch(function (e) { console.error('FAIL: ' + e); process.exit(1); });
    });
""")


def _script(drive: str) -> str:
    with open(os.path.join(ROOT, "frontend", "auto_proxy.js"), encoding="utf-8") as f:
        js = f.read()
    return STUB + js + "\n" + drive


def _run(tmp_path, name: str, drive: str) -> dict:
    path = tmp_path / name
    path.write_text(_script(drive), encoding="utf-8")
    out = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, (out.stdout[-2000:], out.stderr[-2000:])
    line = [l for l in out.stdout.strip().splitlines() if l.startswith("{")][-1]
    return json.loads(line)


node_only = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@node_only
def test_video_streams_to_engine_and_carrier_goes_to_streamlit(tmp_path):
    assert _run(tmp_path, "video.js", VIDEO_DRIVE)["ok"]


@node_only
def test_extraction_failure_aligns_on_the_raw_upload(tmp_path):
    assert _run(tmp_path, "extractfail.js", EXTRACTION_FAILURE_DRIVE)["ok"]


@node_only
def test_without_an_engine_a_big_file_is_refused_not_buffered_by_streamlit(tmp_path):
    assert _run(tmp_path, "engine_down.js", ENGINE_DOWN_DRIVE)["ok"]


@node_only
def test_without_an_engine_a_small_file_still_works_locally(tmp_path):
    assert _run(tmp_path, "engine_down_small.js", SMALL_ENGINE_DOWN_DRIVE)["ok"]


@node_only
def test_a_proxyless_host_refuses_big_files_instead_of_buffering_them(tmp_path):
    assert _run(tmp_path, "engine_html.js", ENGINE_HTML_DRIVE)["ok"]


@node_only
def test_small_audio_streams_raw_without_extraction(tmp_path):
    assert _run(tmp_path, "audio.js", AUDIO_DRIVE)["ok"]


@node_only
def test_oversized_pick_streams_nothing(tmp_path):
    assert _run(tmp_path, "toobig.js", TOO_LARGE_DRIVE)["ok"]


@node_only
def test_big_video_with_local_render_skips_the_raw_size_cap(tmp_path):
    res = _run(tmp_path, "biglocal.js", BIG_LOCAL_VIDEO_DRIVE)
    assert res["ok"] and res["aud"] == 1


@node_only
def test_oversized_audio_is_still_rejected(tmp_path):
    assert _run(tmp_path, "bigaudio.js", BIG_AUDIO_DRIVE)["ok"]


@node_only
def test_big_local_video_that_cannot_extract_audio_shows_an_error(tmp_path):
    assert _run(tmp_path, "bigfail.js", BIG_LOCAL_EXTRACT_FAIL_DRIVE)["ok"]


@node_only
def test_big_clip_is_not_handed_to_streamlit_when_the_engine_is_down(tmp_path):
    assert _run(tmp_path, "bigdown.js", BIG_LOCAL_ENGINE_DOWN_DRIVE)["ok"]


@node_only
def test_a_late_engine_still_lands_direct(tmp_path):
    assert _run(tmp_path, "late.js", PING_LATE_DRIVE)["ok"]


@node_only
def test_soundtrack_extraction_starts_before_the_engine_ping_resolves(tmp_path):
    assert _run(tmp_path, "extractping.js", EXTRACT_BEFORE_PING_DRIVE)["ok"]


@node_only
def test_a_booting_engine_502_is_retried_even_without_generic_ping_retries(tmp_path):
    assert _run(tmp_path, "booting.js", ENGINE_BOOTING_PING_DRIVE)["ok"]


@node_only
def test_offset_mismatch_restarts_the_stream(tmp_path):
    assert _run(tmp_path, "restart.js", RESTART_ON_409_DRIVE)["ok"]


@node_only
def test_engine_restart_mid_upload_retries_the_slice(tmp_path):
    assert _run(tmp_path, "boot.js", BOOT_RETRY_DRIVE)["ok"]


@node_only
def test_picture_streams_during_extraction_and_soundtrack_preempts(tmp_path):
    assert _run(tmp_path, "preempt.js", PREEMPT_DRIVE)["ok"]


@node_only
def test_409_resumes_from_the_engines_actual_size(tmp_path):
    assert _run(tmp_path, "resume409.js", RESUME_ON_409_DRIVE)["ok"]


@node_only
def test_repicking_the_same_file_reuses_the_finished_copy(tmp_path):
    assert _run(tmp_path, "saved.js", SAVED_STATE_DRIVE)["ok"]


@node_only
def test_local_render_skips_the_raw_upload_and_defers_the_fallback(tmp_path):
    res = _run(tmp_path, "local.js", LOCAL_RENDER_DRIVE)
    assert res["ok"] and res["audio"] == 1 and res["fallback"] == 3


@node_only
def test_local_render_falls_back_to_the_old_upload_when_unsupported(tmp_path):
    assert _run(tmp_path, "local_unsupported.js", LOCAL_RENDER_UNSUPPORTED_DRIVE)["ok"]


@node_only
def test_small_video_still_offers_local_render(tmp_path):
    assert _run(tmp_path, "local_small.js", LOCAL_RENDER_SMALL_VIDEO_DRIVE)["ok"]


def test_app_exempts_local_render_from_the_raw_size_cap():
    with open(os.path.join(ROOT, "frontend", "app.py"), encoding="utf-8") as f:
        src = f.read()
    assert 'keep_local = bool(carrier and carrier.get("local_render"))' in src
    assert "if big > MAX_SIZE and not keep_local:" in src
    assert 'carrier.get("error") or f"Max' in src


def test_local_renderer_is_injected_before_the_uploader_script():
    # The local burn-in binds once from the step-1 card; auto_proxy.js asks it
    # first, so it must be injected ahead of the uploader script.
    with open(os.path.join(ROOT, "frontend", "app.py"), encoding="utf-8") as f:
        src = f.read()
    assert '_read_asset("local_render.js")' in src
    assert src.index('_read_asset("local_render.js")') < src.index('_read_asset("auto_proxy.js")')
