/* Web Worker: تحميل الموديل + كل التحليل هنا (NeMo FastConformer CTC). */
importScripts('vendor/ort/ort.min.js', 'ctc.js');

const MODEL_CACHE = 'tasmee-model-v1';
const LEGACY_CACHES = ['tasmee-model-v2'];
const EXPECT = 131652544;
const HF = 'https://huggingface.co/shahlarious/next-ayah-models/resolve/main/nvidia-fastconformer-ar/';
const FILES = { model: HF + 'model.int8.onnx', tokens: HF + 'tokens.txt' };

let sess = null, tokMap = null, ready = false, gen = 0;

function say(type, extra) { self.postMessage(Object.assign({ type }, extra || {})); }

let modelBytes = 0, modelFromCache = false, t0 = 0;

function fetchT(url, opts, ms) {
  return new Promise(function (resolve, reject) {
    var c = new AbortController();
    var t = setTimeout(function () { c.abort(); reject(new Error('السيرفر مش بيرد (' + Math.round(ms / 1000) + 'ث)')); }, ms);
    fetch(url, Object.assign({}, opts || {}, { signal: c.signal })).then(function (r) { clearTimeout(t); resolve(r); }, function (e) { clearTimeout(t); reject(e); });
  });
}



// تنزيل بثّي: المؤشر بيتحرك كل ثانية، والمهلة على السكوت مش على الوقت الكلي
async function fetchStream(u, idleMs, onBytes) {
  const c = new AbortController();
  let timer = setTimeout(function () { c.abort(); }, idleMs);
  let res;
  try { res = await fetch(u, { signal: c.signal }); }
  catch (e) { clearTimeout(timer); throw new Error('السيرفر مش بيرد (' + Math.round(idleMs / 1000) + 'ث)'); }
  if (!res.ok) { clearTimeout(timer); throw new Error('HTTP ' + res.status); }
  const len = Number(res.headers.get('content-length') || 0);
  const reader = res.body.getReader();
  const chunks = []; let off = 0;
  try {
    for (;;) {
      clearTimeout(timer); timer = setTimeout(function () { c.abort(); }, idleMs);
      const r = await reader.read();
      if (r.done) break;
      chunks.push(r.value); off += r.value.length;
      if (onBytes) onBytes(off, len);
    }
  } catch (e) { clearTimeout(timer); throw new Error('انقطع (' + Math.round(off / 1048576) + ' ميجا)'); }
  clearTimeout(timer);
  const buf = new Uint8Array(off); let o = 0;
  for (const ch of chunks) { buf.set(ch, o); o += ch.length; }
  return buf;
}

async function sha256hex(buf) {
  const h = await crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(h)).map(function (b) { return b.toString(16).padStart(2, '0'); }).join('');
}

// تنزيل الموديل من نفس هوست التطبيق — ١٦ جزء + تحقق hash لكل جزء + استكمال
async function downloadLocalChunks(url, label, part) {
  // كاش الموديل — لازم نفتحه هنا؛ من غير كده المرجع كان بيوقع ويرجع لـHuggingFace
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); } catch (e) { cache = null; }
  const base = new URL('model/', self.location.href).href;
  const manRes = await fetchT(base + 'model_manifest.json', {}, 20000);
  if (!manRes.ok) throw new Error('manifest HTTP ' + manRes.status);
  const man = await manRes.json();
  const total = man.total;
  let had = 0;
  const out = new Uint8Array(total);
  say('log', { kind: 'model', msg: 'downloadModel(local, parts=' + man.count + ', size=' + Math.round(total / 1048576) + 'MB) → start' });
  for (let i = 0; i < man.count; i++) {
    const p = man.parts[i];
    const off = i * man.chunk;
    const ck = url + '?tasmee_local=' + p.name;
    let bytes = null;
    if (cache) {
      const hit = await cache.match(ck, { ignoreVary: true });
      if (hit) { try { bytes = new Uint8Array(await hit.arrayBuffer()); } catch (e) { bytes = null; } }
      if (bytes && bytes.length !== p.size) bytes = null;
    }
    if (bytes) had += bytes.length;
    else {
      let lastErr = null;
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          const t0 = Date.now();
          let lastTick = 0;
          bytes = await fetchStream(base + p.name, 30000, function (got, len) {
            const now = Date.now();
            if (now - lastTick < 900) return;
            lastTick = now;
            const mb = (got / 1048576);
            const bps = got / Math.max(0.5, (now - t0) / 1000);
            const doneAll = off + got;
            const left = total - doneAll;
            const etaMin = bps > 0 ? Math.ceil(left / bps / 60) : 0;
            say('progress', {
              msg: 'تنزيل الموديل ' + mb.toFixed(1) + ' من ٨ ميجا (جزء ' + (i + 1) + '/' + man.count + ') · ' + Math.round(bps / 1024) + ' ك.ب/ث · باقي ' + etaMin + ' دقيقة',
              pct: Math.min(0.88, part + (doneAll / total) * 0.85)
            });
          });
          if (bytes.length !== p.size) throw new Error('حجم الجزء ' + bytes.length + ' بدل ' + p.size);
          const h = await sha256hex(bytes);
          if (h !== p.sha256) throw new Error('hash الجزء ' + (i + 1) + ' غلط');
          lastErr = null;
          break;
        } catch (e) {
          lastErr = e;
          say('log', { kind: 'model', msg: 'fail(part ' + (i + 1) + '/' + man.count + ', attempt=' + attempt + ') → ' + (e && e.message || e) });
          say('retry', { attempt: attempt, part: i + 1, of: man.count, msg: (e && e.message) || String(e) });
          if (attempt < 3) await new Promise(function (r) { setTimeout(r, attempt * 1200); });
        }
      }
      if (lastErr) throw lastErr;
      if (cache) { try { await cache.put(ck, new Response(bytes.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) {} }
    }
    out.set(bytes.subarray(0, Math.min(bytes.length, total - off)), off);
    const gotMb = Math.round((off + bytes.length) / 1048576);
    if (i === 0 || i === man.count - 1 || (i + 1) % 4 === 0) say('log', { kind: 'model', msg: 'downloadModel(local part=' + (i + 1) + '/' + man.count + ') → ' + gotMb + 'MB' });
    say('progress', { msg: 'تنزيل الموديل ' + gotMb + ' من ١٢٦ ميجا' + (had ? ' (بيكمّل)' : ''), pct: Math.min(0.88, part + ((off + bytes.length) / total) * 0.85) });
  }
  modelBytes += total;
  if (cache) {
    try { await cache.put(url, new Response(out.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) {}
    for (let i = 0; i < man.count; i++) { try { await cache.delete(url + '?tasmee_local=' + man.parts[i].name); } catch (e) {} }
  }
  say('progress', { msg: 'الموديل اتنزّل كامل', pct: part + 0.85 });
  return out;
}

async function fetchCached(url, label, part, expect) {
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); } catch (e) { cache = null; }
  if (cache) {
    let hit = await cache.match(url, { ignoreVary: true });
    if (!hit) { const all = await cache.keys(); const key = all.find(function(k){ return k.url.indexOf('tasmee_part=') < 0 && k.url.split('?')[0] === url.split('?')[0]; }); if (key) hit = await cache.match(key, { ignoreVary: true }); }
    if (hit) {
      modelFromCache = true;
      const buf = await hit.arrayBuffer();
      if (expect && (buf.byteLength < expect || buf.byteLength > Math.round(expect * 1.01))) {
        say('log', { kind: 'model', msg: 'الملف التالف — ' + Math.round(buf.byteLength / 1048576) + ' ميجا بدل ' + Math.round(expect / 1048576) + '، بنمسحه وننزّل تاني' });
        try { await cache.delete(hit.url || url, { ignoreVary: true }); } catch (e) {}
      } else {
        modelBytes += buf.byteLength;
        say('log', { kind: 'model', msg: 'openModel(fromCache=true, ' + Math.round(buf.byteLength / 1048576) + 'MB) → ok' });
        say('progress', { msg: 'الموديل موجود على الجهاز — بيفتح من الكاش', pct: part, cached: true });
        return new Uint8Array(buf);
      }
    }
  }
  // ترحيل من كاش قديم لو موجود
  for (const name of LEGACY_CACHES) {
    try {
      const old = await caches.open(name);
      const hit = await old.match(url, { ignoreVary: true });
      if (hit) {
        const buf = await hit.arrayBuffer();
        modelBytes += buf.byteLength;
        modelFromCache = true;
        if (cache) { try { await cache.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) {} }
        say('progress', { msg: 'الموديل موجود على الجهاز — بيفتح من الكاش', pct: part, cached: true });
        return new Uint8Array(buf);
      }
    } catch (e) {}
  }
  // تنزيل بالأجزاء (Range) — لو النت قطع أو المستخدم قفل، المرة الجاية بيكمّل من حيث وقف
  const CHUNK = 4 * 1024 * 1024;
  let total = 0;
  try {
    if (url.indexOf('model.int8.onnx') >= 0 && !fetchCached._localTried) {
    fetchCached._localTried = true;
    try { return await downloadLocalChunks(url, label, part); }
    catch (e) { say('log', { kind: 'model', msg: 'fail(downloadLocal) → ' + (e && e.message || e) + ' — بنجرّب HuggingFace' }); }
  }
  const probe = await fetchT(url, { headers: { Range: 'bytes=0-0' } }, 15000);
    if (probe.status === 206) {
      const cr = probe.headers.get('content-range') || '';
      const m = cr.match(/\/(\d+)/);
      if (m) total = Number(m[1]);
    }
  } catch (e) { total = 0; }

  let out;
  if (total > 1048576) {   // الملفات الكبيرة بس تتقسّم — الصغيرة (جدول الرموز) تنزّل مرة واحدة
    out = new Uint8Array(total);
    const n = Math.ceil(total / CHUNK);
    const chunkKey = (i) => url + '?tasmee_part=' + i;
    let had = 0;
    say('log', { kind: 'model', msg: 'downloadModel(parts=' + n + ', size=' + Math.round(total / 1048576) + 'MB) → start' });
    for (let i = 0; i < n; i++) {
      const from = i * CHUNK;
      const to = Math.min(total - 1, from + CHUNK - 1);
      let bytes = null;
      if (cache) {
        const hit = await cache.match(chunkKey(i), { ignoreVary: true });
        if (hit) { try { bytes = new Uint8Array(await hit.arrayBuffer()); } catch (e) { bytes = null; } }
      }
      if (bytes && bytes.length) had += bytes.length;
      else {
        let lastErr = null;
        for (let attempt = 1; attempt <= 3; attempt++) {
          try {
            const res = await fetchT(url, { headers: { Range: 'bytes=' + from + '-' + to } }, 60000);
            if (res.status !== 206 && res.status !== 200) throw new Error('HTTP ' + res.status);
            bytes = new Uint8Array(await res.arrayBuffer());
            if (!bytes.length) throw new Error('جزء فاضي');
            lastErr = null;
            break;
          } catch (e) {
            lastErr = e;
            say('log', { kind: 'model', msg: 'fail(downloadModel, part=' + (i + 1) + '/' + n + ', attempt=' + attempt + ') → ' + (e && e.message || e) });
            say('retry', { attempt: attempt, part: i + 1, of: n, msg: (e && e.message) || String(e) });
            if (attempt < 3) await new Promise((r) => setTimeout(r, attempt * 1500));
          }
        }
        if (lastErr) { say('error', { message: 'التنزيل وقف عند ' + Math.round(from / 1048576) + ' ميجا — ' + (lastErr.message || lastErr) }); throw lastErr; }
        if (cache) { try { await cache.put(chunkKey(i), new Response(bytes.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) {} }
      }
      out.set(bytes.subarray(0, Math.min(bytes.length, total - from)), from);
      const gotMb = Math.round((from + bytes.length) / 1048576);
      if (i === 0 || i === n - 1 || i % 8 === 0) say('log', { kind: 'model', msg: 'downloadModel(part=' + (i + 1) + '/' + n + ') → ' + gotMb + 'MB' });
      if (gotMb !== fetchCached._lastMb) {
        fetchCached._lastMb = gotMb;
        say('progress', { msg: 'تنزيل الموديل ' + gotMb + ' ميجا' + (had ? ' (بيكمّل من اللي اتنزّل قبل كده)' : ''), pct: Math.min(0.88, part + ((from + bytes.length) / total) * 0.85) });
      }
    }
    for (let i = 0; i < n; i++) { try { if (cache) await cache.delete(chunkKey(i)); } catch (e) {} }
    modelBytes += total;
    if (cache) {
      try { await cache.put(url, new Response(out.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); }
      catch (e) {
        say('quota', { msg: String((e && e.name) || e) });
        try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch (e2) {}
      }
    }
    return out;
  }

  const res = await fetch(url);
  if (!res.ok) throw new Error('فشل تنزيل ' + label + ': HTTP ' + res.status);
  const totalLen = Number(res.headers.get('content-length') || 0);
  const chunks = []; let got = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    const frac = totalLen ? got / totalLen : 0.5;
    const mb = Math.round(got / 1048576);
    if (mb !== fetchCached._lastMb) {
      fetchCached._lastMb = mb;
      say('progress', { msg: 'تنزيل الموديل ' + mb + ' ميجا', pct: Math.min(0.88, part + frac * 0.85) });
    }
  }
  out = new Uint8Array(got); let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  modelBytes += got;
  if (cache) {
    try { await cache.put(url, new Response(out.slice(), { headers: { 'Content-Type': 'application/octet-stream' } })); }
    catch (e) {
      say('quota', { msg: String((e && e.name) || e) });
      try { if (navigator.storage && navigator.storage.persist) await navigator.storage.persist(); } catch (e2) {}
    }
  }
  return out;
}

async function init() {
  t0 = (self.performance || Date).now();
  try {
    if (typeof WebAssembly !== 'object') throw new Error('المتصفح مش بيدعم WebAssembly');
    ort.env.wasm.wasmPaths = new URL('vendor/ort/', self.location.href).href;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';
    say('progress', { msg: 'بنزّل موديل التحليل…', pct: 0.02 });
    const mdl = await fetchCached(FILES.model, 'الموديل', 0.02, EXPECT);
    say('progress', { msg: 'بنزّل جدول الرموز…', pct: 0.9 });
    const tokBytes = await fetchCached(FILES.tokens, 'الملفات', 0.9);
    const tokTxt = new TextDecoder('utf-8').decode(tokBytes);
    tokMap = parseTokens(tokTxt);
    say('progress', { msg: 'تهيئة الموديل…', pct: 0.94 });
    let mdl2 = mdl;
    try {
      sess = await ort.InferenceSession.create(mdl2);
    } catch (e1) {
      if (modelFromCache) {
        say('log', { kind: 'model', msg: 'فك ترميز الموديل المخزّن فشل — بنمسحه وننزّل تاني', });
        try { const c = await caches.open(MODEL_CACHE); const ks = await c.keys(); for (const k of ks) { if (k.url.indexOf('model.int8.onnx') >= 0 && k.url.indexOf('tasmee_part=') < 0) await c.delete(k); } } catch (e2) {}
        modelFromCache = false;
        mdl2 = await fetchCached(FILES.model, 'الموديل', 0.02, EXPECT);
        sess = await ort.InferenceSession.create(mdl2);
      } else { throw e1; }
    }
    ready = true;
    const ms = Math.round((self.performance || Date).now() - t0);
    self.__modelInfo = { ms: ms, bytes: modelBytes, fromCache: modelFromCache };
    say('ready', { inputs: sess.inputNames, modelMs: ms, modelBytes: modelBytes, fromCache: modelFromCache });
  } catch (e) {
    say('error', { name: e && e.name, message: (e && e.message) || String(e), stack: (e && e.stack) || '' });
  }
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.type === 'init') { if (!ready && !sess) init(); return; }
  if (m.type === 'cancel') { gen++; say('cancelled', {}); return; }
  if (m.type === 'transcribe') {
    const my = m.gen;
    if (!ready) { say('result', { id: m.id, text: '', gen: my, error: 'الموديل لسه مش جاهز' }); return; }
    try {
      const audio = new Float32Array(m.audio);
      const t0 = performance.now();
      const r = neMel(audio);
      const feeds = {};
      feeds[sess.inputNames[0]] = new ort.Tensor('float32', r.mel, [1, 80, r.T]);
      if (sess.inputNames[1]) feeds[sess.inputNames[1]] = new ort.Tensor('int64', BigInt64Array.from([BigInt(r.T)]), [1]);
      const out = await sess.run(feeds);
      const lg = out[sess.outputNames[0]];
      const text = ctcDecode(lg.data, lg.dims, tokMap);
      if (my !== gen) { say('result', { id: m.id, text: '', gen: my, stale: true }); return; }
      say('result', { id: m.id, text: text || '', gen: my, ms: Math.round(performance.now() - t0) });
    } catch (e) {
      say('result', { id: m.id, text: '', gen: my, error: (e && e.message) || String(e) });
    }
  }
};
