/* Web Worker: تحميل الموديل + كل التحليل هنا (NeMo FastConformer CTC). */
importScripts('vendor/ort/ort.min.js', 'ctc.js');

const MODEL_CACHE = 'tasmee-model-v2';
const HF = 'https://huggingface.co/shahlarious/next-ayah-models/resolve/main/nvidia-fastconformer-ar/';
const FILES = { model: HF + 'model.int8.onnx', tokens: HF + 'tokens.txt' };

let sess = null, tokMap = null, tok2id = null, ready = false, gen = 0;

function say(type, extra) { self.postMessage(Object.assign({ type }, extra || {})); }

async function fetchCached(url, label, part) {
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); } catch (e) { cache = null; }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) { say('progress', { msg: 'تحميل الموديل من الكاش', pct: part }); return new Uint8Array(await hit.arrayBuffer()); }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error('فشل تنزيل ' + label + ': HTTP ' + res.status);
  const total = Number(res.headers.get('content-length') || 0);
  const chunks = []; let got = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    const frac = total ? got / total : 0.5;
    say('progress', { msg: 'تنزيل الموديل ' + Math.round(got / 1048576) + ' ميجا', pct: Math.min(0.88, part + frac * 0.85) });
  }
  const out = new Uint8Array(got); let off = 0;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  if (cache) { try { await cache.put(url, new Response(out.slice(), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) {} }
  return out;
}

async function init() {
  try {
    if (typeof WebAssembly !== 'object') throw new Error('المتصفح مش بيدعم WebAssembly');
    ort.env.wasm.wasmPaths = new URL('vendor/ort/', self.location.href).href;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';
    say('progress', { msg: 'بنزّل موديل التحليل…', pct: 0.02 });
    const mdl = await fetchCached(FILES.model, 'الموديل', 0.02);
    say('progress', { msg: 'بنزّل جدول الرموز…', pct: 0.9 });
    const tokTxt = await (await fetch(FILES.tokens)).text();
    tokMap = parseTokens(tokTxt);
    tok2id = tokIndex(tokMap);
    say('progress', { msg: 'تهيئة الموديل…', pct: 0.94 });
    sess = await ort.InferenceSession.create(mdl);
    ready = true;
    say('ready', { inputs: sess.inputNames });
  } catch (e) {
    say('error', { name: e && e.name, message: (e && e.message) || String(e), stack: (e && e.stack) || '' });
  }
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.type === 'init') { if (!ready && !sess) init(); return; }
  if (m.type === 'cancel') { gen++; say('cancelled', {}); return; }
  if (m.type === 'alignPages') {
    try {
      const t0 = performance.now();
      const audio = new Float32Array(m.audio);
      const r = neMel(audio);
      const feeds = {};
      feeds[sess.inputNames[0]] = new ort.Tensor('float32', r.mel, [1, 80, r.T]);
      if (sess.inputNames[1]) feeds[sess.inputNames[1]] = new ort.Tensor('int64', BigInt64Array.from([BigInt(r.T)]), [1]);
      const out = await sess.run(feeds);
      const lg = out[sess.outputNames[0]];
      const T = lg.dims[1], V = lg.dims[2];
      const probs = new Float32Array(T * V);
      logSoftmax(lg.data, T, V, probs);
      const results = [];
      for (const pg of (m.pages || [])) {
        const labels = [], wordOf = [];
        for (let w = 0; w < pg.words.length; w++) {
          const ids = tokenizeWord(pg.words[w], tok2id);
          if (!ids) continue;
          for (const id of ids) { labels.push(id); wordOf.push(w); }
        }
        if (!labels.length) { results.push({ p: pg.p, norm: -1e9, consumed: 0 }); continue; }
        const al = alignCTC(probs, T, V, labels, wordOf, { prefix: true, blank: 1024 });
        results.push({ p: pg.p, norm: al.norm, consumed: al.consumed, labels: labels.length });
      }
      say('alignPages', { id: m.id, T: T, frameSec: audio.length / 16000 / T, results: results, ms: Math.round(performance.now() - t0) });
    } catch (e) {
      say('alignPages', { id: m.id, error: (e && e.message) || String(e) });
    }
    return;
  }
  if (m.type === 'tokens') {
    try {
      const audio = new Float32Array(m.audio);
      const r = neMel(audio);
      const feeds = {};
      feeds[sess.inputNames[0]] = new ort.Tensor('float32', r.mel, [1, 80, r.T]);
      if (sess.inputNames[1]) feeds[sess.inputNames[1]] = new ort.Tensor('int64', BigInt64Array.from([BigInt(r.T)]), [1]);
      const out = await sess.run(feeds);
      const lg = out[sess.outputNames[0]];
      const T = lg.dims[1], V = lg.dims[2];
      const frameSec = audio.length / 16000 / T;
      const toks = [];
      let prev = -1;
      for (let t = 0; t < T; t++) {
        let best = 0, bv = -1e9;
        for (let v = 0; v < V; v++) { const x = lg.data[t * V + v]; if (x > bv) { bv = x; best = v; } }
        if (best !== prev && best !== 1024) toks.push([+(t * frameSec).toFixed(2), tokMap[best] || best]);
        prev = best;
      }
      say('tokens', { id: m.id, T: T, frameSec: frameSec, tokens: toks });
    } catch (e) { say('tokens', { id: m.id, error: (e && e.message) || String(e) }); }
    return;
  }
  if (m.type === 'align') {
    if (!ready) { say('align', { id: m.id, error: 'الموديل لسه مش جاهز' }); return; }
    try {
      const t0 = performance.now();
      const audio = new Float32Array(m.audio);
      const r = neMel(audio);
      const feeds = {};
      feeds[sess.inputNames[0]] = new ort.Tensor('float32', r.mel, [1, 80, r.T]);
      if (sess.inputNames[1]) feeds[sess.inputNames[1]] = new ort.Tensor('int64', BigInt64Array.from([BigInt(r.T)]), [1]);
      const out = await sess.run(feeds);
      const lg = out[sess.outputNames[0]];
      const dims = lg.dims, V = dims[2], T = dims[1];
      const tInf = performance.now();
      const probs = new Float32Array(T * V);
      logSoftmax(lg.data, T, V, probs);
      const labels = [], wordOf = [];
      let skipped = 0;
      for (let w = 0; w < m.words.length; w++) {
        const ids = tokenizeWord(m.words[w], tok2id);
        if (!ids) { skipped++; continue; }
        for (const id of ids) { labels.push(id); wordOf.push(w); }
      }
      const al = alignCTC(probs, T, V, labels, wordOf, { prefix: !!m.prefix, blank: 1024 });
      const frameSec = audio.length / 16000 / T;
      for (const o of al.words) {
        if (o.startF === undefined) { o.heard = ''; continue; }
        const a = Math.max(0, Math.round(o.startF)), b = Math.min(T - 1, Math.round(o.endF));
        let heard = [], prevBest = -1;
        for (let t = a; t <= b; t++) {
          let best = 0, bv = -1e9;
          for (let v = 0; v < V; v++) { const x = lg.data[t * V + v]; if (x > bv) { bv = x; best = v; } }
          if (best !== 1024 && best !== prevBest) heard.push(tokMap[best] || '');
          prevBest = best;
        }
        o.heard = heard.join('').replace(/\u2581/g, ' ').trim();
      }
      say('align', {
        id: m.id, T: T, frameSec: frameSec, skipped: skipped, consumed: al.consumed,
        norm: al.norm, words: al.words.map((o, i) => ({ i: i, start: o.start < 0 ? -1 : o.start * frameSec, end: o.end < 0 ? -1 : (o.end + 1) * frameSec, rs: o.startF === undefined ? -1 : +(o.startF * frameSec).toFixed(3), re: o.endF === undefined ? -1 : +((o.endF + 1) * frameSec).toFixed(3), heard: o.heard || '', score: +o.score.toFixed(3) })),
        msInf: Math.round(tInf - t0), msAlign: Math.round(performance.now() - tInf),
      });
    } catch (e) {
      say('align', { id: m.id, error: (e && e.message) || String(e) });
    }
    return;
  }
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
