/* Web Worker: تحميل الموديل + كل التحليل هنا. الـmain thread مبيحسبش حاجة. */
importScripts('vendor/ort/ort.min.js', 'asr-classic.js');

const MODEL_CACHE = 'tasmee-model-v1';
const HF = 'https://huggingface.co/shahlarious/next-ayah-models/resolve/main/tarteel-base/';
const FILES = {
  encoder: HF + 'tarteel-base-encoder.int8.onnx',
  decoder: HF + 'tarteel-base-decoder.int8.onnx',
  tokens: HF + 'tarteel-base-tokens.txt',
};
let asr = null, ready = false, gen = 0;

function say(type, extra) { self.postMessage(Object.assign({ type }, extra || {})); }

async function fetchCached(url, label, part) {
  let cache = null;
  try { cache = await caches.open(MODEL_CACHE); } catch (e) { cache = null; }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) { say('progress', { msg: `تحميل الموديل من الكاش (${label})`, pct: part }); return new Uint8Array(await hit.arrayBuffer()); }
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
    say('progress', { msg: `تنزيل الموديل (${label}) ${Math.round(got / 1048576)} ميجا`, pct: Math.min(0.99, (part + frac * 0.33)) });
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
    say('progress', { msg: 'بنزّل الموديل…', pct: 0.02 });
    const enc = await fetchCached(FILES.encoder, 'المشفّر', 0.02);
    const dec = await fetchCached(FILES.decoder, 'المفكّك', 0.35);
    const tokRes = await fetch(FILES.tokens);
    if (!tokRes.ok) throw new Error('فشل تنزيل جدول الرموز: HTTP ' + tokRes.status);
    const toks = await tokRes.text();
    say('progress', { msg: 'تهيئة الموديل…', pct: 0.9 });
    const mel = await (await fetch('models/mel_filters.json')).json();
    asr = await WhisperASR.create(ort, {
      encoder: enc, decoder: dec, tokens: toks, mel,
      loadModel: (buf) => ort.InferenceSession.create(buf),
    });
    ready = true;
    say('ready', {});
  } catch (e) {
    say('error', { name: e && e.name, message: (e && e.message) || String(e), stack: (e && e.stack) || '' });
  }
}

self.onmessage = async (ev) => {
  const m = ev.data || {};
  if (m.type === 'init') { if (!ready && !asr) init(); return; }
  if (m.type === 'cancel') { gen++; say('cancelled', {}); return; }
  if (m.type === 'transcribe') {
    const my = m.gen;
    if (!ready) { say('result', { id: m.id, text: '', gen: my, error: 'الموديل لسه مش جاهز' }); return; }
    try {
      const audio = new Float32Array(m.audio);
      const t0 = performance.now();
      const r = await asr.transcribe(audio, m.short ? { short: true } : {});
      if (my !== gen) { say('result', { id: m.id, text: '', gen: my, stale: true }); return; }
      say('result', { id: m.id, text: r.text || '', gen: my, ms: Math.round(performance.now() - t0) });
    } catch (e) {
      say('result', { id: m.id, text: '', gen: my, error: (e && e.message) || String(e) });
    }
  }
};
