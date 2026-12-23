import { compare } from './norm.js';
import { WhisperASR } from './asr.js';

const MODEL_BASE = 'https://huggingface.co/shahlarious/next-ayah-models/resolve/main/tarteel-base/';
const MODEL_FILES = {
  encoder: MODEL_BASE + 'tarteel-base-encoder.int8.onnx',
  decoder: MODEL_BASE + 'tarteel-base-decoder.int8.onnx',
  tokens: MODEL_BASE + 'tarteel-base-tokens.txt',
  mel: 'models/mel_filters.json',
};
const MODEL_CACHE = 'tasmee-model-v1';
const RECITER = 'Alafasy_128kbps';
const SR = 16000;
const MAX_CHUNK = 25;
const MAX_TAKE = 100;

const $ = (id) => document.getElementById(id);

const state = {
  quran: null,
  mushaf: null,
  page: null,
  results: {},
  corrections: {},
  asr: null,
  ready: false,
  audioCtx: null,
  sessionAudio: null,
  slices: null,
  rec: null,
  chunks: [],
  timer: null,
  urls: [],
  locate: false,
  index: null,
  surahPage: {},
  hideVerses: false,
};

const pad3 = (n) => String(n).padStart(3, '0');
const reciterUrl = (s, a) => `https://everyayah.com/data/${RECITER}/${pad3(s)}${pad3(a)}.mp3`;
const ar = (n) => String(n).replace(/\d/g, (d) => '٠١٢٣٤٥٦٧٨٩'[d]);

/* ---------------- بيانات ---------------- */
async function loadData() {
  const [q, m] = await Promise.all([
    fetch('quran.json').then((r) => r.json()),
    fetch('mushaf_full.json').then((r) => r.json()),
  ]);
  state.quran = q;
  state.mushaf = m;
  try { state.bands = await fetch('surah_bands.json').then((r) => r.json()); } catch (e) { state.bands = {}; }
  for (const [n, pg] of Object.entries(m)) {
    for (const line of pg.lines) {
      if (line.t !== 'x') continue;
      for (const [loc] of line.w) {
        const s = loc.split(':')[0];
        if (!state.surahPage[s]) state.surahPage[s] = Number(n);
      }
    }
  }
  buildIndex();
}

function pageLines(n) { return (state.mushaf[String(n)] || {}).lines || []; }

/** كلمات الصفحة بالترتيب مع فصل رقم الآية */
function pageWords(n) {
  const out = [];
  for (const line of pageLines(n)) {
    if (line.t !== 'x') continue;
    for (const [loc, w] of line.w) {
      const m = w.match(/^(.*?)\s+([٠-٩]+)$/);
      out.push({ loc, text: (m ? m[1] : w).trim(), num: m ? m[2] : null, verse: loc.split(':').slice(0, 2).join(':') });
    }
  }
  return out;
}

function buildIndex() {
  const idx = new Map();
  for (const n of Object.keys(state.mushaf)) {
    const words = pageWords(Number(n)).map((w) => w.text.replace(/[\u064b-\u0652\u0670\u0640]/g, '')
      .replace(/[أإآٱ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه').replace(/[^\u0621-\u064a]/g, ''));
    for (let i = 0; i + 2 < words.length; i++) {
      const k = words[i] + ' ' + words[i + 1] + ' ' + words[i + 2];
      let arr = idx.get(k);
      if (!arr) { arr = []; idx.set(k, arr); }
      arr.push(Number(n));
    }
  }
  state.index = idx;
}

function locatePage(text) {
  const w = text.replace(/[\u064b-\u0652\u0670\u0640]/g, '').replace(/[أإآٱ]/g, 'ا')
    .replace(/ى/g, 'ي').replace(/ة/g, 'ه').replace(/[^\u0621-\u064a\s]/g, ' ')
    .split(/\s+/).filter(Boolean);
  const score = new Map();
  for (let i = 0; i + 2 < w.length; i++) {
    const k = w[i] + ' ' + w[i + 1] + ' ' + w[i + 2];
    const arr = state.index.get(k);
    if (arr) for (const p of arr) score.set(p, (score.get(p) || 0) + 1);
  }
  let best = null, bestScore = 0;
  for (const [p, s] of score) if (s > bestScore) { bestScore = s; best = p; }
  return bestScore >= 2 ? best : null;
}

/* ---------------- خطوط QCF + ملاءمة الصفحة ---------------- */
const QCF_CDN = 'https://verses.quran.foundation/fonts/quran/hafs/v2/woff2/p';
const pageFonts = new Map();
async function ensurePageFont(n) {
  const name = 'QCF_P' + String(n).padStart(3, '0');
  if (pageFonts.has(name)) return pageFonts.get(name) ? name : null;
  const url = QCF_CDN + n + '.woff2';
  try {
    let cache = null; try { cache = await caches.open('tasmee-qcf-v1'); } catch (e) {}
    let blob = null;
    if (cache) { const hit = await cache.match(url); if (hit) blob = await hit.blob(); }
    if (!blob) {
      const r = await fetch(url);
      if (!r.ok) throw new Error('HTTP ' + r.status);
      blob = await r.blob();
      if (cache) { try { await cache.put(url, new Response(blob.slice(), { headers: { 'Content-Type': 'font/woff2' } })); } catch (e) {} }
    }
    const u = URL.createObjectURL(blob);
    const st = document.createElement('style');
    st.textContent = "@font-face{font-family:'" + name + "';src:url('" + u + "') format('woff2');font-display:block;}";
    document.head.appendChild(st);
    pageFonts.set(name, true);
    return name;
  } catch (e) {
    pageFonts.set(name, false);
    return null;
  }
}

const SHEET_W = 600, SHEET_H = 840;
function fitSheet() {
  const stage = $('stage'), sheet = $('sheet');
  if (!stage || !sheet) return;
  const k = Math.min(stage.clientWidth / SHEET_W, stage.clientHeight / SHEET_H);
  sheet.style.transform = 'scale(' + (k > 0 ? k : 1) + ')';
  state.sheetScale = k;
}
window.addEventListener('resize', function () { try { fitSheet(); } catch (e) {} });

function fitPage() {
  const box = $('mushaf');
  if (!box) return;
  const root = document.documentElement;
  const setFs = function (v) { root.style.setProperty('--fs', v + 'px'); };
  let fs = 30;
  setFs(fs);
  for (let i = 0; i < 60; i++) {
    let over = box.scrollWidth > box.clientWidth + 1;
    if (!over) {
      const lines = box.querySelectorAll('.mline');
      for (let j = 0; j < lines.length; j++) {
        if (lines[j].scrollWidth > lines[j].clientWidth + 1) { over = true; break; }
      }
    }
    if (!over) break;
    fs -= 0.5;
    if (fs <= 11) break;
    setFs(fs);
  }
  state.fitFs = fs;
}

/* ---------------- تنقّل ---------------- */
function showScreen(name) {
  for (const el of document.querySelectorAll('.screen')) el.classList.remove('active');
  $(name).classList.add('active');
  if (name === 'home') renderHome();
  if (name === 'log') renderLog();
  const onSession = name === 'session';
  $('hideBtn').hidden = !onSession;
  $('prevBtn').hidden = !onSession;
  $('nextBtn').hidden = !onSession;
  $('mushafBtn').classList.toggle('on', onSession);
}

/* ---------------- الرئيسية ---------------- */
function progress() { try { return JSON.parse(localStorage.getItem('tasmee.progress') || '{}'); } catch { return {}; } }
function saveProgress(p) { localStorage.setItem('tasmee.progress', JSON.stringify(p)); }

function renderHome() {
  const list = $('surahList');
  const q = ($('search').value || '').trim();
  list.innerHTML = '';
  const last = Number(localStorage.getItem('tasmee.lastPage') || 0);
  if (last) {
    $('continueCard').hidden = false;
    const pg = state.mushaf[String(last)] || {};
    $('continueText').textContent = `صفحة ${ar(last)} · ${pg.surah || ''}`;
    $('continueGo').onclick = () => openPage(last);
  } else $('continueCard').hidden = true;

  const addRow = (title, sub, page) => {
    const b = document.createElement('button');
    b.className = 'surahrow';
    b.innerHTML = `<div><div class="sname">${title}</div><div class="smeta">${sub}</div></div><div class="smeta">›</div>`;
    b.onclick = () => { closeDrawer(); openPage(page); };
    list.appendChild(b);
  };

  if (/^\d+$/.test(q)) {
    const n = Number(q);
    if (n >= 1 && n <= 604) addRow(`صفحة ${ar(n)}`, (state.mushaf[String(n)] || {}).surah || '', n);
  }
  for (const [id, name, count] of state.quran.chapters) {
    if (q && !name.includes(q)) continue;
    addRow(name, `${ar(count)} آية · صفحة ${ar(state.surahPage[String(id)] || 0)}`, state.surahPage[String(id)]);
  }
  if (q && !/^\d+$/.test(q) && q.length >= 3) {
    const norm = q.replace(/[\u064b-\u0652\u0670\u0640]/g, '').replace(/[أإآٱ]/g, 'ا').replace(/[^\u0621-\u064a\s]/g, ' ').trim();
    const hits = [];
    for (const n of Object.keys(state.mushaf)) {
      const t = pageWords(Number(n)).map((w) => w.text.replace(/[\u064b-\u0652\u0670\u0640]/g, '').replace(/[أإآٱ]/g, 'ا').replace(/[^\u0621-\u064a\s]/g, '')).join(' ');
      if (t.includes(norm)) hits.push(Number(n));
      if (hits.length > 6) break;
    }
    for (const n of hits) addRow(`صفحة ${ar(n)}`, (state.mushaf[String(n)] || {}).surah || '', n);
  }
}

/* ---------------- الموديل ---------------- */
async function cachedFetch(url, onProgress, asText = false) {
  let cache = null;
  if (typeof caches !== 'undefined') {
    try { cache = await caches.open(MODEL_CACHE); } catch { cache = null; }
  }
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onProgress(buf.byteLength, buf.byteLength);
      return asText ? new TextDecoder('utf-8').decode(buf) : new Uint8Array(buf);
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error('تعذر تنزيل ' + url + ' (' + res.status + ')');
  const total = Number(res.headers.get('content-length')) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  if (cache) { try { await cache.put(url, new Response(out, { headers: { 'Content-Type': 'application/octet-stream' } })); } catch { /* ignore */ } }
  return asText ? new TextDecoder('utf-8').decode(out) : out;
}

function modelBar(msg, pct) {
  const t = $('modelText'), f = $('modelFill');
  if (t) t.textContent = msg;
  if (f) f.style.width = Math.round(pct * 100) + '%';
  state.modelPct = Math.round(pct * 100); state.modelMsg = msg;
  if (!state.ready && state.pendingRec) setMic(`الموديل لسه بينزل ${ar(state.modelPct)}٪ — هيبدأ لوحده أول ما يخلص`);
}

let worker = null, workerReady = false, workerGen = 0, reqId = 0;
const pending = new Map();

function startWorker() {
  if (worker) return worker;
  worker = new Worker('asr-worker.js');
  worker.onmessage = (ev) => {
    const m = ev.data || {};
    if (m.type === 'progress') { modelBar(m.msg, (m.pct || 0)); return; }
    if (m.type === 'ready') {
      workerReady = true; state.ready = true;
      $('modelBar').classList.add('done');
      setMic('جاهز. اضغط المايك واقرأ — وأنا هلاقي الصفحة لوحدي.');
      if (state.pendingRec) { state.pendingRec = false; startRec(!state.pagePicked); }
      return;
    }
    if (m.type === 'cancelled') return;
    if (m.type === 'error') {
      workerReady = false; state.ready = false;
      $('modelText').textContent = 'الموديل مشتغلش: ' + (m.message || m.name || 'خطأ غير معروف');
      setMic('الموديل مشتغلش: ' + (m.message || 'خطأ غير معروف'));
      console.error('worker error', m);
      return;
    }
    if (m.type === 'result') {
      const p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      if (m.stale) { p.resolve({ text: '', stale: true }); return; }
      if (m.error) { p.resolve({ text: '', error: m.error }); return; }
      p.resolve({ text: m.text || '' });
    }
  };
  worker.onerror = (e) => {
    workerReady = false; state.ready = false;
    setMic('حصل خطأ في المحرّك: ' + (e.message || 'خطأ غير معروف'));
    console.error('worker crash', e);
  };
  worker.postMessage({ type: 'init' });
  return worker;
}

function workerTranscribe(audio) {
  return new Promise((resolve) => {
    if (!worker || !workerReady) { resolve({ text: '', error: 'not-ready' }); return; }
    const id = ++reqId;
    pending.set(id, { resolve });
    const copy = audio.slice();
    worker.postMessage({ type: 'transcribe', id, gen: workerGen, audio: copy }, [copy.buffer]);
    setTimeout(() => { if (pending.has(id)) { pending.delete(id); resolve({ text: '', error: 'timeout' }); } }, 300000);
  });
}

async function initModel() {
  const text = $('modelText');
  try {
    if (typeof WebAssembly !== 'object') throw new Error('المتصفح مش بيدعم WebAssembly');
    modelBar('بنشغّل المحرّك…', 0.01);
    startWorker();
  } catch (e) {
    state.ready = false;
    text.textContent = 'المحرّك مشتغلش: ' + e.message;
    setMic('المحرّك مشتغلش: ' + e.message);
  }
}

/* ---------------- الصوت ---------------- */
async function decodeTo16k(blob) {
  const ctx = state.audioCtx || (state.audioCtx = new AudioContext());
  const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
  const len = Math.ceil(decoded.duration * SR);
  const off = new OfflineAudioContext(1, len, SR);
  const src = off.createBufferSource();
  src.buffer = decoded;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0).slice();
}

function speechRegions(audio, minGap = 0.13, minLen = 0.06) {
  const win = 400, hop = 160;
  const env = [];
  for (let i = 0; i + win < audio.length; i += hop) {
    let s = 0;
    for (let k = 0; k < win; k++) s += audio[i + k] * audio[i + k];
    env.push(Math.sqrt(s / win));
  }
  if (!env.length) return [];
  const max = Math.max(...env);
  const thr = Math.max(max * 0.06, 0.004);
  const regs = [];
  let start = -1;
  for (let i = 0; i < env.length; i++) {
    if (env[i] > thr && start < 0) start = i;
    if (env[i] <= thr && start >= 0) { regs.push([start * hop, i * hop]); start = -1; }
  }
  if (start >= 0) regs.push([start * hop, env.length * hop]);
  const merged = [];
  for (const r of regs) {
    if (merged.length && r[0] - merged[merged.length - 1][1] < minGap * SR) merged[merged.length - 1][1] = r[1];
    else merged.push([r[0], r[1]]);
  }
  return merged.filter((r) => r[1] - r[0] > minLen * SR);
}

function splitForModel(audio) {
  const maxs = MAX_CHUNK * SR;
  if (audio.length <= maxs) return [[0, audio.length]];
  const regs = speechRegions(audio, 0.25, 0.05);
  const cuts = [];
  let start = 0;
  while (audio.length - start > maxs) {
    const hi = start + maxs;
    const lo = start + maxs * 0.5;
    const inWin = regs.filter((r) => r[0] > lo && r[1] < hi);
    let cut = hi;
    if (inWin.length) {
      let best = -1, bestGap = 0;
      for (let i = 1; i < inWin.length; i++) {
        const gap = inWin[i][0] - inWin[i - 1][1];
        if (gap > bestGap) { bestGap = gap; best = inWin[i][0]; }
      }
      if (best > 0) cut = best;
    }
    cuts.push(cut);
    start = cut;
  }
  const bounds = [0, ...cuts, audio.length];
  return bounds.slice(1).map((b, i) => [bounds[i], b]);
}

function wavBlob(audio, from, to) {
  const pad = Math.round(0.05 * SR);
  const a = Math.max(0, from - pad);
  const b = Math.min(audio.length, to + pad);
  const len = Math.max(1, b - a);
  const buf = new ArrayBuffer(44 + len * 2);
  const v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, 'RIFF'); v.setUint32(4, 36 + len * 2, true); ws(8, 'WAVEfmt ');
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, SR, true); v.setUint32(28, SR * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36, 'data'); v.setUint32(40, len * 2, true);
  for (let i = 0; i < len; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, audio[a + i])) * 32767, true);
  return new Blob([buf], { type: 'audio/wav' });
}

/* ---------------- الصفحة ---------------- */
function openPage(n) {
  if (!n || !state.mushaf[String(n)]) return;
  state.page = Number(n);
  state.results = {};
  state.corrections = {};
  localStorage.setItem('tasmee.lastPage', String(state.page));
  state.pagePicked = true;
  showScreen('session');
  renderPage();
}

function renderPage() {
  const n = state.page;
  const pg = state.mushaf[String(n)] || { lines: [] };
  const box = $('mushaf');
  box.innerHTML = '';
  const res = state.results[n];
  const words = pageWords(n);
  let wi = 0;

  for (const line of pg.lines) {
    const div = document.createElement('div');
    if (line.t === 's') {
      div.className = 'mline surah';
      const sn = String((words[wi] && words[wi].loc) ? words[wi].loc.split(':')[0] : '');
      const glyph = state.bands && state.bands[sn];
      if (glyph) {
        const band = document.createElement('span');
        band.className = 'band';
        band.textContent = glyph;
        div.appendChild(band);
      } else {
        div.textContent = line.name;
      }
    } else if (line.t === 'b') {
      div.className = 'mline basmala';
      div.textContent = 'بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ';
    } else {
      div.className = 'mline';
      for (const [loc, raw, glyph] of line.w) {
        const w = words[wi];
        const span = document.createElement('span');
        span.className = 'w';
        span.dataset.loc = loc;
        span.textContent = glyph || (w ? w.text : raw);
        if (res && w) {
          const r = res.words[wi];
          if (r) {
            span.className = 'w ' + (r.status === 'ok' ? 'ok' : r.status === 'review' ? 'miss' : 'bad');
            if (r.status !== 'ok') { span.classList.add('flagged'); span.onclick = () => openPop(wi); }
          }
        }
        if (w && w.num && !glyph) {
          const num = document.createElement('span');
          num.className = 'aynum';
          num.textContent = ar(w.num);
          span.appendChild(num);
        }
        div.appendChild(span);
        wi++;
      }
    }
    box.appendChild(div);
  }

  box.classList.toggle('hide-verses', state.hideVerses);
  $('hideBtn').classList.toggle('on', state.hideVerses);
  $('hideBtn').textContent = state.hideVerses ? 'إظهار الآيات' : 'إخفاء الآيات';
  const surahNums = [...new Set(words.map((w) => Number(w.loc.split(':')[0])))];
  const surahs = surahNums.map((s) => (state.quran.chapters[s - 1] || [0, ''])[1]);
  $('pbSurah').textContent = surahs.length ? surahs.join(' – ') : (pg.surah || '');
  box.style.setProperty('--rows', String(Math.max(pg.lines.length, 1)));
  fitPage();
  fitSheet();
  ensurePageFont(n).then((f) => { if (f) { box.style.setProperty('--page-font', `'${f}'`); fitPage(); fitSheet(); } });
  $('pbMeta').textContent = `صفحة ${ar(n)} · الجزء ${ar(pg.juz || '')} · الحزب ${ar(pg.hizb || '')}`;
  setMic(state.ready ? 'اضغط المايك واقرأ' : `بيحمّل الموديل ${ar(state.modelPct || 0)}٪…`);
  const first = words[0] ? words[0].loc.split(':').map(Number) : null;
  $('reciterAudio').src = first ? reciterUrl(first[0], first[1]) : '';
}

/* ---------------- التسجيل ---------------- */
async function startRec(locate = false) {
  if (!state.ready) { state.pendingRec = true; setMic(`الموديل لسه بينزل ${ar(state.modelPct || 0)}٪ — هبدأ لوحدي أول ما يخلص`); return; }
  state.locate = locate;
  state.liveStopped = false;
  state.liveWords = 0;
  state.liveAudio = [];
  state.liveBusy = false;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    const ctx = state.audioCtx || (state.audioCtx = new AudioContext());
    await ctx.resume();
    const srcNode = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 1024;
    srcNode.connect(analyser);

    // تجميع الصوت لحظياً للتمييز المباشر
    const sp = ctx.createScriptProcessor(4096, 1, 1);
    sp.onaudioprocess = (e) => {
      if (!state.rec) return;
      state.liveAudio.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    srcNode.connect(sp);
    sp.connect(ctx.destination);

    const rec = new MediaRecorder(stream);
    state.chunks = [];
    rec.ondataavailable = (e) => { if (e.data.size) state.chunks.push(e.data); };
    rec.start();
    state.rec = { rec, stream, analyser, sp };
    $('bigMic').classList.add('rec');
    setMic(locate ? 'بيسمع… اقرأ أول آية وأنا هلاقي الصفحة' : 'بيسمع… اسكت لما تخلص الصفحة', true);

    if (!locate) state.liveTimer = setInterval(liveTick, 5000);

    let speech = 0, silence = 0, started = false;
    const maxMs = locate ? 9000 : MAX_TAKE * 1000;
    const data = new Float32Array(analyser.fftSize);
    const tick = () => {
      if (!state.rec) return;
      analyser.getFloatTimeDomainData(data);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / data.length);
      $('levelFill').style.width = Math.min(100, rms * 400) + '%';
      if (rms > 0.015) { started = true; speech += 100; silence = 0; }
      else if (started) silence += 100;
      if ((started && silence > (locate ? 1200 : 2000)) || speech > maxMs) stopRec();
      else state.timer = setTimeout(tick, 100);
    };
    state.timer = setTimeout(tick, 100);
  } catch (e) {
    const n = (e && e.name) || '';
    const msg = n === 'NotAllowedError' || n === 'SecurityError'
      ? 'المتصفح رفض المايك. من كروم: دوس على 🔒 جنب العنوان ← الأذونات ← الميكروفون ← سماح، وبعدين جرّب تاني.'
      : n === 'NotFoundError' || n === 'OverconstrainedError'
        ? 'مفيش ميكروفون متاح على الجهاز ده.'
        : 'المايك مشتغلش: ' + (e && e.message ? e.message : n);
    setMic(msg);
    console.error(e);
  }
}

function setMic(msg, live) {
  const el = $('micline');
  el.textContent = msg;
  el.classList.toggle('live', !!live);
  const b = $('bigMic');
  b.classList.toggle('busy', !state.ready);
}

/* ---------------- التمييز المباشر ---------------- */
function downsample(bufs, fromRate, toRate = SR) {
  let len = 0;
  for (const b of bufs) len += b.length;
  const all = new Float32Array(len);
  let off = 0;
  for (const b of bufs) { all.set(b, off); off += b.length; }
  if (fromRate === toRate) return all;
  const ratio = fromRate / toRate;
  const outLen = Math.floor(len / ratio);
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const a = Math.floor(i * ratio);
    const b = Math.min(len, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let k = a; k < b; k++) s += all[k];
    out[i] = s / Math.max(1, b - a);
  }
  return out;
}

async function liveTick() {
  if (!state.rec || state.liveBusy || state.locate || state.liveStopped) return;
  if (!state.liveAudio.length) return;
  state.liveBusy = true;
  try {
    const rate = state.audioCtx.sampleRate;
    const all = downsample(state.liveAudio, rate);
    if (all.length < 1.2 * SR) return;
    const from = Math.max(0, all.length - 5 * SR);
    const win = all.subarray(from, all.length);
    const { text } = await workerTranscribe(win);
    if (!text) return;
    const words = pageWords(state.page);
    const start = state.liveWords || 0;
    if (start >= words.length) return;
    const ref = words.slice(start).map((w) => w.text).join(' ');
    const res = compare(ref, text);
    let advance = 0;
    for (let i = 0; i < res.words.length; i++) {
      const w = res.words[i];
      if (w.hypIndex < 0) break;          // أول كلمة مش مسموعة = وقف هنا
      if (w.status === 'missing') break;
      advance = i + 1;
    }
    // نتأكد إن اللي اتقدم متوافق فعلاً
    if (advance > 0 && advance >= (state.liveWords || 0) - start + 0) {
      const next = start + advance;
      if (next > (state.liveWords || 0)) {
        state.liveWords = next;
        paintLive();
      }
    }
  } catch (e) {
    /* تجاهل أخطاء النافذة الواحدة */
  } finally {
    state.liveBusy = false;
  }
}

function paintLive() {
  const spans = $('mushaf').querySelectorAll('.w');
  const n = state.liveWords || 0;
  spans.forEach((s, i) => {
    if (i < n) s.classList.add('read');
    else s.classList.remove('read');
  });
  if (n) {
    const el = spans[n - 1];
    if (el) el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }
}

function stopRec() {
  if (!state.rec) return;
  state.liveStopped = true;
  workerGen++;                       // أي نتيجة جاية من المحرّك بقت قديمة
  if (worker) worker.postMessage({ type: 'cancel' });
  for (const [id, p] of pending) { p.resolve({ text: '', stale: true }); pending.delete(id); }
  const { rec, stream } = state.rec;
  clearTimeout(state.timer);
  clearInterval(state.liveTimer);
  try { state.rec.sp.disconnect(); } catch { /* ignore */ }
  state.rec = null;
  $('levelFill').style.width = '0%';
  $('bigMic').classList.remove('rec');
  setMic('اتوقف التسجيل. بحلّل اللي سمعته…');
  rec.onstop = async () => {
    stream.getTracks().forEach((t) => t.stop());
    const blob = new Blob(state.chunks, { type: rec.mimeType || 'audio/webm' });
    state.chunks = [];
    await check(blob);
  };
  rec.stop();
}

/* ---------------- الفحص ---------------- */
async function transcribeLong(audio) {
  const parts = splitForModel(audio);
  const chunks = [];
  for (let i = 0; i < parts.length; i++) {
    const [a, b] = parts[i];
    $('micline').textContent = `بيفهم… ${ar(i + 1)} من ${ar(parts.length)}`;
    const { text } = await workerTranscribe(audio.subarray(a, b));
    const words = (text || '').trim().split(/\s+/).filter(Boolean);
    chunks.push({ start: a, end: b, words });
  }
  return chunks;
}

function buildSlices(chunks, res) {
  const flat = [];
  for (const c of chunks) {
    const n = c.words.length;
    if (!n) continue;
    const span = (c.end - c.start) / n;
    for (let i = 0; i < n; i++) flat.push([c.start + i * span, c.start + (i + 1) * span]);
  }
  return res.words.map((w) => (w.hypIndex >= 0 && flat[w.hypIndex] ? flat[w.hypIndex] : null));
}

async function check(blob) {
  const wasLocate = state.locate;
  try {
    const audio = await decodeTo16k(blob);
    const chunks = await transcribeLong(audio);
    const hyp = chunks.map((c) => c.words.join(' ')).join(' ').trim();
    if (!hyp) {
      let rms = 0; for (let i = 0; i < audio.length; i++) rms += audio[i] * audio[i];
      rms = Math.sqrt(rms / Math.max(1, audio.length));
      setMic(`مسِعتش كلام. (طول ${audio.length} عينة = ${(audio.length / 16000).toFixed(1)} ثانية، RMS ${rms.toFixed(3)}، معدل ${state.audioCtx ? state.audioCtx.sampleRate : '?'} هرتز)`);
      return;
    }

    if (wasLocate) {
      const p = locatePage(hyp);
      if (p) { openPage(p); state.pagePicked = false; setMic(`لقيتك في صفحة ${ar(p)} — كمّل قراءة`); }
      else { $('micline').textContent = 'مش عارف أحدد الصفحة. جرّب تقرأ آية أوضح.'; }
      return;
    }

    const ref = pageWords(state.page).map((w) => w.text).join(' ');
    const res = compare(ref, hyp);
    for (const w of res.words) if (w.status === 'missing') w.status = 'review';
    state.results[state.page] = res;
    state.sessionAudio = audio;
    state.slices = buildSlices(chunks, res);
    renderPage();
    showSummary(res);
    logErrors(res);
    saveProgressFor(res);
    $('micline').textContent = 'تم. دوس على أي كلمة معلّمة لو عايز تراجعها';
  } catch (e) {
    console.error(e);
    $('micline').textContent = 'حصل خطأ في التحليل: ' + e.message;
  }
}

function recompute(res) {
  res.ok = res.words.filter((w) => w.status === 'ok').length;
  res.bad = res.words.filter((w) => w.status === 'harakat' || w.status === 'wrong' || w.status === 'bad').length;
  res.review = res.words.filter((w) => w.status === 'review').length;
  res.mastery = res.total ? Math.round((res.ok / res.total) * 100) : 0;
}

function showSummary(res) {
  recompute(res);
  const bits = [`إتقان ${ar(res.mastery)}٪`, `صح ${ar(res.ok)}/${ar(res.total)}`];
  if (res.bad) bits.push(`غلط ${ar(res.bad)}`);
  if (res.review) bits.push(`مراجعة ${ar(res.review)}`);
  $('micline').textContent = bits.join(' · ');
}

/* ---------------- نافذة الكلمة ---------------- */
let popIdx = null;

function openPop(i) {
  const res = state.results[state.page];
  if (!res) return;
  const w = res.words[i];
  popIdx = i;
  const label = { harakat: 'التشكيل مختلف', wrong: 'كلمة مختلفة', bad: 'كلمة مختلفة', review: 'سكوت طويل — كلمة ناقصة؟' }[w.status] || '';
  $('popTitle').textContent = `«${w.text}» — ${label}`;
  $('popUserRow').hidden = w.status === 'review' || !state.slices || !state.slices[i];
  $('pop').hidden = false;
}

function closePop() { $('pop').hidden = true; popIdx = null; }
function closeDrawer() { $('drawer').hidden = true; $('drawerBack').hidden = true; }

function playUser() {
  if (popIdx === null || !state.sessionAudio || !state.slices) return;
  const sl = state.slices[popIdx];
  if (!sl) return;
  const url = URL.createObjectURL(wavBlob(state.sessionAudio, sl[0], sl[1]));
  state.urls.push(url);
  new Audio(url).play();
}

function playReciter() {
  const el = $('reciterAudio');
  el.currentTime = 0;
  el.play();
}

function markOk() {
  if (popIdx === null) return;
  const res = state.results[state.page];
  res.words[popIdx].status = 'ok';
  recompute(res);
  state.corrections[`${state.page}:${popIdx}`] = 'ok';
  removeFromLog(state.page, popIdx);
  closePop();
  renderPage();
  showSummary(res);
  saveProgressFor(res);
}

function markBad() {
  if (popIdx === null) return;
  const res = state.results[state.page];
  const w = res.words[popIdx];
  if (w.status === 'ok') w.status = 'bad';
  recompute(res);
  logErrors(res);
  closePop();
  renderPage();
  showSummary(res);
  saveProgressFor(res);
}

/* ---------------- التخزين ---------------- */
function readLog() { try { return JSON.parse(localStorage.getItem('tasmee.errors') || '[]'); } catch { return []; } }
function writeLog(l) { localStorage.setItem('tasmee.errors', JSON.stringify(l.slice(-500))); }

function logErrors(res) {
  const list = readLog();
  const p = state.page;
  for (let i = list.length - 1; i >= 0; i--) if (list[i].p === p) list.splice(i, 1);
  res.words.forEach((w, i) => {
    const bad = w.status === 'harakat' || w.status === 'wrong' || w.status === 'bad';
    if (bad && !state.corrections[`${p}:${i}`]) {
      list.push({ p, i, word: w.text, type: w.status, heard: w.heard || '', ts: Date.now() });
    }
  });
  writeLog(list);
}

function removeFromLog(p, i) { writeLog(readLog().filter((e) => !(e.p === p && e.i === i))); }

function saveProgressFor(res) {
  const pr = progress();
  pr[String(state.page)] = Math.max(pr[String(state.page)] || 0, res.mastery);
  saveProgress(pr);
}

function renderLog() {
  const list = readLog().slice().reverse();
  const box = $('logList');
  box.innerHTML = '';
  if (!list.length) { box.innerHTML = '<div class="card" style="text-align:center">مفيش أخطاء مسجلة.</div>'; return; }
  for (const e of list) {
    const d = document.createElement('div');
    d.className = 'errrow';
    const tag = e.type === 'harakat' ? 'حركة' : 'كلمة';
    d.innerHTML = `<div><div class="eword">${e.word}</div><div class="emeta">صفحة ${ar(e.p)}</div></div><div class="tag b">${tag}</div>`;
    box.appendChild(d);
  }
}

/* ---------------- النتيجة ---------------- */
function endSession() {
  let total = 0, ok = 0, bad = 0, review = 0;
  const items = [];
  for (const k of Object.keys(state.results)) {
    const r = state.results[k];
    recompute(r);
    total += r.total; ok += r.ok; bad += r.bad; review += r.review;
    for (const w of r.words) if (w.status !== 'ok') items.push({ ...w });
  }
  const mastery = total ? Math.round((ok / total) * 100) : 0;
  $('scoreVal').textContent = ar(mastery) + '٪';
  $('errCount').textContent = ar(bad);
  $('revCount').textContent = ar(review);
  const box = $('resultList');
  box.innerHTML = '';
  if (!items.length) box.innerHTML = '<div class="card" style="text-align:center">مفيش أخطاء. تمام!</div>';
  for (const it of items) {
    const isReview = it.status === 'review';
    const d = document.createElement('div');
    d.className = 'errrow';
    d.innerHTML = `<div><div class="eword">${it.text}</div><div class="emeta">صفحة ${ar(state.page)}</div></div>
      <div class="tag ${isReview ? 'm' : 'b'}">${isReview ? 'للمراجعة' : 'غلط'}</div>`;
    box.appendChild(d);
  }
  const next = state.page + 1;
  $('nextPageCard').textContent = next <= 604 ? `الصفحة الجاية: ${ar(next)}` : 'خلصت المصحف';
  for (const u of state.urls) URL.revokeObjectURL(u);
  state.urls = [];
  state.sessionAudio = null;
  state.slices = null;
  if (state.rec) { try { state.rec.rec.stop(); } catch {} state.rec = null; }
  showScreen('result');
}

/* ---------------- ربط ---------------- */
function bind() {
  $('search').oninput = renderHome;
  $('mushafBtn').onclick = () => { if (state.page) showScreen('session'); else showScreen('home'); };
  $('hideBtn').onclick = () => { state.hideVerses = !state.hideVerses; renderPage(); };
  $('prevBtn').onclick = () => { if (state.page > 1) openPage(state.page - 1); };
  $('nextBtn').onclick = () => { if (state.page < 604) openPage(state.page + 1); };
  $('bigMic').onclick = () => {
    if (state.rec) { stopRec(); return; }
    if (!state.ready) {
      state.pendingRec = true;
      const pct = state.modelPct || 0;
      setMic(pct < 100
        ? `الموديل لسه بينزل ${ar(pct)}٪ — سيب الصفحة مفتوحة وهبدأ لوحدي أول ما يخلص`
        : 'بجهّز الموديل… هستنى ثانية وأبدأ لوحدي');
      return;
    }
    startRec(!state.pagePicked);
  };
  $('againBtn').onclick = () => { state.results = {}; state.corrections = {}; showScreen('session'); renderPage(); };
  $('nextPageBtn').onclick = () => { if (state.page < 604) openPage(state.page + 1); };
  $('popUser').onclick = playUser;
  $('popReciter').onclick = playReciter;
  $('popRight').onclick = markOk;
  $('popWrong').onclick = markBad;
  $('clearLog').onclick = () => { if (confirm('تمسح السجل كله؟')) { writeLog([]); renderLog(); } };
  $('pop').addEventListener('click', (e) => { if (e.target.id === 'pop') closePop(); });
  window.addEventListener('pagehide', () => {
    state.sessionAudio = null; state.slices = null;
    for (const u of state.urls) URL.revokeObjectURL(u);
    state.urls = [];
  });
  const savedTheme = localStorage.getItem('tasmee.theme');
  if (savedTheme) document.documentElement.dataset.theme = savedTheme;
  const savedFs = localStorage.getItem('tasmee.fs');
  if (savedFs) document.documentElement.style.setProperty('--fs', savedFs + 'px');

  $('drawerBtn').onclick = () => { $('drawer').hidden = false; $('drawerBack').hidden = false; };
  $('drawerClose').onclick = closeDrawer;
  $('drawerBack').onclick = closeDrawer;
  $('drTheme').onclick = () => { $('themeBtn') && null; const el = document.documentElement; const next = el.dataset.theme === 'night' ? 'day' : 'night'; el.dataset.theme = next; localStorage.setItem('tasmee.theme', next); };
  $('drLog').onclick = () => { closeDrawer(); showScreen('log'); };
  $('drPlan').onclick = () => { closeDrawer(); if (state.page) showScreen('session'); };
  $('drAbout').onclick = () => { closeDrawer(); alert('تسميع — تطبيق مجاني لتسميع القرآن.\nالموديل بيشتغل جوه المتصفح، وصوتك مبيطلعش من جهازك.'); };
  $('drMushaf').onclick = () => alert('المصحف: مصحف المدينة (حفص عن عاصم).');
  $('drFont').onclick = () => {
    const cur = Number((localStorage.getItem('tasmee.fs') || '21'));
    const next = cur >= 25 ? 18 : cur + 1;
    localStorage.setItem('tasmee.fs', String(next));
    document.documentElement.style.setProperty('--fs', next + 'px');
  };
}

(async function main() {
  bind();
  await loadData();
  renderHome();
  const last = Number(localStorage.getItem('tasmee.lastPage') || 0);
  openPage(last >= 1 && last <= 604 ? last : 1);
  state.pagePicked = false;
  initModel();
})();

window.__tasmee = { state, openPage, renderPage, showSummary, openPop, endSession, showScreen, locatePage, pageWords, paintLive };
