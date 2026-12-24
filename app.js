import { compare, wordsLetters } from './norm.js';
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

window.__timing = {};
const tmark = (k) => { try { window.__timing[k] = Math.round(performance.now()); } catch (e) {} };
tmark('boot');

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
  mode: 'recite',
  paused: false,
  silenceMs: 0,
  speechMs: 0,
  index: null,
  pageNorm: null,
  locateTimer: null,
  locateBusy: false,
  lastLocate: null,
  surahPage: {},
  hideVerses: localStorage.getItem('tasmee.hideVerses') === '1',
  hideAyahMarks: localStorage.getItem('tasmee.hideAyahMarks') === '1',
};

const pad3 = (n) => String(n).padStart(3, '0');
const reciterUrl = (s, a) => `https://everyayah.com/data/${RECITER}/${pad3(s)}${pad3(a)}.mp3`;
const ar = (n) => String(n).replace(/\d/g, (d) => '٠١٢٣٤٥٦٧٨٩'[d]);

/* ---------------- بيانات ---------------- */
function hasQuran() { return !!(state.quran && Array.isArray(state.quran.chapters) && state.quran.chapters.length === 114); }
function hasMushaf() { return !!(state.mushaf && Object.keys(state.mushaf).length > 100); }

async function loadJsonRetry(path, tries = 3) {
  for (let i = 1; i <= tries; i++) {
    try {
      const r = await fetch(path, { cache: 'reload' });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      if (window.__log) window.__log('data', 'loadJson(' + path + ', try=' + i + ') → ok');
      return j;
    } catch (e) {
      if (window.__log) window.__log('data', 'fail(loadJson, ' + path + ', try=' + i + ') → ' + ((e && e.message) || e), '', true);
      try {
        const c = await caches.match(path);
        if (c) { const j = await c.json(); if (window.__log) window.__log('data', 'loadJson(' + path + ') → من الكاش'); return j; }
      } catch (e2) {}
      await new Promise((r) => setTimeout(r, 400 * i));
    }
  }
  return null;
}

function showDataError(which) {
  try {
    const box = document.getElementById('dataErr');
    if (box) {
      box.hidden = false;
      const d = document.getElementById('dataErrWhy');
      if (d) d.textContent = 'الملف اللي مش محمّل: ' + which;
    }
  } catch (e) {}
}

async function loadData() {
  // كل ملف لوحده: أول ما يوصل بيتعيّن وبيترسم — مفيش انتظار لملف تاني
  const qP = loadJsonRetry('quran.json').then((q) => {
    if (q && q.chapters && q.chapters.length) {
      state.quran = q;
      if (window.__log) window.__log('data', 'state.quran=ok (' + q.chapters.length + ' سورة)');
      try { renderTabs(); } catch (e) { if (window.__log) window.__log('ui', 'fail(renderTabs) → ' + e.message + ' @' + ((e.stack || '').split('\n')[1] || '').trim().slice(0, 60), '', true); }
      try { renderHome(); } catch (e) { if (window.__log) window.__log('ui', 'fail(renderHome) → ' + e.message + ' @' + ((e.stack || '').split('\n')[1] || '').trim().slice(0, 60), '', true); }
    } else if (window.__log) {
      window.__log('data', 'fail(loadData, quran) → محتوى غير صالح', '', true);
    }
    return q;
  });
  const mP = loadJsonRetry('mushaf_full.json').then((m) => {
    const n = m ? Object.keys(m).length : 0;
    if (n > 100) {
      state.mushaf = m;
      if (window.__log) window.__log('data', 'state.mushaf=ok (' + n + ' صفحة)');
      try {
        for (const [pg, page] of Object.entries(m)) {
          for (const line of page.lines) {
            if (line.t !== 'x') continue;
            for (const w of line.w) {
              const su = String(w[0]).split(':')[0];
              if (!state.surahPage[su]) state.surahPage[su] = Number(pg);
            }
          }
        }
        buildIndex();
        if (state.page) renderPage();
        renderTabs();
      } catch (e) { if (window.__log) window.__log('data', 'fail(buildIndex) → ' + e.message, '', true); }
    } else if (window.__log) {
      window.__log('data', 'fail(loadData, mushaf) → محتوى غير صالح', '', true);
    }
    return m;
  });
  try { state.bands = await fetch('surah_bands.json').then((r) => r.json()); } catch (e) { state.bands = {}; }
  const [q, m] = await Promise.all([qP, mP]);
  if (!q && !m) showDataError('quran.json + mushaf_full.json');
  return !!(q || m);
}

let beepCtx = null;
function beep(kind) {
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    beepCtx = beepCtx || new AC();
    if (beepCtx.state === 'suspended') beepCtx.resume();
    const cfg = ({ start: [640, 0.10], stop: [420, 0.14], error: [220, 0.18], ok: [780, 0.08] })[kind] || [520, 0.08];
    const osc = beepCtx.createOscillator();
    const g = beepCtx.createGain();
    osc.type = 'sine';
    osc.frequency.value = cfg[0];
    const t = beepCtx.currentTime;
    g.gain.setValueAtTime(0.05, t);
    g.gain.exponentialRampToValueAtTime(0.0001, t + cfg[1]);
    osc.connect(g); g.connect(beepCtx.destination);
    osc.start(t); osc.stop(t + cfg[1] + 0.02);
  } catch (e) {}
}

function buzz(ms) { try { if (navigator.vibrate) navigator.vibrate(ms); } catch (e) {} }

function toggleTheme() {
  const el = document.documentElement;
  const next = el.dataset.theme === 'night' ? 'day' : 'night';
  el.dataset.theme = next;
  localStorage.setItem('tasmee.theme', next);
  try { const w = $('mushaf').contentWindow; if (w && w.setDark) w.setDark(next === 'night'); } catch (e) {}
  try { const w2 = $('mushaf2').contentWindow; if (w2 && w2.setDark) w2.setDark(next === 'night'); } catch (e) {}
}

function pageLines(n) {
  if (!hasMushaf() || !state.mushaf[String(n)]) return []; return (state.mushaf[String(n)] || {}).lines || []; }

/** كلمات الصفحة بالترتيب مع فصل رقم الآية */
function pageWords(n) {
  if (!hasMushaf() || !state.mushaf[String(n)]) return [];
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


/* الصفحة بتسمّي الكلمة بسورة:آية:رقمها جوه الآية — لازم نحوّل قبل التلوين أو القايمة */
function domLoc(words, i) {
  const v = words[i].verse;
  let k = 0;
  for (let j = 0; j <= i; j++) if (words[j].verse === v) k++;
  return v + ':' + k;
}
function indexByDomLoc(words, loc) {
  const p = String(loc).split(':');
  if (p.length < 3) return -1;
  const v = p[0] + ':' + p[1], n = Number(p[2]);
  let k = 0;
  for (let i = 0; i < words.length; i++) {
    if (words[i].verse === v) { k++; if (k === n) return i; }
  }
  return -1;
}

function buildIndex() {
  const pages = {};
  const idx = { 2: new Map(), 3: new Map(), 4: new Map() };
  for (const n of Object.keys(state.mushaf)) {
    const p = Number(n);
    const ws = wordsLetters(pageWords(p).map((w) => w.text).join(' '));
    pages[p] = ws;
    for (const k of [2, 3, 4]) {
      const m = idx[k];
      for (let i = 0; i + k <= ws.length; i++) {
        const key = ws.slice(i, i + k).join(' ');
        let a = m.get(key);
        if (!a) { a = []; m.set(key, a); }
        if (a[a.length - 1] !== p) a.push(p);
      }
    }
  }
  state.pageNorm = pages;
  state.index = idx;
}

const LOC_MAX = 20;

/** بيدوّر على الصفحة: تصويت من مقاطع الكلمات + محاذاة فعلية مع كل صفحة مرشّحة */
function locatePage(text) {
  const r = locatePageCalc(text);
  if (window.__log) {
    window.__log('page', 'matchWords(words=' + (r.words || 0) + ') → ' + (r.page ? 'page=' + r.page + ' score=' + (r.score || 0) + '/' + (r.need || 0) : 'none (' + (r.reason || '?') + ') best=' + (r.best || '-') + ' ' + (r.score || 0) + '/' + (r.need || 0)));
  }
  return r;
}

const LOC_MIN_WORDS = 8;   // أقل من كده مش دليل على صفحة — بنسأل بدل ما نقفل غلط

function locatePageCalc(text) {
  const w = wordsLetters(text || '');
  if (w.length < 3) return { page: null, reason: 'short', words: w.length };
  if (w.length < LOC_MIN_WORDS) return { page: null, reason: 'few', words: w.length };
  const q = w.slice(0, LOC_MAX);
  const votes = new Map();
  for (const k of [4, 3, 2]) {
    const m = state.index[k];
    if (!m) continue;
    for (let i = 0; i + k <= q.length; i++) {
      const hits = m.get(q.slice(i, i + k).join(' '));
      if (!hits) continue;
      for (const p of hits) votes.set(p, (votes.get(p) || 0) + (k - 1));
    }
  }
  if (!votes.size) return { page: null, reason: 'weak', best: 0, score: 0, words: q.length };
  const cands = [...votes.entries()].sort((a, b) => b[1] - a[1]).slice(0, 40);
  const scored = cands.map(([p, v]) => {
    const ref = pageWords(p).map((x) => x.text).join(' ');
    const r = compare(ref, q.join(' '));
    // درجة ناعمة: القريبة = ١، المتوسطة = ٠.٥ — أحسن من العد الحرفي للجُمل القصيرة
    let exact = 0;
    for (const x of r.words) {
      if (x.status === 'ok' || x.status === 'harakat' || x.status === 'close') exact += 1;
      else if (x.status === 'unsure') exact += 0.5;
    }
    return { page: p, votes: v, exact };
  });
  scored.sort((a, b) => b.exact - a.exact || b.votes - a.votes);
  const best = scored[0], second = scored[1] || { exact: 0 };
  // الثقة: لازم نسبة معقولة من الكلمات المسموعة، مش كلمتين في صفحة فيها ١٠٠
  const need = Math.max(4, Math.ceil(q.length * 0.6));
  const cur = Number(state.page) || 0;
  const near = cur ? scored.filter((s) => Math.abs(s.page - cur) <= 3) : scored;
  const bestNear = near[0] || null;
  const out = { page: null, best: best.page, score: best.exact, need: need, second: second.exact, words: q.length, cur: cur };
  // ١) نافذة الصفحة الحالية (±٣) الأول
  if (bestNear && bestNear.exact >= need) {
    const secondNear = near[1] || { exact: 0 };
    const tieNear = bestNear.exact === secondNear.exact && bestNear.votes >= Math.max(4, secondNear.votes * 1.6);
    const marginNear = bestNear.exact > secondNear.exact
      ? (bestNear.exact >= secondNear.exact + 1 || bestNear.exact >= secondNear.exact * 1.3)
      : tieNear;
    if (marginNear) { out.page = bestNear.page; out.kind = 'align'; return out; }
  }
  // ٢) برّه النافذة: لازم تفوّق واضح جدًا، وإلا بنسأل المستخدم هو في أي صفحة
  const farDecisive = best.exact >= need && best.exact >= second.exact + 2 && best.votes >= Math.max(6, second.votes * 2);
  if (farDecisive) { out.page = best.page; out.kind = 'align'; return out; }
  out.reason = cur ? 'far' : 'weak';
  return out;
}

/* ---------------- خطوط QCF + ملاءمة الصفحة ---------------- */
const QCF_CDN = 'https://verses.quran.foundation/fonts/quran/hafs/v2/woff2/p';
const pageFonts = new Map();
async function fetchFontBlob(u) {
  try {
    const c = await caches.open(MUSHAF_CACHE);
    const hit = await c.match(u, { ignoreSearch: true });
    if (hit) return { blob: await hit.blob(), from: 'cache' };
  } catch (e) {}
  try {
    const r = await fetch(u);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const b = await r.blob();
    if (b.size < 20000) { if (window.__log) window.__log('font', 'fail(loadFont, ' + u.split('/').pop() + ') → ' + b.size + 'B صغير جدًا', '', true); return null; }
    try { const c2 = await caches.open(MUSHAF_CACHE); await c2.put(u, new Response(b.slice(0), { headers: { 'Content-Type': 'font/woff2' } })); } catch (e) {}
    return { blob: b, from: 'net' };
  } catch (e) { return null; }
}
async function ensurePageFont(n) {
  const name = 'QCF_P' + String(n).padStart(3, '0');
  if (pageFonts.has(name)) return pageFonts.get(name) ? name : null;
  const local = new URL('fonts/' + name + '.woff2', location.href).href;
  const cdn = QCF_CDN + n + '.woff2';
  let got = await fetchFontBlob(local);
  let src = 'local';
  if (!got) { got = await fetchFontBlob(cdn); src = 'cdn'; }
  if (!got) {
    pageFonts.set(name, false);
    if (window.__log) window.__log('font', 'fail(loadFont, page=' + n + ', file=' + name + '.woff2) → not loaded', '', true);
    return null;
  }
  try {
    const u = URL.createObjectURL(got.blob);
    const st = document.createElement('style');
    st.textContent = "@font-face{font-family:'" + name + "';src:url('" + u + "') format('woff2');font-display:block;}";
    document.head.appendChild(st);
    pageFonts.set(name, true);
    if (window.__log) window.__log('font', 'loadFont(page=' + n + ', src=' + src + ', from=' + got.from + ') → ok');
    return name;
  } catch (e) {
    pageFonts.set(name, false);
    if (window.__log) window.__log('font', 'fail(loadFont, page=' + n + ') → ' + ((e && e.message) || e), '', true);
    return null;
  }
}

const SHEET_W = 600, SHEET_H = 840, SHEET_PAGES = 3;
function fitSheet() {
  const stage = $('stage'), sheet = $('sheet');
  if (!stage || !sheet) return;
  // الصفحة بتترسم بتخطيطها الأصلي ٦٠٠×٨٤٠ وبعدين تتكبّر كوحدة واحدة — تحويل مقياس واحد
  const sw = stage.clientWidth, sh = stage.clientHeight;
  const scale = Math.min((sw - 8) / SHEET_W, (sh - 8) / SHEET_H);
  const k = scale > 0 ? scale : 1;
  sheet.style.position = 'absolute';
  sheet.style.top = '0';
  sheet.style.left = '0';
  sheet.style.margin = '0';
  sheet.style.transformOrigin = 'top left';
  state.sheetScale = k;
  state.sheetX = (sw - SHEET_W * k) / 2;
  state.sheetY = (sh - SHEET_H * k) / 2;
  setSheetDrag(0, false);
}
window.addEventListener('resize', function () { try { fitSheet(); } catch (e) {} try { placeDbg(); } catch (e) {} });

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
  if (window.__log) window.__log('ui', 'openScreen(name=' + name + ') → ok');
  setTimeout(() => { try { fitSheet(); } catch (e) {} }, 30);
  setTimeout(() => { try { placeDbg(); } catch (e) {} }, 60);
  // أول تشغيل: مفيش الرئيسية قبل الإقلاع
  try { if (name === 'home' && localStorage.getItem('tasmee.onboarded') !== '1') name = 'onboarding'; } catch (e) {}
  document.body.classList.toggle('ob-mode', name === 'onboarding');
  for (const el of document.querySelectorAll('.screen')) el.classList.remove('active');
  $(name).classList.add('active');
  // صفحة المصحف بتتنقل مع الشاشة: ظاهرة في الرئيسية والقارئ (زي ترتيل)
  try {
    const st = $('stage');
    if (st && $('home') && $('session')) {
      if (name === 'home' && st.parentElement !== $('home')) $('home').appendChild(st);
      else if (name === 'session' && st.parentElement !== $('session')) $('session').insertBefore(st, $('session').firstChild);
      setTimeout(() => { try { fitSheet(); } catch (e) {} }, 40);
      setTimeout(() => { try { fitSheet(); } catch (e) {} }, 300);
    }
  } catch (e) {}
  if (name === 'home') renderHome();
  if (name === 'log') renderLog();
  setTimeout(() => { try { auditImages(name); } catch (e) {} }, 400);
  if (name === 'techlog') {
    try { localStorage.setItem('tasmee.logSeen', String((window.__logRead ? window.__logRead() : []).length)); } catch (e) {}
    const lb = $('logBadge'); if (lb) lb.hidden = true;
    renderTechLog();
  }
  const onSession = name === 'session';
  $('hideBtn').hidden = !onSession;
  $('prevBtn').hidden = !onSession;
  $('nextBtn').hidden = !onSession;
  if ($('mushafBtn')) $('mushafBtn').classList.toggle('on', onSession);
  if ($('resultBar')) $('resultBar').hidden = name !== 'result';
  const isTab = name === 'tabDashboard' || name === 'tabSurahs' || name === 'tabActivity' || name === 'tabMenu';
  // الشريط السفلي بأربع تابات (زي ترتيل) ظاهر في الرئيسية وفي التابات — مش في القارئ
  const shell = isTab || name === 'home';
  const chrome = name === 'onboarding' ? false : true;
  const t0 = document.querySelector('.topbar'), b0 = document.querySelector('.bottombar');
  if (!chrome) { if (t0) t0.style.display = 'none'; if (b0) b0.style.display = 'none'; }
  else if (!isTab) { if (t0) t0.style.display = ''; if (b0) b0.style.display = ''; }
  const tb = $('tabbar');
  if (tb) tb.hidden = !shell;
  const top = document.querySelector('.topbar'), bot = document.querySelector('.bottombar');
  if (top) top.style.display = isTab ? 'none' : '';
  if (bot) bot.style.display = shell ? 'none' : '';
  if ($('home')) $('home').style.paddingBottom = (name === 'home') ? '84px' : '';
}




/* ---------------- أزرار النتيجة ---------------- */
function playSessionFrom(idx) {
  if (!state.sessionAudio || !state.slices) return;
  const sl = state.slices[idx] || state.slices[0];
  if (!sl) return;
  const url = URL.createObjectURL(wavBlob(state.sessionAudio, sl[0], sl[1]));
  const a = new Audio(url);
  a.onended = () => URL.revokeObjectURL(url);
  a.play().catch(() => {});
  state.sessionPlayer = a;
}
function firstErrorIdx() {
  const res = state.results[state.page];
  if (!res) return 0;
  for (let i = 0; i < res.words.length; i++) {
    const st = res.words[i].status;
    if (st === 'wrong' || st === 'bad' || st === 'review' || st === 'missing') return i;
  }
  return 0;
}

/* ---------------- الإقلاع ---------------- */
function showUpdateBar() {
  const b = $('updBar');
  if (b) b.hidden = false;
}

function applyUpdate() {
  const reg = state.swReg;
  const w = reg && (reg.waiting || reg.installing);
  state.swReloading = true;
  if (w) { try { w.postMessage({ type: 'SKIP_WAITING' }); } catch (e) {} }
  setTimeout(() => { location.reload(); }, 900);
}

function initSW() {
  if (!('serviceWorker' in navigator)) return;
  navigator.serviceWorker.register('./sw.js').then((reg) => {
    state.swReg = reg;
    if (window.__log) window.__log('sw', 'الـSW اتسجل — نشط: ' + (reg.active ? 'أيوة' : 'لأ') + (reg.waiting ? ' · في انتظار' : ''));
    try { reg.update(); } catch (e) {}
    if (reg.waiting && navigator.serviceWorker.controller) showUpdateBar();
    reg.addEventListener('updatefound', () => {
      const nw = reg.installing;
      if (!nw) return;
      nw.addEventListener('statechange', () => {
        if (nw.state === 'installed' && navigator.serviceWorker.controller) showUpdateBar();
      });
    });
  }).catch((e) => { if (window.__log) window.__log('sw', 'فشل تسجيل الـSW', e && e.message, true); });
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (state.swReloading) { state.swReloading = false; location.reload(); }
  });
}

function hideSplash() {
  const sp = $('splash');
  if (!sp) return;
  sp.classList.add('hide');
  setTimeout(() => { sp.style.display = 'none'; }, 600);
}

function obShow(n) {
  document.querySelectorAll('.ob-step').forEach((el) => { el.hidden = Number(el.dataset.step) !== n; });
}
function obBind() {
  const pick = (id, next, save) => {
    const box = $(id);
    if (!box) return;
    [...box.querySelectorAll('button')].forEach((b) => {
      b.onclick = () => {
        [...box.querySelectorAll('button')].forEach((x) => x.classList.remove('on'));
        b.classList.add('on');
        if (save) localStorage.setItem(save, b.dataset.v);
        setTimeout(() => obShow(next), 180);
      };
    });
  };
  pick('obIntent', 5, 'tasmee.intent');
  if ($('obIntentNext')) $('obIntentNext').onclick = () => obShow(5);
  if ($('obSkip')) $('obSkip').onclick = () => obShow(1);
  if ($('obAllowMic')) $('obAllowMic').onclick = async () => {
    try { const st = await navigator.mediaDevices.getUserMedia({ audio: true }); st.getTracks().forEach((t) => t.stop()); setMic('الميكروفون جاهز'); } catch (e) {}
    obShow(1);
  };
  pick('obJuz', 2, 'tasmee.juzMemorized');
  pick('obActive', 3, 'tasmee.activeMemorizing');
  pick('obPages', 4, 'tasmee.pagesGoal');
  if ($('obDone')) $('obDone').onclick = () => {
    localStorage.setItem('tasmee.onboarded', '1');
    const pg = Number(localStorage.getItem('tasmee.pagesGoal') || 1);
    const arr = goalsData();
    if (!arr.length) { arr.push({ type: localStorage.getItem('tasmee.activeMemorizing') === '1' ? 'memorize' : 'review', from: 1, to: pg, perDay: pg, at: new Date().toISOString() }); saveGoals(arr); }
    showTab('tabDashboard');
  };
}

/* ---------------- تابات ترتيل الأربعة ---------------- */
function goalsData() { try { return JSON.parse(localStorage.getItem('tasmee.goals') || '[]'); } catch (e) { return []; } }
function saveGoals(g) { localStorage.setItem('tasmee.goals', JSON.stringify(g)); }
function showEduTip() {
  if (localStorage.getItem('tasmee.eduShown') === '1') return;
  const t = $('eduTip'); if (t) t.hidden = false;
}

/** قايمة السور في تاب «السور» — ١١٤ سورة بأسمائها وأرقامها */
function renderSurahTab() {
  const el = $('surahListTab');
  if (!el) return;
  const ch = (state.quran && state.quran.chapters) || [];
  const q = (($('surahSearch') || {}).value || '').trim();
  const rows = ch.map((c, i) => ({ n: i + 1, name: c[1] })).filter((r) => !q || r.name.includes(q) || String(r.n) === q);
  el.innerHTML = rows.length
    ? rows.map((r) => `<div class="surah-row" data-surah="${r.n}"><span>${r.name}</span><span>${ar(r.n)}</span></div>`).join('')
    : '<div class="goal-sub" style="padding:12px 4px">مفيش سورة بالاسم ده</div>';
  [...el.querySelectorAll('.surah-row')].forEach((x) => {
    x.onclick = () => {
      const n = Number(x.dataset.surah);
      const p = firstPageOfSurah(n) || state.surahPage[String(n)] || null;
      if (p) { openPage(Number(p)); showScreen('session'); }
      else setMic('مقدرتش ألاقي صفحة السورة دي');
    };
  });
}

/** سجل العمليات */
function renderTechLog() {
  const list = (window.__logRead ? window.__logRead() : []).slice().reverse();
  const box = $('techList');
  const errN = window.__logErrCount ? window.__logErrCount() : 0;
  if ($('techCount')) $('techCount').textContent = list.length ? ar(list.length) + ' عملية مسجّلة (الأحدث فوق)' : 'مفيش عمليات مسجلة';
  if (!box) return;
  box.innerHTML = list.length
    ? list.map((e) => `<div class="techrow${e.e ? ' iserr' : ''}"><span class="lgk k-${e.k}">${e.k}</span><span class="tm">${e.m}${e.x ? '<br><span style="opacity:.6">' + e.x + '</span>' : ''}</span><span class="tt">${e.ms == null ? '' : ar(e.ms) + 'ms'}</span></div>`).join('')
    : '<div class="card" style="text-align:center">مفيش أحداث مسجلة.</div>';
}

/** حزمة المصحف: نص الصفحات + الفهرس + خطوط QCF — تنزيل مرة واحدة في كاش مستقل */
const MUSHAF_CACHE = 'tasmee-mushaf-v3';
const mushafBundle = { done: 0, total: 0, ready: false, busy: false };

function paintBoot() {
  const m = $('bootMushafPct'), f = $('bootMushafFill'), mp = $('bootModelPct'), mf = $('bootModelFill'), box = $('boot');
  if (m && f) { const p = mushafBundle.total ? Math.round((mushafBundle.done / mushafBundle.total) * 100) : 0; m.textContent = ar(p) + '٪'; f.style.width = p + '%'; }
  if (mp && mf) { const p = state.ready ? 100 : Math.round((state.modelPct || 0)); mp.textContent = ar(p) + '٪'; mf.style.width = p + '%'; }
  if (box) {
    const mushafDone = mushafBundle.ready || mushafBundle.total === 0;
    const modelDone = !!state.ready;
    const wasHidden = box.hidden;
    box.hidden = true;  // البوابة مابتغطيش التطبيق — التقدّم بيبان في سطر الموديل والسجل
    if (box.hidden && !wasHidden && window.__log) window.__log('boot', 'خلص التحميل — الشاشة اتقفلت (مصحف ' + (mushafDone ? '١٠٠' : 'ناقص') + '٪، موديل ' + (modelDone ? '١٠٠' : 'ناقص') + '٪)');
    if ($('bootNote')) $('bootNote').textContent = (mushafDone && !modelDone) ? 'خلص المصحف — فاضل موديل الصوت' : (!mushafDone && modelDone ? 'خلص الموديل — فاضل المصحف' : '');
  }
}

async function ensureMushafBundle() {
  if (mushafBundle.busy) return;
  mushafBundle.busy = true;
  const t0 = Date.now();
  if (window.__log) window.__log('data', 'downloadMushaf() → start');
  let cache = null;
  try { cache = await caches.open(MUSHAF_CACHE); } catch (e) { cache = null; }
  let files = [];
  try {
    const res = await fetch('mushaf_bundle.json');
    files = (await res.json()).files || [];
  } catch (e) {
    if (window.__log) window.__log('mushaf', 'فشل قراءة قائمة حزمة المصحف', e && e.message);
    mushafBundle.busy = false; mushafBundle.ready = false; paintBoot(); return;
  }
  mushafBundle.total = files.length;
  let done = 0, failed = 0;
  const queue = files.slice();
  const worker = async () => {
    for (;;) {
      const f = queue.shift();
      if (!f) return;
      const url = new URL(f, location.href).href;
      let ok = false;
      if (cache) { try { ok = !!(await cache.match(url, { ignoreVary: true })); } catch (e) { ok = false; } }
      if (!ok) {
        for (let a = 0; a < 2 && !ok; a++) {
          try {
            const res = await fetch(url, { cache: 'reload' });
            if (res.ok && cache) { await cache.put(url, res.clone()); ok = true; }
          } catch (e) {
            if (window.__log) window.__log('mushaf', 'فشل تنزيل ' + f.slice(0, 90) + ' (محاولة ' + (a + 1) + ')', e && e.message);
          }
        }
      }
      if (!ok) failed++;
      done++; mushafBundle.done = done;
      if (done % 5 === 0 || done === files.length) {
        paintBoot();
        if (!state.ready && done % 20 === 0) {
          const p = Math.round((done / files.length) * 100);
          const mb = Math.round((done / files.length) * 48);
          setMic('بنزّل المصحف ' + ar(p) + '٪ (~' + ar(mb) + ' من ٤٨ ميجا)');
        }
      }
    }
  };
  await Promise.all([worker(), worker(), worker(), worker(), worker(), worker()]);
  mushafBundle.ready = failed === 0;
  mushafBundle.busy = false;
  if (window.__log) window.__log('data', 'downloadMushaf(files=' + done + ', failed=' + failed + ') → ' + Math.round((Date.now() - t0) / 1000) + 's');
  paintBoot();
  if (mushafBundle.ready) {
    try { localStorage.setItem('tasmee.mushafBundle', '1'); } catch (e) {}
    try {
      const all = await caches.keys();
      for (const n of all) {
        if (n.indexOf('tasmee-mushaf-') === 0 && n !== MUSHAF_CACHE) {
          await caches.delete(n);
          if (window.__log) window.__log('data', 'مسح حزمة مصحف قديمة: ' + n);
        }
      }
    } catch (e) {}
  }
}

/** فحص الصور: أي صورة مش بتحمّل (naturalWidth === 0) تتسجل في السجل */
function auditImages(where) {
  try {
    const imgs = document.images || [];
    let bad = 0;
    for (const im of imgs) {
      if (im.complete && im.naturalWidth === 0) {
        bad++;
        if (window.__log) window.__log('ui', 'صورة مش بتحمّل: ' + (im.currentSrc || im.src || '?').slice(-70) + ' (' + where + ')', '', true);
      }
    }
    if (window.__log) window.__log('ui', 'checkImages(where=' + where + ', total=' + imgs.length + ') → failed=' + bad);
    return bad;
  } catch (e) { return 0; }
}

function renderTabs() {
  // اللوحة
  const items = savedSessions();
  const streak = daysStreak();
  const g = goalsData();
  const goal = g[0];
  const done = todayCount();
  if ($('tabGreet')) $('tabGreet').textContent = 'السلام عليكم';
  if ($('tabGoalCard')) {
    $('tabGoalCard').innerHTML = goal
      ? `<div class="goal-head">${goal.type === 'memorize' ? 'هدف حفظ' : 'هدف مراجعة'}</div>
         <div class="goal-sub">صفحة ${ar(goal.from)} → ${ar(goal.to)} · ${ar(goal.perDay)} صفحة في اليوم</div>
         <div class="goal-sub">تبقَّت ${ar(Math.max(0, goal.perDay - done))} صفحة اليوم</div>`
      : '<div class="goal-head">مفيش هدف لسه</div><div class="goal-sub">أضف هدفًا من تاب نشاط</div>';
  }
  let resume = null;
  try { resume = JSON.parse(localStorage.getItem('tasmee.resume') || 'null'); } catch (e) { resume = null; }
  if (resume && resume.page && $('tabGoalCard')) {
    $('tabGoalCard').innerHTML += `<button class="btn-primary" id="resumeBtn" style="margin-top:10px">كمّل من حيث وقفت — صفحة ${ar(resume.page)}</button>`;
    const rb = $('resumeBtn');
    if (rb) rb.onclick = () => { openPage(resume.page); showScreen('session'); };
  }
  if (goal && done < goal.perDay && $('tabGoalCard')) {
    const nm = goal.type === 'memorize' ? 'الحفظ' : 'المراجعة';
    $('tabGoalCard').innerHTML += `<div class="goal-sub" style="color:#57D798;margin-top:6px">حان الوقت للعمل على هدف ${nm}</div>`;
  }
  if ($('tabTasks') ) {
    const doneN = done, totalN = goal ? goal.perDay : 0;
    const left = Math.max(0, totalN - doneN);
    $('tabTasks').innerHTML = `<div class="goal-head">مهام اليوم</div>
      <div class="goal-sub">جاهزة ${ar(totalN)} · متبقية ${ar(left)} · مكتملة ${ar(doneN)}</div>`;
  }
  if ($('tabNextReview')) {
    const nxt = new Date(); nxt.setDate(nxt.getDate() + 1);
    $('tabNextReview').innerHTML = `<div class="goal-head">المراجعة القادمة</div><div class="goal-sub">المراجعة القادمة خلال ${ar(24 - new Date().getHours())} ساعة</div>`;
  }
  // مؤشر الحفظ الدائري
  if ($('tabRing')) {
    const tot = goal ? Math.max(1, goal.to - goal.from + 1) : 1;
    const pctRing = Math.min(100, Math.round((done / tot) * 100));
    const C = 2 * Math.PI * 26;
    $('tabRing').innerHTML = `<div class="ring-wrap">
      <svg width="64" height="64" viewBox="0 0 64 64"><circle cx="32" cy="32" r="26" fill="none" stroke="rgba(255,255,255,.12)" stroke-width="6"/>
      <circle cx="32" cy="32" r="26" fill="none" stroke="#57D798" stroke-width="6" stroke-linecap="round"
        stroke-dasharray="${C}" stroke-dashoffset="${C - (C * pctRing) / 100}" transform="rotate(-90 32 32)"/></svg>
      <div><div class="ring-num">${ar(pctRing)}٪</div><div class="goal-sub">مؤشر الحفظ</div></div></div>`;
  }
  // استمع إلى تطورك بمرور الوقت
  if ($('tabTrend')) {
    const last7 = savedSessions().slice(-7);
    const trend = last7.length > 1
      ? (last7[last7.length - 1].mastery || 0) >= (last7[0].mastery || 0) ? 'في تحسّن' : 'محتاج مراجعة أكتر'
      : 'لسه محتاج تسميعات أكتر';
    $('tabTrend').innerHTML = `<div class="goal-head">استمع إلى تطورك بمرور الوقت</div><div class="goal-sub">${trend} · ${ar(last7.length)} تسميعة</div>`;
  }
  // أكمل المعلومات المفقودة
  if ($('tabMissing')) {
    const have = ['tasmee.intent', 'tasmee.juzMemorized', 'tasmee.activeMemorizing', 'tasmee.pagesGoal'].filter((k) => localStorage.getItem(k) !== null);
    $('tabMissing').innerHTML = have.length < 4
      ? `<div class="goal-head">أكمل المعلومات المفقودة للهدف للمتابعة</div><div class="goal-sub">${ar(4 - have.length)} معلومات ناقصة</div>`
      : '';
    if (have.length >= 4) $('tabMissing').hidden = true;
  }
  // اقرأ القرآن، وأهدِ القرآن
  if ($('tabGift')) {
    $('tabGift').innerHTML = `<div class="goal-head">اقرأ القرآن، وأهدِ القرآن</div><button class="btn-primary" id="giftNow" style="margin-top:8px;background:rgba(87,215,152,.14);color:#57D798">أهدِ تسميع لحد تحبه</button>`;
    const gb = $('giftNow');
    if (gb) gb.onclick = () => {
      const txt = 'تسميع — احفظ القرآن بالتلاوة: https://tasmee-belal.surge.sh';
      if (navigator.share) navigator.share({ title: 'تسميع', text: txt }).catch(() => {});
      else { try { navigator.clipboard.writeText(txt); } catch (e) {} setMic('اتنسخ رابط الإهداء'); }
    };
  }
  if ($('tabAyah')) {
    const v = state.quran && state.quran.verses ? Object.values(state.quran.verses)[0] : null;
    const txt = (state.quran && state.quran.chapters && state.quran.chapters[0]) ? 'آية كل يوم — «وَرَتِّلِ ٱلْقُرْءَانَ تَرْتِيلًا»' : '';
    $('tabAyah').innerHTML = `<div class="goal-sub">${txt}</div>`;
  }
  if ($('tabStreak')) {
    $('tabStreak').innerHTML = `<div class="goal-head">${ar(streak)} يوم</div>
      <div class="goal-sub">خاصية المداومة تظهر لك عدد الأيام المتتالية التي تقرأ أو تتلو فيها القرآن</div>`;
  }
  // السور
  try { renderJuzBar(); } catch (e) {}
  renderSurahTab();
  // التقدم
  if ($('progressCards')) {
    const ss = savedSessions();
    const last = ss.length ? (ss[ss.length - 1].at || '').slice(0, 10) : null;
    const reviews = ss.length;
    const byDay = {};
    for (const x of ss) { const d = (x.at || '').slice(0, 10); byDay[d] = (byDay[d] || 0) + 1; }
    const days = [];
    for (let i = 6; i >= 0; i--) { const d = new Date(); d.setDate(d.getDate() - i); const k = d.toISOString().slice(0, 10); days.push({ k, n: byDay[k] || 0 }); }
    const maxN = Math.max(1, ...days.map((d) => d.n));
    $('progressCards').innerHTML = `
      <div class="card"><div class="goal-head">التقدم</div>
        <div class="goal-sub">آخر مرة تمت المراجعة: ${last ? last : 'لسه'}</div>
        <div class="goal-sub">تمت المراجعة ${ar(reviews)} مرات</div>
        <div class="goal-sub">المراجعة القادمة: خلال ${ar(24 - new Date().getHours())} ساعة</div>
        <div class="bars">${days.map((d) => `<div class="bar-col"><div class="bar-v" style="height:${Math.round((d.n / maxN) * 46) + 3}px"></div><span>${d.k.slice(8)}</span></div>`).join('')}</div>
      </div>`;
  }
  // خريطة حرارة المصحف
  if ($('heatCard')) {
    const pgs = new Set();
    for (const k of Object.keys(state.results || {})) pgs.add(Number(k));
    savedSessions().forEach((x) => { if (x.page) pgs.add(Number(x.page)); });
    const tracked = pgs.size;
    let cells = '';
    for (let i = 1; i <= 604; i++) cells += `<span class="hm${pgs.has(i) ? ' on' : ''}"></span>`;
    $('heatCard').innerHTML = `<div class="goal-head">خريطة حرارة المصحف</div>
      <div class="goal-sub">${ar(tracked)} من ${ar(604)} صفحات قيد المراجعة</div>
      <div class="heatgrid">${cells}</div>`;
  }
  // نشاط = الأهداف
  if ($('goalsList')) {
    $('goalsList').innerHTML = g.length ? g.map((x, i) => `<div class="goal-row"><div><b>${x.type === 'memorize' ? 'حفظ' : 'مراجعة'}</b><div class="goal-sub">صفحة ${ar(x.from)} → ${ar(x.to)} · ${ar(x.perDay)} صفحة في اليوم</div></div><button class="ag-del" data-i="${i}">حذف</button></div>`).join('')
      : '<div class="card" style="text-align:center">أعدّ خطتك اليومية لترى مهامك هنا.</div>';
    [...$('goalsList').querySelectorAll('.ag-del')].forEach((b) => { b.onclick = () => {
      const arr = goalsData();
      const gone = arr.splice(Number(b.dataset.i), 1)[0];
      saveGoals(arr);
      if (gone) { let a = []; try { a = JSON.parse(localStorage.getItem('tasmee.goalsArch') || '[]'); } catch (e) {} a.push(gone); localStorage.setItem('tasmee.goalsArch', JSON.stringify(a.slice(-50))); }
      renderTabs();
    }; });
    // اقتراحات أهداف
    if ($('goalSuggest')) {
      const sug = [
        { t: 'صفحة في اليوم', type: 'memorize', perDay: 1 },
        { t: 'صفحتان في اليوم', type: 'memorize', perDay: 2 },
        { t: 'مراجعة ٥ صفحات', type: 'review', perDay: 5 },
        { t: 'ورد خفيف: نصف صفحة', type: 'review', perDay: 1 },
      ];
      $('goalSuggest').innerHTML = sug.map((x, i) => `<button data-s="${i}">${x.t}</button>`).join('');
      [...$('goalSuggest').querySelectorAll('button')].forEach((b) => {
        b.onclick = () => {
          const x = sug[Number(b.dataset.s)];
          document.querySelectorAll('.ag-type').forEach((n) => n.classList.toggle('on', n.dataset.type === x.type));
          $('agPerDay').value = String(x.perDay);
          $('agTo').value = String(Math.min(604, (Number($('agFrom').value) || 1) + x.perDay - 1));
        };
      });
    }
    // الأهداف المؤرشفة
    if ($('goalsArchive')) {
      let arch = [];
      try { arch = JSON.parse(localStorage.getItem('tasmee.goalsArch') || '[]'); } catch (e) {}
      $('goalsArchive').innerHTML = arch.length
        ? `<div class="goal-head" style="margin-top:14px">إدارة الأهداف التي أكملتها أو لم تعد تعمل عليها</div>` +
          arch.map((x, i) => `<div class="goal-row"><div><b>${x.type === 'memorize' ? 'حفظ' : 'مراجعة'}</b><div class="goal-sub">صفحة ${ar(x.from)} → ${ar(x.to)}</div></div><button class="ag-back" data-i="${i}">رجّعه</button></div>`).join('')
        : '';
      [...$('goalsArchive').querySelectorAll('.ag-back')].forEach((b) => {
        b.onclick = () => {
          const arr = goalsData(); const a = JSON.parse(localStorage.getItem('tasmee.goalsArch') || '[]');
          const g2 = a.splice(Number(b.dataset.i), 1)[0]; if (g2) { arr.push(g2); saveGoals(arr); localStorage.setItem('tasmee.goalsArch', JSON.stringify(a)); }
          renderTabs();
        };
      });
    }
  }
  // خطة المراجعة + SRS
  if ($('planCard')) {
    $('planCard').innerHTML = goal
      ? `<div class="goal-head">خطة مراجعتك جاهزة</div><div class="goal-sub">${ar(goal.perDay)} صفحة اليوم · ${({ daily: 'كل يوم', weekly: 'كل أسبوع', biweekly: 'كل أسبوعين', monthly: 'كل شهرين' }[goal.freq || 'daily'])}</div>`
      : `<div class="goal-head">خطة مراجعتك جاهزة</div><div class="goal-sub">حدّد هدفك وتظهر الخطة هنا</div>`;
  }
  if ($('srsCard')) {
    $('srsCard').innerHTML = `<div class="goal-head">نظام التكرار المتباعد</div>
      <div class="goal-sub">المراجعة القادمة: بعد ${ar(1)} يوم · ثم ${ar(3)} · ${ar(7)} · ${ar(16)} · ${ar(35)}</div>`;
  }
  // اختيار الأجزاء المحفوظة
  if ($('juzPick')) {
    let sel = [];
    try { sel = JSON.parse(localStorage.getItem('tasmee.savedJuz') || '[]'); } catch (e) {}
    $('juzPick').innerHTML = Array.from({ length: 30 }, (_, i) => i + 1).map((j) => `<button data-j="${j}" class="${sel.includes(j) ? 'on' : ''}">${ar(j)}</button>`).join('');
    [...$('juzPick').querySelectorAll('button')].forEach((b) => {
      b.onclick = () => {
        const j = Number(b.dataset.j);
        let cur = [];
        try { cur = JSON.parse(localStorage.getItem('tasmee.savedJuz') || '[]'); } catch (e) {}
        cur = cur.includes(j) ? cur.filter((x) => x !== j) : cur.concat(j);
        localStorage.setItem('tasmee.savedJuz', JSON.stringify(cur));
        b.classList.toggle('on');
        const jp = juzPages();
        if (jp[j]) { $('agFrom').value = String(jp[j]); $('agTo').value = String(Math.min(604, jp[j] + (Number($('agPerDay').value) || 1) - 1)); }
      };
    });
  }
  // قائمة
  if ($('menuList')) {
    const rows = [
      ['التسميعات المحفوظة', 'log'],
      ['الوضع الليلي', 'theme'],
      ['إخفاء الكلمات التي لم تتلوها بعد', 'peek'],
      ['إخفاء الآيات', 'hide'],
      ['إخفاء علامات الآية: ' + (state.hideAyahMarks ? 'مقفول' : 'ظاهر'), 'ayahmarks'],
      ['جلسات قابلة للتكملة', 'resume'],
      ['قفل الجلسة على الصفحة الحالية', 'lock'],
      ['مستوى الصرامة: ' + ({ tolerant: 'متساهل', normal: 'عادي', strict: 'صارم' }[localStorage.getItem('tasmee.strictness') || 'normal']), 'strict'],
      ['أسلوب التلاوة: ' + (localStorage.getItem('tasmee.style') === 'mujawwad' ? 'مجوّد' : 'مرتّل'), 'style'],
      ['تحقق من التحديثات', 'checkupd'],
      ['عرض النص المُتعرَّف عليه: ' + (localStorage.getItem('tasmee.showHyp') === '1' ? 'ظاهر' : 'مخفي'), 'hyp'],
      ['سجل العمليات — ' + ar((window.__logRead ? window.__logRead() : []).length) + ' عملية', 'techlog'],
      ['حفظ البيانات الصوتية: ' + (localStorage.getItem('tasmee.keepAudio') === '1' ? 'محفوظ' : 'مؤقت'), 'audio'],
      ['القارئ الخارق: ' + (localStorage.getItem('tasmee.superReader') === '1' ? 'مفتوح' : 'مقفول'), 'super'],
      ['جلسات الاستماع', 'listen'],
      ['الحساب: بدون حساب — البيانات على جهازك', 'account'],
      ['تبديل الحساب', 'switch'],
      ['أهدِ ترتيل', 'gift'],
      ['الخطة العائلية', 'family'],
      ['تحدي رمضان', 'ramadan'],
      ['الإشعارات', 'notify'],
      ['اللغة: العربية', 'lang'],
      ['سرعة التلاوة: ' + (localStorage.getItem('tasmee.rate') || '١') + '×', 'rate'],
      ['حجم خط المصحف', 'fontsize'],
      ['لون صفحة المصحف: ' + (localStorage.getItem('tasmee.pageColor') === 'sepia' ? 'سيبيا' : 'أبيض'), 'pagecolor'],
    ];
    $('menuList').innerHTML = rows.map(([t, k]) => `<div class="surah-row" data-k="${k}"><span>${t}</span><span>›</span></div>`).join('');
    [...$('menuList').querySelectorAll('.surah-row')].forEach((el) => {
      el.onclick = () => {
        const k = el.dataset.k;
        if (k === 'log') { showScreen('log'); return; }
        if (k === 'theme') { toggleTheme(); return; }
        if (k === 'peek') { state.peek = !state.peek; renderPage(); return; }
        if (k === 'hide') { state.hideVerses = !state.hideVerses; renderPage(); return; }
        if (k === 'ayahmarks') { state.hideAyahMarks = !state.hideAyahMarks; localStorage.setItem('tasmee.hideAyahMarks', state.hideAyahMarks ? '1' : '0'); paintMarks(); renderTabs(); return; }
        if (k === 'resume') { state.resumable = !state.resumable; localStorage.setItem('tasmee.resumable', state.resumable ? '1' : '0'); return; }
        if (k === 'strict') {
          const order = ['tolerant', 'normal', 'strict'];
          const cur = localStorage.getItem('tasmee.strictness') || 'normal';
          localStorage.setItem('tasmee.strictness', order[(order.indexOf(cur) + 1) % 3]);
          renderTabs(); return;
        }
        if (k === 'style') {
          localStorage.setItem('tasmee.style', localStorage.getItem('tasmee.style') === 'mujawwad' ? 'murattal' : 'mujawwad');
          renderTabs(); return;
        }
        if (k === 'audio') {
          const cur = localStorage.getItem('tasmee.keepAudio') === '1';
          localStorage.setItem('tasmee.keepAudio', cur ? '0' : '1');
          renderTabs(); return;
        }
        if (k === 'notify') {
          try { if (window.Notification && Notification.permission === 'default') Notification.requestPermission(); } catch (e) {}
          setMic('الإشعارات: ' + (window.Notification ? Notification.permission : 'غير مدعومة'));
          return;
        }
        if (k === 'lang') { setMic('اللغة: العربية'); return; }
        if (k === 'rate') {
          const cur = Number(localStorage.getItem('tasmee.rate') || 1);
          const next = cur >= 1.5 ? 0.75 : cur + 0.25;
          localStorage.setItem('tasmee.rate', String(next));
          renderTabs(); return;
        }
        if (k === 'fontsize') {
          const cur = Number(localStorage.getItem('tasmee.fs') || 30);
          const next = cur >= 44 ? 26 : cur + 2;
          localStorage.setItem('tasmee.fs', String(next));
          document.documentElement.style.setProperty('--fs', next + 'px');
          renderTabs(); return;
        }
        if (k === 'pagecolor') {
          const cur = localStorage.getItem('tasmee.pageColor') === 'sepia' ? 'white' : 'sepia';
          localStorage.setItem('tasmee.pageColor', cur);
          applyPageColor(); renderTabs(); return;
        }
        if (k === 'lock') { state.lockPage = !state.lockPage; localStorage.setItem('tasmee.lockPage', state.lockPage ? '1' : '0'); return; }
        if (k === 'super') {
          const cur = localStorage.getItem('tasmee.superReader') === '1';
          localStorage.setItem('tasmee.superReader', cur ? '0' : '1');
          setMic(cur ? 'القارئ الخارق: مقفول' : 'القارئ الخارق: مفتوح — تمييز أسرع وأدق');
          renderTabs(); return;
        }
        if (k === 'listen') { showScreen('listen'); renderListen(); return; }
        if (k === 'checkupd') {
          const reg = state.swReg;
          if (!reg) { setMic('مفيش تحديث في المتصفح ده'); return; }
          setMic('بيدوّر على تحديث…');
          reg.update().then(() => setTimeout(() => {
            if (reg.waiting || reg.installing) { showUpdateBar(); setMic('فيه تحديث جديد — دوس «تحديث» فوق'); }
            else setMic('آخر نسخة عندك');
          }, 1800)).catch(() => setMic('مقدرتش أتحقق من التحديث'));
          return;
        }
        if (k === 'techlog') { showScreen('techlog'); renderTechLog(); return; }
        if (k === 'hyp') {
          const on = localStorage.getItem('tasmee.showHyp') === '1';
          localStorage.setItem('tasmee.showHyp', on ? '0' : '1');
          const el = $('dbgText');
          if (el) {
            el.hidden = on;
            if (!on) { el.textContent = 'سمعت: ' + (cleanHyp(state.lastHyp) || '—'); }
          }
          placeDbg();
          setMic(on ? 'النص المتعرَّف عليه: مخفي' : 'النص المتعرَّف عليه: ظاهر');
          renderTabs();
          return;
        }
        if (k === 'account') { setMic('تسميع بدون حساب: كل حاجة محفوظة على جهازك بس'); return; }
        if (k === 'switch') { setMic('مفيش حسابات في تسميع — مفيش حاجة تتبدّل'); return; }
        if (k === 'gift') {
          const txt = 'تسميع — احفظ القرآن بالتلاوة: https://tasmee-belal.surge.sh';
          if (navigator.share) navigator.share({ title: 'تسميع', text: txt }).catch(() => {});
          else { try { navigator.clipboard.writeText(txt); } catch (e) {} setMic('اتنسخ رابط الإهداء'); }
          return;
        }
        if (k === 'family') { setMic('الخطة العائلية مش محتاجة حساب في تسميع — التطبيق مجاني بالكامل'); return; }
        if (k === 'ramadan') { setMic('تحدي رمضان: هدف يومي إضافي في الشهر الكريم'); return; }
      };
    });
  }
}

function juzPages() {
  const out = {};
  const m = state.mushaf || {};
  for (const k of Object.keys(m)) { const pg = m[k]; if (pg && pg.juz && !out[pg.juz]) out[pg.juz] = Number(k); }
  return out;
}
function hizbPages() {
  const out = {};
  const m = state.mushaf || {};
  for (const k of Object.keys(m)) { const pg = m[k]; if (pg && pg.hizb && !out[pg.hizb]) out[pg.hizb] = Number(k); }
  return out;
}
function renderJuzBar() {
  const bar = $('juzBar');
  if (!bar) return;
  const jp = juzPages();
  const juzs = Object.keys(jp).map(Number).sort((a, b) => a - b);
  if (!juzs.length) return;
  bar.innerHTML = `<button data-j="hizb">اختيار الحزب</button>` + juzs.map((j) => `<button data-j="${j}">جزء ${ar(j)}</button>`).join('');
  [...bar.querySelectorAll('button')].forEach((b) => {
    b.onclick = () => {
      const v = b.dataset.j;
      if (v === 'hizb') {
        const hz = hizbPages();
        const hs = Object.keys(hz).map(Number).sort((a, b) => a - b);
        if (!hs.length) return;
        bar.innerHTML = `<button data-j="juz">اختيار الجزء</button>` + hs.map((h) => `<button data-j="h${h}">حزب ${ar(h)}</button>`).join('');
        [...bar.querySelectorAll('button')].forEach((nb) => {
          nb.onclick = () => {
            const val = nb.dataset.j;
            if (val === 'juz') { renderJuzBar(); return; }
            const p2 = hz[Number(val.slice(1))];
            if (p2) { openPage(p2); showScreen('session'); }
          };
        });
        return;
      }
      const p = v === 'hizb' ? jp[juzs[0]] : jp[Number(v)];
      if (p) { openPage(p); showScreen('session'); }
    };
  });
}

function listenSessions() { try { return JSON.parse(localStorage.getItem('tasmee.listenSessions') || '[]'); } catch (e) { return []; } }
const reciterUrlFor = (r, s, a) => `https://everyayah.com/data/${r}/${pad3(s)}${pad3(a)}.mp3`;

function renderListen() {
  if (!$('listenList')) return;
  const ss = listenSessions();
  $('listenList').innerHTML = ss.length
    ? ss.slice().reverse().map((x, i) => `<div class="goal-row"><div><b>صفحة ${ar(x.from)}</b><div class="goal-sub">${ar(x.repeat)} تكرار · ${x.reciterName || 'العفاسي'}</div></div><button class="ag-del" data-i="${ss.length - 1 - i}">حذف</button></div>`).join('')
    : '<div class="card" style="text-align:center">لسه مفيش جلسات استماع</div>';
  [...$('listenList').querySelectorAll('.ag-del')].forEach((b) => {
    b.onclick = () => { const a = listenSessions(); a.splice(Number(b.dataset.i), 1); localStorage.setItem('tasmee.listenSessions', JSON.stringify(a)); renderListen(); };
  });
}

let listenStop = false;
async function startListening() {
  const recSel = $('listenReciter');
  const reciter = recSel ? recSel.value : 'Alafasy_128kbps';
  const reciterName = recSel && recSel.selectedOptions[0] ? recSel.selectedOptions[0].textContent : 'العفاسي';
  const from = Math.max(1, Math.min(604, Number($('listenFrom').value) || 1));
  const repeat = Math.max(1, Math.min(10, Number($('listenRepeat').value) || 1));
  const ss = listenSessions();
  ss.push({ from, repeat, reciter, reciterName, at: new Date().toISOString() });
  localStorage.setItem('tasmee.listenSessions', JSON.stringify(ss.slice(-50)));
  renderListen();
  const words = pageWords(from);
  const ayahs = [];
  const seen = {};
  for (const w of words) { const k = w.loc.split(':').slice(0, 2).join(':'); if (!seen[k]) { seen[k] = 1; ayahs.push(k.split(':').map(Number)); } }
  listenStop = false;
  $('listenNow').textContent = `بيتلا صفحة ${ar(from)} · ${ar(repeat)} تكرار`;
  const frame = $('mushaf');
  for (let rep = 0; rep < repeat && !listenStop; rep++) {
    for (const [su, ay] of ayahs) {
      if (listenStop) break;
      try { frame.contentWindow.highlightAyah(su, ay); } catch (e) {}
      await new Promise((res) => {
        const a = new Audio(reciterUrlFor(reciter, su, ay));
        a.onended = res; a.onerror = res; a.play().catch(res);
        state.listenAudio = a;
      });
    }
  }
  try { frame.contentWindow.clearHighlight(); } catch (e) {}
  $('listenNow').textContent = listenStop ? 'اتوقف الاستماع' : `خلصت صفحة ${ar(from)}`;
  state.listenAudio = null;
}

function applyPageColor() {
  const c = localStorage.getItem('tasmee.pageColor') || 'white';
  try {
    const f = $('mushaf'), f2 = $('mushaf2');
    for (const fr of [f, f2]) {
      if (!fr) continue;
      const d = fr.contentWindow && fr.contentWindow.document;
      if (d && d.documentElement) d.documentElement.style.setProperty('--page-tint', c === 'sepia' ? '#FAF3DD' : '#FFFFFF');
    }
  } catch (e) {}
}

function todayCount() {
  const today = new Date().toISOString().slice(0, 10);
  return savedSessions().filter((x) => (x.at || '').slice(0, 10) === today).length;
}
function firstPageOfSurah(n) {
  const keys = Object.keys(state.mushaf || {}).map(Number).sort((a, b) => a - b);
  for (const p of keys) {
    const pg = state.mushaf[String(p)];
    if (!pg || !pg.lines) continue;
    for (const line of pg.lines) {
      if (line.t !== 'x') continue;
      for (const [loc] of line.w) {
        if (Number(loc.split(':')[0]) === n) return p;
      }
    }
  }
  return null;
}

function showTab(name) {
  showScreen(name);
  const tb = $('tabbar');
  if (tb) { tb.hidden = false; [...tb.querySelectorAll('.tab-item')].forEach((b) => b.classList.toggle('on', b.dataset.tab === name)); }
  renderTabs();
}

/* ---------------- الرئيسية ---------------- */
function progress() { try { return JSON.parse(localStorage.getItem('tasmee.progress') || '{}'); } catch { return {}; } }
function saveProgress(p) { localStorage.setItem('tasmee.progress', JSON.stringify(p)); }

function renderHome() {
  if (!hasQuran()) { if (window.__log) window.__log('ui', 'renderHome(quran=' + (hasQuran() ? 'ok' : 'null') + ') → مؤجل', ''); return; }
  const list = $('surahList');
  const q = ($('search').value || '').trim();
  list.innerHTML = '';
  const last = Number(localStorage.getItem('tasmee.lastPage') || 0);
  if (last && hasMushaf() && state.mushaf[String(last)]) {
    const pg = (state.mushaf && state.mushaf[String(last)]) || {};
    const chs = [...new Set(pageWords(last).map((w) => Number(w.loc.split(':')[0])))];
    const nm = chs.map((x) => (state.quran.chapters[x - 1] || [0, ''])[1]).filter(Boolean).join(' – ');
    $('continueCard').hidden = false;
    $('continueText').textContent = `${nm || pg.surah || 'المصحف'} · صفحة ${ar(last)}${pg.juz ? ' · الجزء ' + ar(pg.juz) : ''}`;
    $('continueGo').textContent = 'ابدأ التسميع';
    $('continueGo').onclick = () => openPage(last);
  } else {
    // أول مرة: مفيش موضع سابق — نبدأ من الفاتحة بدل الشرطة
    $('continueCard').hidden = false;
    $('continueText').textContent = 'ابدأ من الفاتحة · صفحة ١';
    $('continueGo').textContent = 'ابدأ من الفاتحة';
    $('continueGo').onclick = () => openPage(1);
  }

  const addRow = (title, sub, page) => {
    const b = document.createElement('button');
    b.className = 'surahrow';
    b.innerHTML = `<div><div class="sname">${title}</div><div class="smeta">${sub}</div></div><div class="smeta">›</div>`;
    b.onclick = () => { closeDrawer(); openPage(page); };
    list.appendChild(b);
  };

  if (/^\d+$/.test(q)) {
    const n = Number(q);
    if (n >= 1 && n <= 604) addRow(`صفحة ${ar(n)}`, ((state.mushaf && state.mushaf[String(n)]) || {}).surah || '', n);
  }
  for (const [id, name, count] of (hasQuran() ? state.quran.chapters : (state.surahsList || []))) {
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
    for (const n of hits) addRow(`صفحة ${ar(n)}`, ((state.mushaf && state.mushaf[String(n)]) || {}).surah || '', n);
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
  const bar = $('modelBar');
  if (bar && bar.hidden) bar.hidden = false;
  if (t) t.textContent = msg;
  if (f) f.style.width = Math.round(pct * 100) + '%';
  state.modelPct = Math.round(pct * 100); state.modelMsg = msg;
  if (!state.ready && state.pendingRec) setMic(`الموديل لسه بينزل ${ar(state.modelPct)}٪ — هيبدأ لوحده أول ما يخلص`);
}

let worker = null, workerReady = false, workerGen = 0, reqId = 0;
const pending = new Map();

const WORKER_MULT = Number(localStorage.getItem('tasmee.workerMult') || 0);

/** لاختبار الأجهزة البطيئة: نفس المحرّك، بس الاستنتاج بيتم ببطء K× (بحرق وقت في الـworker) */
async function patchedWorkerUrl(mult) {
  let txt = await (await fetch('asr-worker.js')).text();
  const ortUrl = new URL('vendor/ort/ort.min.js', location.href).href;
  const ctcUrl = new URL('ctc.js', location.href).href;
  const ortDir = new URL('vendor/ort/', location.href).href;
  txt = txt.replace("importScripts('vendor/ort/ort.min.js', 'ctc.js')",
    "importScripts('" + ortUrl + "', '" + ctcUrl + "')");
  txt = txt.replace("new URL('vendor/ort/', self.location.href).href", "('" + ortDir + "')");
  txt += "\n(function(){var K=" + mult + ";if(!self.ort||K<=1)return;var c=ort.InferenceSession.create.bind(ort.InferenceSession);" +
    "ort.InferenceSession.create=async function(){var s=await c.apply(null,arguments);var r=s.run.bind(s);" +
    "s.run=async function(){var t0=performance.now();var o=await r.apply(null,arguments);var el=performance.now()-t0;" +
    "var until=performance.now()+(K-1)*el;while(performance.now()<until){}return o;};return s;};})();\n";
  return URL.createObjectURL(new Blob([txt], { type: 'text/javascript' }));
}

function startWorker() {
  if (worker) return worker;
  if (WORKER_MULT > 1) {
    patchedWorkerUrl(WORKER_MULT).then((u) => {
      worker = new Worker(u);
      attachWorker(worker);
      worker.postMessage({ type: 'init' });
    });
    return null;
  }
  worker = new Worker('asr-worker.js?v=2026-12-24.0013');
  attachWorker(worker);
  worker.postMessage({ type: 'init' });
  return worker;
}

function attachWorker(w) {
  w.onmessage = (ev) => {
    const m = ev.data || {};
    if (m.type === 'log') { if (window.__log) window.__log(m.kind || 'model', m.msg || ''); return; }
    if (m.type === 'progress') {
      const label = m.cached ? m.msg : (m.msg + ' · بيتحمّل مرة واحدة بس');
      modelBar(label, (m.pct || 0));
      state.lastModelProgress = Date.now();
      const st = $('bootModelState');
      if (st && !state.ready) {
        if (m.cached) st.textContent = 'بيفتح من الجهاز…';
        else if (/تنزيل الموديل/.test(m.msg || '')) st.textContent = 'بنزّل الموديل الصوتي — ' + ar(Math.round((m.pct || 0) * 100)) + '٪' + (state.modelFreeSpace ? ' · مساحة حرة ' + state.modelFreeSpace : '');
        else st.textContent = 'بنجهّز المحرّك…';
      }
      paintBoot();
      return;
    }
    if (m.type === 'retry') {
      const st = $('bootModelState');
      if (st) st.textContent = 'التنزيل واقف — بيعيد المحاولة (' + ar(m.attempt || 1) + '/٣)';
      if (window.__log) window.__log('model', 'retry(downloadModel, part=' + (m.part || '?') + '/' + (m.of || '?') + ', attempt=' + (m.attempt || '?') + ') → ' + (m.msg || 'retrying'), '', true);
      return;
    }
    if (m.type === 'ready') { state.modelInfo = { ms: m.modelMs, bytes: m.modelBytes, fromCache: m.fromCache }; if (window.__log) window.__log('model', 'modelReady(ms=' + Math.round(m.modelMs || 0) + ', fromCache=' + !!m.fromCache + ') → ok'); }
    if (m.type === 'quota') { if (window.__log) window.__log('model', 'مساحة التخزين مش كفاية: ' + (m.msg || '')); setMic('مساحة التخزين مش كفاية — مسحنا كاش قديم'); return; }
    if (m.type === 'ready') {
      workerReady = true; state.ready = true; tmark('model');
      $('modelBar').classList.add('done');
      setTimeout(() => { const mb = $('modelBar'); if (mb) mb.hidden = true; }, 2500);
      const st = $('bootModelState');
      if (st) st.textContent = 'الموديل جاهز';
      paintBoot();
      setMic('جاهز. اضغط المايك واقرأ — وأنا هلاقي الصفحة لوحدي.');
      if (state.pendingRec) { state.pendingRec = false; startRec(!state.pagePicked); }
      return;
    }
    if (m.type === 'cancelled') return;
    if (m.type === 'error') {
      if (window.__log) window.__log('model', 'فشل تجهيز الموديل: ' + (m.message || m.name || '?'), m.stack || '', true);
      workerReady = false; state.ready = false;
      $('modelText').textContent = 'الموديل مشتغلش: ' + (m.message || m.name || 'خطأ غير معروف');
      setMic('الموديل مشتغلش: ' + (m.message || 'خطأ غير معروف'));
      console.error('worker error', m);
      return;
    }
    if (m.type === 'result') {
      const p = pending.get(m.id);
      if (m.stale) { if (window.__log) window.__log('rec', 'نتيجة قديمة (اتلغت)'); }
      if (window.__log && !m.stale) window.__log('rec', 'تفريغ من الـworker: ' + String(m.text || '').length + ' حرف في ' + Math.round(m.ms || 0) + 'ms' + (m.error ? ' — خطأ: ' + m.error : ''), '', !!m.error);
      if (!p) return;
      pending.delete(m.id);
      if (m.stale) { p.resolve({ text: '', stale: true }); return; }
      if (m.error) { p.resolve({ text: '', error: m.error }); return; }
      p.resolve({ text: m.text || '' });
    }
    if (m.type === 'align' || m.type === 'alignPages') {
      if (window.__log) window.__log('rec', 'محاذاة من الـworker: ' + (m.type) + ' · ' + (m.page ? 'صفحة ' + m.page : 'مفيش') + ' · ' + Math.round(m.ms || 0) + 'ms');
      const p = pending.get(m.id);
      if (!p) return;
      pending.delete(m.id);
      p.resolve(m);
    }
  };
  w.onerror = (e) => {
    workerReady = false; state.ready = false;
    setMic('حصل خطأ في المحرّك: ' + (e.message || 'خطأ غير معروف'));
    console.error('worker crash', e);
  };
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

function workerAlignPages(audio, pages) {
  return new Promise((resolve) => {
    if (!worker || !workerReady) { resolve({ error: 'not-ready' }); return; }
    const id = ++reqId;
    pending.set(id, { resolve });
    const copy = audio.slice();
    worker.postMessage({ type: 'alignPages', id: id, audio: copy, pages: pages }, [copy.buffer]);
    setTimeout(() => { if (pending.has(id)) { pending.delete(id); resolve({ error: 'timeout' }); } }, 120000);
  });
}

/** مرشّحون للصفحة من تصويت المقاطع (بدون شرط فوز) */
function candidatePages(text, max) {
  const w = wordsLetters(text || '');
  if (w.length < 3) return { reason: 'short', words: w.length, cands: [] };
  const q = w.slice(0, LOC_MAX);
  const votes = new Map();
  for (const k of [4, 3, 2]) {
    const m = state.index[k];
    if (!m) continue;
    for (let i = 0; i + k <= q.length; i++) {
      const hits = m.get(q.slice(i, i + k).join(' '));
      if (!hits) continue;
      for (const p of hits) votes.set(p, (votes.get(p) || 0) + (k - 1));
    }
  }
  const cands = [...votes.entries()].sort((a, b) => b[1] - a[1]).slice(0, max || 20).map((x) => x[0]);
  return { words: q.length, cands: cands, votes: votes };
}

function workerAlign(audio, words, opts) {
  return new Promise((resolve) => {
    if (!worker || !workerReady) { resolve({ error: 'not-ready' }); return; }
    const id = ++reqId;
    pending.set(id, { resolve });
    const copy = audio.slice();
    worker.postMessage({ type: 'align', id: id, audio: copy, words: words, prefix: !!(opts && opts.prefix) }, [copy.buffer]);
    setTimeout(() => { if (pending.has(id)) { pending.delete(id); resolve({ error: 'timeout' }); } }, 300000);
  });
}

function levRatio(a, b) {
  if (a === b) return 1;
  const n = a.length, m = b.length;
  if (!n || !m) return 0;
  let prev = new Array(m + 1), cur = new Array(m + 1);
  for (let j = 0; j <= m; j++) prev[j] = j;
  for (let i = 1; i <= n; i++) {
    cur[0] = i;
    for (let j = 1; j <= m; j++) {
      const c = a[i - 1] === b[j - 1] ? 0 : 1;
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c);
    }
    const t = prev; prev = cur; cur = t;
  }
  return 1 - prev[m] / Math.max(n, m);
}

function resultFromAlign(al, words) {
  const out = words.map((w, i) => {
    const a = al[i] || {};
    const exp = wordsLetters(w.text).join('');
    const heard = a.heard ? wordsLetters(a.heard).join('') : '';
    let status = 'review';
    if (a.rs >= 0 && a.re >= 0 && heard) {
      const lvl = localStorage.getItem('tasmee.strictness') || 'normal';
      const thr = lvl === 'tolerant' ? 0.7 : lvl === 'strict' ? 0.9 : 0.8;
      const sm = levRatio(exp, heard);
      if (sm >= thr) status = 'ok';
      // فرق التشكيل لوحده مش خطأ ومش بيتلوّن
      else if (wordsLetters(exp) === wordsLetters(heard)) status = 'ok';
      // متوسط: مش متأكدين إنها غلطة → نسيبها من غير لون بدل ما نلوّنها أحمر
      else if (sm >= 0.62) status = 'review';
      else {
        // الكلمة المسموعة مش شبه الكلمة المتوقعة — نشوف لو هي شبه كلمة تانية في النافذة
        // (إزاحة موضع أو ضوضاء من الموديل): نسيبها من غير لون بدل ما نعلّمها غلط
        let bestAny = 0;
        for (let k = Math.max(0, i - 3); k <= Math.min(words.length - 1, i + 25); k++) {
          const ex = wordsLetters(words[k].text).join('');
          if (!ex) continue;
          const s2 = levRatio(ex, heard);
          if (s2 > bestAny) bestAny = s2;
        }
        status = bestAny >= 0.55 ? 'wrong' : 'review';
      }
      if (status === 'wrong' && !state.errBeeped) { state.errBeeped = true; beep('error'); buzz(60); }
    }
    return { index: i, letters: exp, text: w.text, status: status, heard: heard, hypIndex: i, start: a.rs, end: a.re };
  });
  const res = { words: out, extra: [], total: out.length };
  recompute(res);
  return res;
}

const MODEL_EXPECT = 131652544; /* model.int8.onnx */

/* فحص الموديل قبل أي تهيئة: موجود / مش موجود / تالف */
async function modelCacheProbe() {
  const out = { state: 'missing', bytes: 0, cache: 'tasmee-model-v1', key: null };
  try {
    for (const name of ['tasmee-model-v1', 'tasmee-model-v2']) {
      const c = await caches.open(name);
      const keys = await c.keys();
      const k = keys.find((x) => /model\.int8\.onnx/.test(x.url) && x.url.indexOf('tasmee_part=') < 0);
      if (!k) continue;
      const r = await c.match(k, { ignoreVary: true });
      const b = r ? (await r.arrayBuffer()).byteLength : 0;
      out.cache = name; out.key = k.url; out.bytes = b;
      out.state = (b >= MODEL_EXPECT && b <= Math.round(MODEL_EXPECT * 1.01)) ? 'ok' : 'corrupt';
      return out;
    }
  } catch (e) {
    if (window.__log) window.__log('model', 'فشل فحص كاش الموديل', e && e.message, true);
  }
  return out;
}

async function freeSpaceText() {
  try {
    const e = await navigator.storage.estimate();
    const free = Math.max(0, (e.quota || 0) - (e.usage || 0));
    return free >= 1073741824 ? (free / 1073741824).toFixed(1) + ' جيجا' : Math.round(free / 1048576) + ' ميجا';
  } catch (e) { return ''; }
}

let stallTimer = null;
function startStallWatch() {
  if (stallTimer) return;
  stallTimer = setInterval(() => {
    if (state.ready) { clearInterval(stallTimer); stallTimer = null; return; }
    const last = state.lastModelProgress || 0;
    if (!last) return;
    const idle = Date.now() - last;
    if (idle > 6000) {
      const st = $('bootModelState');
      if (st) st.textContent = 'التنزيل واقف — بيعيد المحاولة';
      if (!state.stallLogged || Date.now() - state.stallLogged > 20000) {
        state.stallLogged = Date.now();
        if (window.__log) window.__log('model', 'التنزيل واقف ' + Math.round(idle / 1000) + 'ث من غير تقدّم — بيعيد المحاولة');
      }
    }
  }, 1500);
}

async function initModel() {
  const text = $('modelText');
  const st = $('bootModelState');
  try {
    if (typeof WebAssembly !== 'object') throw new Error('المتصفح مش بيدعم WebAssembly');
    modelBar('بنشغّل المحرّك…', 0.01);
    try {
      if (navigator.storage && navigator.storage.persist) state.persisted = await navigator.storage.persist();
    } catch (e) {}
    try {
      const est = await navigator.storage.estimate();
      const free = Math.max(0, (est.quota || 0) - (est.usage || 0));
      state.freeBytes = free;
      if (window.__log) window.__log('model', 'storage(quota=' + Math.round((est.quota || 0) / 1048576) + 'MB, used=' + Math.round((est.usage || 0) / 1048576) + 'MB, free=' + Math.round(free / 1048576) + 'MB)');
      if (free < 200 * 1048576) {
        const st0 = $('bootModelState');
        if (st0) st0.textContent = 'محتاج ٢٠٠ ميجا مساحة — المتبقي ' + Math.round(free / 1048576) + ' ميجا';
        setMic('محتاج ٢٠٠ ميجا مساحة لتزيل الموديل — المتبقي ' + Math.round(free / 1048576) + ' ميجا');
        if (window.__log) window.__log('model', 'fail(downloadModel) → مساحة غير كافية (' + Math.round(free / 1048576) + 'MB)', '', true);
        return;
      }
    } catch (e) {}
    const p = await modelCacheProbe();
    if (window.__log) window.__log('model', 'probeModelCache() → ' + p.state + ' (' + Math.round(p.bytes / 1048576) + 'MB, ' + p.cache + ')');
    if (p.state === 'ok') {
      state.modelFromCache = true;
      if (st) st.textContent = 'بيفتح من الجهاز…';
    } else {
      if (p.state === 'corrupt') {
        if (st) st.textContent = 'الملف تالف، بينزّله تاني';
        if (window.__log) window.__log('model', 'الملف تالف — الحجم ' + p.bytes + ' بدل ' + MODEL_EXPECT + ' — بنمسحه وننزّل تاني', '', true);
        try { const c = await caches.open(p.cache); await c.delete(p.key); } catch (e) {}
      }
      state.modelFreeSpace = await freeSpaceText();
      if (st) st.textContent = 'بنزّل الموديل الصوتي' + (state.modelFreeSpace ? ' · مساحة حرة ' + state.modelFreeSpace : '');
    }
    startStallWatch();
    startWorker();
  } catch (e) {
    state.ready = false;
    text.textContent = 'المحرّك مشتغلش: ' + e.message;
    setMic('المحرّك مشتغلش: ' + e.message);
    if (window.__log) window.__log('model', 'المحرّك مشتغلش', e && e.message, true);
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
  state.lastMarks = {};
  state.pageTurnAt = Date.now(); state.liveIdx = null; state.liveWords = 0;
  if (!n || Number(n) < 1 || Number(n) > 604) return;
  state.page = Number(n);
  state.results = {};
  state.corrections = {};
  localStorage.setItem('tasmee.lastPage', String(state.page));
  state.pagePicked = true;
  state.showMissing = false;
  showScreen('session');
  renderPage();
  if (window.__log) window.__log('page', 'openPage(page=' + state.page + ') → ok');
}

function setSheetDrag(dx, animate) {
  const sheet = $('sheet');
  if (!sheet) return;
  const k = state.sheetScale || 1;
  const x = (state.sheetX || 0) + dx;
  const y = state.sheetY || 0;
  sheet.style.transition = animate ? 'transform .22s ease' : 'none';
  sheet.style.transform = 'translate(' + x + 'px,' + y + 'px) scale(' + k + ')';
}

function bindSwipe() {
  const stage = $('stage');
  if (!stage || stage.dataset.swipe === '1') return;
  stage.dataset.swipe = '1';
  let sx = 0, sy = 0, dx = 0, active = false, decided = false;
  stage.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    active = true; decided = false; sx = e.clientX; sy = e.clientY; dx = 0;
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove', (e) => {
    if (!active) return;
    const mx = e.clientX - sx, my = e.clientY - sy;
    if (!decided) {
      if (Math.abs(mx) < 8 && Math.abs(my) < 8) return;
      decided = true;
      if (Math.abs(my) > Math.abs(mx)) { active = false; return; } // رأسي = مفيش تمرير، الصفحة ثابتة
    }
    dx = mx;
    setSheetDrag(dx, false);
  });
  const finish = () => {
    if (!active) return;
    active = false;
    const w = stage.clientWidth || 390;
    const pass = Math.abs(dx) > w * 0.3;
    if (!pass) { setSheetDrag(0, true); dx = 0; return; }
    const dir = dx < 0 ? 1 : -1; // شمال = الصفحة الجاية
    const target = dir > 0 ? -w : w;
    setSheetDrag(target, true);
    setTimeout(() => {
      const next = (state.page || 1) + dir;
      dx = 0;
      if (next >= 1 && next <= 604) openPage(next);
      else setSheetDrag(0, true);
      fitSheet();
    }, 200);
  };
  stage.addEventListener('pointerup', finish);
  stage.addEventListener('pointercancel', () => { active = false; setSheetDrag(0, true); });
  stage.addEventListener('pointerleave', () => { if (active) finish(); });
}

function renderPage() {
  const n = state.page;
  const pg = (state.mushaf && state.mushaf[String(n)]) || { lines: [] };
  const frame = $('mushaf');
  const words = hasMushaf() ? pageWords(n) : [];
  const want = 'madani/index.html?p=' + n;
  const f2 = $('mushaf2');
  if (f2) {
    const want2 = 'madani/index.html?p=' + Math.min(604, n + 1);
    if (f2.getAttribute('src') !== want2) {
      f2.onload = () => { try { const w = f2.contentWindow; if (w && w.setDark) w.setDark(document.documentElement.dataset.theme === 'night'); } catch (e) {} };
      f2.setAttribute('src', want2);
    }
  }
  const f3 = $('mushaf3');
  if (f3) {
    const want3 = 'madani/index.html?p=' + Math.min(604, n + 2);
    if (f3.getAttribute('src') !== want3) {
      f3.onload = () => { try { const w = f3.contentWindow; if (w && w.setDark) w.setDark(document.documentElement.dataset.theme === 'night'); } catch (e) {} };
      f3.setAttribute('src', want3);
    }
  }
  frame.onerror = () => { if (window.__log) window.__log('iframe', 'فشل تحميل صفحة المصحف: ' + want); };
  if (frame.getAttribute('src') !== want) {
    frame.onload = () => {
      try {
        const w = frame.contentWindow;
        if (w && w.setDark) w.setDark(document.documentElement.dataset.theme === 'night');
      } catch (e) {}
      tmark('iframe');
      try { const d0 = frame.contentDocument; if (d0 && d0.fonts) { setTimeout(() => { try { const st2 = d0.fonts.status; if (st2 !== 'loaded') window.__log && window.__log('font', 'خط صفحة المصحف لسه مش محمّل بعد ٣ ثواني — الحالة: ' + st2 + ' (' + want + ')'); } catch (e) {} }, 3000); } } catch (e) {}
      paintMarks(); fitSheet();
    };
    frame.setAttribute('src', want);
  }
  const surahNums = [...new Set(words.map((w) => Number(w.loc.split(':')[0])))];
  const chs0 = hasQuran() ? state.quran.chapters : (state.surahsList || []);
  const surahs = surahNums.map((s) => ((chs0[s - 1] || [0, ''])[1] || ''));
  let title = '';
  const smallS = state.pageSurahs && state.pageSurahs[String(n)];
  const metaS = (smallS && smallS.length) ? smallS : (state.pageMeta && state.pageMeta[String(n)] && state.pageMeta[String(n)].surahs);
  if (metaS && metaS.length) title = metaS.join(' – ');
  if (!title && surahs.length) title = surahs.filter(Boolean).join(' – ');
  if (!title && pg.surah) title = pg.surah;
  if (!title) title = 'صفحة ' + ar(n);
  $('pbSurah').textContent = title;
  const meta = `صفحة ${ar(n)}` + (pg.juz ? ` | الجزء ${ar(pg.juz)}` : '') + (pg.hizb ? ` | الحزب ${ar(pg.hizb)}` : '');
  $('pbMeta').textContent = meta;
  const _hint = !state.ready && !state.modelStarted;
  if (state.pageMissing === n) setMic('الصفحة دي لسه ما نزلتش — نزّل المصحف كامل من القائمة');
  else setMic(state.ready ? 'اضغط المايك واقرأ' : (state.modelStarted ? `بنزّل الموديل الصوتي ${ar(state.modelPct || 0)}٪…` : 'الموديل الصوتي مش متحمّل — دوس المايك عشان ينزّل'));
  try { const ml = $('micline'); if (ml) ml.style.color = (_hint || state.ready) ? 'var(--muted)' : ''; } catch (e) {}
  const first = words[0] ? words[0].loc.split(':').map(Number) : null;
  $('reciterAudio').src = first ? reciterUrl(first[0], first[1]) : '';
  fitSheet();
  try { preloadPageAudio(); } catch (e) {}
  try { applyPageColor(); } catch (e) {}
  if ($('hideBtn')) {
    $('hideBtn').classList.toggle('off', !!state.hideVerses);
    $('hideBtn').title = state.hideVerses ? 'إظهار الآيات' : 'إخفاء الآيات';
  }
  paintMarkIcon();
  setTimeout(paintMarks, 300);
  setTimeout(paintMarks, 1200);
}

function applyMarksDiff(win, marks) {
  const wmap = win.__wordMap || {};
  const prev = state.lastMarks || {};
  const next = {};
  for (const m of marks) next[m.loc] = m.status;
  for (const loc in prev) {
    if (prev[loc] !== next[loc]) {
      const el = wmap[loc];
      if (el) el.classList.remove('tm-' + prev[loc]);
    }
  }
  for (const loc in next) {
    if (prev[loc] !== next[loc]) {
      const el = wmap[loc];
      if (el) el.classList.add('tm-' + next[loc]);
    }
  }
  state.lastMarks = next;
}

function paintMarks() {
  const t0 = (window.performance || Date).now();
  const frame = $('mushaf');
  let win = null;
  try { win = frame.contentWindow; } catch (e) { win = null; }
  if (!win || !win.applyMarks) return;
  const marks = [];
  const words = pageWords(state.page);
  const res = state.results[state.page] || null;
  const live = state.liveWords || 0;
  for (let i = 0; i < words.length; i++) {
    const cur = live > 0 && i === live - 1;
    if (res && res.words[i]) {
      const st = res.words[i].status;
      if (st === 'wrong' || st === 'bad') marks.push({ loc: words[i].loc, status: 'bad' });
      else if (st === 'review' || st === 'missing') marks.push({ loc: words[i].loc, status: 'miss' });
    }
    if (cur) marks.push({ loc: words[i].loc, status: 'live' });
  }
  applyMarksDiff(win, marks);
  // إخفاء علامات الآية = آخر جليف في كل آية (رقم الآية)
  try {
    const wmap = win.__wordMap || {};
    const lastOf = {};
    Object.keys(wmap).forEach((loc) => {
      const parts = loc.split(':');
      const k2 = parts[0] + ':' + parts[1];
      const idx = Number(parts[2]);
      if (!lastOf[k2] || idx > lastOf[k2].idx) lastOf[k2] = { idx, loc };
    });
    Object.keys(lastOf).forEach((k2) => { wmap[lastOf[k2].loc].classList.toggle('tm-noaya', !!state.hideAyahMarks); });
  } catch (e) {}
  state.badLive = marks.filter((m) => m.status === 'bad').length;
  if (state.hideVerses) {
    try {
      const wm = win.__wordMap || {};
      const keys = Object.keys(wm);
      const upto = state.liveWords || 0;
      keys.forEach((loc, i) => { wm[loc].classList.toggle('tm-hidden', i >= upto); });
    } catch (e) {}
  }
  if (state.peek && state.peekKey !== (state.liveIdx || 0)) {
    state.peekKey = state.liveIdx || 0;
    try {
      const wm = win.__wordMap || {};
      const keys = Object.keys(wm);
      const upto = (state.liveIdx || 0);
      keys.forEach((loc, i) => { wm[loc].classList.toggle('tm-hidden', i > upto); });
    } catch (e) {}
  }
  const dt = (window.performance || Date).now() - t0;
  state.perf = state.perf || { n: 0, sum: 0, last: 0, max: 0 };
  state.perf.n += 1; state.perf.sum += dt; state.perf.last = dt; state.perf.max = Math.max(state.perf.max, dt);
  state.perf.avg = state.perf.sum / state.perf.n;
}

state.resumable = localStorage.getItem('tasmee.resumable') !== '0';
state.lockPage = localStorage.getItem('tasmee.lockPage') === '1';

function saveResume() {
  if (!state.resumable || !state.page) return;
  localStorage.setItem('tasmee.resume', JSON.stringify({ page: state.page, at: new Date().toISOString(), idx: state.liveIdx || 0 }));
}

function setMode(m) {
  state.mode = m;
  const b = $('bigMic');
  if (b) { b.dataset.mode = m; b.classList.toggle('listen', m === 'listen'); b.classList.toggle('test', m === 'test'); }
  if (m === 'test') { state.hideVerses = true; renderPage(); }
  if (m === 'context') { state.hideVerses = false; renderPage(); }
  setMic(m === 'listen' ? 'وضع الاستماع — اضغط الزر تسمع الصفحة'
    : m === 'test' ? 'وضع الاختبار — الآيات مخفية، اقرأ من حفظك'
    : m === 'context' ? 'وضع التجربة — اضغط أي آية تشوف معناها وسياقها'
    : 'وضع التلاوة — اضغط المايك واقرأ');
}

let pageAudio = null;
async function playPage() {
  const words = pageWords(state.page);
  if (!words.length) return;
  const [s, a] = words[0].loc.split(':').map(Number);
  if (pageAudio) { try { pageAudio.pause(); } catch (e) {} }
  pageAudio = new Audio(reciterUrl(s, a));
  pageAudio.onended = () => setMic('خلصت التلاوة');
  setMic('بسمعك التلاوة…');
  try { await pageAudio.play(); } catch (e) { setMic('المتصفح منع التشغيل — دوس تاني'); }
}

/* ---------------- التسجيل ---------------- */
async function startRec(locate = false) {
  saveResume();
  state.errBeeped = false;
  beep('start'); buzz(30);
  if (!state.ready) {
    state.pendingRec = true;
    if (!state.modelStarted) { state.modelStarted = true; try { initModel(); } catch (e) {} }
    setMic('بنزّل الموديل الصوتي ' + ar(state.modelPct || 0) + '٪ — هبدأ لوحدي أول ما يخلص (أو اقرا بالعين من غير تسميع)');
    return;
  }
  state.locate = locate;
  state.paused = false;
  state.silenceMs = 0;
  state.speechMs = 0;
  state.showMissing = false;
  state.liveStopped = false;
  state.liveWords = 0;
  state.liveStall = 0;
  state.lockPage = locate ? null : state.page;   // صفحة مفتوحة بنفسه = مقفولين عليها من الأول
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
    setMic('', true);

    if (!locate) state.liveTimer = setInterval(alignTick, 1200);
    else { state.locateTimer = setInterval(locateTick, 1000); setMic('بسمعك… بدوّر على الصفحة', true); }

    let speech = 0, silence = 0, started = false;
    const maxMs = MAX_TAKE * 1000;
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
      if (started && silence > 30000) { pauseRec(); setMic('وقفت لوحدها بعد ٣٠ ثانية سكوت — دوس «متابعة من نفس المكان»'); return; }
      if (speech > maxMs) stopRec();
      else state.timer = setTimeout(tick, 100);
    };
    state.timer = setTimeout(tick, 100);
  } catch (e) {
    const n = (e && e.name) || '';
    const msg = n === 'NotAllowedError' || n === 'SecurityError'
      ? 'المتصفح رفض المايك. من كروم: دوس على 🔒 جنب العنوان ← الأذونات ← الميكروفون ← سماح، وبعدين جرّب تاني.'
      : n === 'NotFoundError' || n === 'OverconstrainedError'
        ? 'الميكروفون غير متوفر على هذا الجهاز.'
        : 'المايك مشتغلش: ' + (e && e.message ? e.message : n);
    setMic(msg);
    console.error(e);
  }
}

function pauseRec() {
  if (!state.rec) return;
  state.paused = true;
  clearInterval(state.liveTimer); state.liveTimer = null;
  clearInterval(state.locateTimer); state.locateTimer = null;
  const { rec } = state.rec;
  try { if (rec.state === 'recording') rec.pause(); } catch (e) {}
  try { const w = $('mushaf').contentWindow; if (w && w.applyMarks) w.applyMarks([]); } catch (e) {}
  if ($('liveCount')) $('liveCount').hidden = true;
  setMic('موقّف مؤقتًا — دوس «متابعة» تحت تكمل من نفس المكان');
  $('pauseBar').hidden = false;
  if ($('pausePlay')) $('pausePlay').textContent = 'متابعة من نفس المكان';
  $('bigMic').classList.add('paused');
}

function resumeRec() {
  if (!state.paused) return;
  state.paused = false;
  const { rec } = state.rec || {};
  try { if (rec && rec.state === 'paused') rec.resume(); } catch (e) {}
  $('pauseBar').hidden = true;
  $('bigMic').classList.remove('paused');
  if (state.locate) state.locateTimer = setInterval(locateTick, 1000);
  else state.liveTimer = setInterval(alignTick, 1200);
  setMic('كمّل قراءة…', true);
  state.silenceMs = 0;
  state.timer = setTimeout(function tick2() {
    if (!state.rec || state.paused) return;
    const analyser = state.rec.analyser, data = new Float32Array(analyser.fftSize);
    analyser.getFloatTimeDomainData(data);
    let sum = 0; for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
    const rms = Math.sqrt(sum / data.length);
    $('levelFill').style.width = Math.min(100, rms * 400) + '%';
    if (rms > 0.015) { state.speechMs = (state.speechMs || 0) + 100; state.silenceMs = 0; }
    else state.silenceMs = (state.silenceMs || 0) + 100;
    if ((state.silenceMs || 0) > 30000) { pauseRec(); setMic('وقفت لوحدها بعد ٣٠ ثانية سكوت — دوس «متابعة من نفس المكان»'); return; }
    state.timer = setTimeout(tick2, 100);
  }, 100);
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

async function locateTick() {
  if (!state.rec || !state.locate || state.locateBusy) return;
  if (!state.liveAudio.length) return;
  state.locateBusy = true;
  try {
    const rate = state.audioCtx.sampleRate;
    let all = downsample(state.liveAudio, rate);
    const cap = all.length < 10 * SR ? 6 * SR : 10 * SR;
    if (all.length > cap) all = all.subarray(all.length - cap);
    if (all.length < 1.0 * SR) return;
    const { text } = await workerTranscribe(all);
    if (!text || !state.locate) return;
    state.lastHyp = text;
    paintLiveText();
    // البحث في المصحف كله بالنص — أسرع بكتير من محاذاة الصوت مع كل صفحة مرشّحة
    const t0 = performance.now();
    const lp = locatePage(text);
    const loc = { page: lp.page, reason: lp.reason || '', best: lp.best || null, score: lp.score || 0, need: lp.need || 0, second: lp.second || 0, words: lp.words || 0, ms: Math.round(performance.now() - t0), kind: lp.kind || 'text' };
    state.lastLocate = loc;
    if (loc.page && state.lockPage && state.page && loc.page !== state.page) {
      // قفل الجلسة على الصفحة الحالية: نتجاهل الانتقال ونكمل على نفس الصفحة
      state.locate = false;
      clearInterval(state.locateTimer); state.locateTimer = null;
      setMic('');
      state.liveTimer = setInterval(alignTick, 1200);
      return;
    }
    if (loc.page) {
      state.locate = false;
      clearInterval(state.locateTimer); state.locateTimer = null;
      openPage(loc.page);
      state.pagePicked = true;
      state.liveWords = 0;
      setMic('');
      state.liveTimer = setInterval(alignTick, 1200);
    }
  } catch (e) {
    /* تجاهل */
  } finally {
    state.locateBusy = false;
  }
}

async function alignTick() {
  if (!state.rec || state.locate || state.liveBusy || state.liveStopped) return;
  if (!state.liveAudio.length) return;
  state.liveBusy = true;
  try {
    const rate = state.audioCtx.sampleRate;
    const all = downsample(state.liveAudio, rate);
    if (all.length < 0.8 * SR) return;
    // نافذة قصيرة = تلوين لحظي؛ وطويلة لما مفيش تقدّم (عشان يلحق اللي فاته)
    const win = ((state.liveStall || 0) >= 2 ? 9 : 4) * SR;
    const seg = all.length > win ? all.subarray(all.length - win) : all;
    const words = pageWords(state.page);
    const start = state.liveWords || 0;
    if (start >= words.length) return;
    const slice = words.slice(start, Math.min(words.length, start + 25));
    const al = await workerAlign(seg, slice.map((w) => wordsLetters(w.text).join('')), { prefix: true });
    if (!al || al.error || !al.words) return;
    const heard = al.words.map((w) => (w.heard || '').trim()).filter(Boolean).slice(-10).join(' ');
    if (heard) { state.lastHyp = heard; paintLiveText(); }
    let last = -1;
    const maxWords = Math.max(3, Math.round(seg.length / SR * 2.6));
    // علامات حيّة على الكلمات نفسها — الصح عادي، الغلط أحمر في مكانه على طول
    // الكلمات اللي لسه ما اتقريتش تفضل بلون النص العادي (مش أصفر) — الأصفر للنتيجة بس
    const live = state.results[state.page] || (state.results[state.page] = {
      words: words.map((w) => ({ text: w.text, loc: w.loc, status: 'pending' })),
      total: words.length, live: true,
    });
    live.live = true;
    al.words.forEach((w, i) => {
      if (i >= maxWords) return;
      if (w.rs < 0 || w.re < 0) return;
      const exp = wordsLetters(slice[i].text).join('');
      const hd = w.heard ? wordsLetters(w.heard).join('') : '';
      if (!hd) return;
      const sim = levRatio(exp, hd);
      const gi = start + i;
      if (sim >= 0.55) { last = Math.max(last, i); if (live.words[gi] && live.words[gi].status !== 'wrong') live.words[gi].status = 'ok'; }
      else if (sim < 0.45 && live.words[gi]) live.words[gi].status = 'wrong';
    });
    if (last >= 0) {
      const next = start + last + 1;
      if (next > (state.liveWords || 0)) { state.liveWords = next; state.liveIdx = start + last; state.liveStall = 0; }
    } else {
      state.liveStall = (state.liveStall || 0) + 1;
    }
    paintLive();
    // قفل الصفحة بعد ٨ كلمات واثقة: بعدها بنتابع بالكلمات مش بإعادة القفل
    if (!state.lockPage && (state.liveWords || 0) >= 8) state.lockPage = state.page;
    // آخر الصفحة → الصفحة اللي بعدها تفتح لوحدها
    if (words.length && (state.liveWords || 0) >= words.length - 1 && state.page < 604 && !state.pageFlipBusy) {
      state.pageFlipBusy = true;
      const nx = state.page + 1;
      if (window.__log) window.__log('page', 'autoFlip(from=' + state.page + ') → ' + nx);
      setTimeout(() => { state.pageFlipBusy = false; if (state.rec && !state.locate) { openPage(nx); state.liveStall = 0; } }, 600);
    }
  } catch (e) {
    /* تجاهل */
  } finally {
    state.liveBusy = false;
  }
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

let scrollAnim = null;
function autoScrollToLive() {
  const stage = $('stage');
  if (!stage) return;
  // حماية: ثانية كاملة مفيش تمرير تلقائي بعد قلب الصفحة
  if (Date.now() - (state.pageTurnAt || 0) < 1000) return;
  const lw = pageWords(state.page);
  if (typeof state.liveIdx !== 'number' || !lw[state.liveIdx]) return;
  const loc = lw[state.liveIdx].loc;
  const frame = $('mushaf');
  let r = null;
  try {
    const el = frame.contentWindow && frame.contentWindow.__wordMap ? frame.contentWindow.__wordMap[loc] : null;
    if (el) r = el.getBoundingClientRect();
  } catch (e) { r = null; }
  if (!r) return;
  const f = frame.getBoundingClientRect();
  const k = state.sheetScale || 1;
  const wordTop = stage.scrollTop + (f.top - stage.getBoundingClientRect().top) + r.top * k;
  // ١٧٪ من المساحة الحرة تحت الهيدر (أو نص الشاشة في وضع الاختبار)
  const H = 48 * (stage.clientWidth / 375), F = 80 * (stage.clientWidth / 375);
  const free = stage.clientHeight - H - F;
  const anchorY = state.mode === 'test' ? stage.clientHeight / 2 : H + Math.round(free * 0.17);
  const target = Math.max(0, wordTop - anchorY);
  if (Math.abs(target - stage.scrollTop) < 2) return;
  if (scrollAnim) cancelAnimationFrame(scrollAnim);
  const from = stage.scrollTop, t0 = performance.now(), dur = 220;
  const step = (now) => {
    const p = Math.min(1, (now - t0) / dur);
    const e = 1 - Math.pow(1 - p, 3);
    stage.scrollTop = from + (target - from) * e;
    if (p < 1) scrollAnim = requestAnimationFrame(step); else scrollAnim = null;
  };
  scrollAnim = requestAnimationFrame(step);
}

function paintLive() { paintMarks(); }

/** تنظيف نص الموديل قبل العرض: الموديل أحيانًا بيحشر حروف لاتينية جوه العربي (زي a) */
function cleanHyp(t) {
  return String(t == null ? '' : t)
    .replace(/[\u200e\u200f\u202a-\u202e\u2066-\u2069]/g, '')
    .replace(/[A-Za-z]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/** سطر «سمعت:»: ملزوق فوق الشريط السفلي، ولو هيزحم الصفحة بيقصّرها بقدره */
function placeDbg() {
  const dbg = $('dbgText'), ses = $('session'), stage = $('stage'), bb = document.querySelector('.bottombar');
  if (!dbg || !ses) return;
  if (dbg.hidden || !ses.classList.contains('active')) {
    if (state._dbgH) {
      state._dbgH = 0; state._padBase = null;
      ses.style.paddingBottom = ''; dbg.style.bottom = '';
      try { fitSheet(); } catch (e) {}
      try { paintMarks(); } catch (e) {}
    }
    return;
  }
  const vh = window.innerHeight;
  const bbTop = bb ? bb.getBoundingClientRect().top : vh;
  dbg.style.bottom = Math.max(0, Math.round(vh - bbTop + 6)) + 'px';
  const h = dbg.offsetHeight;
  if (state._dbgH === h) return;
  state._dbgH = h;
  if (state._padBase == null) state._padBase = parseFloat(getComputedStyle(ses).paddingBottom) || 0;
  const wantTop = bbTop - h - 8;
  const sb = stage ? stage.getBoundingClientRect().bottom : wantTop;
  const cut = Math.max(0, Math.round(sb - wantTop));
  ses.style.paddingBottom = cut ? Math.round(state._padBase + cut) + 'px' : '';
  try { fitSheet(); } catch (e) {}
  try { paintMarks(); } catch (e) {}
}

/** النص اللي بيتلقط من القراءة — آخر الكلمات، والكلمة الحالية مميزة */
function paintLiveText() {
  const el = $('liveText');
  const txt = cleanHyp(state.lastHyp);
  const dbg = $('dbgText');
  if (dbg && !dbg.hidden) { dbg.textContent = 'سمعت: ' + (txt || '—'); dbg.title = txt; placeDbg(); }
  if (!el) return;
  // القارئ صفحة مصحف نضيفة — النص المسموع مش بيظهر فوق الصفحة (إلا لو وضع التشخيص شغال)
  let showHyp = false;
  try { showHyp = localStorage.getItem('tasmee.showHyp') === '1'; } catch (e) {}
  if (!showHyp) { el.hidden = true; el.innerHTML = ''; return; }
  if (!txt) { el.hidden = true; el.innerHTML = ''; return; }
  const ws = txt.split(/\s+/).filter(Boolean).slice(-14);
  el.hidden = false;
  el.innerHTML = ws.map((w, i) => '<span class="w' + (i === ws.length - 1 ? ' last' : '') + '">' + w + '</span>').join(' ');
}

/** وقف التسجيل من غير تحليل — لما المستخدم يخرج من القارئ */
function abortRec() {
  if (!state.rec) return;
  state.liveStopped = true;
  workerGen++;
  if (worker) worker.postMessage({ type: 'cancel' });
  for (const [id, p] of pending) { p.resolve({ text: '', stale: true }); pending.delete(id); }
  const { rec, stream } = state.rec;
  clearTimeout(state.timer);
  clearInterval(state.liveTimer);
  clearInterval(state.locateTimer);
  state.locateTimer = null;
  rec.onstop = () => { stream.getTracks().forEach((t) => t.stop()); state.chunks = []; };
  try { state.rec.sp.disconnect(); } catch { /* ignore */ }
  state.rec = null;
  state.chunks = [];
  $('levelFill').style.width = '0%';
  $('bigMic').classList.remove('rec');
  $('bigMic').classList.remove('paused');
  if ($('pauseBar')) $('pauseBar').hidden = true;
  state.paused = false;
  try { rec.stop(); } catch (e) {}
}

/** سهم الرجوع في شريط القارئ: يوقف التسجيل بهدوء ويرجع للتابات */
function navBackToTabs() {
  try { if (state.rec) abortRec(); } catch (e) {}
  setMic('');
  try { showTab('tabDashboard'); } catch (e) {}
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
  clearInterval(state.locateTimer);
  state.locateTimer = null;
  try { state.rec.sp.disconnect(); } catch { /* ignore */ }
  state.rec = null;
  $('levelFill').style.width = '0%';
  $('bigMic').classList.remove('rec');
  $('bigMic').classList.remove('paused');
  if ($('pauseBar')) $('pauseBar').hidden = true;
  state.paused = false;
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
    let chunks = null, hyp = '';
    if (state.locate) {
      chunks = await transcribeLong(audio);
      hyp = chunks.map((c) => c.words.join(' ')).join(' ').trim();
      state.lastHyp = hyp;
    }
    if (!hyp && !state.locate) {
      // صفحة معروفة: مفيش داعي لنص حر — المحاذاة بتتكلم لوحدها
    } else if (!hyp) {
      let rms = 0; for (let i = 0; i < audio.length; i++) rms += audio[i] * audio[i];
      rms = Math.sqrt(rms / Math.max(1, audio.length));
      setMic(`مسِعتش كلام. (طول ${audio.length} عينة = ${(audio.length / 16000).toFixed(1)} ثانية، RMS ${rms.toFixed(3)}، معدل ${state.audioCtx ? state.audioCtx.sampleRate : '?'} هرتز)`);
      return;
    }

    if (wasLocate) {
      const loc = locatePage(hyp);
      state.lastLocate = loc;
      if (loc.page) {
        state.locate = false;
        openPage(loc.page);
        state.pagePicked = true;
        setMic(`لقيتك في صفحة ${ar(loc.page)} — بحسب النتيجة`);
      } else if (loc.reason === 'short' || loc.reason === 'few') {
        setMic('مش سامع كفاية — اقرأ ٨ كلمات على الأقل (آية كاملة) وأنا هلاقي الصفحة');
        return;
      } else if (loc.reason === 'far') {
        setMic('مش متأكد من الصفحة — انت في أي صفحة؟ اقفلها من السور وأنا هسمعك');
        return;
      } else {
        setMic('مش واضح — اقرأ آية تانية، هحاول تاني');
        return;
      }
    }

    const words = pageWords(state.page);
    let res = null, slices = null;
    const al = await workerAlign(audio, words.map((w) => wordsLetters(w.text).join('')), { prefix: true });
    if (al && !al.error && al.words && al.words.length === words.length) {
      res = resultFromAlign(al.words, words);
      slices = al.words.map((w) => (w.rs >= 0 && w.re >= w.rs ? [w.rs, w.re] : null));
      state.lastAlign = { T: al.T, frameSec: al.frameSec, consumed: al.consumed, msInf: al.msInf, msAlign: al.msAlign, skipped: al.skipped };
    } else {
      const ref = words.map((w) => w.text).join(' ');
      res = compare(ref, hyp);
      for (const w of res.words) if (w.status === 'missing') w.status = 'review';
      slices = chunks ? buildSlices(chunks, res) : null;
      state.lastAlign = { error: (al && al.error) || 'fallback' };
    }
    state.results[state.page] = res;
    state.sessionAudio = audio;
    state.slices = slices;
    recompute(res);
    // مفيش كلمة صح واحدة = الصفحة أو القراءة مش مطابقة — منعرضش شاشة نتيجة مليانة «ناقص»
    if (!res.ok && res.total > 6) {
      renderPage();
      paintMarks();
      if (window.__log) window.__log('match', 'skipResult(page=' + state.page + ', ok=0, yellow=' + res.review + ') → مفيش نتيجة');
      setMic('مش سامعك كفاية — مفيش كلمة اتطابقت. اقرأ آية كاملة وأنا هسمعك تاني');
      return;
    }
    renderPage();
    showSummary(res);
    renderResultList(res);
    showScreen('result');
    logErrors(res);
    saveProgressFor(res);
    $('micline').textContent = 'تم. دوس على أي كلمة معلّمة لو عايز تراجعها';
  } catch (e) {
    console.error(e);
    $('micline').textContent = 'حصل خطأ في التحليل: ' + e.message;
  }
}

function savedSessions() {
  try { return JSON.parse(localStorage.getItem('tasmee.sessions') || '[]'); } catch (e) { return []; }
}

function saveSession() {
  const res = state.results[state.page];
  if (!res) { setMic('مفيش نتيجة تحفظها'); return; }
  recompute(res);
  const items = savedSessions();
  items.push({
    at: new Date().toISOString(), page: state.page,
    surah: ((state.mushaf && state.mushaf[String(state.page)]) || {}).surah || '',
    total: res.total, ok: res.ok, bad: res.bad, review: res.review, mastery: res.mastery,
    words: res.words.filter((w) => w.status !== 'ok').map((w) => ({ t: w.text, s: w.status })),
  });
  localStorage.setItem('tasmee.sessions', JSON.stringify(items.slice(-200)));
  setMic('اتحفظ في المتصفح. عندك ' + ar(items.length) + ' تسميع محفوظ.');
}

function renderSaved() {
  showScreen('log');
  $('logList').innerHTML = '';
  const items = savedSessions().slice().reverse();
  if (!items.length) { $('logList').innerHTML = '<div class="card" style="text-align:center">مفيش تسميع محفوظ لسه.</div>'; return; }
  for (const it of items) {
    const d = document.createElement('div');
    d.className = 'errrow';
    const day = it.at ? it.at.slice(0, 10) : '';
    d.innerHTML = '<div class="erw"><b>صفحة ' + ar(it.page) + (it.surah ? ' · ' + it.surah : '') + '</b><span>' + ar(it.mastery) + '٪ · صح ' + ar(it.ok) + '/' + ar(it.total) + (it.bad ? ' · غلط ' + ar(it.bad) : '') + (it.review ? ' · مراجعة ' + ar(it.review) : '') + ' · ' + day + '</span></div>';
    $('logList').appendChild(d);
  }
}

function recompute(res) {
  res.ok = res.words.filter((w) => w.status === 'ok').length;
  res.bad = res.words.filter((w) => w.status === 'harakat' || w.status === 'wrong' || w.status === 'bad').length;
  res.review = res.words.filter((w) => w.status === 'review').length;
  res.mastery = res.total ? Math.round((res.ok / res.total) * 100) : 0;
  if (window.__log && res.words) {
    let red = 0, yel = 0;
    for (const w of res.words) { if (w.status === 'wrong' || w.status === 'bad') red++; else if (w.status === 'review' || w.status === 'missing') yel++; }
    window.__log('match', 'paintWords(page=' + (state.page || '-') + ', plain=' + res.ok + ', red=' + red + ', yellow=' + yel + ') → ok');
    for (const w of res.words) {
      if (w.status === 'wrong' || w.status === 'bad') window.__log('match', 'colorWord(red) «' + String(w.text || '').slice(0, 26) + '» heard=«' + String(w.heard || '').slice(0, 26) + '»');
    }
  }
}


function daysStreak() {
  const items = savedSessions();
  const days = new Set(items.map((x) => (x.at || '').slice(0, 10)).filter(Boolean));
  const today = new Date().toISOString().slice(0, 10);
  let n = 0;
  const d = new Date();
  for (;;) {
    const key = d.toISOString().slice(0, 10);
    if (days.has(key)) { n++; d.setDate(d.getDate() - 1); }
    else if (key === today) { d.setDate(d.getDate() - 1); }
    else break;
    if (n > 400) break;
  }
  return n;
}

function paintResultBar(res) {
  const bar = $('resultBar');
  if (!bar) return;
  bar.hidden = (document.querySelector('.screen.active') || {}).id !== 'result';
  $('rbMistakes').textContent = ar(res.bad || 0) + ' غلطة';
  $('rbScore').textContent = ar(res.mastery || 0) + '٪';
  $('rbStreak').textContent = ar(daysStreak()) + ' يوم';
}

function renderResultList(res) {
  recompute(res);
  $('scoreVal').textContent = ar(res.mastery) + '٪';
  $('errCount').textContent = ar(res.bad);
  $('revCount').textContent = ar(res.review);
  const box = $('resultList');
  box.innerHTML = '';
  fillResultRows(res);
  paintResultBar(res);
}

function fillResultRows(res) {
  const box = $('resultList');
  if (!box || !res) return;
  const items = res.words.map((w, i) => ({ ...w, i })).filter((w) => w.status !== 'ok');
  box.innerHTML = items.length
    ? items.map((w) => {
      const manual = state.corrections[state.page + ':' + w.i] === 'wrong';
      return `<div class="errrow"><div><div class="eword">${w.text}</div>
        <div class="emeta">صفحة ${ar(state.page)}${manual ? ' · أنت أضفت هذا الخطأ. احذفه للتراجع.' : ''}</div></div>
        <button class="tag b errdel" data-i="${w.i}">احذف الخطأ حتى لا يُحتسب</button></div>`;
    }).join('')
    : '<div class="card" style="text-align:center">مفيش أخطاء في الصفحة دي. تمام.</div>';
  [...box.querySelectorAll('.errdel')].forEach((b) => {
    b.onclick = () => {
      const i = Number(b.dataset.i);
      const r = state.results[state.page];
      if (!r || !r.words[i]) return;
      r.words[i].status = 'ok';
      state.corrections[state.page + ':' + i] = 'ok';
      removeFromLog(state.page, i);
      recompute(r);
      if ($('errCount')) $('errCount').textContent = ar(r.bad);
      if ($('revCount')) $('revCount').textContent = ar(r.review);
      if ($('scoreVal')) $('scoreVal').textContent = ar(r.mastery) + '٪';
      paintMarks(); renderResultList(r); showSummary(r);
    };
  });
}

function showSummary(res) {
  state.showMissing = true;
  recompute(res);
  const bits = [`إتقان ${ar(res.mastery)}٪`, `صح ${ar(res.ok)}/${ar(res.total)}`];
  if (res.bad) bits.push(`غلط ${ar(res.bad)}`);
  if (res.review) bits.push(`مراجعة ${ar(res.review)}`);
  $('micline').textContent = bits.join(' · ');
}

/* ---------------- نافذة الكلمة ---------------- */
let popIdx = null;

let wmLoc = null, wmIdx = null;

function wordIndexByLoc(loc) {
  const ws = pageWords(state.page);
  for (let i = 0; i < ws.length; i++) if (ws[i].loc === loc) return i;
  return -1;
}

function wordScreenRect(loc) {
  const frame = $('mushaf');
  const f = frame.getBoundingClientRect();
  let r = null;
  try {
    const win = frame.contentWindow;
    const el = win && win.__wordMap ? win.__wordMap[loc] : null;
    if (el) r = el.getBoundingClientRect();
  } catch (e) { r = null; }
  if (!r) return null;
  const k = state.sheetScale || 1;
  return { left: f.left + r.left * k, top: f.top + r.top * k, width: r.width * k, height: r.height * k };
}

function placeWordMenu() {
  const el = $('wordMenu');
  if (el.hidden || !wmLoc) return;
  const r = wordScreenRect(wmLoc);
  if (!r) { closeWordMenu(); return; }
  // تقفل لو الكلمة خرجت من الشاشة
  if (r.top + r.height < 0 || r.top > window.innerHeight || r.left + r.width < 0 || r.left > window.innerWidth) { closeWordMenu(); return; }
  const w = el.offsetWidth || 170, ht = el.offsetHeight || 180;
  const gap = 10;
  const cx = r.left + r.width / 2;
  const left = Math.max(8, Math.min(window.innerWidth - w - 8, cx - w / 2));
  let top = r.top - ht - gap;
  let below = false;
  if (top < 8) { top = Math.min(window.innerHeight - ht - 8, r.top + r.height + gap); below = true; }
  el.style.left = left + 'px';
  el.style.top = top + 'px';
  const rr = el.getBoundingClientRect();
  if (rr.left < 8) el.style.left = '8px';
  if (rr.right > window.innerWidth - 8) el.style.left = Math.max(8, window.innerWidth - rr.width - 8) + 'px';
  if (rr.top < 8) el.style.top = '8px';
  el.classList.toggle('below', below);
  const arrow = $('wmArrow');
  if (arrow) {
    const ax = Math.max(12, Math.min(w - 12, cx - left));
    arrow.style.left = ax + 'px';
    arrow.style.top = below ? '-7px' : (ht - 1) + 'px';
  }
}

function openWordMenu(loc, x, y, h) {
  const idx = wordIndexByLoc(loc);
  const res = state.results[state.page];
  if (idx < 0 || !res || !res.words[idx]) return;
  if (res.words[idx].status === 'ok') return;   // الكلمات الصح ملهاش قائمة
  wmLoc = loc; wmIdx = idx;
  const el = $('wordMenu');
  $('wmHead').textContent = res.words[idx].text || 'الكلمة';
  const w = res.words[idx];
  const heardTxt = (w.heard || '').trim();
  if ($('wmMeta')) {
    $('wmMeta').innerHTML = `متوقع: ${w.text || '—'}` + (heardTxt ? `<br>ما تم تلاوته: ${heardTxt}` : '');
  }
  el.hidden = false;
  $('wordMenuBack').hidden = false;
  placeWordMenu();
  prepareSheikh(loc);
}

const RECITER_CACHE = 'tasmee-reciter-v1';
const ayahTimings = {};

async function fetchAyahBuffer(s, a) {
  const url = reciterUrl(s, a);
  let cache = null;
  try { cache = await caches.open(RECITER_CACHE); } catch (e) {}
  if (cache) {
    const hit = await cache.match(url);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  const buf = new Uint8Array(await r.arrayBuffer());
  if (cache) { try { await cache.put(url, new Response(buf.slice(), { headers: { 'Content-Type': 'audio/mpeg' } })); } catch (e) {} }
  return buf;
}

async function decodeMp3(bytes) {
  const ctx = state.audioCtx || (state.audioCtx = new AudioContext());
  const ab = await ctx.decodeAudioData(bytes.slice(0).buffer);
  const n = Math.floor(ab.length * 16000 / ab.sampleRate);
  const out = new Float32Array(n);
  const ratio = ab.sampleRate / 16000;
  const ch = ab.getChannelData(0);
  for (let i = 0; i < n; i++) out[i] = ch[Math.floor(i * ratio)] || 0;
  return out;
}

/** توقيتات كلمات تلاوة الشيخ لنفس الآية — بالتحليل مرة واحدة وبتتخزن */
async function ayahWordTimings(s, a) {
  const key = s + ':' + a;
  if (ayahTimings[key]) return ayahTimings[key];
  const stored = localStorage.getItem('tasmee.sheikh.' + key);
  if (stored) { try { ayahTimings[key] = JSON.parse(stored); return ayahTimings[key]; } catch (e) {} }
  const bytes = await fetchAyahBuffer(s, a);
  const pcm = await decodeMp3(bytes);
  const ws = pageWords(state.page).filter((w) => w.loc.split(':')[0] === String(s) && w.loc.split(':')[1] === String(a));
  const words = ws.length ? ws : [];
  const res = await workerAlign(pcm, words.map((w) => wordsLetters(w.text).join('')), { prefix: false });
  if (!res || res.error || !res.words) return null;
  const out = res.words.map((w) => ({ rs: w.rs, re: w.re, heard: w.heard }));
  ayahTimings[key] = out;
  try { localStorage.setItem('tasmee.sheikh.' + key, JSON.stringify(out)); } catch (e) {}
  return out;
}

let sheikhAudio = null;
async function playSheikh(loc) {
  const [s, a, w] = loc.split(':').map(Number);
  const url = reciterUrl(s, a);
  if (sheikhAudio) { try { sheikhAudio.pause(); } catch (e) {} }
  const au = new Audio(url);
  au.preload = 'auto';
  au.playbackRate = Number(localStorage.getItem('tasmee.rate') || 1);
  sheikhAudio = au;
  let started = false, ended = false;
  const startAt = (t) => {
    if (ended) return;
    try { if (t > 0.05) au.currentTime = t; } catch (e) {}
    au.play().catch(() => {});
    started = true;
  };
  // ١) ابدأ فورًا من أول الآية — من غير ما نستنى المحاذاة
  startAt(0);
  const t0 = Date.now();
  // ٢) لما المحاذاة توصل، ظبّط الموضع على الكلمة (لو لسه بدري)
  const timings = ayahWordTimings(s, a).catch(() => null);
  const withTimeout = Promise.race([timings, new Promise((r) => setTimeout(() => r(null), 1500))]);
  const t = await withTimeout;
  const w0 = t && t[w - 1];
  if (w0 && w0.rs >= 0) {
    const target = Math.max(0, w0.rs - 0.15);
    const elapsed = (Date.now() - t0) / 1000;
    if (!started || elapsed < target + 0.3) { try { au.currentTime = target; } catch (e) {} }
    const end = w0.re > 0 ? w0.re + 0.2 : null;
    if (end) setTimeout(() => { ended = true; try { au.pause(); } catch (e) {} }, Math.max(600, (end - (au.currentTime || target)) * 1000));
  }
}

/* تحميل أصوات آيات الصفحة كلها مقدمًا */
const pageAudioCache = {};
function preloadPageAudio() {
  const words = pageWords(state.page);
  const verses = [...new Set(words.map((w) => w.verse))].slice(0, 20);
  for (const v of verses) {
    const [s, a] = v.split(':').map(Number);
    const url = reciterUrl(s, a);
    if (pageAudioCache[url]) continue;
    const au = new Audio();
    au.preload = 'auto';
    au.src = url;
    pageAudioCache[url] = au;
  }
}

function prepareSheikh(loc) {
  const [s, a] = loc.split(':').map(Number);
  ayahWordTimings(s, a).catch(() => {});
}

function closeWordMenu() { $('wordMenu').hidden = true; $('wordMenuBack').hidden = true; wmLoc = null; wmIdx = null; }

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
function openDrawer() { $('drawer').hidden = false; $('drawerBack').hidden = false; renderHome(); }
function closeDrawer() { $('drawer').hidden = true; $('drawerBack').hidden = true; }

function bookmarks() { try { return JSON.parse(localStorage.getItem('tasmee.marks') || '[]'); } catch (e) { return []; } }
function toggleBookmark() {
  const p = state.page;
  if (!p) return;
  const m = bookmarks();
  const i = m.indexOf(p);
  if (i >= 0) m.splice(i, 1); else m.push(p);
  localStorage.setItem('tasmee.marks', JSON.stringify(m.slice(-200)));
  paintMarkIcon();
  setMic(i >= 0 ? 'اتشالت العلامة من صفحة ' + ar(p) : 'اتحطت علامة على صفحة ' + ar(p));
}
function paintMarkIcon() {
  const b = $('tbMark');
  if (!b) return;
  const on = bookmarks().indexOf(state.page) >= 0;
  b.classList.toggle('on', on);
  b.textContent = on ? '🔖' : '🏷';
}

function playUserAt(i) {
  if (!state.sessionAudio || !state.slices) return;
  const sl = state.slices[i];
  if (!sl) return;
  const url = URL.createObjectURL(wavBlob(state.sessionAudio, sl[0], sl[1]));
  state.urls.push(url);
  const a = new Audio(url);
  a.onended = () => { try { URL.revokeObjectURL(url); } catch (e) {} };
  a.play().catch(() => {});
}

function playUser() {
  if ($('playerBar')) { showPlayer('استماع لقراءتي', `صفحة ${ar(state.page || 1)}`); }
  if (state.userAudioEl) { try { state.userAudioEl.pause(); } catch (e) {} }
  if (popIdx === null || !state.sessionAudio || !state.slices) return;
  const sl = state.slices[popIdx];
  if (!sl) return;
  const url = URL.createObjectURL(wavBlob(state.sessionAudio, sl[0], sl[1]));
  state.urls.push(url);
  new Audio(url).play();
}

function showPlayer(title, sub) {
  if (!$('playerBar')) return;
  $('playerBar').hidden = false;
  if ($('plTitle')) $('plTitle').textContent = title;
  if ($('plSub')) $('plSub').textContent = sub || '';
  if ($('plToggle')) $('plToggle').textContent = '❚❚';
}

function playReciter() {
  const el = $('reciterAudio');
  el.currentTime = 0;
  el.play();
  showPlayer('استماع للشيخ', `صفحة ${ar(state.page || 1)}`);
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
  saveResume();
  beep('stop'); buzz(30);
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
  const cur = state.results[state.page];
  if (cur) fillResultRows(cur);
  else if ($('resultList')) $('resultList').innerHTML = '<div class="card" style="text-align:center">مفيش أخطاء. تمام!</div>';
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
  $('tbMenu').onclick = () => openDrawer();
  if ($('drawerBtn')) $('drawerBtn').onclick = () => openDrawer();
  $('tbSearch').onclick = () => { openDrawer(); setTimeout(() => { const s = $('search'); if (s) s.focus(); }, 60); };
  $('tbSet').onclick = () => openDrawer();
  $('tbMark').onclick = () => toggleBookmark();
  $('hideBtn').onclick = () => {
    state.hideVerses = !state.hideVerses;
    localStorage.setItem('tasmee.hideVerses', state.hideVerses ? '1' : '0');
    $('hideBtn').classList.toggle('off', state.hideVerses);
    $('hideBtn').title = state.hideVerses ? 'إظهار الآيات' : 'إخفاء الآيات';
    paintMarks();
    setMic(state.hideVerses ? 'الآيات مخفية — اقرأ والكلمات تظهر لوحدها' : 'الآيات ظاهرة');
  };
  $('prevBtn').onclick = () => { if (state.page > 1) openPage(state.page - 1); };
  $('nextBtn').onclick = () => { if (state.page < 604) openPage(state.page + 1); };
  let pressTimer = null, longPressed = false;
  const micEl = $('bigMic');
  const openModes = () => {
    const mm = $('modeMenu');
    const sc = $('modeScrim'); if (sc) sc.hidden = false;
    mm.hidden = false;
    [...mm.querySelectorAll('.mode-item')].forEach((b) => b.classList.toggle('on', b.dataset.mode === state.mode));
  };
  const closeModes = () => { const mm = $('modeMenu'); if (mm) mm.hidden = true; const sc = $('modeScrim'); if (sc) sc.hidden = true; };
  micEl.addEventListener('pointerdown', () => {
    longPressed = false;
    pressTimer = setTimeout(() => { longPressed = true; if (!state.rec) openModes(); }, 420);
  });
  ['pointerup', 'pointercancel', 'pointerleave'].forEach((ev) => micEl.addEventListener(ev, () => clearTimeout(pressTimer)));
  [...document.querySelectorAll('#modeMenu .mode-item')].forEach((b) => {
    b.onclick = () => { setMode(b.dataset.mode); closeModes(); };
  });
  document.addEventListener('click', (e) => { if (!e.target.closest('#modeMenu') && !e.target.closest('#bigMic')) closeModes(); });

  $('bigMic').onclick = () => {
    if (longPressed) { longPressed = false; return; }
    if (state.rec) { pauseRec(); return; }
    if (state.paused) { resumeRec(); return; }
    if (state.mode === 'listen') { playPage(); return; }
    if (!state.ready) {
      state.pendingRec = true;
      const pct = state.modelPct || 0;
      setMic(pct < 100
        ? `الموديل لسه بينزل ${ar(pct)}٪ — سيب الصفحة مفتوحة وهبدأ لوحدي أول ما يخلص`
        : 'بجهّز الموديل… هستنى ثانية وأبدأ لوحدي');
      return;
    }
    startRec(!state.lockPage);
  };
  $('againBtn').onclick = () => { state.results = {}; state.corrections = {}; showScreen('session'); renderPage(); };
  $('keepBtn').onclick = () => { $('resultBar').hidden = true; showScreen('session'); renderPage(); setMic('كمّل من نفس المكان'); };
  $('pauseStop').onclick = () => { $('pauseBar').hidden = true; stopRec(); };
  $('pausePlay').onclick = () => resumeRec();
  $('saveBtn').onclick = () => saveSession();
  if ($('listenMineBtn')) $('listenMineBtn').onclick = () => playSessionFrom(0);
  if ($('listenErrsBtn')) $('listenErrsBtn').onclick = () => playSessionFrom(firstErrorIdx());
  if ($('shareBtn')) $('shareBtn').onclick = async () => {
    const res = state.results[state.page];
    const pct = res && res.total ? Math.round((res.ok / res.total) * 100) : 0;
    const txt = `تسميع صفحة ${ar(state.page)} — إتقان ${ar(pct)}٪`;
    try {
      if (navigator.share) await navigator.share({ title: 'تسميع', text: txt });
      else { await navigator.clipboard.writeText(txt); setMic('اتنسخ النص'); }
    } catch (e) {}
  };
  $('endBtn').onclick = () => { state.results = {}; state.corrections = {}; state.sessionAudio = null; state.slices = null; showScreen('home'); renderHome(); setMic('خلصت الجلسة — صوتك اتمسح من الذاكرة'); };
  $('drSaved').onclick = () => { closeDrawer(); renderSaved(); };
  $('nextPageBtn').onclick = () => { if (state.page < 604) openPage(state.page + 1); };
  [...document.querySelectorAll('#tabbar .tab-item')].forEach((b) => { b.onclick = () => showTab(b.dataset.tab); });
  if ($('tbBack')) $('tbBack').onclick = navBackToTabs;
  if ($('surahSearch')) $('surahSearch').oninput = () => { try { renderSurahTab(); } catch (e) {} };
  if ($('tabStart')) $('tabStart').onclick = () => { openPage(state.page || 1); showScreen('session'); showEduTip(); };
  if ($('eduOk')) $('eduOk').onclick = () => { const t = $('eduTip'); if (t) t.hidden = true; localStorage.setItem('tasmee.eduShown', '1'); };
  [...document.querySelectorAll('.ag-freq')].forEach((b) => { b.onclick = () => { document.querySelectorAll('.ag-freq').forEach((x) => x.classList.remove('on')); b.classList.add('on'); }; });
  if ($('surahSearch')) $('surahSearch').oninput = () => renderTabs();
  renderJuzBar();
  if ($('addGoalBtn')) $('addGoalBtn').onclick = () => { const f = $('addGoalForm'); f.hidden = !f.hidden; };
  if ($('addHabitBtn')) $('addHabitBtn').onclick = () => { const f = $('addGoalForm'); f.hidden = false; const fr = document.querySelector('.ag-freq[data-f="daily"]'); if (fr) { document.querySelectorAll('.ag-freq').forEach((x) => x.classList.remove('on')); fr.classList.add('on'); } setMic('هدف عادة: اختار صفحة وعدد صفحات في اليوم'); };
  [...document.querySelectorAll('.ag-type')].forEach((b) => { b.onclick = () => { document.querySelectorAll('.ag-type').forEach((x) => x.classList.remove('on')); b.classList.add('on'); }; });
  if ($('agWheel')) $('agWheel').oninput = () => {
    const v = Number($('agWheel').value) || 1;
    $('agTo').value = String(v);
    if ($('agWheelVal')) $('agWheelVal').textContent = 'إلى صفحة ' + ar(v);
  };
  if ($('agSave')) $('agSave').onclick = () => {
    const type = (document.querySelector('.ag-type.on') || {}).dataset ? document.querySelector('.ag-type.on').dataset.type : 'review';
    const from = Number($('agFrom').value) || 1, to = Number($('agTo').value) || from, perDay = Number($('agPerDay').value) || 1;
    const freqEl = document.querySelector('.ag-freq.on');
    const freq = freqEl ? freqEl.dataset.f : 'daily';
    const arr = goalsData(); arr.push({ type, from, to, perDay, freq, at: new Date().toISOString() }); saveGoals(arr);
    $('addGoalForm').hidden = true; renderTabs();
  };
  $('stage').addEventListener('scroll', () => {
    if (!state.programScroll) state.userScrollAt = Date.now();
    if (wmLoc) {
      const r = wordScreenRect(wmLoc);
      const st = $('stage').getBoundingClientRect();
      if (!r || r.bottom < st.top || r.top > st.bottom) closeWordMenu();
      else placeWordMenu();
    }
  }, { passive: true });
  if ($('plToggle')) $('plToggle').onclick = () => {
    const a = $('reciterAudio');
    if (a && !a.paused) { a.pause(); $('plToggle').textContent = '▶'; }
    else if (a) { a.play().catch(() => {}); $('plToggle').textContent = '❚❚'; }
  };
  if ($('plClose')) $('plClose').onclick = () => { $('playerBar').hidden = true; try { $('reciterAudio').pause(); } catch (e) {} };
  window.addEventListener('resize', () => { try { fitSheet(); } catch (e) {} });
  bindSwipe();
  $('wordMenuBack').onclick = () => closeWordMenu();
  window.addEventListener('scroll', placeWordMenu, true);
  window.addEventListener('resize', placeWordMenu);
  setInterval(() => { if (!$('wordMenu').hidden) placeWordMenu(); }, 350);
  if ($('repBtn')) $('repBtn').onclick = () => { const l = readLog(); l.push({ p: state.page, report: true, at: new Date().toISOString() }); writeLog(l); setMic('تم الإبلاغ عن خطأ الذكاء الاصطناعي'); };
  if ($('histBtn')) $('histBtn').onclick = () => {
    const box = $('histBox');
    if (!box) return;
    const past = readLog().slice(-12).reverse();
    box.innerHTML = past.length
      ? past.map((e) => `<div class="goal-sub">${(e.at || '').slice(0, 10)} — صفحة ${ar(e.p)} · ${e.report ? 'بلاغ' : (e.status === 'ok' ? 'صح' : 'خطأ')}</div>`).join('')
      : '<div class="goal-sub">مفيش تاريخ لسه</div>';
    box.hidden = false;
  };
  if ($('wmReport')) $('wmReport').onclick = () => { const l = readLog(); l.push({ p: state.page, i: wmIdx, loc: wmLoc, report: true, at: new Date().toISOString() }); writeLog(l); setMic('تم الإبلاغ عن خطأ الذكاء الاصطناعي'); closeWordMenu(); };
  if ($('wmHistory')) $('wmHistory').onclick = () => {
    const box = $('wmHist');
    if (!box) return;
    const past = readLog().filter((e) => e.loc === wmLoc || (e.p === state.page && e.i === wmIdx));
    box.innerHTML = past.length
      ? past.slice(-6).reverse().map((e) => `<div>${(e.at || '').slice(0, 10)} — ${e.report ? 'بلاغ' : (e.status === 'ok' ? 'صح' : 'خطأ')}</div>`).join('')
      : '<div>مفيش تاريخ للكلمة دي</div>';
    box.hidden = false;
  };
  $('wmRight').onclick = () => { if (wmIdx !== null) { const res = state.results[state.page]; res.words[wmIdx].status = 'ok'; state.corrections[state.page + ':' + wmIdx] = 'ok'; removeFromLog(state.page, wmIdx); recompute(res); paintMarks(); showSummary(res); paintResultBar(res); } closeWordMenu(); };
  $('wmWrong').onclick = () => { if (wmIdx !== null) { const res = state.results[state.page]; res.words[wmIdx].status = 'wrong'; recompute(res); paintMarks(); showSummary(res); paintResultBar(res); } closeWordMenu(); };
  $('wmUser').onclick = () => { if (wmIdx !== null) playUserAt(wmIdx); };
  $('wmSheikh').onclick = () => { if (wmLoc) playSheikh(wmLoc); };
  window.addEventListener('message', (ev) => {
    const d = ev.data || {};
    if (d.type === 'tasmee-word') openWordMenu(d.loc, d.x, d.y, d.h);
    if (d.type === 'tasmee-page-missing') {
      state.pageMissing = Number(d.page) || state.page;
      if (window.__log) window.__log('page', 'openPage(page=' + d.page + ') → الصفحة لسه ما نزلتش');
      setMic('الصفحة دي لسه ما نزلتش — نزّل المصحف كامل من القائمة');
    }
    if (d.type === 'tasmee-page-ok') {
      if (state.pageMissing === Number(d.page)) {
        state.pageMissing = null;
        setMic(state.ready ? 'اضغط المايك واقرأ' : 'الموديل الصوتي مش متحمّل — دوس المايك عشان ينزّل');
      }
    }
  });
  if ($('popUser')) $('popUser').onclick = playUser;
  if ($('popReciter')) $('popReciter').onclick = playReciter;
  if ($('popRight')) $('popRight').onclick = markOk;
  if ($('popWrong')) $('popWrong').onclick = markBad;
  $('clearLog').onclick = () => { if (confirm('تمسح السجل كله؟')) { writeLog([]); renderLog(); } };
  if ($('pop')) $('pop').addEventListener('click', (e) => { if (e.target.id === 'pop') closePop(); });
  window.addEventListener('pagehide', () => {
    state.sessionAudio = null; state.slices = null;
    for (const u of state.urls) URL.revokeObjectURL(u);
    state.urls = [];
  });
  const savedTheme = localStorage.getItem('tasmee.theme');
  if (savedTheme) document.documentElement.dataset.theme = savedTheme;
  const savedFs = localStorage.getItem('tasmee.fs');
  if (savedFs) document.documentElement.style.setProperty('--fs', savedFs + 'px');
  try {
    if (localStorage.getItem('tasmee.showHyp') === '1') {
      const el = $('dbgText');
      if (el) { el.hidden = false; el.textContent = 'سمعت: —'; }
    }
  } catch (e) {}

  if ($('drawerBtn')) $('drawerBtn').onclick = () => openDrawer();
  $('drawerClose').onclick = closeDrawer;
  $('drawerBack').onclick = closeDrawer;
  $('drTheme').onclick = () => { $('themeBtn') && null; const el = document.documentElement; const next = el.dataset.theme === 'night' ? 'day' : 'night'; el.dataset.theme = next; localStorage.setItem('tasmee.theme', next); };
  if ($('listenBack')) $('listenBack').onclick = () => { listenStop = true; if (state.listenAudio) { try { state.listenAudio.pause(); } catch (e) {} } showTab('tabMenu'); };
  if ($('listenStart')) $('listenStart').onclick = () => { startListening(); };
  $('drLog').onclick = () => { closeDrawer(); showScreen('log'); };
  if ($('drTech')) $('drTech').onclick = () => { closeDrawer(); showScreen('techlog'); };
  if ($('drModel')) $('drModel').onclick = () => {
    closeDrawer();
    if (state.ready) { setMic('الموديل الصوتي جاهز خلاص'); return; }
    state.modelStarted = true;
    setMic('بنزّل الموديل الصوتي… التقدّم في السجل وفي شريط الموديل');
    if (window.__log) window.__log('model', 'downloadModel() → طلب المستخدم');
    try { initModel(); } catch (e) { if (window.__log) window.__log('model', 'fail(initModel) → ' + e.message, '', true); }
  };
  if ($('drMushafAll')) $('drMushafAll').onclick = async () => {
    closeDrawer();
    if (mushafBundle.ready) { setMic('المصحف كامل على الجهاز خلاص'); return; }
    if (window.__log) window.__log('data', 'downloadMushaf() → طلب المستخدم');
    setMic('بنزّل المصحف كامل…');
    try { await ensureMushafBundle(); setMic(mushafBundle.ready ? 'المصحف كامل على الجهاز — يشتغل بدون نت' : 'التنزيل وقف — دوس تاني يكمّل من اللي وصل'); }
    catch (e) { setMic('التنزيل وقف — دوس تاني يكمّل'); }
  };
  if ($('drRepair')) $('drRepair').onclick = async () => {
    closeDrawer();
    if (window.__log) window.__log('ui', 'repairCache() → start');
    try {
      const names = await caches.keys();
      for (const n of names) { if (n.indexOf('tasmee-') === 0) await caches.delete(n); }
      const regs = await navigator.serviceWorker.getRegistrations();
      for (const r of regs) await r.unregister();
      setMic('اتصلح الكاش — بيعيد التحميل');
    } catch (e) { setMic('مقدرتش أصلح الكاش'); }
    setTimeout(() => location.reload(), 600);
  };
  if ($('techCopy')) $('techCopy').onclick = async () => {
    const txt = window.__logText ? window.__logText() : '';
    let ok = false;
    try {
      ok = await Promise.race([
        navigator.clipboard.writeText(txt).then(() => true).catch(() => false),
        new Promise((r) => setTimeout(() => r(false), 700)),
      ]);
    } catch (e) { ok = false; }
    if (!ok) {
      try {
        const ta = document.createElement('textarea');
        ta.value = txt;
        ta.setAttribute('readonly', 'readonly');
        ta.style.cssText = 'position:fixed;top:0;left:0;width:1px;height:1px;opacity:0';
        document.body.appendChild(ta);
        ta.select();
        ta.setSelectionRange(0, txt.length);
        ok = document.execCommand('copy');
        document.body.removeChild(ta);
      } catch (e) { ok = false; }
    }
    const dump = $('techDump');
    if (dump) {
      dump.value = txt;
      dump.hidden = ok;
      if (!ok) { try { dump.focus(); dump.select(); dump.setSelectionRange(0, txt.length); } catch (e) {} }
    }
    setMic(ok ? 'اتنسخ السجل (' + (window.__logRead ? window.__logRead().length : 0) + ' حدث) — الصقه في واتساب' : 'مقدرتش أنسخ — السجل مفتوح تحت ومحدد، اضغط مطوّل وانسخ، أو نزّله ملف');
  };
  if ($('techSave')) $('techSave').onclick = () => {
    try {
      const txt = window.__logText ? window.__logText() : '';
      const blob = new Blob([txt], { type: 'text/plain;charset=utf-8' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'tasmee-log-' + new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-') + '.txt';
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { try { URL.revokeObjectURL(a.href); a.remove(); } catch (e) {} }, 2000);
      setMic('السجل اتنزّل كملف نصي');
      if (window.__log) window.__log('ui', 'تنزيل السجل كملف نصي');
    } catch (e) { setMic('مقدرتش أنزّل الملف — استخدم زرار النسخ'); }
  };
  if ($('techClear')) $('techClear').onclick = () => { if (window.__logClear) window.__logClear(); renderTechLog(); setMic('اتمسح السجل'); };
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
  obBind();
  // قائمة السور الصغيرة (٣ كيلو) أول حاجة — بتظهر في أقل من ثانية
  fetch('surahs.json').then((r) => r.json()).then((list) => {
    state.surahsList = list;
    if (window.__log) window.__log('data', 'surahs.json → ' + list.length + ' سورة');
    try { renderTabs(); } catch (e) {}
  }).catch((e) => { if (window.__log) window.__log('data', 'fail(surahs.json) → ' + ((e && e.message) || e), '', true); });
  // أسماء سور كل صفحة — ملف صغير (١٥ ك.ب) بيوصل مع surahs.json عشان العنوان يظهر فورًا
  fetch('page_surahs.json').then((r) => r.json()).then((ps) => {
    state.pageSurahs = ps;
    if (window.__log) window.__log('data', 'page_surahs.json → ' + Object.keys(ps).length + ' صفحة');
    if (state.page) { try { renderPage(); } catch (e) {} }
  }).catch((e) => { if (window.__log) window.__log('data', 'fail(page_surahs.json) → ' + ((e && e.message) || e), '', true); });
  fetch('pages.json').then((r) => r.json()).then((pj) => {
    state.pageMeta = (pj && pj.meta) || {};
    if (window.__log) window.__log('data', 'pages.json → meta ' + Object.keys(state.pageMeta).length + ' صفحة');
    if (state.page) { try { renderPage(); } catch (e) {} }
  }).catch((e) => { if (window.__log) window.__log('data', 'fail(pages.json) → ' + ((e && e.message) || e), '', true); });
  // البيانات تتحمّل في الخلفية — الشل والتابات بتظهر فورًا
  loadData().catch((e) => { if (window.__log) window.__log('data', 'fail(loadData) → ' + ((e && e.message) || e), '', true); });
  tmark('data');
  renderHome();
  const last = Number(localStorage.getItem('tasmee.lastPage') || 0);
  if (hasMushaf()) openPage(last >= 1 && last <= 604 ? last : 1);
  else { state.page = last >= 1 && last <= 604 ? last : 1; if (window.__log) window.__log('page', 'openPage() → مؤجل (mushaf لسه)'); }
  tmark('page');
  state.pagePicked = false;
  // الموديل يتجهّز في الخلفية بعد أول رسم — مش قبل الصفحة
  // الموديل اختياري: بيتنزّل لما المستخدم يطلبه (زرار) أو أول ما يحاول يسمّع
  if (window.__log) window.__log('boot', 'modelDownload() → مؤجل (اختياري)');
  paintBoot();
  // حزمة المصحف الكاملة (٤٨ ميجا) مش بتتنزّل تلقائيًا — الخطوط بتتجاب صفحة بصفحة عند فتحها
  if (window.__log) window.__log('data', 'downloadMushaf() → مؤجل (صفحة بصفحة)');
  try {
    if (localStorage.getItem('tasmee.onboarded') !== '1') { showScreen('onboarding'); obShow(0); }
    else showTab('tabDashboard');   // نبدأ على اللوحة بالشريط السفلي (زي ترتيل) — مش جوّه القارئ
    tmark('tabs');
  } catch (e) {}
})();

if (document.readyState === 'complete' || document.readyState === 'interactive') initSW();
else window.addEventListener('DOMContentLoaded', initSW);
const updBtn = document.getElementById('updBtn');
if (updBtn) updBtn.onclick = applyUpdate;

/* أي خطأ غير متوقع يظهر في سطر الحالة + الكونسول بدل ما الشاشة تفضل فاضية */
function showFatal(where, msg) {
  try {
    console.error('[' + where + ']', msg);
    const line = 'خطأ: ' + where + ' — ' + String(msg).slice(0, 90);
    if ($('micline')) { $('micline').textContent = line; $('micline').style.color = 'var(--red)'; }
    const d = $('dbgText');
    if (d && !d.hidden) d.textContent = line;
  } catch (e) {}
}
window.addEventListener('error', (e) => showFatal('js', (e.message || '') + ' @ ' + ((e.filename || '').split('/').pop() || '') + ':' + (e.lineno || 0)));
window.addEventListener('unhandledrejection', (e) => showFatal('promise', (e.reason && (e.reason.message || e.reason)) || 'unknown'));

setTimeout(hideSplash, 1200);
window.addEventListener('load', () => setTimeout(hideSplash, 600));

window.__tasmee = { initModel, ensureMushafBundle, state, navBackToTabs, abortRec, paintLiveText, placeDbg, cleanHyp, hideSplash, renderResultList, fillResultRows, startListening, renderListen, listenSessions, showTab, renderTabs, goalsData, obShow, setMode, candidatePages, workerAlignPages, workerTranscribe, openPage, renderPage, showSummary, openPop, endSession, showScreen, locatePage, pageWords, paintLive, check, paintMarks, locateTick, alignTick, startRec, stopRec, workerAlign, openWordMenu, wordIndexByLoc, closeWordMenu };
window.__tasmee.testUrl = async (url, page) => {
  if (page) openPage(page);
  const blob = await (await fetch(url)).blob();
  await check(blob);
  const res = state.results[state.page];
  return {
    page: state.page,
    words: res ? res.words.length : 0,
    bad: res ? res.words.filter((w) => w.status === 'wrong' || w.status === 'bad').length : 0,
    review: res ? res.words.filter((w) => w.status === 'review' || w.status === 'missing').length : 0,
    mic: $('micline').textContent,
  };
};
