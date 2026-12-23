// تطبيع النص العربي ومقارنة التلاوة بنص الآية
// (نسخة JS من طبقة التطبيع اللي منعت الإنذارات الكاذبة في القياس)

const HARAKAT = new Set(['\u064b', '\u064c', '\u064d', '\u064e', '\u064f', '\u0650', '\u0651', '\u0652', '\u0653', '\u0654', '\u0655']);
const QURAN_MARKS = new Set();
for (let c = 0x06D6; c <= 0x06ED; c++) QURAN_MARKS.add(String.fromCharCode(c));
QURAN_MARKS.add('\u0670'); // ألف خنجرية
const ALEFS = { '\u0623': '\u0627', '\u0625': '\u0627', '\u0622': '\u0627', '\u0671': '\u0627', '\u0672': '\u0627', '\u0673': '\u0627' };
const OTHER = { '\u0649': '\u064a', '\u0626': '\u064a', '\u0624': '\u0648', '\u0629': '\u0647' };

function cleanBase(t) {
  let out = '';
  for (const ch of t.replace(/\u0640/g, '').replace(/[\u200e\u200f]/g, '')) {
    if (QURAN_MARKS.has(ch)) continue;
    out += ALEFS[ch] || OTHER[ch] || ch;
  }
  return out;
}

export function letters(t) {
  const base = cleanBase(t);
  let s = '';
  for (const ch of base) if (!HARAKAT.has(ch)) s += ch;
  return s.replace(/[^\u0621-\u064a\s]/g, ' ').replace(/\s+/g, ' ').trim();
}

function clusters(w) {
  const res = [];
  let cur = '';
  for (const ch of w) {
    if (HARAKAT.has(ch)) cur += ch;
    else { if (cur) res.push(cur); cur = ch; }
  }
  if (cur) res.push(cur);
  return res;
}

function canonCluster(c) {
  const base = c[0];
  const marks = [...c.slice(1)].filter((m) => HARAKAT.has(m)).sort();
  return base + marks.join('');
}

export function diac(t) {
  const base = cleanBase(t);
  const words = base.replace(/[^\u0621-\u064a\u064b-\u0655\s]/g, ' ').split(/\s+/).filter(Boolean);
  return words.map((w) => clusters(w).map(canonCluster).join(''));
}

export function wordsLetters(t) { return letters(t).split(' ').filter(Boolean); }
export function wordsDiac(t) { return diac(t); }

/* ---------- محاذاة كلمة بكلمة ---------- */
export function align(ref, hyp) {
  const n = ref.length, m = hyp.length;
  const D = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(Infinity));
  const P = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(null));
  D[0][0] = 0;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      if (i === 0 && j === 0) continue;
      let best = Infinity, bp = null;
      if (i > 0 && j > 0) {
        const c = D[i - 1][j - 1] + (ref[i - 1] === hyp[j - 1] ? 0 : 1);
        if (c < best) { best = c; bp = ['match', i - 1, j - 1]; }
      }
      if (i > 0) {
        const c = D[i - 1][j] + 1;
        if (c < best) { best = c; bp = ['del', i - 1, null]; }
      }
      if (j > 0) {
        const c = D[i][j - 1] + 1;
        if (c < best) { best = c; bp = ['ins', null, j - 1]; }
      }
      D[i][j] = best; P[i][j] = bp;
    }
  }
  const ops = [];
  let i = n, j = m;
  while (i > 0 || j > 0) {
    const [op, a, b] = P[i][j];
    ops.push([op, a, b]);
    if (op === 'match') { i = a; j = b; }
    else if (op === 'del') i = a;
    else j = b;
  }
  ops.reverse();
  return ops;
}

const SUKUN = '\u0652';
const SHADDA = '\u0651';

const bareWord = (w) => [...w].filter((c) => !HARAKAT.has(c)).join('');

function classify(refWord, hypWord) {
  if (refWord === hypWord) return 'exact';
  // المحرّك مش بيطلع تشكيل: لو المسموع من غير حركات وباقي الحروف مطابقة، يبقى صح
  if (![...hypWord].some((c) => HARAKAT.has(c)) && bareWord(refWord) === hypWord) return 'sukun';
  const a = refWord.replaceAll(SUKUN, '');
  const b = hypWord.replaceAll(SUKUN, '');
  if (a === b) return 'sukun';
  const rc = clusters(a), hc = clusters(b);
  if (rc.length !== hc.length) return 'vowel';
  const diffs = [];
  for (let i = 0; i < rc.length; i++) if (rc[i] !== hc[i]) diffs.push(i);
  if (!diffs.length) return 'sukun';
  if (diffs.every((i) => i === rc.length - 1)) return 'final';
  for (const i of diffs) {
    if (rc[i].replaceAll(SHADDA, '') !== hc[i].replaceAll(SHADDA, '')) return 'vowel';
  }
  return 'shadda';
}

/**
 * يقارن نص الآية بالنص المسموع.
 * بيرجّع مصفوفة لكل كلمة في الآية: status = ok | harakat | wrong | missing
 * + كلمات زايدة.
 */
export function compare(refText, hypText) {
  const rl = wordsLetters(refText);
  const hl = wordsLetters(hypText);
  const rd = wordsDiac(refText);
  const hd = wordsDiac(hypText);
  const ops = align(rl, hl);

  const words = rl.map((w, i) => ({ index: i, letters: w, text: rd[i] || w, status: 'missing', heard: null, hypIndex: -1 }));
  const extra = [];
  for (const [op, a, b] of ops) {
    if (op === 'match') {
      if (rl[a] === hl[b]) {
        const k = classify(rd[a] || '', hd[b] || '');
        words[a].heard = hd[b];
        words[a].hypIndex = b;
        words[a].status = (k === 'exact' || k === 'sukun' || k === 'final' || k === 'shadda') ? 'ok' : 'harakat';
      } else {
        words[a].status = 'wrong';
        words[a].heard = hd[b];
        words[a].hypIndex = b;
      }
    } else if (op === 'ins') {
      extra.push({ text: hd[b], letters: hl[b], hypIndex: b });
    }
  }
  const total = words.length;
  const ok = words.filter((w) => w.status === 'ok').length;
  const harakat = words.filter((w) => w.status === 'harakat').length;
  const wrong = words.filter((w) => w.status === 'wrong').length;
  const missing = words.filter((w) => w.status === 'missing').length;
  return {
    words, extra, total, ok, harakat, wrong, missing,
    mastery: total ? Math.round((ok / total) * 100) : 0,
  };
}
