/* NeMo FastConformer CTC — ملامح NeMo + فك ترميز CTC. */
const SR_C = 16000, NFFT_C = 512, WIN_C = 400, HOP_C = 160, NMEL_C = 80;

function hz2melC(f) { return f < 1000 ? f / (200 / 3) : 15 * Math.log(f / 1000) / Math.log(6.4) + 15; }
function mel2hzC(m) { return m < 15 ? m * (200 / 3) : 1000 * Math.pow(6.4, (m - 15) / 15); }

function fftC(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k], ui = im[i + k];
        const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}

function buildFilterbank() {
  const nBins = NFFT_C / 2 + 1, fmin = 0, fmax = 8000;
  const mlo = hz2melC(fmin), mhi = hz2melC(fmax);
  const pts = [];
  for (let i = 0; i < NMEL_C + 2; i++) pts.push(mel2hzC(mlo + (mhi - mlo) * i / (NMEL_C + 1)));
  const binHz = SR_C / NFFT_C;
  const fb = new Float32Array(NMEL_C * nBins);
  for (let m = 0; m < NMEL_C; m++) {
    const l = pts[m], c = pts[m + 1], r = pts[m + 2], enorm = 2 / (r - l);
    for (let k = 0; k < nBins; k++) {
      const f = k * binHz; let v = 0;
      if (f >= l && f <= c) v = (f - l) / (c - l);
      else if (f > c && f <= r) v = (r - f) / (r - c);
      fb[m * nBins + k] = v * enorm;
    }
  }
  return fb;
}

function neMel(audio) {
  const nBins = NFFT_C / 2 + 1;
  const fb = neMel.fb || (neMel.fb = buildFilterbank());
  const T = Math.floor(audio.length / HOP_C) + 1;
  const win = new Float64Array(WIN_C);
  for (let i = 0; i < WIN_C; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / WIN_C);
  const out = new Float32Array(NMEL_C * T);
  const re = new Float64Array(NFFT_C), im = new Float64Array(NFFT_C);
  for (let t = 0; t < T; t++) {
    const start = t * HOP_C;
    for (let i = 0; i < NFFT_C; i++) { re[i] = 0; im[i] = 0; }
    for (let i = 0; i < WIN_C; i++) { const idx = start + i; if (idx < audio.length) re[i] = audio[idx] * win[i]; }
    fftC(re, im);
    for (let k = 0; k < nBins; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      for (let m = 0; m < NMEL_C; m++) out[m * T + t] += fb[m * nBins + k] * p;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] = Math.log(out[i] + 1e-5);
  // تطبيع لكل ميزة
  const mean = new Float32Array(NMEL_C), sd = new Float32Array(NMEL_C);
  for (let f = 0; f < NMEL_C; f++) {
    let s1 = 0, s2 = 0;
    for (let i = 0; i < T; i++) { const v = out[f * T + i]; s1 += v; s2 += v * v; }
    mean[f] = s1 / T; sd[f] = Math.sqrt(Math.max(1e-8, s2 / T - mean[f] * mean[f]));
  }
  for (let f = 0; f < NMEL_C; f++) for (let i = 0; i < T; i++) out[f * T + i] = (out[f * T + i] - mean[f]) / (sd[f] + 1e-5);
  return { mel: out, T };
}

function ctcDecode(logits, dims, tokens) {
  const [, TT, V] = dims;
  const out = [];
  let prev = -1;
  for (let i = 0; i < TT; i++) {
    let best = 0, bv = -1e9;
    for (let v = 0; v < V; v++) { const val = logits[i * V + v]; if (val > bv) { bv = val; best = v; } }
    if (best !== prev && best !== 1024) {
      const t = tokens[best];
      if (t && t !== '<blk>' && t !== '<unk>') out.push(t);
    }
    prev = best;
  }
  return out.join('').replace(/\u2581/g, ' ').trim();
}

function parseTokens(txt) {
  const map = {};
  for (const line of txt.split('\n')) {
    const p = line.trim().split(' ');
    if (p.length >= 2) map[+p[p.length - 1]] = p.slice(0, -1).join(' ');
  }
  return map;
}

if (typeof module !== 'undefined') module.exports = { neMel, ctcDecode, parseTokens };
if (typeof self !== 'undefined') { self.neMel = neMel; self.ctcDecode = ctcDecode; self.parseTokens = parseTokens; }

/* ---------- محاذاة إجبارية (CTC forced alignment) ---------- */
function tokIndex(tokens) {
  const map = new Map();
  for (const k of Object.keys(tokens)) {
    const s = tokens[k];
    if (!s || s === '<blk>' || s === '<unk>') continue;
    if (!map.has(s)) map.set(s, +k);
  }
  return map;
}

function tokenizeWord(word, tokMap, maxLen) {
  maxLen = maxLen || 8;
  const ids = [];
  let i = 0;
  while (i < word.length) {
    let hit = null;
    for (let len = Math.min(maxLen, word.length - i); len >= 1; len--) {
      const piece = word.substr(i, len);
      const key = i === 0 ? '\u2581' + piece : piece;
      if (tokMap.has(key)) { hit = [tokMap.get(key), len]; break; }
    }
    if (!hit) return null;
    ids.push(hit[0]);
    i += hit[1];
  }
  return ids;
}

function logSoftmax(logits, T, V, out) {
  for (let t = 0; t < T; t++) {
    const off = t * V;
    let mx = -1e30;
    for (let v = 0; v < V; v++) { const x = logits[off + v]; if (x > mx) mx = x; }
    let s = 0;
    for (let v = 0; v < V; v++) s += Math.exp(logits[off + v] - mx);
    const lse = mx + Math.log(s);
    for (let v = 0; v < V; v++) out[off + v] = logits[off + v] - lse;
  }
}

function alignCTC(probs, T, V, labels, wordOf, opts) {
  const blank = (opts && opts.blank) || 1024;
  const prefix = !!(opts && opts.prefix);
  const L = labels.length, S = 2 * L + 1, NEG = -1e30;
  if (!L) return { words: [], score: 0, consumed: 0 };
  const ext = (s) => (s % 2 === 1 ? labels[(s - 1) >> 1] : blank);
  let prev = new Float32Array(S).fill(NEG), cur = new Float32Array(S).fill(NEG);
  const bp = new Uint8Array(T * S);
  prev[0] = probs[ext(0)];
  if (S > 1) prev[1] = probs[ext(1)];
  for (let t = 1; t < T; t++) {
    const off = t * V;
    for (let s = 0; s < S; s++) {
      let best = prev[s], from = 0;
      if (s > 0 && prev[s - 1] > best) { best = prev[s - 1]; from = 1; }
      if (s > 1 && ext(s) !== blank && ext(s) !== ext(s - 2) && prev[s - 2] > best) { best = prev[s - 2]; from = 2; }
      cur[s] = best + probs[off + ext(s)];
      bp[t * S + s] = from;
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  let endS = -1, bestScore = NEG;
  if (prefix) {
    for (let s = 0; s < S; s++) {
      if (prev[s] <= NEG / 2) continue;
      const consumed = (s + 1) >> 1;
      const norm = prev[s] / Math.max(1, consumed);
      if (norm > bestScore) { bestScore = norm; endS = s; }
    }
  } else {
    const cand = [S - 1, S - 2];
    for (const s of cand) if (s >= 0 && prev[s] > bestScore) { bestScore = prev[s]; endS = s; }
  }
  if (endS < 0) return { words: [], score: NEG, consumed: 0 };
  const total = prev[endS];
  const labelFrame = new Float64Array(L).fill(-1);
  let s = endS;
  for (let t = T - 1; t >= 0; t--) {
    if (s % 2 === 1) labelFrame[(s - 1) >> 1] = t;
    const from = bp[t * S + s];
    if (t > 0) s = s - from;
  }
  const nW = (wordOf && wordOf.length) ? wordOf[wordOf.length - 1] + 1 : 0;
  const words = [];
  for (let w = 0; w < nW; w++) words.push({ start: -1, end: -1, score: 0, n: 0 });
  for (let i = 0; i < L; i++) {
    const t = labelFrame[i];
    if (t < 0) continue;
    const w = wordOf[i], o = words[w];
    if (o.start < 0 || t < o.start) o.start = t;
    if (t > o.end) o.end = t;
    o.score += probs[t * V + labels[i]];
    o.n++;
  }
  for (const o of words) { if (o.n) o.score /= o.n; }
  const firstLabelOf = new Array(nW).fill(-1), lastLabelOf = new Array(nW).fill(-1);
  for (let i = 0; i < L; i++) {
    const w = wordOf[i], t = labelFrame[i];
    if (t < 0) continue;
    if (firstLabelOf[w] < 0) firstLabelOf[w] = i;
    lastLabelOf[w] = i;
  }
  for (let w = 0; w < nW; w++) {
    const o = words[w];
    if (firstLabelOf[w] < 0) continue;
    const f0 = labelFrame[firstLabelOf[w]];
    const f1 = labelFrame[lastLabelOf[w]];
    let st = f0, en = f1;
    const cap = 4;      // أقصى تمديد 4 إطارات (~0.32 ثانية)
    const pause = 12;   // لو السكوت أطول من ~1 ثانية، الحد الحقيقي هو الرمز نفسه
    if (w > 0 && lastLabelOf[w - 1] >= 0) { const g = f0 - labelFrame[lastLabelOf[w - 1]]; if (g <= pause) st = f0 - Math.min(cap, g / 2); }
    if (w < nW - 1 && firstLabelOf[w + 1] >= 0) { const g = labelFrame[firstLabelOf[w + 1]] - f1; if (g <= pause) en = f1 + Math.min(cap, g / 2); }
    o.startF = st; o.endF = en;
  }
  return { words: words, score: total, norm: bestScore, consumed: (endS + 1) >> 1, frames: T };
}

if (typeof self !== 'undefined') { self.tokIndex = tokIndex; self.tokenizeWord = tokenizeWord; self.logSoftmax = logSoftmax; self.alignCTC = alignCTC; }
if (typeof module !== 'undefined') { module.exports.tokIndex = tokIndex; module.exports.tokenizeWord = tokenizeWord; module.exports.logSoftmax = logSoftmax; module.exports.alignCTC = alignCTC; }
