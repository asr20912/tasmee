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
