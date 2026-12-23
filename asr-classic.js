// تشغيل Whisper (نسخة ترتيل للقرآن) بـ ONNX — بلا transformers.js.
// الموديل بصيغة sherpa-onnx: encoder (mel → cross k/v) + decoder بذاكرة KV.

const SR = 16000, N_FFT = 400, HOP = 160, N_MELS = 80, N_SAMPLES = 30 * SR;
const N_TEXT_CTX = 448;

/* ---------------- FFT ---------------- */
function fftInPlace(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = -2 * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = re[i + k], ui = im[i + k];
        const vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
        const vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
        re[i + k] = ur + vr; im[i + k] = ui + vi;
        re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = ncr;
      }
    }
  }
}

function makeBluestein(N, M) {
  const chirpRe = new Float64Array(N), chirpIm = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const a = Math.PI * ((n * n) % (2 * N)) / N;
    chirpRe[n] = Math.cos(-a); chirpIm[n] = Math.sin(-a);
  }
  const bre = new Float64Array(M), bim = new Float64Array(M);
  for (let n = 0; n < N; n++) {
    const a = Math.PI * ((n * n) % (2 * N)) / N;
    bre[n] = Math.cos(a); bim[n] = Math.sin(a);
    if (n > 0) { bre[M - n] = Math.cos(a); bim[M - n] = Math.sin(a); }
  }
  fftInPlace(bre, bim);
  return { chirpRe, chirpIm, bre, bim };
}

function dft(inputRe, inputIm, bl, M) {
  const are = new Float64Array(M), aim = new Float64Array(M);
  for (let n = 0; n < inputRe.length; n++) {
    are[n] = inputRe[n] * bl.chirpRe[n] - inputIm[n] * bl.chirpIm[n];
    aim[n] = inputRe[n] * bl.chirpIm[n] + inputIm[n] * bl.chirpRe[n];
  }
  fftInPlace(are, aim);
  for (let i = 0; i < M; i++) {
    const r = are[i] * bl.bre[i] - aim[i] * bl.bim[i];
    const m = are[i] * bl.bim[i] + aim[i] * bl.bre[i];
    are[i] = r; aim[i] = m;
  }
  for (let i = 0; i < M; i++) aim[i] = -aim[i];
  fftInPlace(are, aim);
  const outRe = new Float64Array(inputRe.length), outIm = new Float64Array(inputRe.length);
  for (let k = 0; k < inputRe.length; k++) {
    const r = are[k] / M, m = -aim[k] / M;
    outRe[k] = r * bl.chirpRe[k] - m * bl.chirpIm[k];
    outIm[k] = r * bl.chirpIm[k] + m * bl.chirpRe[k];
  }
  return [outRe, outIm];
}

function logMel(audio, melFilter, melBins, padSamples) {
  const total = padSamples || N_SAMPLES;
  const padded = new Float32Array(total);
  padded.set(audio.subarray(0, Math.min(audio.length, total)));
  const nFrames = Math.floor(total / HOP);
  const win = new Float64Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N_FFT);
  const M = 1 << Math.ceil(Math.log2(2 * N_FFT - 1));
  const bl = makeBluestein(N_FFT, M);
  const nBins = N_FFT / 2 + 1;
  const mel = new Float32Array(N_MELS * nFrames);
  const frameRe = new Float64Array(N_FFT), frameIm = new Float64Array(N_FFT);
  const pow = new Float64Array(nBins);

  for (let f = 0; f < nFrames; f++) {
    const start = f * HOP - N_FFT / 2;
    for (let i = 0; i < N_FFT; i++) {
      let idx = start + i;
      if (idx < 0) idx = -idx;
      if (idx >= N_SAMPLES) idx = 2 * N_SAMPLES - 2 - idx;
      if (idx < 0) idx = 0;
      frameRe[i] = padded[idx] * win[i];
      frameIm[i] = 0;
    }
    const [re, im] = dft(frameRe, frameIm, bl, M);
    for (let k = 0; k < nBins; k++) pow[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < N_MELS; m++) {
      let acc = 0;
      const off = m * melBins;
      for (let k = 0; k < nBins; k++) acc += melFilter[off + k] * pow[k];
      mel[m * nFrames + f] = acc;
    }
  }
  let maxv = -Infinity;
  for (let i = 0; i < mel.length; i++) {
    mel[i] = Math.log10(Math.max(mel[i], 1e-10));
    if (mel[i] > maxv) maxv = mel[i];
  }
  const floor = maxv - 8;
  for (let i = 0; i < mel.length; i++) mel[i] = (Math.max(mel[i], floor) + 4) / 4;
  return mel;
}

function b64ToBytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

class WhisperASR {
  constructor(ort, enc, dec, tokenBytes, melFilter, melBins) {
    this.ort = ort; this.enc = enc; this.dec = dec;
    this.tokenBytes = tokenBytes; this.melFilter = melFilter; this.melBins = melBins;
    this.crossShape = null;
  }

  static async create(ort, { encoder, decoder, tokens, mel, loadText, loadJson, loadModel }) {
    const jsonLoader = loadJson || (async (u) => (await fetch(u)).json());
    const textLoader = loadText || (async (u) => (await fetch(u)).text());
    const modelLoader = loadModel || (async (p) => ort.InferenceSession.create(p));

    const enc = await modelLoader(encoder);
    const dec = await modelLoader(decoder);
    const tokTxt = (typeof tokens === 'string' && tokens.length < 500 && !tokens.includes('\n'))
      ? await textLoader(tokens)
      : tokens;
    const tokenBytes = new Array(51865);
    for (const line of tokTxt.split('\n')) {
      const i = line.lastIndexOf(' ');
      if (i < 0) continue;
      const id = Number(line.slice(i + 1));
      if (!Number.isFinite(id) || id < 0 || id >= tokenBytes.length) continue;
      try { tokenBytes[id] = b64ToBytes(line.slice(0, i)); } catch { /* ignore */ }
    }
    const melJson = typeof mel === 'string' ? await jsonLoader(mel) : mel;
    const melFilter = new Float32Array(b64ToBytes(melJson.data).buffer);
    return new WhisperASR(ort, enc, dec, tokenBytes, melFilter, melJson.shape[1]);
  }

  decodeTokens(ids) {
    let total = 0;
    const parts = [];
    for (const id of ids) {
      const b = this.tokenBytes[id];
      if (!b) continue;
      parts.push(b); total += b.length;
    }
    const all = new Uint8Array(total);
    let off = 0;
    for (const p of parts) { all.set(p, off); off += p.length; }
    return new TextDecoder('utf-8').decode(all).trim();
  }

  async transcribe(audio, opts = {}) {
    const maxTokens = opts.maxTokens || 160;
    let pad = N_SAMPLES;
    if (opts.short) {
      const need = Math.ceil(audio.length / HOP) + 1;
      const frames = Math.max(200, Math.ceil(need / 2) * 2);
      pad = Math.min(N_SAMPLES, frames * HOP);
    }
    const mel = logMel(audio, this.melFilter, this.melBins, pad);
    const T = this.ort;
    const encOut = await this.enc.run({ mel: new T.Tensor('float32', mel, [1, N_MELS, pad / HOP]) });
    const ck = encOut.n_layer_cross_k, cv = encOut.n_layer_cross_v;
    const nLayer = ck.dims[0];
    const nState = ck.dims[3];

    let K = new T.Tensor('float32', new Float32Array(nLayer * N_TEXT_CTX * nState), [nLayer, 1, N_TEXT_CTX, nState]);
    let V = new T.Tensor('float32', new Float32Array(nLayer * N_TEXT_CTX * nState), [nLayer, 1, N_TEXT_CTX, nState]);

    let ids = [50258n, 50272n, 50359n, 50363n];   // start / ar / transcribe / notimestamps
    let offset = 0;
    const out = [];
    for (let step = 0; step < maxTokens; step++) {
      const res = await this.dec.run({
        tokens: new T.Tensor('int64', BigInt64Array.from(ids), [1, ids.length]),
        in_n_layer_self_k_cache: K,
        in_n_layer_self_v_cache: V,
        n_layer_cross_k: ck,
        n_layer_cross_v: cv,
        offset: new T.Tensor('int64', BigInt64Array.from([BigInt(offset)]), [1]),
      });
      const logits = res.logits;
      const [, n, Vv] = logits.dims;
      const base = (n - 1) * Vv;
      let best = 0, bv = -Infinity;
      for (let v = 0; v < Vv; v++) {
        const val = logits.data[base + v];
        if (val > bv) { bv = val; best = v; }
      }
      if (best === 50257) break;                   // end of text
      out.push(best);
      K = res.out_n_layer_self_k_cache;
      V = res.out_n_layer_self_v_cache;
      offset += n;
      ids = [BigInt(best)];
    }
    return { text: this.decodeTokens(out), tokens: out };
  }
}

self.WhisperASR = WhisperASR;
self.logMel = logMel;
