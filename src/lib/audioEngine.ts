/**
 * Specialized Audio & Voice AI Engine (DSP + Log-Mel Spectrogram + MFCC + Real Classifier + ASR Eval)
 * - Hann windowing & real Radix-2 Cooley-Tukey FFT
 * - Triangular Mel filterbank -> Log-Mel Spectrogram (2D matrix ready for canvas rendering)
 * - DCT-II MFCC extraction + RMS energy, Zero-Crossing Rate, Spectral Centroid
 * - Trainable 2-layer Spectral Classifier (Adam backprop, stratified train/val, macro-F1, confusion matrix)
 * - Pure WAV PCM decoder for real uploaded .wav audio files
 * - Real Speech-to-Text evaluation metrics: Word Error Rate (WER) & Character Error Rate (CER)
 */

export interface AudioSample {
  id: string;
  label: string;
  sampleRate: number;
  pcm: Float32Array;
  origin: 'upload' | 'benchmark';
}

export interface AudioPreprocessConfig {
  sampleRate: number;
  fftSize: number; // power of 2 (e.g. 256, 512)
  hopSize: number;
  numMelBands: number; // e.g. 20
  numMfcc: number; // e.g. 12
}

export interface AudioTrainConfig {
  hiddenDim: number;
  epochs: number;
  learningRate: number;
  valRatio: number;
  seed: number;
  preprocess: AudioPreprocessConfig;
}

export interface SpectrogramResult {
  frames: number;
  melBands: number;
  /** Row-major [frame][melBand] in log-power scale */
  melMatrix: number[][];
  mfccMean: number[];
  mfccStd: number[];
  rmsMean: number;
  zcrMean: number;
  centroidMean: number;
  featureVector: Float32Array;
}

export interface AudioModelCheckpoint {
  schema: 'modelfoundry-audio-ckpt-v1';
  id: string;
  name: string;
  task: 'audio-classification';
  architecture: 'LogMelSpectralMLP';
  labels: string[];
  featureDim: number;
  hiddenDim: number;
  preprocess: AudioPreprocessConfig;
  featureMean: number[];
  featureStd: number[];
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number[];
  parameterCount: number;
  epochs: number;
  lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number; valLoss?: number }>;
  metrics: {
    trainSamples: number;
    valSamples: number;
    trainLoss: number;
    valLoss: number;
    trainAccuracy: number;
    valAccuracy: number;
    macroF1: number;
    confusion: Array<{ label: string; counts: number[]; f1: number }>;
  };
  createdAt: string;
}

export const DEFAULT_AUDIO_PREPROCESS: AudioPreprocessConfig = {
  sampleRate: 8000,
  fftSize: 256,
  hopSize: 128,
  numMelBands: 20,
  numMfcc: 12,
};

export const DEFAULT_AUDIO_TRAIN_CONFIG: AudioTrainConfig = {
  hiddenDim: 28,
  epochs: 45,
  learningRate: 0.015,
  valRatio: 0.25,
  seed: 101,
  preprocess: DEFAULT_AUDIO_PREPROCESS,
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * In-place iterative Cooley-Tukey Radix-2 FFT.
 */
function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenR = Math.cos(ang);
    const wlenI = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wr = 1, wi = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uR = re[i + j], uI = im[i + j];
        const vR = re[i + j + half] * wr - im[i + j + half] * wi;
        const vI = re[i + j + half] * wi + im[i + j + half] * wr;
        re[i + j] = uR + vR;
        im[i + j] = uI + vI;
        re[i + j + half] = uR - vR;
        im[i + j + half] = uI - vI;
        const nextWr = wr * wlenR - wi * wlenI;
        wi = wr * wlenI + wi * wlenR;
        wr = nextWr;
      }
    }
  }
}

const hzToMel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
const melToHz = (mel: number) => 700 * (Math.pow(10, mel / 2595) - 1);

function buildMelFilterbank(fftSize: number, sampleRate: number, numBands: number): Float32Array[] {
  const numBins = fftSize / 2 + 1;
  const fMin = 40;
  const fMax = sampleRate / 2;
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);
  const melPoints = Array.from({ length: numBands + 2 }, (_, i) =>
    melMin + ((melMax - melMin) * i) / (numBands + 1)
  );
  const bins = melPoints.map((m) => Math.floor(((fftSize + 1) * melToHz(m)) / sampleRate));

  const filters: Float32Array[] = [];
  for (let m = 1; m <= numBands; m++) {
    const f = new Float32Array(numBins);
    const left = bins[m - 1];
    const center = bins[m];
    const right = bins[m + 1];
    for (let k = left; k < center; k++) {
      if (k >= 0 && k < numBins && center > left) f[k] = (k - left) / (center - left);
    }
    for (let k = center; k <= right; k++) {
      if (k >= 0 && k < numBins && right > center) f[k] = (right - k) / (right - center);
    }
    filters.push(f);
  }
  return filters;
}

/**
 * Computes real Log-Mel spectrogram, MFCCs (DCT-II), RMS energy, zero-crossing rate,
 * and spectral centroid for a PCM audio waveform.
 */
export function computeLogMelAndMfcc(
  pcm: Float32Array,
  sampleRate: number,
  cfg: AudioPreprocessConfig = DEFAULT_AUDIO_PREPROCESS
): SpectrogramResult {
  const fftSize = 1 << Math.max(6, Math.min(11, Math.round(Math.log2(cfg.fftSize))));
  const hop = Math.max(32, cfg.hopSize);
  const numMel = Math.max(8, Math.min(40, cfg.numMelBands));
  const numMfcc = Math.max(4, Math.min(numMel, cfg.numMfcc));
  const filterbank = buildMelFilterbank(fftSize, sampleRate, numMel);

  const hann = new Float32Array(fftSize);
  for (let i = 0; i < fftSize; i++) {
    hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, fftSize - 1)));
  }

  const padded = pcm.length < fftSize ? (() => {
    const p = new Float32Array(fftSize);
    p.set(pcm);
    return p;
  })() : pcm;

  const melMatrix: number[][] = [];
  const mfccFrames: number[][] = [];
  let rmsSum = 0, zcrSum = 0, centSum = 0;
  const freqStep = sampleRate / fftSize;

  for (let start = 0; start + fftSize <= padded.length; start += hop) {
    const re = new Float32Array(fftSize);
    const im = new Float32Array(fftSize);
    let sq = 0, zc = 0;
    for (let i = 0; i < fftSize; i++) {
      const s = padded[start + i];
      re[i] = s * hann[i];
      sq += s * s;
      if (i > 0 && ((s >= 0 && padded[start + i - 1] < 0) || (s < 0 && padded[start + i - 1] >= 0))) {
        zc++;
      }
    }
    rmsSum += Math.sqrt(sq / fftSize);
    zcrSum += zc / fftSize;

    fftRadix2(re, im);
    const numBins = fftSize / 2 + 1;
    const power = new Float32Array(numBins);
    let magSum = 0, weightedFreq = 0;
    for (let k = 0; k < numBins; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      power[k] = p;
      const m = Math.sqrt(p);
      magSum += m;
      weightedFreq += m * k * freqStep;
    }
    centSum += magSum > 1e-8 ? weightedFreq / magSum / (sampleRate / 2) : 0;

    const logMel = new Array<number>(numMel);
    for (let m = 0; m < numMel; m++) {
      const filt = filterbank[m];
      let e = 0;
      for (let k = 0; k < numBins; k++) e += power[k] * filt[k];
      logMel[m] = Math.log(Math.max(1e-6, e));
    }
    melMatrix.push(logMel);

    // DCT-II to obtain MFCCs
    const mfcc = new Array<number>(numMfcc);
    for (let c = 0; c < numMfcc; c++) {
      let sum = 0;
      for (let m = 0; m < numMel; m++) {
        sum += logMel[m] * Math.cos((Math.PI * c * (m + 0.5)) / numMel);
      }
      mfcc[c] = sum;
    }
    mfccFrames.push(mfcc);
  }

  const nFrames = Math.max(1, melMatrix.length);
  const mfccMean = new Array<number>(numMfcc).fill(0);
  const mfccStd = new Array<number>(numMfcc).fill(0);
  for (const frame of mfccFrames) {
    for (let c = 0; c < numMfcc; c++) mfccMean[c] += frame[c] / nFrames;
  }
  for (const frame of mfccFrames) {
    for (let c = 0; c < numMfcc; c++) {
      const d = frame[c] - mfccMean[c];
      mfccStd[c] += (d * d) / nFrames;
    }
  }
  for (let c = 0; c < numMfcc; c++) mfccStd[c] = Math.sqrt(mfccStd[c]);

  const melMean = new Array<number>(numMel).fill(0);
  for (const frame of melMatrix) {
    for (let m = 0; m < numMel; m++) melMean[m] += frame[m] / nFrames;
  }

  const rmsMean = rmsSum / nFrames;
  const zcrMean = zcrSum / nFrames;
  const centroidMean = centSum / nFrames;

  const featureVector = Float32Array.from([
    ...mfccMean,
    ...mfccStd,
    ...melMean,
    rmsMean,
    zcrMean,
    centroidMean,
  ]);

  return {
    frames: melMatrix.length,
    melBands: numMel,
    melMatrix,
    mfccMean,
    mfccStd,
    rmsMean,
    zcrMean,
    centroidMean,
    featureVector,
  };
}

/**
 * Pure PCM 16-bit/8-bit mono/stereo WAV decoder (no external libraries).
 */
export function decodeWavPcm(buffer: ArrayBuffer): { sampleRate: number; pcm: Float32Array } {
  const view = new DataView(buffer);
  if (buffer.byteLength < 44) throw new Error('WAV file is too short.');
  const riff = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (riff !== 'RIFF') throw new Error('Unsupported audio format — upload a standard PCM .wav file.');

  const channels = view.getUint16(22, true);
  const sampleRate = view.getUint32(24, true);
  const bitsPerSample = view.getUint16(34, true);

  let offset = 12;
  let dataOffset = -1;
  let dataSize = 0;
  while (offset + 8 <= buffer.byteLength) {
    const id = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const chunkSize = view.getUint32(offset + 4, true);
    if (id === 'data') {
      dataOffset = offset + 8;
      dataSize = Math.min(chunkSize, buffer.byteLength - dataOffset);
      break;
    }
    offset += 8 + chunkSize;
  }
  if (dataOffset < 0 || dataSize <= 0) throw new Error('WAV data chunk not found.');

  const bytesPerSample = Math.max(1, bitsPerSample / 8);
  const totalFrames = Math.floor(dataSize / (bytesPerSample * Math.max(1, channels)));
  const maxFrames = Math.min(totalFrames, sampleRate * 10); // cap at 10s in-browser
  const pcm = new Float32Array(maxFrames);

  for (let i = 0; i < maxFrames; i++) {
    let mono = 0;
    for (let ch = 0; ch < channels; ch++) {
      const pos = dataOffset + (i * channels + ch) * bytesPerSample;
      if (bitsPerSample === 16) mono += view.getInt16(pos, true) / 32768;
      else if (bitsPerSample === 8) mono += (view.getUint8(pos) - 128) / 128;
      else if (bitsPerSample === 32) mono += view.getFloat32(pos, true);
    }
    pcm[i] = mono / Math.max(1, channels);
  }
  return { sampleRate, pcm };
}

/**
 * Generates clearly labeled synthetic acoustic benchmark waveforms (low hum,
 * speech-like formant chirp, high alarm tone, broadband noise).
 */
export function buildSyntheticAudioBenchmark(samplesPerClass = 8, sampleRate = 8000): AudioSample[] {
  const rng = mulberry32(3030);
  const classes = ['low-bass-hum', 'rising-chirp', 'high-alert-tone', 'white-noise'] as const;
  const durationSec = 0.25;
  const len = Math.floor(sampleRate * durationSec);
  const out: AudioSample[] = [];

  for (const label of classes) {
    for (let n = 0; n < samplesPerClass; n++) {
      const pcm = new Float32Array(len);
      const detune = 1 + (rng() - 0.5) * 0.14;
      for (let i = 0; i < len; i++) {
        const t = i / sampleRate;
        const noise = (rng() - 0.5) * 0.08;
        if (label === 'low-bass-hum') {
          pcm[i] = 0.7 * Math.sin(2 * Math.PI * 160 * detune * t) + 0.25 * Math.sin(2 * Math.PI * 320 * detune * t) + noise;
        } else if (label === 'rising-chirp') {
          const f = 350 * detune + 1400 * t;
          pcm[i] = 0.7 * Math.sin(2 * Math.PI * f * t) + noise;
        } else if (label === 'high-alert-tone') {
          const env = Math.sin(2 * Math.PI * 8 * t) > 0 ? 0.8 : 0.15;
          pcm[i] = env * Math.sin(2 * Math.PI * 2200 * detune * t) + noise;
        } else {
          pcm[i] = (rng() * 2 - 1) * 0.65;
        }
      }
      out.push({ id: `syn_aud_${label}_${n}`, label, sampleRate, pcm, origin: 'benchmark' });
    }
  }
  return out;
}

function softmax(logits: Float32Array): Float32Array {
  let maxV = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxV) maxV = logits[i];
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxV);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < out.length; i++) out[i] /= Math.max(1e-12, sum);
  return out;
}

/**
 * Trains a real neural audio classifier over standardized log-Mel + MFCC + spectral features.
 */
export function trainAudioClassifier(
  samples: AudioSample[],
  modelName: string,
  config: Partial<AudioTrainConfig> = {}
): AudioModelCheckpoint {
  const cfg: AudioTrainConfig = {
    ...DEFAULT_AUDIO_TRAIN_CONFIG,
    ...config,
    preprocess: { ...DEFAULT_AUDIO_PREPROCESS, ...(config.preprocess ?? {}) },
  };
  const labels = Array.from(new Set(samples.map((s) => s.label.trim()).filter(Boolean))).sort();
  if (labels.length < 2) throw new Error('Audio classification requires at least 2 classes.');
  if (samples.length < 4) throw new Error('Provide at least 4 audio samples before training.');

  const labelToIdx = new Map(labels.map((l, i) => [l, i]));
  const rng = mulberry32(cfg.seed);
  const byClass = new Map<number, AudioSample[]>();
  for (const s of samples) {
    const ci = labelToIdx.get(s.label.trim());
    if (ci === undefined) continue;
    const arr = byClass.get(ci) ?? [];
    arr.push(s);
    byClass.set(ci, arr);
  }

  const trainRows: Array<{ x: Float32Array; y: number }> = [];
  const valRows: Array<{ x: Float32Array; y: number }> = [];
  for (const [ci, list] of byClass.entries()) {
    const shuffled = [...list];
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const valCount = shuffled.length >= 2 ? Math.max(1, Math.round(shuffled.length * cfg.valRatio)) : 0;
    for (const s of shuffled.slice(0, valCount)) {
      valRows.push({ x: computeLogMelAndMfcc(s.pcm, s.sampleRate, cfg.preprocess).featureVector, y: ci });
    }
    for (const s of shuffled.slice(valCount)) {
      trainRows.push({ x: computeLogMelAndMfcc(s.pcm, s.sampleRate, cfg.preprocess).featureVector, y: ci });
    }
  }

  const D = trainRows[0].x.length;
  const H = Math.max(8, Math.min(96, Math.round(cfg.hiddenDim)));
  const C = labels.length;

  const mean = new Float32Array(D);
  const std = new Float32Array(D);
  for (const r of trainRows) for (let d = 0; d < D; d++) mean[d] += r.x[d];
  for (let d = 0; d < D; d++) mean[d] /= trainRows.length;
  for (const r of trainRows) {
    for (let d = 0; d < D; d++) std[d] += (r.x[d] - mean[d]) ** 2;
  }
  for (let d = 0; d < D; d++) std[d] = Math.sqrt(std[d] / trainRows.length) || 1;

  const norm = (v: Float32Array) => {
    const o = new Float32Array(D);
    for (let d = 0; d < D; d++) o[d] = (v[d] - mean[d]) / std[d];
    return o;
  };
  const trainX = trainRows.map((r) => ({ x: norm(r.x), y: r.y }));
  const valX = valRows.map((r) => ({ x: norm(r.x), y: r.y }));

  const w1 = new Float32Array(D * H);
  const b1 = new Float32Array(H);
  const w2 = new Float32Array(H * C);
  const b2 = new Float32Array(C);
  for (let i = 0; i < w1.length; i++) w1[i] = (rng() * 2 - 1) * Math.sqrt(2 / D);
  for (let i = 0; i < w2.length; i++) w2[i] = (rng() * 2 - 1) * Math.sqrt(2 / H);

  const mw1 = new Float32Array(w1.length), vw1 = new Float32Array(w1.length);
  const mb1 = new Float32Array(b1.length), vb1 = new Float32Array(b1.length);
  const mw2 = new Float32Array(w2.length), vw2 = new Float32Array(w2.length);
  const mb2 = new Float32Array(b2.length), vb2 = new Float32Array(b2.length);

  const forward = (x: Float32Array) => {
    const h = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      let s = b1[j];
      for (let d = 0; d < D; d++) s += x[d] * w1[d * H + j];
      h[j] = s > 0 ? s : 0;
    }
    const logits = new Float32Array(C);
    for (let c = 0; c < C; c++) {
      let s = b2[c];
      for (let j = 0; j < H; j++) s += h[j] * w2[j * C + c];
      logits[c] = s;
    }
    return { h, probs: softmax(logits) };
  };

  const evalSplit = (rows: Array<{ x: Float32Array; y: number }>) => {
    let lossSum = 0, correct = 0;
    const mat = Array.from({ length: C }, () => Array(C).fill(0) as number[]);
    for (const r of rows) {
      const { probs } = forward(r.x);
      lossSum += -Math.log(Math.max(1e-12, probs[r.y]));
      let best = 0;
      for (let c = 1; c < C; c++) if (probs[c] > probs[best]) best = c;
      if (best === r.y) correct++;
      mat[r.y][best]++;
    }
    let f1Sum = 0;
    const confusion = labels.map((label, c) => {
      const tp = mat[c][c];
      const rs = mat[c].reduce((a, b) => a + b, 0);
      const cs = mat.reduce((a, row) => a + row[c], 0);
      const prec = cs > 0 ? tp / cs : 0;
      const rec = rs > 0 ? tp / rs : 0;
      const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
      f1Sum += f1;
      return { label, counts: mat[c], f1: Number((f1 * 100).toFixed(1)) };
    });
    return {
      loss: rows.length > 0 ? lossSum / rows.length : 0,
      accuracy: rows.length > 0 ? Number(((correct / rows.length) * 100).toFixed(1)) : 0,
      macroF1: C > 0 ? Number(((f1Sum / C) * 100).toFixed(1)) : 0,
      confusion,
    };
  };

  const gw1 = new Float32Array(w1.length);
  const gb1 = new Float32Array(b1.length);
  const gw2 = new Float32Array(w2.length);
  const gb2 = new Float32Array(b2.length);
  const lossHistory: AudioModelCheckpoint['lossHistory'] = [];

  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    gw1.fill(0); gb1.fill(0); gw2.fill(0); gb2.fill(0);
    let epochLoss = 0;
    for (const r of trainX) {
      const { h, probs } = forward(r.x);
      epochLoss += -Math.log(Math.max(1e-12, probs[r.y]));
      const dLogit = new Float32Array(C);
      for (let c = 0; c < C; c++) dLogit[c] = probs[c] - (c === r.y ? 1 : 0);
      for (let j = 0; j < H; j++) {
        let dh = 0;
        for (let c = 0; c < C; c++) {
          gw2[j * C + c] += h[j] * dLogit[c];
          dh += w2[j * C + c] * dLogit[c];
        }
        if (h[j] > 0) {
          gb1[j] += dh;
          for (let d = 0; d < D; d++) gw1[d * H + j] += r.x[d] * dh;
        }
      }
      for (let c = 0; c < C; c++) gb2[c] += dLogit[c];
    }
    const invN = 1 / trainX.length;
    const b1c = 1 - Math.pow(0.9, epoch);
    const b2c = 1 - Math.pow(0.999, epoch);
    const upd = (p: Float32Array, g: Float32Array, m: Float32Array, v: Float32Array) => {
      for (let i = 0; i < p.length; i++) {
        const gi = g[i] * invN;
        m[i] = 0.9 * m[i] + 0.1 * gi;
        v[i] = 0.999 * v[i] + 0.001 * gi * gi;
        p[i] -= cfg.learningRate * ((m[i] / b1c) / (Math.sqrt(v[i] / b2c) + 1e-8));
      }
    };
    upd(w1, gw1, mw1, vw1); upd(b1, gb1, mb1, vb1);
    upd(w2, gw2, mw2, vw2); upd(b2, gb2, mb2, vb2);

    const trL = epochLoss * invN;
    const vl = valX.length > 0 ? evalSplit(valX).loss : undefined;
    lossHistory.push({
      step: epoch,
      epoch,
      loss: Number(trL.toFixed(4)),
      perplexity: Number(Math.exp(Math.min(10, trL)).toFixed(2)),
      valLoss: vl !== undefined ? Number(vl.toFixed(4)) : undefined,
    });
  }

  const finalTrain = evalSplit(trainX);
  const finalVal = valX.length > 0 ? evalSplit(valX) : finalTrain;

  return {
    schema: 'modelfoundry-audio-ckpt-v1',
    id: `aud_model_${Date.now()}`,
    name: modelName.trim() || 'Audio Classifier v1',
    task: 'audio-classification',
    architecture: 'LogMelSpectralMLP',
    labels,
    featureDim: D,
    hiddenDim: H,
    preprocess: cfg.preprocess,
    featureMean: Array.from(mean),
    featureStd: Array.from(std),
    w1: Array.from(w1, (v) => Number(v.toFixed(6))),
    b1: Array.from(b1, (v) => Number(v.toFixed(6))),
    w2: Array.from(w2, (v) => Number(v.toFixed(6))),
    b2: Array.from(b2, (v) => Number(v.toFixed(6))),
    parameterCount: w1.length + b1.length + w2.length + b2.length,
    epochs: cfg.epochs,
    lossHistory,
    metrics: {
      trainSamples: trainX.length,
      valSamples: valX.length,
      trainLoss: Number(finalTrain.loss.toFixed(4)),
      valLoss: Number(finalVal.loss.toFixed(4)),
      trainAccuracy: finalTrain.accuracy,
      valAccuracy: finalVal.accuracy,
      macroF1: finalVal.macroF1,
      confusion: finalVal.confusion,
    },
    createdAt: new Date().toISOString(),
  };
}

export function predictAudio(
  ckpt: AudioModelCheckpoint,
  pcm: Float32Array,
  sampleRate: number
): Array<{ label: string; probability: number }> {
  const raw = computeLogMelAndMfcc(pcm, sampleRate, ckpt.preprocess).featureVector;
  const D = ckpt.featureDim;
  const H = ckpt.hiddenDim;
  const C = ckpt.labels.length;
  const x = new Float32Array(D);
  for (let d = 0; d < D; d++) {
    x[d] = ((raw[d] ?? 0) - ckpt.featureMean[d]) / (ckpt.featureStd[d] || 1);
  }
  const h = new Float32Array(H);
  for (let j = 0; j < H; j++) {
    let s = ckpt.b1[j];
    for (let d = 0; d < D; d++) s += x[d] * ckpt.w1[d * H + j];
    h[j] = s > 0 ? s : 0;
  }
  const logits = new Float32Array(C);
  for (let c = 0; c < C; c++) {
    let s = ckpt.b2[c];
    for (let j = 0; j < H; j++) s += h[j] * ckpt.w2[j * C + c];
    logits[c] = s;
  }
  const probs = softmax(logits);
  return ckpt.labels
    .map((label, i) => ({ label, probability: Number((probs[i] * 100).toFixed(2)) }))
    .sort((a, b) => b.probability - a.probability);
}

function editDistance<T>(a: T[], b: T[]): number {
  const dp = Array.from({ length: a.length + 1 }, () => new Array<number>(b.length + 1).fill(0));
  for (let i = 0; i <= a.length; i++) dp[i][0] = i;
  for (let j = 0; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return dp[a.length][b.length];
}

/**
 * Computes honest Speech-to-Text Word Error Rate (WER) & Character Error Rate (CER).
 */
export function computeAsrErrorRates(reference: string, hypothesis: string): { wer: number; cer: number } {
  const refWords = reference.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const hypWords = hypothesis.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const refChars = Array.from(reference.trim().toLowerCase());
  const hypChars = Array.from(hypothesis.trim().toLowerCase());

  const wer = refWords.length > 0 ? editDistance(refWords, hypWords) / refWords.length : hypWords.length > 0 ? 1 : 0;
  const cer = refChars.length > 0 ? editDistance(refChars, hypChars) / refChars.length : hypChars.length > 0 ? 1 : 0;
  return {
    wer: Number((wer * 100).toFixed(2)),
    cer: Number((cer * 100).toFixed(2)),
  };
}
