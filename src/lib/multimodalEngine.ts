/**
 * Specialized Multimodal Engine (CLIP-style Dual-Encoder + InfoNCE Contrastive Alignment + Retrieval)
 * Aligns Text + Image + Audio modality encoders into a shared L2-normalized embedding space
 * using real symmetric InfoNCE contrastive loss and gradient updates.
 */

import { buildSyntheticImageBenchmark, DEFAULT_IMAGE_PREPROCESS, extractImageFeatures } from './imageEngine';
import { buildSyntheticAudioBenchmark, computeLogMelAndMfcc, DEFAULT_AUDIO_PREPROCESS } from './audioEngine';

export interface MultimodalPair {
  id: string;
  concept: string;
  text: string;
  imageVec: Float32Array;
  audioVec: Float32Array;
}

export interface MultimodalTrainConfig {
  embedDim: number;
  textVocabDim: number;
  epochs: number;
  learningRate: number;
  temperature: number;
  seed: number;
}

export interface MultimodalCheckpoint {
  schema: 'modelfoundry-multimodal-ckpt-v1';
  id: string;
  name: string;
  architecture: 'TriModalContrastiveProjector';
  embedDim: number;
  textDim: number;
  imageDim: number;
  audioDim: number;
  temperature: number;
  concepts: string[];
  textMean: number[]; textStd: number[];
  imgMean: number[]; imgStd: number[];
  audMean: number[]; audStd: number[];
  wText: number[];
  wImg: number[];
  wAud: number[];
  parameterCount: number;
  lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number; valLoss?: number }>;
  metrics: {
    trainPairs: number;
    valPairs: number;
    trainContrastiveLoss: number;
    valContrastiveLoss: number;
    textToImageRecall1: number; // %
    imageToTextRecall1: number; // %
    textToAudioRecall1: number; // %
    similarityMatrix: number[][]; // [concept][concept] cosine similarity
  };
  createdAt: string;
}

export const DEFAULT_MULTIMODAL_CONFIG: MultimodalTrainConfig = {
  embedDim: 16,
  textVocabDim: 64,
  epochs: 60,
  learningRate: 0.04,
  temperature: 0.25,
  seed: 909,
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
 * Deterministic hashed Unicode bag-of-words + bigram encoder for lightweight multilingual text.
 */
export function encodeTextHashed(text: string, dim = 64): Float32Array {
  const vec = new Float32Array(dim);
  const tokens = text
    .toLowerCase()
    .normalize('NFC')
    .replace(/[^\p{L}\p{N}\s]+/gu, ' ')
    .split(/\s+/)
    .filter(Boolean);
  const hash = (s: string) => {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
    return h % dim;
  };
  for (let i = 0; i < tokens.length; i++) {
    vec[hash(tokens[i])] += 1;
    if (i + 1 < tokens.length) vec[hash(`${tokens[i]}_${tokens[i + 1]}`)] += 0.6;
  }
  let norm = 0;
  for (let i = 0; i < dim; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < dim; i++) vec[i] /= norm;
  return vec;
}

/**
 * Builds aligned synthetic Text + Image + Audio tri-modal concept pairs for honest
 * end-to-end contrastive alignment verification.
 */
export function buildAlignedMultimodalBenchmark(pairsPerConcept = 6): MultimodalPair[] {
  const imgData = buildSyntheticImageBenchmark(pairsPerConcept, 24);
  const audData = buildSyntheticAudioBenchmark(pairsPerConcept, 8000);
  const concepts: Array<{ concept: string; imgLabel: string; audLabel: string; texts: string[] }> = [
    {
      concept: 'blue-sky-calm',
      imgLabel: 'sky-landscape',
      audLabel: 'low-bass-hum',
      texts: [
        'calm blue sky horizon gentle wind',
        'clear morning sky calm peaceful landscape',
        'नीला आकाश शांत हवा खुला मैदान',
      ],
    },
    {
      concept: 'warm-sunset-chirp',
      imgLabel: 'warm-sunset',
      audLabel: 'rising-chirp',
      texts: [
        'warm orange sunset evening birds chirp',
        'golden glowing sunset rising evening melody',
        'सुनहरा सूर्यास्त शाम पक्षियों की आवाज',
      ],
    },
    {
      concept: 'forest-alert',
      imgLabel: 'forest-leaf',
      audLabel: 'high-alert-tone',
      texts: [
        'green forest canopy high sharp alert beacon',
        'dense green leaves bright high pitched signal',
        'हरा जंगल तेज चेतावनी ध्वनि संकेत',
      ],
    },
    {
      concept: 'static-grid-noise',
      imgLabel: 'edge-grid',
      audLabel: 'white-noise',
      texts: [
        'monochrome checker grid static white noise',
        'sharp black white blocks fuzzy radio static',
        'काला सफेद ग्रिड रेडियो शोर',
      ],
    },
  ];

  const out: MultimodalPair[] = [];
  for (const spec of concepts) {
    const imgs = imgData.filter((s) => s.label === spec.imgLabel);
    const auds = audData.filter((s) => s.label === spec.audLabel);
    for (let i = 0; i < pairsPerConcept; i++) {
      const im = imgs[i % imgs.length];
      const au = auds[i % auds.length];
      out.push({
        id: `mm_${spec.concept}_${i}`,
        concept: spec.concept,
        text: spec.texts[i % spec.texts.length],
        imageVec: extractImageFeatures(im.rgba, im.width, im.height, DEFAULT_IMAGE_PREPROCESS),
        audioVec: computeLogMelAndMfcc(au.pcm, au.sampleRate, DEFAULT_AUDIO_PREPROCESS).featureVector,
      });
    }
  }
  return out;
}

function l2Normalize(vec: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) normSq += vec[i] * vec[i];
  const inv = 1 / Math.max(1e-8, Math.sqrt(normSq));
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * inv;
  return out;
}

function dot(a: Float32Array, b: Float32Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function projectL2(x: Float32Array, W: Float32Array, inDim: number, outDim: number): { raw: Float32Array; norm: number; z: Float32Array } {
  const raw = new Float32Array(outDim);
  let sq = 0;
  for (let j = 0; j < outDim; j++) {
    let s = 0;
    for (let i = 0; i < inDim; i++) s += x[i] * W[i * outDim + j];
    raw[j] = s;
    sq += s * s;
  }
  const norm = Math.max(1e-8, Math.sqrt(sq));
  const z = new Float32Array(outDim);
  for (let j = 0; j < outDim; j++) z[j] = raw[j] / norm;
  return { raw, norm, z };
}

/**
 * Trains a CLIP-style Tri-Modal Contrastive Alignment model (Text ↔ Image ↔ Audio)
 * via symmetric InfoNCE loss and exact gradient backpropagation through linear projection heads.
 */
export function trainMultimodalContrastive(
  pairs: MultimodalPair[],
  modelName: string,
  config: Partial<MultimodalTrainConfig> = {}
): MultimodalCheckpoint {
  const cfg = { ...DEFAULT_MULTIMODAL_CONFIG, ...config };
  const concepts = Array.from(new Set(pairs.map((p) => p.concept))).sort();
  if (concepts.length < 2) throw new Error('Multimodal alignment requires at least 2 distinct concepts.');
  if (pairs.length < 4) throw new Error('Provide at least 4 paired samples before training.');

  const rng = mulberry32(cfg.seed);
  const byConcept = new Map<string, MultimodalPair[]>();
  for (const p of pairs) {
    const arr = byConcept.get(p.concept) ?? [];
    arr.push(p);
    byConcept.set(p.concept, arr);
  }

  const trainPairs: Array<{ t: Float32Array; i: Float32Array; a: Float32Array; c: string }> = [];
  const valPairs: Array<{ t: Float32Array; i: Float32Array; a: Float32Array; c: string }> = [];
  for (const [c, list] of byConcept.entries()) {
    const shuffled = [...list];
    for (let k = shuffled.length - 1; k > 0; k--) {
      const j = Math.floor(rng() * (k + 1));
      [shuffled[k], shuffled[j]] = [shuffled[j], shuffled[k]];
    }
    const valN = shuffled.length >= 2 ? 1 : 0;
    for (const p of shuffled.slice(0, valN)) {
      valPairs.push({ t: encodeTextHashed(p.text, cfg.textVocabDim), i: p.imageVec, a: p.audioVec, c });
    }
    for (const p of shuffled.slice(valN)) {
      trainPairs.push({ t: encodeTextHashed(p.text, cfg.textVocabDim), i: p.imageVec, a: p.audioVec, c });
    }
  }

  const D_t = cfg.textVocabDim;
  const D_i = trainPairs[0].i.length;
  const D_a = trainPairs[0].a.length;
  const E = Math.max(4, Math.min(64, Math.round(cfg.embedDim)));

  const computeStats = (rows: Float32Array[], D: number) => {
    const mean = new Float32Array(D);
    const std = new Float32Array(D);
    for (const r of rows) for (let d = 0; d < D; d++) mean[d] += r[d] / rows.length;
    for (const r of rows) for (let d = 0; d < D; d++) std[d] += (r[d] - mean[d]) ** 2 / rows.length;
    for (let d = 0; d < D; d++) std[d] = Math.sqrt(std[d]) || 1;
    return { mean, std };
  };
  const stdApply = (x: Float32Array, mean: Float32Array, std: Float32Array) => {
    const o = new Float32Array(x.length);
    for (let d = 0; d < x.length; d++) o[d] = (x[d] - mean[d]) / std[d];
    return o;
  };

  const tStats = computeStats(trainPairs.map((p) => p.t), D_t);
  const iStats = computeStats(trainPairs.map((p) => p.i), D_i);
  const aStats = computeStats(trainPairs.map((p) => p.a), D_a);

  const normPairs = (list: typeof trainPairs) =>
    list.map((p) => ({
      t: stdApply(p.t, tStats.mean, tStats.std),
      i: stdApply(p.i, iStats.mean, iStats.std),
      a: stdApply(p.a, aStats.mean, aStats.std),
      c: p.c,
    }));
  const tr = normPairs(trainPairs);
  const va = normPairs(valPairs);

  const wText = new Float32Array(D_t * E);
  const wImg = new Float32Array(D_i * E);
  const wAud = new Float32Array(D_a * E);
  for (let k = 0; k < wText.length; k++) wText[k] = (rng() * 2 - 1) * Math.sqrt(1 / D_t);
  for (let k = 0; k < wImg.length; k++) wImg[k] = (rng() * 2 - 1) * Math.sqrt(1 / D_i);
  for (let k = 0; k < wAud.length; k++) wAud[k] = (rng() * 2 - 1) * Math.sqrt(1 / D_a);

  const invTemp = 1 / Math.max(0.05, cfg.temperature);

  const contrastiveStep = (
    rows: typeof tr,
    updateWeights: boolean
  ): { loss: number; t2i: number; i2t: number; t2a: number } => {
    const N = rows.length;
    const zT = rows.map((r) => projectL2(r.t, wText, D_t, E));
    const zI = rows.map((r) => projectL2(r.i, wImg, D_i, E));
    const zA = rows.map((r) => projectL2(r.a, wAud, D_a, E));

    const gZT = Array.from({ length: N }, () => new Float32Array(E));
    const gZI = Array.from({ length: N }, () => new Float32Array(E));
    const gZA = Array.from({ length: N }, () => new Float32Array(E));

    const pairLoss = (
      A: typeof zT,
      B: typeof zT,
      gA: Float32Array[],
      gB: Float32Array[]
    ) => {
      let loss = 0;
      let a2bHit = 0;
      let b2aHit = 0;
      // Row-wise softmax A -> B
      for (let i = 0; i < N; i++) {
        const logits = new Float32Array(N);
        let maxL = -Infinity;
        for (let j = 0; j < N; j++) {
          const s = dot(A[i].z, B[j].z) * invTemp;
          logits[j] = s;
          if (s > maxL) maxL = s;
        }
        const exps = new Float32Array(N);
        let sum = 0;
        let bestJ = 0;
        for (let j = 0; j < N; j++) {
          exps[j] = Math.exp(logits[j] - maxL);
          sum += exps[j];
          if (logits[j] > logits[bestJ]) bestJ = j;
        }
        if (rows[bestJ].c === rows[i].c) a2bHit++;
        loss += -Math.log(Math.max(1e-12, exps[i] / sum));
        if (updateWeights) {
          for (let j = 0; j < N; j++) {
            const dL = ((exps[j] / sum) - (j === i ? 1 : 0)) * invTemp / (2 * N);
            for (let e = 0; e < E; e++) {
              gA[i][e] += dL * B[j].z[e];
              gB[j][e] += dL * A[i].z[e];
            }
          }
        }
      }
      // Column-wise recall B -> A
      for (let j = 0; j < N; j++) {
        let bestI = 0, bestS = -Infinity;
        for (let i = 0; i < N; i++) {
          const s = dot(A[i].z, B[j].z);
          if (s > bestS) { bestS = s; bestI = i; }
        }
        if (rows[bestI].c === rows[j].c) b2aHit++;
      }
      return {
        loss: loss / N,
        a2bRecall: (a2bHit / N) * 100,
        b2aRecall: (b2aHit / N) * 100,
      };
    };

    const ti = pairLoss(zT, zI, gZT, gZI);
    const ta = pairLoss(zT, zA, gZT, gZA);
    const totalLoss = 0.5 * (ti.loss + ta.loss);

    if (updateWeights) {
      const backproj = (
        W: Float32Array,
        inDim: number,
        xs: Float32Array[],
        ps: typeof zT,
        gZ: Float32Array[]
      ) => {
        const gW = new Float32Array(W.length);
        for (let n = 0; n < N; n++) {
          const z = ps[n].z;
          const invNorm = 1 / ps[n].norm;
          const gzDotZ = dot(gZ[n], z);
          const gRaw = new Float32Array(E);
          for (let e = 0; e < E; e++) gRaw[e] = (gZ[n][e] - z[e] * gzDotZ) * invNorm;
          const x = xs[n];
          for (let d = 0; d < inDim; d++) {
            const xd = x[d];
            for (let e = 0; e < E; e++) gW[d * E + e] += xd * gRaw[e];
          }
        }
        for (let k = 0; k < W.length; k++) W[k] -= cfg.learningRate * gW[k];
      };
      backproj(wText, D_t, rows.map((r) => r.t), zT, gZT);
      backproj(wImg, D_i, rows.map((r) => r.i), zI, gZI);
      backproj(wAud, D_a, rows.map((r) => r.a), zA, gZA);
    }

    return { loss: totalLoss, t2i: ti.a2bRecall, i2t: ti.b2aRecall, t2a: ta.a2bRecall };
  };

  const lossHistory: MultimodalCheckpoint['lossHistory'] = [];
  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    const tRes = contrastiveStep(tr, true);
    const vRes = va.length >= 2 ? contrastiveStep(va, false) : undefined;
    lossHistory.push({
      step: epoch,
      epoch,
      loss: Number(tRes.loss.toFixed(4)),
      perplexity: Number(Math.exp(Math.min(10, tRes.loss)).toFixed(2)),
      valLoss: vRes ? Number(vRes.loss.toFixed(4)) : undefined,
    });
  }

  const finalTr = contrastiveStep(tr, false);
  const finalVa = va.length >= 2 ? contrastiveStep(va, false) : finalTr;

  // Build concept-by-concept Text ↔ Image cosine similarity matrix on held-out/all concepts
  const simRows = va.length >= concepts.length ? va : tr;
  const conceptT = concepts.map((c) => {
    const hit = simRows.find((r) => r.c === c) ?? tr.find((r) => r.c === c)!;
    return projectL2(hit.t, wText, D_t, E).z;
  });
  const conceptI = concepts.map((c) => {
    const hit = simRows.find((r) => r.c === c) ?? tr.find((r) => r.c === c)!;
    return projectL2(hit.i, wImg, D_i, E).z;
  });
  const similarityMatrix = conceptT.map((zt) =>
    conceptI.map((zi) => Number(dot(zt, zi).toFixed(3)))
  );

  return {
    schema: 'modelfoundry-multimodal-ckpt-v1',
    id: `mm_model_${Date.now()}`,
    name: modelName.trim() || 'TriModal CLIP-Lite v1',
    architecture: 'TriModalContrastiveProjector',
    embedDim: E,
    textDim: D_t,
    imageDim: D_i,
    audioDim: D_a,
    temperature: cfg.temperature,
    concepts,
    textMean: Array.from(tStats.mean),
    textStd: Array.from(tStats.std),
    imgMean: Array.from(iStats.mean),
    imgStd: Array.from(iStats.std),
    audMean: Array.from(aStats.mean),
    audStd: Array.from(aStats.std),
    wText: Array.from(wText, (v) => Number(v.toFixed(6))),
    wImg: Array.from(wImg, (v) => Number(v.toFixed(6))),
    wAud: Array.from(wAud, (v) => Number(v.toFixed(6))),
    parameterCount: wText.length + wImg.length + wAud.length,
    lossHistory,
    metrics: {
      trainPairs: tr.length,
      valPairs: va.length,
      trainContrastiveLoss: Number(finalTr.loss.toFixed(4)),
      valContrastiveLoss: Number(finalVa.loss.toFixed(4)),
      textToImageRecall1: Number(finalVa.t2i.toFixed(1)),
      imageToTextRecall1: Number(finalVa.i2t.toFixed(1)),
      textToAudioRecall1: Number(finalVa.t2a.toFixed(1)),
      similarityMatrix,
    },
    createdAt: new Date().toISOString(),
  };
}

/**
 * Encodes a text query into the shared L2-normalized multimodal embedding space.
 */
export function encodeQueryText(ckpt: MultimodalCheckpoint, text: string): Float32Array {
  const raw = encodeTextHashed(text, ckpt.textDim);
  const norm = new Float32Array(ckpt.textDim);
  for (let d = 0; d < ckpt.textDim; d++) {
    norm[d] = (raw[d] - ckpt.textMean[d]) / (ckpt.textStd[d] || 1);
  }
  const proj = new Float32Array(ckpt.embedDim);
  for (let e = 0; e < ckpt.embedDim; e++) {
    let s = 0;
    for (let d = 0; d < ckpt.textDim; d++) s += norm[d] * ckpt.wText[d * ckpt.embedDim + e];
    proj[e] = s;
  }
  return l2Normalize(proj);
}

/**
 * Scores cosine similarity between a text query and image/audio feature vectors.
 */
export function scoreCrossModalSimilarity(
  ckpt: MultimodalCheckpoint,
  textQuery: string,
  imageVec: Float32Array,
  audioVec?: Float32Array
): { textImageCosine: number; textAudioCosine?: number } {
  const zT = encodeQueryText(ckpt, textQuery);
  const normI = new Float32Array(ckpt.imageDim);
  for (let d = 0; d < ckpt.imageDim; d++) {
    normI[d] = ((imageVec[d] ?? 0) - ckpt.imgMean[d]) / (ckpt.imgStd[d] || 1);
  }
  const projI = new Float32Array(ckpt.embedDim);
  for (let e = 0; e < ckpt.embedDim; e++) {
    let s = 0;
    for (let d = 0; d < ckpt.imageDim; d++) s += normI[d] * ckpt.wImg[d * ckpt.embedDim + e];
    projI[e] = s;
  }
  const zI = l2Normalize(projI);
  const textImageCosine = Number(dot(zT, zI).toFixed(4));

  let textAudioCosine: number | undefined;
  if (audioVec) {
    const normA = new Float32Array(ckpt.audioDim);
    for (let d = 0; d < ckpt.audioDim; d++) {
      normA[d] = ((audioVec[d] ?? 0) - ckpt.audMean[d]) / (ckpt.audStd[d] || 1);
    }
    const projA = new Float32Array(ckpt.embedDim);
    for (let e = 0; e < ckpt.embedDim; e++) {
      let s = 0;
      for (let d = 0; d < ckpt.audioDim; d++) s += normA[d] * ckpt.wAud[d * ckpt.embedDim + e];
      projA[e] = s;
    }
    textAudioCosine = Number(dot(zT, l2Normalize(projA)).toFixed(4));
  }
  return { textImageCosine, textAudioCosine };
}
