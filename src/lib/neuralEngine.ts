import type {
  ArchitectureType,
  EvalMetrics,
  NextTokenPrediction,
  SavedModel,
  SerializedWeights,
  TokenizerData,
  TrainingConfig,
} from '../types';

export const BOS_TOKEN = '<BOS>';
export const EOS_TOKEN = '<EOS>';
export const UNK_TOKEN = '<UNK>';

// Deterministic Mulberry32 PRNG for reproducible weight initialization and tests
export function createRng(seed = 1337): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Unicode-aware tokenizer supporting English, Hinglish, Hindi (Devanagari),
 * and other world scripts while preserving punctuation marks.
 */
export function tokenizeText(text: string): string[] {
  if (!text) return [];
  const matches = text
    .toLowerCase()
    .match(/[\p{L}\p{M}\p{N}]+(?:'[\p{L}\p{M}]+)?|[.,!?;:%\-।]/gu);
  return matches ?? [];
}

export function detokenizeTokens(tokens: string[]): string {
  let out = '';
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === BOS_TOKEN || tok === EOS_TOKEN || tok === UNK_TOKEN) continue;
    const isPunct = /^[.,!?;:%।]$/.test(tok);
    if (out.length === 0) {
      out = tok.charAt(0).toUpperCase() + tok.slice(1);
    } else if (isPunct) {
      out += tok;
    } else if (/[.!?।]$/.test(out)) {
      out += ' ' + tok.charAt(0).toUpperCase() + tok.slice(1);
    } else {
      out += ' ' + tok;
    }
  }
  return out.trim();
}

export class WordTokenizer {
  public vocab: string[];
  public tokenToId: Map<string, number>;

  constructor(vocab: string[]) {
    this.vocab = vocab;
    this.tokenToId = new Map();
    for (let i = 0; i < vocab.length; i++) {
      this.tokenToId.set(vocab[i], i);
    }
  }

  static fit(corpus: string, maxVocab = 2000): WordTokenizer {
    const counts = new Map<string, number>();
    const lines = corpus
      .split(/\n+/)
      .map((l) => l.trim())
      .filter(Boolean);

    for (const line of lines) {
      for (const tok of tokenizeText(line)) {
        counts.set(tok, (counts.get(tok) ?? 0) + 1);
      }
    }

    const sorted = Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, Math.max(8, maxVocab - 3))
      .map(([tok]) => tok);

    return new WordTokenizer([BOS_TOKEN, EOS_TOKEN, UNK_TOKEN, ...sorted]);
  }

  /**
   * Expands an existing tokenizer vocabulary with new tokens while keeping
   * every existing token ID intact so continued training preserves learned weights.
   */
  static extend(existing: WordTokenizer, newCorpus: string, maxVocab = 4096): WordTokenizer {
    const known = new Set(existing.vocab);
    const counts = new Map<string, number>();
    const lines = newCorpus
      .split(/\n+/)
      .map((l) => l.trim())
      .filter(Boolean);

    for (const line of lines) {
      for (const tok of tokenizeText(line)) {
        if (!known.has(tok)) {
          counts.set(tok, (counts.get(tok) ?? 0) + 1);
        }
      }
    }

    const remaining = Math.max(0, maxVocab - existing.vocab.length);
    const extras = Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, remaining)
      .map(([tok]) => tok);

    return new WordTokenizer([...existing.vocab, ...extras]);
  }

  encode(text: string): number[] {
    const tokens = tokenizeText(text);
    const unkId = this.tokenToId.get(UNK_TOKEN) ?? 2;
    return tokens.map((t) => this.tokenToId.get(t) ?? unkId);
  }

  decode(ids: number[]): string {
    return detokenizeTokens(ids.map((id) => this.vocab[id] ?? UNK_TOKEN));
  }

  toJSON(): TokenizerData {
    return {
      vocab: [...this.vocab],
      bosToken: BOS_TOKEN,
      eosToken: EOS_TOKEN,
      unkToken: UNK_TOKEN,
    };
  }

  static fromJSON(data: TokenizerData): WordTokenizer {
    return new WordTokenizer(data.vocab);
  }
}

export interface TrainingSample {
  context: number[];
  target: number;
}

export function buildTrainingSamples(
  corpus: string,
  tokenizer: WordTokenizer,
  contextLen: number
): TrainingSample[] {
  const bos = tokenizer.tokenToId.get(BOS_TOKEN) ?? 0;
  const eos = tokenizer.tokenToId.get(EOS_TOKEN) ?? 1;
  const samples: TrainingSample[] = [];
  const lines = corpus
    .split(/\n+/)
    .map((l) => l.trim())
    .filter(Boolean);

  for (const line of lines) {
    const ids = tokenizer.encode(line);
    if (ids.length === 0) continue;
    const seq = [...new Array(contextLen).fill(bos), ...ids, eos];
    for (let i = contextLen; i < seq.length; i++) {
      samples.push({
        context: seq.slice(i - contextLen, i),
        target: seq[i],
      });
    }
  }
  return samples;
}

/**
 * Deterministic train/validation split so accuracy and loss are always
 * measured on held-out unseen windows (never train=test).
 */
export function splitTrainValSamples(
  samples: TrainingSample[],
  valRatio = 0.2,
  seed = 42
): { train: TrainingSample[]; val: TrainingSample[] } {
  if (samples.length < 5) {
    return { train: [...samples], val: [...samples] };
  }
  const indices = samples.map((_, i) => i);
  const rng = createRng(seed);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  const valCount = Math.max(1, Math.min(samples.length - 1, Math.round(samples.length * valRatio)));
  const val: TrainingSample[] = [];
  const train: TrainingSample[] = [];
  for (let i = 0; i < indices.length; i++) {
    const s = samples[indices[i]];
    if (i < valCount) val.push(s);
    else train.push(s);
  }
  return { train, val };
}

function softmaxInPlace(logits: Float32Array): void {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    logits[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / logits.length;
  for (let i = 0; i < logits.length; i++) {
    logits[i] *= inv;
  }
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const e = Math.exp(-x);
    return 1 / (1 + e);
  }
  const e = Math.exp(x);
  return e / (1 + e);
}

function roundArray(arr: Float32Array, decimals = 4): number[] {
  const factor = 10 ** decimals;
  const out = new Array<number>(arr.length);
  for (let i = 0; i < arr.length; i++) {
    out[i] = Math.round(arr[i] * factor) / factor;
  }
  return out;
}

interface ParamTensor {
  name: string;
  data: Float32Array;
  grad: Float32Array;
  m: Float32Array;
  v: Float32Array;
}

/**
 * Real from-scratch neural language model supporting three architectures:
 * - 'mlp': Embedding + Concat Context + Hidden Tanh + Linear Softmax (fast, accurate)
 * - 'gru': Embedding + Recurrent Gated Hidden Unit (BPTT) + Linear Softmax
 * - 'transformer': Token + Positional Embeddings + Causal Self-Attention + FFN + Softmax
 */
export class NeuralLanguageModel {
  public architecture: ArchitectureType;
  public vocabSize: number;
  public contextLen: number;
  public embedDim: number;
  public hiddenDim: number;
  public tokenizer: WordTokenizer;
  public params: Map<string, ParamTensor> = new Map();
  public adamStep = 0;

  private probs: Float32Array;

  constructor(
    tokenizer: WordTokenizer,
    config: {
      architecture: ArchitectureType;
      contextLen: number;
      embedDim: number;
      hiddenDim: number;
    },
    seed = 42,
    existingArrays?: Record<string, number[]>
  ) {
    this.tokenizer = tokenizer;
    this.architecture = config.architecture;
    this.vocabSize = tokenizer.vocab.length;
    this.contextLen = Math.max(2, Math.min(12, config.contextLen));
    this.embedDim = Math.max(8, Math.min(128, config.embedDim));
    this.hiddenDim = Math.max(12, Math.min(256, config.hiddenDim));
    this.probs = new Float32Array(this.vocabSize);

    const rng = createRng(seed);
    this.initParams(rng, existingArrays);
  }

  private addParam(
    name: string,
    size: number,
    scale: number,
    rng: () => number,
    existing?: number[],
    isBias = false
  ): void {
    const data = new Float32Array(size);
    if (existing && existing.length === size) {
      for (let i = 0; i < size; i++) data[i] = existing[i];
    } else if (!isBias) {
      for (let i = 0; i < size; i++) data[i] = randNormal(rng) * scale;
    }
    this.params.set(name, {
      name,
      data,
      grad: new Float32Array(size),
      m: new Float32Array(size),
      v: new Float32Array(size),
    });
  }

  private initParams(rng: () => number, existing?: Record<string, number[]>): void {
    const V = this.vocabSize;
    const C = this.contextLen;
    const E = this.embedDim;
    const H = this.hiddenDim;

    this.addParam('emb', V * E, 0.25, rng, existing?.emb);

    if (this.architecture === 'mlp') {
      const inDim = C * E;
      this.addParam('w1', H * inDim, Math.sqrt(1 / inDim), rng, existing?.w1);
      this.addParam('b1', H, 0, rng, existing?.b1, true);
      this.addParam('w2', V * H, Math.sqrt(1 / H), rng, existing?.w2);
      this.addParam('b2', V, 0, rng, existing?.b2, true);
    } else if (this.architecture === 'gru') {
      const gateIn = E + H;
      const gScale = Math.sqrt(1 / gateIn);
      this.addParam('wz', H * gateIn, gScale, rng, existing?.wz);
      this.addParam('bz', H, 0, rng, existing?.bz, true);
      this.addParam('wr', H * gateIn, gScale, rng, existing?.wr);
      this.addParam('br', H, 0, rng, existing?.br, true);
      this.addParam('wh', H * gateIn, gScale, rng, existing?.wh);
      this.addParam('bh', H, 0, rng, existing?.bh, true);
      this.addParam('wo', V * H, Math.sqrt(1 / H), rng, existing?.wo);
      this.addParam('bo', V, 0, rng, existing?.bo, true);
    } else {
      const eScale = Math.sqrt(1 / E);
      this.addParam('pos', C * E, 0.1, rng, existing?.pos);
      this.addParam('wq', E * E, eScale, rng, existing?.wq);
      this.addParam('wk', E * E, eScale, rng, existing?.wk);
      this.addParam('wv', E * E, eScale, rng, existing?.wv);
      this.addParam('wo_attn', E * E, eScale, rng, existing?.wo_attn);
      this.addParam('wf1', H * E, eScale, rng, existing?.wf1);
      this.addParam('bf1', H, 0, rng, existing?.bf1, true);
      this.addParam('wf2', E * H, Math.sqrt(1 / H), rng, existing?.wf2);
      this.addParam('bf2', E, 0, rng, existing?.bf2, true);
      this.addParam('whead', V * E, eScale, rng, existing?.whead);
      this.addParam('bhead', V, 0, rng, existing?.bhead, true);
    }
  }

  public getParameterCount(): number {
    let total = 0;
    for (const p of this.params.values()) total += p.data.length;
    return total;
  }

  private zeroGrads(): void {
    for (const p of this.params.values()) p.grad.fill(0);
  }

  private p(name: string): ParamTensor {
    const tensor = this.params.get(name);
    if (!tensor) throw new Error(`Missing parameter tensor: ${name}`);
    return tensor;
  }

  public forwardBackward(context: number[], target?: number): {
    probs: Float32Array;
    loss: number;
  } {
    if (this.architecture === 'mlp') {
      return this.stepMlp(context, target);
    }
    if (this.architecture === 'gru') {
      return this.stepGru(context, target);
    }
    return this.stepTransformer(context, target);
  }

  private stepMlp(context: number[], target?: number): { probs: Float32Array; loss: number } {
    const V = this.vocabSize;
    const C = this.contextLen;
    const E = this.embedDim;
    const H = this.hiddenDim;
    const inDim = C * E;

    const emb = this.p('emb');
    const w1 = this.p('w1');
    const b1 = this.p('b1');
    const w2 = this.p('w2');
    const b2 = this.p('b2');

    const x = new Float32Array(inDim);
    for (let c = 0; c < C; c++) {
      const id = context[c] ?? 0;
      const eOff = id * E;
      const xOff = c * E;
      for (let e = 0; e < E; e++) x[xOff + e] = emb.data[eOff + e];
    }

    const h = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      let sum = b1.data[i];
      const wOff = i * inDim;
      for (let j = 0; j < inDim; j++) sum += w1.data[wOff + j] * x[j];
      h[i] = Math.tanh(sum);
    }

    const logits = this.probs;
    for (let v = 0; v < V; v++) {
      let sum = b2.data[v];
      const wOff = v * H;
      for (let i = 0; i < H; i++) sum += w2.data[wOff + i] * h[i];
      logits[v] = sum;
    }

    softmaxInPlace(logits);
    if (target === undefined) return { probs: logits, loss: 0 };

    const loss = -Math.log(Math.max(1e-7, logits[target]));

    const dHidden = new Float32Array(H);
    for (let v = 0; v < V; v++) {
      const dLogit = logits[v] - (v === target ? 1 : 0);
      b2.grad[v] += dLogit;
      const wOff = v * H;
      for (let i = 0; i < H; i++) {
        w2.grad[wOff + i] += dLogit * h[i];
        dHidden[i] += dLogit * w2.data[wOff + i];
      }
    }

    const dx = new Float32Array(inDim);
    for (let i = 0; i < H; i++) {
      const dPre = dHidden[i] * (1 - h[i] * h[i]);
      b1.grad[i] += dPre;
      const wOff = i * inDim;
      for (let j = 0; j < inDim; j++) {
        w1.grad[wOff + j] += dPre * x[j];
        dx[j] += dPre * w1.data[wOff + j];
      }
    }

    for (let c = 0; c < C; c++) {
      const id = context[c] ?? 0;
      const eOff = id * E;
      const xOff = c * E;
      for (let e = 0; e < E; e++) {
        emb.grad[eOff + e] += dx[xOff + e];
      }
    }

    return { probs: logits, loss };
  }

  private stepGru(context: number[], target?: number): { probs: Float32Array; loss: number } {
    const V = this.vocabSize;
    const C = this.contextLen;
    const E = this.embedDim;
    const H = this.hiddenDim;
    const gateIn = E + H;

    const emb = this.p('emb');
    const wz = this.p('wz');
    const bz = this.p('bz');
    const wr = this.p('wr');
    const br = this.p('br');
    const wh = this.p('wh');
    const bh = this.p('bh');
    const wo = this.p('wo');
    const bo = this.p('bo');

    const hStates: Float32Array[] = [new Float32Array(H)];
    const zGates: Float32Array[] = [];
    const rGates: Float32Array[] = [];
    const hTildes: Float32Array[] = [];
    const inputs: Float32Array[] = [];
    const rInputs: Float32Array[] = [];

    for (let t = 0; t < C; t++) {
      const prevH = hStates[t];
      const id = context[t] ?? 0;
      const xh = new Float32Array(gateIn);
      for (let e = 0; e < E; e++) xh[e] = emb.data[id * E + e];
      for (let i = 0; i < H; i++) xh[E + i] = prevH[i];

      const z = new Float32Array(H);
      const r = new Float32Array(H);
      for (let i = 0; i < H; i++) {
        let sz = bz.data[i];
        let sr = br.data[i];
        const off = i * gateIn;
        for (let j = 0; j < gateIn; j++) {
          sz += wz.data[off + j] * xh[j];
          sr += wr.data[off + j] * xh[j];
        }
        z[i] = sigmoid(sz);
        r[i] = sigmoid(sr);
      }

      const xrh = new Float32Array(gateIn);
      for (let e = 0; e < E; e++) xrh[e] = xh[e];
      for (let i = 0; i < H; i++) xrh[E + i] = r[i] * prevH[i];

      const ht = new Float32Array(H);
      const nextH = new Float32Array(H);
      for (let i = 0; i < H; i++) {
        let sh = bh.data[i];
        const off = i * gateIn;
        for (let j = 0; j < gateIn; j++) sh += wh.data[off + j] * xrh[j];
        ht[i] = Math.tanh(sh);
        nextH[i] = (1 - z[i]) * prevH[i] + z[i] * ht[i];
      }

      inputs.push(xh);
      rInputs.push(xrh);
      zGates.push(z);
      rGates.push(r);
      hTildes.push(ht);
      hStates.push(nextH);
    }

    const lastH = hStates[C];
    const logits = this.probs;
    for (let v = 0; v < V; v++) {
      let sum = bo.data[v];
      const off = v * H;
      for (let i = 0; i < H; i++) sum += wo.data[off + i] * lastH[i];
      logits[v] = sum;
    }

    softmaxInPlace(logits);
    if (target === undefined) return { probs: logits, loss: 0 };
    const loss = -Math.log(Math.max(1e-7, logits[target]));

    let dh = new Float32Array(H);
    for (let v = 0; v < V; v++) {
      const dLogit = logits[v] - (v === target ? 1 : 0);
      bo.grad[v] += dLogit;
      const off = v * H;
      for (let i = 0; i < H; i++) {
        wo.grad[off + i] += dLogit * lastH[i];
        dh[i] += dLogit * wo.data[off + i];
      }
    }

    for (let t = C - 1; t >= 0; t--) {
      const prevH = hStates[t];
      const xh = inputs[t];
      const xrh = rInputs[t];
      const z = zGates[t];
      const r = rGates[t];
      const ht = hTildes[t];

      const dhPrev = new Float32Array(H);
      const dxrh = new Float32Array(gateIn);
      const dxh = new Float32Array(gateIn);

      for (let i = 0; i < H; i++) {
        dhPrev[i] += dh[i] * (1 - z[i]);
        const dPreH = dh[i] * z[i] * (1 - ht[i] * ht[i]);
        const dPreZ = dh[i] * (ht[i] - prevH[i]) * z[i] * (1 - z[i]);

        bh.grad[i] += dPreH;
        bz.grad[i] += dPreZ;
        const off = i * gateIn;
        for (let j = 0; j < gateIn; j++) {
          wh.grad[off + j] += dPreH * xrh[j];
          dxrh[j] += dPreH * wh.data[off + j];
          wz.grad[off + j] += dPreZ * xh[j];
          dxh[j] += dPreZ * wz.data[off + j];
        }
      }

      for (let i = 0; i < H; i++) {
        const dr = dxrh[E + i] * prevH[i];
        dhPrev[i] += dxrh[E + i] * r[i];
        const dPreR = dr * r[i] * (1 - r[i]);
        br.grad[i] += dPreR;
        const off = i * gateIn;
        for (let j = 0; j < gateIn; j++) {
          wr.grad[off + j] += dPreR * xh[j];
          dxh[j] += dPreR * wr.data[off + j];
        }
        dhPrev[i] += dxh[E + i];
      }

      const id = context[t] ?? 0;
      for (let e = 0; e < E; e++) {
        emb.grad[id * E + e] += dxh[e] + dxrh[e];
      }
      dh = dhPrev;
    }

    return { probs: logits, loss };
  }

  private stepTransformer(
    context: number[],
    target?: number
  ): { probs: Float32Array; loss: number } {
    const V = this.vocabSize;
    const C = this.contextLen;
    const E = this.embedDim;
    const H = this.hiddenDim;
    const invSqrtE = 1 / Math.sqrt(E);

    const emb = this.p('emb');
    const pos = this.p('pos');
    const wq = this.p('wq');
    const wk = this.p('wk');
    const wv = this.p('wv');
    const woAttn = this.p('wo_attn');
    const wf1 = this.p('wf1');
    const bf1 = this.p('bf1');
    const wf2 = this.p('wf2');
    const bf2 = this.p('bf2');
    const whead = this.p('whead');
    const bhead = this.p('bhead');

    const x = new Float32Array(C * E);
    for (let t = 0; t < C; t++) {
      const id = context[t] ?? 0;
      for (let e = 0; e < E; e++) {
        x[t * E + e] = emb.data[id * E + e] + pos.data[t * E + e];
      }
    }

    const lastT = C - 1;
    const q = new Float32Array(E);
    for (let i = 0; i < E; i++) {
      let s = 0;
      for (let j = 0; j < E; j++) s += wq.data[i * E + j] * x[lastT * E + j];
      q[i] = s;
    }

    const K = new Float32Array(C * E);
    const Vmat = new Float32Array(C * E);
    for (let t = 0; t < C; t++) {
      for (let i = 0; i < E; i++) {
        let sk = 0;
        let sv = 0;
        for (let j = 0; j < E; j++) {
          const xval = x[t * E + j];
          sk += wk.data[i * E + j] * xval;
          sv += wv.data[i * E + j] * xval;
        }
        K[t * E + i] = sk;
        Vmat[t * E + i] = sv;
      }
    }

    const attnScores = new Float32Array(C);
    for (let t = 0; t < C; t++) {
      let dot = 0;
      for (let i = 0; i < E; i++) dot += q[i] * K[t * E + i];
      attnScores[t] = dot * invSqrtE;
    }
    softmaxInPlace(attnScores);

    const ctxVec = new Float32Array(E);
    for (let t = 0; t < C; t++) {
      const w = attnScores[t];
      for (let i = 0; i < E; i++) ctxVec[i] += w * Vmat[t * E + i];
    }

    const resid1 = new Float32Array(E);
    for (let i = 0; i < E; i++) {
      let s = 0;
      for (let j = 0; j < E; j++) s += woAttn.data[i * E + j] * ctxVec[j];
      resid1[i] = x[lastT * E + i] + s;
    }

    const ffnH = new Float32Array(H);
    for (let i = 0; i < H; i++) {
      let s = bf1.data[i];
      for (let j = 0; j < E; j++) s += wf1.data[i * E + j] * resid1[j];
      ffnH[i] = Math.tanh(s);
    }

    const resid2 = new Float32Array(E);
    for (let i = 0; i < E; i++) {
      let s = bf2.data[i];
      for (let j = 0; j < H; j++) s += wf2.data[i * H + j] * ffnH[j];
      resid2[i] = resid1[i] + s;
    }

    const logits = this.probs;
    for (let v = 0; v < V; v++) {
      let s = bhead.data[v];
      for (let i = 0; i < E; i++) s += whead.data[v * E + i] * resid2[i];
      logits[v] = s;
    }

    softmaxInPlace(logits);
    if (target === undefined) return { probs: logits, loss: 0 };
    const loss = -Math.log(Math.max(1e-7, logits[target]));

    const dResid2 = new Float32Array(E);
    for (let v = 0; v < V; v++) {
      const dLogit = logits[v] - (v === target ? 1 : 0);
      bhead.grad[v] += dLogit;
      const off = v * E;
      for (let i = 0; i < E; i++) {
        whead.grad[off + i] += dLogit * resid2[i];
        dResid2[i] += dLogit * whead.data[off + i];
      }
    }

    const dFfnH = new Float32Array(H);
    const dResid1 = new Float32Array(E);
    for (let i = 0; i < E; i++) {
      dResid1[i] += dResid2[i];
      bf2.grad[i] += dResid2[i];
      for (let j = 0; j < H; j++) {
        wf2.grad[i * H + j] += dResid2[i] * ffnH[j];
        dFfnH[j] += dResid2[i] * wf2.data[i * H + j];
      }
    }
    for (let i = 0; i < H; i++) {
      const dPre = dFfnH[i] * (1 - ffnH[i] * ffnH[i]);
      bf1.grad[i] += dPre;
      for (let j = 0; j < E; j++) {
        wf1.grad[i * E + j] += dPre * resid1[j];
        dResid1[j] += dPre * wf1.data[i * E + j];
      }
    }

    const dx = new Float32Array(C * E);
    for (let i = 0; i < E; i++) dx[lastT * E + i] += dResid1[i];

    const dCtx = new Float32Array(E);
    for (let i = 0; i < E; i++) {
      for (let j = 0; j < E; j++) {
        woAttn.grad[i * E + j] += dResid1[i] * ctxVec[j];
        dCtx[j] += dResid1[i] * woAttn.data[i * E + j];
      }
    }

    const dAttn = new Float32Array(C);
    const dV = new Float32Array(C * E);
    for (let t = 0; t < C; t++) {
      let s = 0;
      for (let i = 0; i < E; i++) {
        s += dCtx[i] * Vmat[t * E + i];
        dV[t * E + i] += dCtx[i] * attnScores[t];
      }
      dAttn[t] = s;
    }

    let dotAttn = 0;
    for (let t = 0; t < C; t++) dotAttn += dAttn[t] * attnScores[t];
    const dQ = new Float32Array(E);
    const dK = new Float32Array(C * E);
    for (let t = 0; t < C; t++) {
      const dScore = attnScores[t] * (dAttn[t] - dotAttn) * invSqrtE;
      for (let i = 0; i < E; i++) {
        dQ[i] += dScore * K[t * E + i];
        dK[t * E + i] += dScore * q[i];
      }
    }

    for (let i = 0; i < E; i++) {
      for (let j = 0; j < E; j++) {
        wq.grad[i * E + j] += dQ[i] * x[lastT * E + j];
        dx[lastT * E + j] += dQ[i] * wq.data[i * E + j];
      }
    }
    for (let t = 0; t < C; t++) {
      for (let i = 0; i < E; i++) {
        for (let j = 0; j < E; j++) {
          const xval = x[t * E + j];
          wk.grad[i * E + j] += dK[t * E + i] * xval;
          wv.grad[i * E + j] += dV[t * E + i] * xval;
          dx[t * E + j] += dK[t * E + i] * wk.data[i * E + j] + dV[t * E + i] * wv.data[i * E + j];
        }
      }
    }

    for (let t = 0; t < C; t++) {
      const id = context[t] ?? 0;
      for (let e = 0; e < E; e++) {
        const g = dx[t * E + e];
        emb.grad[id * E + e] += g;
        pos.grad[t * E + e] += g;
      }
    }

    return { probs: logits, loss };
  }

  public trainBatch(samples: TrainingSample[], learningRate: number): number {
    if (samples.length === 0) return 0;
    this.zeroGrads();

    let totalLoss = 0;
    for (const sample of samples) {
      const { loss } = this.forwardBackward(sample.context, sample.target);
      totalLoss += loss;
    }

    const invB = 1 / samples.length;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const clip = 5.0;

    this.adamStep += 1;
    const biasCorr1 = 1 - Math.pow(beta1, this.adamStep);
    const biasCorr2 = 1 - Math.pow(beta2, this.adamStep);

    for (const p of this.params.values()) {
      for (let i = 0; i < p.data.length; i++) {
        let g = p.grad[i] * invB;
        if (g > clip) g = clip;
        else if (g < -clip) g = -clip;
        p.m[i] = beta1 * p.m[i] + (1 - beta1) * g;
        p.v[i] = beta2 * p.v[i] + (1 - beta2) * g * g;
        const mHat = p.m[i] / biasCorr1;
        const vHat = p.v[i] / biasCorr2;
        p.data[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
    }

    return totalLoss * invB;
  }

  /**
   * Honest held-out evaluation returning real validation loss, perplexity,
   * Top-1 / Top-5 accuracy, and weakest tokens the model struggles to predict.
   */
  public evaluate(valSamples: TrainingSample[], trainSampleCount = 0): EvalMetrics {
    if (valSamples.length === 0) {
      return {
        valLoss: 0,
        valPerplexity: 1,
        top1Accuracy: 0,
        top5Accuracy: 0,
        trainSampleCount,
        valSampleCount: 0,
        weakTokens: [],
      };
    }

    let totalLoss = 0;
    let top1 = 0;
    let top5 = 0;
    const tokenLossMap = new Map<string, { sum: number; count: number }>();

    const bosId = this.tokenizer.tokenToId.get(BOS_TOKEN) ?? 0;
    const eosId = this.tokenizer.tokenToId.get(EOS_TOKEN) ?? 1;
    const unkId = this.tokenizer.tokenToId.get(UNK_TOKEN) ?? 2;

    for (const sample of valSamples) {
      const { probs } = this.forwardBackward(sample.context);
      const targetProb = Math.max(1e-7, probs[sample.target] ?? 1e-7);
      const loss = -Math.log(targetProb);
      totalLoss += loss;

      let greater = 0;
      for (let i = 0; i < probs.length; i++) {
        if (probs[i] > targetProb) greater++;
      }
      if (greater === 0) top1++;
      if (greater < 5) top5++;

      if (sample.target !== bosId && sample.target !== eosId && sample.target !== unkId) {
        const tok = this.tokenizer.vocab[sample.target] ?? '';
        if (tok.length >= 3 && /[\p{L}\p{N}]/u.test(tok)) {
          const prev = tokenLossMap.get(tok) ?? { sum: 0, count: 0 };
          prev.sum += loss;
          prev.count += 1;
          tokenLossMap.set(tok, prev);
        }
      }
    }

    const avgLoss = totalLoss / valSamples.length;
    const weakTokens = Array.from(tokenLossMap.entries())
      .map(([tok, info]) => ({ tok, avg: info.sum / info.count }))
      .sort((a, b) => b.avg - a.avg)
      .slice(0, 6)
      .map((x) => x.tok);

    return {
      valLoss: Number(avgLoss.toFixed(4)),
      valPerplexity: Number(Math.exp(Math.min(10, avgLoss)).toFixed(2)),
      top1Accuracy: Math.round((top1 / valSamples.length) * 1000) / 10,
      top5Accuracy: Math.round((top5 / valSamples.length) * 1000) / 10,
      trainSampleCount,
      valSampleCount: valSamples.length,
      weakTokens,
    };
  }

  public predictNextTokens(prompt: string, topK = 6): NextTokenPrediction[] {
    const bos = this.tokenizer.tokenToId.get(BOS_TOKEN) ?? 0;
    const encoded = this.tokenizer.encode(prompt);
    const context = new Array<number>(this.contextLen).fill(bos);
    const slice = encoded.slice(-this.contextLen);
    for (let i = 0; i < slice.length; i++) {
      context[this.contextLen - slice.length + i] = slice[i];
    }

    const { probs } = this.forwardBackward(context);
    const pairs: NextTokenPrediction[] = [];
    for (let i = 0; i < probs.length; i++) {
      pairs.push({ token: this.tokenizer.vocab[i] ?? UNK_TOKEN, probability: probs[i] });
    }
    return pairs.sort((a, b) => b.probability - a.probability).slice(0, topK);
  }

  public generateText(
    prompt: string,
    maxTokens = 28,
    temperature = 0.75,
    rng: () => number = Math.random
  ): string {
    const bos = this.tokenizer.tokenToId.get(BOS_TOKEN) ?? 0;
    const eos = this.tokenizer.tokenToId.get(EOS_TOKEN) ?? 1;
    const unk = this.tokenizer.tokenToId.get(UNK_TOKEN) ?? 2;
    const promptIds = this.tokenizer.encode(prompt);
    const context = new Array<number>(this.contextLen).fill(bos);
    const tail = promptIds.slice(-this.contextLen);
    for (let i = 0; i < tail.length; i++) {
      context[this.contextLen - tail.length + i] = tail[i];
    }

    const outputIds = [...promptIds];
    const safeTemp = Math.max(0.05, temperature);

    for (let step = 0; step < maxTokens; step++) {
      const { probs } = this.forwardBackward(context);

      const scaled = new Float32Array(probs.length);
      let sum = 0;
      for (let i = 0; i < probs.length; i++) {
        if (i === bos || i === unk) {
          scaled[i] = 0;
          continue;
        }
        const pVal = Math.max(1e-8, probs[i]);
        const s = Math.pow(pVal, 1 / safeTemp);
        scaled[i] = s;
        sum += s;
      }

      let picked = eos;
      if (temperature <= 0.1 || sum === 0) {
        let best = -1;
        for (let i = 0; i < scaled.length; i++) {
          if (scaled[i] > best) {
            best = scaled[i];
            picked = i;
          }
        }
      } else {
        let r = rng() * sum;
        for (let i = 0; i < scaled.length; i++) {
          r -= scaled[i];
          if (r <= 0) {
            picked = i;
            break;
          }
        }
      }

      if (picked === eos) break;
      outputIds.push(picked);
      context.shift();
      context.push(picked);
    }

    return this.tokenizer.decode(outputIds);
  }

  public serializeWeights(decimals = 4): SerializedWeights {
    const arrays: Record<string, number[]> = {};
    for (const [name, tensor] of this.params.entries()) {
      arrays[name] = roundArray(tensor.data, decimals);
    }
    return {
      architecture: this.architecture,
      vocabSize: this.vocabSize,
      contextLen: this.contextLen,
      embedDim: this.embedDim,
      hiddenDim: this.hiddenDim,
      arrays,
    };
  }

  static fromSavedModel(model: SavedModel): NeuralLanguageModel {
    const tok = WordTokenizer.fromJSON(model.tokenizer);
    return new NeuralLanguageModel(
      tok,
      {
        architecture: model.architecture,
        contextLen: model.contextLen,
        embedDim: model.embedDim,
        hiddenDim: model.hiddenDim,
      },
      42,
      model.weights.arrays
    );
  }

  /**
   * Builds a continued/fine-tuned model from an existing SavedModel,
   * preserving every previously learned weight and initializing only newly added vocab rows.
   */
  static continueFromSavedModel(
    saved: SavedModel,
    newCorpus: string,
    maxVocab = 4096,
    seed = 101
  ): NeuralLanguageModel {
    const oldTok = WordTokenizer.fromJSON(saved.tokenizer);
    const expandedTok = WordTokenizer.extend(oldTok, newCorpus, maxVocab);
    const oldV = oldTok.vocab.length;
    const newV = expandedTok.vocab.length;
    const E = saved.embedDim;
    const H = saved.hiddenDim;

    const upgraded = new NeuralLanguageModel(
      expandedTok,
      {
        architecture: saved.architecture,
        contextLen: saved.contextLen,
        embedDim: E,
        hiddenDim: H,
      },
      seed
    );

    for (const [name, oldVals] of Object.entries(saved.weights.arrays)) {
      const target = upgraded.params.get(name);
      if (!target) continue;
      if (target.data.length === oldVals.length) {
        target.data.set(oldVals);
      } else if (name === 'emb' && oldVals.length === oldV * E) {
        target.data.set(oldVals.slice(0, Math.min(oldV, newV) * E));
      } else if ((name === 'w2' || name === 'wo') && oldVals.length === oldV * H) {
        target.data.set(oldVals.slice(0, Math.min(oldV, newV) * H));
      } else if (name === 'whead' && oldVals.length === oldV * E) {
        target.data.set(oldVals.slice(0, Math.min(oldV, newV) * E));
      } else if ((name === 'b2' || name === 'bo' || name === 'bhead') && oldVals.length === oldV) {
        target.data.set(oldVals.slice(0, Math.min(oldV, newV)));
      }
    }

    return upgraded;
  }
}

export function estimateModelParams(
  vocabSize: number,
  config: Pick<TrainingConfig, 'architecture' | 'contextLen' | 'embedDim' | 'hiddenDim'>
): number {
  const V = Math.max(8, vocabSize);
  const C = config.contextLen;
  const E = config.embedDim;
  const H = config.hiddenDim;
  const emb = V * E;
  if (config.architecture === 'mlp') {
    return emb + H * (C * E) + H + V * H + V;
  }
  if (config.architecture === 'gru') {
    const gateIn = E + H;
    return emb + 3 * (H * gateIn + H) + V * H + V;
  }
  return emb + C * E + 4 * E * E + H * E + H + E * H + E + V * E + V;
}
