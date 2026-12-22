/**
 * Reproducible Multilingual BPE Tokenizer (Unicode/Hindi/English/Hinglish safe)
 * Explicit special tokens: <PAD>=0, <UNK>=1, <BOS>=2, <EOS>=3.
 * Serializes identically for browser token counting and Python GPU worker compatibility.
 */

export const SPECIAL_TOKENS = {
  PAD: '<PAD>',
  UNK: '<UNK>',
  BOS: '<BOS>',
  EOS: '<EOS>',
} as const;

export const SPECIAL_IDS = {
  PAD: 0,
  UNK: 1,
  BOS: 2,
  EOS: 3,
} as const;

export interface BpeTokenizerArtifact {
  format: 'modelfoundry-bpe-v1' | 'modelfoundry-bpe-v2';
  byteFallback?: boolean;
  vocabSize: number;
  specialTokens: typeof SPECIAL_TOKENS;
  vocab: string[]; // index -> token piece
  merges: Array<[string, string]>; // ordered BPE merge pairs
  fingerprint: string; // compatibility hash checked before loading any checkpoint
  trainedAt: string;
}

const PRETOKENIZE_RE = /\s+|[\p{L}\p{M}]+|[\p{N}]+|[^\s\p{L}\p{M}\p{N}]+/gu;

export function pretokenizeUnicode(text: string): string[] {
  const normalized = text.normalize('NFC');
  if (!normalized) return [];
  const pieces = normalized.match(PRETOKENIZE_RE) ?? [];
  return pieces.map((p) => (/^\s+$/.test(p) ? '▁' : p));
}

function fnv1aHex(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

export function computeTokenizerFingerprint(vocab: string[], merges: Array<[string, string]>): string {
  const payload = JSON.stringify({
    v: vocab.slice(0, 200),
    len: vocab.length,
    m: merges.slice(0, 120),
    mlen: merges.length,
    s: SPECIAL_TOKENS,
  });
  return `bpe_${vocab.length}_${merges.length}_${fnv1aHex(payload)}`;
}

export const BYTE_TOKEN_PREFIX = '<0x';
export const BYTE_TOKEN_RE = /^<0x([0-9A-F]{2})>$/;
const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder('utf-8', { fatal: false });

export function byteToToken(byteVal: number): string {
  return `<0x${(byteVal & 0xff).toString(16).toUpperCase().padStart(2, '0')}>`;
}

export interface BpeTrainOptions {
  byteFallback?: boolean;
}

/**
 * Trains a reproducible subword BPE tokenizer on English, Hindi, or mixed Unicode corpora.
 * Pass `{ byteFallback: true }` (or use `trainMultilingualByteBpe`) to emit modelfoundry-bpe-v2
 * with full <0x00>..<0xFF> UTF-8 byte fallback so unseen scripts never collapse to <UNK>.
 */
export function trainBpeTokenizer(
  corpusTexts: string[],
  targetVocabSize = 1024,
  maxTrainingWords = 15000,
  opts: BpeTrainOptions = {}
): BpeTokenizerArtifact {
  const byteFallback = Boolean(opts.byteFallback);
  const vocab: string[] = [
    SPECIAL_TOKENS.PAD,
    SPECIAL_TOKENS.UNK,
    SPECIAL_TOKENS.BOS,
    SPECIAL_TOKENS.EOS,
  ];
  const seenVocab = new Set<string>(vocab);

  if (byteFallback) {
    for (let b = 0; b < 256; b++) {
      const bt = byteToToken(b);
      seenVocab.add(bt);
      vocab.push(bt);
    }
  }

  const wordCounts = new Map<string, number>();
  for (const raw of corpusTexts) {
    for (const token of pretokenizeUnicode(raw)) {
      wordCounts.set(token, (wordCounts.get(token) ?? 0) + 1);
      for (const ch of Array.from(token)) {
        if (!seenVocab.has(ch)) {
          seenVocab.add(ch);
          vocab.push(ch);
        }
      }
      if (wordCounts.size >= maxTrainingWords) break;
    }
    if (wordCounts.size >= maxTrainingWords) break;
  }

  // Always include space marker so decoding preserves word boundaries cleanly
  if (!seenVocab.has('▁')) {
    seenVocab.add('▁');
    vocab.push('▁');
  }

  // Represent each unique word as array of Unicode code points (symbols)
  const words: Array<{ symbols: string[]; count: number }> = [];
  for (const [w, count] of wordCounts.entries()) {
    const syms = Array.from(w);
    if (syms.length >= 2) {
      words.push({ symbols: syms, count });
    }
  }

  const merges: Array<[string, string]> = [];
  const cap = Math.max(vocab.length, targetVocabSize);

  while (vocab.length < cap && words.length > 0) {
    const pairFreq = new Map<string, { a: string; b: string; count: number }>();
    for (const w of words) {
      const s = w.symbols;
      for (let i = 0; i < s.length - 1; i++) {
        const key = `${s[i]}\u0000${s[i + 1]}`;
        const existing = pairFreq.get(key);
        if (existing) existing.count += w.count;
        else pairFreq.set(key, { a: s[i], b: s[i + 1], count: w.count });
      }
    }

    let best: { a: string; b: string; count: number } | null = null;
    for (const entry of pairFreq.values()) {
      if (entry.count < 2) continue;
      if (
        !best ||
        entry.count > best.count ||
        (entry.count === best.count && `${entry.a}${entry.b}` < `${best.a}${best.b}`)
      ) {
        best = entry;
      }
    }
    if (!best) break;

    const merged = `${best.a}${best.b}`;
    merges.push([best.a, best.b]);
    if (!seenVocab.has(merged)) {
      seenVocab.add(merged);
      vocab.push(merged);
    }

    for (const w of words) {
      const s = w.symbols;
      const next: string[] = [];
      let i = 0;
      while (i < s.length) {
        if (i < s.length - 1 && s[i] === best.a && s[i + 1] === best.b) {
          next.push(merged);
          i += 2;
        } else {
          next.push(s[i]);
          i += 1;
        }
      }
      w.symbols = next;
    }
  }

  return {
    format: byteFallback ? 'modelfoundry-bpe-v2' : 'modelfoundry-bpe-v1',
    byteFallback: byteFallback || undefined,
    vocabSize: vocab.length,
    specialTokens: { ...SPECIAL_TOKENS },
    vocab,
    merges,
    fingerprint: computeTokenizerFingerprint(vocab, merges),
    trainedAt: new Date().toISOString(),
  };
}

/**
 * Convenience helper for zero-<UNK> multilingual BPE (Hindi, English, Hinglish, symbols, emojis).
 */
export function trainMultilingualByteBpe(
  corpusTexts: string[],
  targetVocabSize = 1536,
  maxTrainingWords = 15000
): BpeTokenizerArtifact {
  return trainBpeTokenizer(corpusTexts, Math.max(260, targetVocabSize), maxTrainingWords, {
    byteFallback: true,
  });
}

export class BpeTokenizer {
  public readonly artifact: BpeTokenizerArtifact;
  private readonly stoi: Map<string, number>;
  private readonly mergeRank: Map<string, number>;

  constructor(artifact: BpeTokenizerArtifact) {
    this.artifact = artifact;
    this.stoi = new Map();
    artifact.vocab.forEach((tok, idx) => this.stoi.set(tok, idx));
    this.mergeRank = new Map();
    artifact.merges.forEach(([a, b], idx) => this.mergeRank.set(`${a}\u0000${b}`, idx));
  }

  public get vocabSize(): number {
    return this.artifact.vocab.length;
  }

  public get fingerprint(): string {
    return this.artifact.fingerprint;
  }

  public verifyCompatible(expectedFingerprint: string): boolean {
    return this.artifact.fingerprint === expectedFingerprint;
  }

  private applyMerges(word: string): string[] {
    let syms = Array.from(word);
    if (syms.length <= 1 || this.mergeRank.size === 0) return syms;

    while (syms.length >= 2) {
      let bestIdx = -1;
      let bestRank = Infinity;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = this.mergeRank.get(`${syms[i]}\u0000${syms[i + 1]}`);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const merged = syms[bestIdx] + syms[bestIdx + 1];
      syms = [...syms.slice(0, bestIdx), merged, ...syms.slice(bestIdx + 2)];
    }
    return syms;
  }

  public encode(text: string, opts: { addBos?: boolean; addEos?: boolean } = {}): number[] {
    const ids: number[] = [];
    if (opts.addBos) ids.push(SPECIAL_IDS.BOS);
    if (!text) {
      if (opts.addEos) ids.push(SPECIAL_IDS.EOS);
      return ids;
    }

    for (const token of pretokenizeUnicode(text)) {
      const pieces = this.applyMerges(token);
      for (const p of pieces) {
        const id = this.stoi.get(p);
        if (id !== undefined) {
          ids.push(id);
        } else if (this.artifact.byteFallback) {
          const bytes = UTF8_ENCODER.encode(p);
          for (const b of bytes) {
            const bid = this.stoi.get(byteToToken(b));
            ids.push(bid !== undefined ? bid : SPECIAL_IDS.UNK);
          }
        } else {
          ids.push(SPECIAL_IDS.UNK);
        }
      }
    }
    if (opts.addEos) ids.push(SPECIAL_IDS.EOS);
    return ids;
  }

  public decode(ids: number[], skipSpecial = true): string {
    const parts: string[] = [];
    let pendingBytes: number[] = [];
    const flushBytes = () => {
      if (pendingBytes.length > 0) {
        parts.push(UTF8_DECODER.decode(new Uint8Array(pendingBytes)));
        pendingBytes = [];
      }
    };
    for (const id of ids) {
      if (id < 0 || id >= this.artifact.vocab.length) continue;
      if (skipSpecial && id <= SPECIAL_IDS.EOS) {
        flushBytes();
        continue;
      }
      const piece = this.artifact.vocab[id];
      const byteMatch = this.artifact.byteFallback ? BYTE_TOKEN_RE.exec(piece) : null;
      if (byteMatch) {
        pendingBytes.push(parseInt(byteMatch[1], 16));
      } else {
        flushBytes();
        parts.push(piece === '▁' ? ' ' : piece);
      }
    }
    flushBytes();
    return parts.join('');
  }

  public toJSON(): BpeTokenizerArtifact {
    return this.artifact;
  }

  public static fromJSON(raw: BpeTokenizerArtifact): BpeTokenizer {
    if (
      !raw ||
      (raw.format !== 'modelfoundry-bpe-v1' && raw.format !== 'modelfoundry-bpe-v2') ||
      !Array.isArray(raw.vocab)
    ) {
      throw new Error('Incompatible or corrupted BPE tokenizer artifact.');
    }
    const recomputed = computeTokenizerFingerprint(raw.vocab, raw.merges ?? []);
    if (raw.fingerprint && raw.fingerprint !== recomputed) {
      throw new Error('Tokenizer fingerprint mismatch — refusing to load incompatible vocabulary.');
    }
    return new BpeTokenizer(raw);
  }
}
