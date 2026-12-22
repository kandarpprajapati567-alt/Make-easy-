/**
 * Persistent Hybrid RAG & Memory Engine (Zero Paid Vector DB Required)
 * Uses overlapping Unicode chunking + BM25/TF-IDF + Character N-Gram Cosine Similarity
 * persisted in IndexedDB. Clearly distinguished from dense neural embeddings (optional
 * adapter slot reserved for Colab worker dense embeddings).
 */

export interface MemoryChunk {
  id: string;
  docId: string;
  text: string;
  sourceLabel: string;
  sourceUrl?: string;
  topic: string;
  kind: 'fact' | 'document' | 'long_term_memory' | 'conversation';
  approved: boolean;
  version: number;
  createdAt: string;
  updatedAt: string;
  tokens: string[];
  charGrams: string[];
}

export interface RagSearchHit {
  chunk: MemoryChunk;
  score: number; // 0..1 normalized hybrid relevance
  matchedTerms: string[];
  method: 'hybrid-bm25-tfidf-ngram';
}

export interface ConversationTurn {
  id: string;
  role: 'user' | 'assistant' | 'system';
  text: string;
  citations?: Array<{ sourceLabel: string; chunkId: string }>;
  createdAt: string;
}

const STOP_WORDS = new Set([
  'the', 'is', 'at', 'which', 'on', 'a', 'an', 'and', 'or', 'for', 'to', 'of', 'in',
  'by', 'with', 'as', 'from', 'that', 'this', 'it', 'are', 'be', 'was', 'were', 'has',
  'have', 'had', 'not', 'but', 'can', 'will', 'about', 'what', 'how', 'who', 'where',
]);

export function tokenizeForRag(text: string): string[] {
  const words = text.normalize('NFC').toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
  return words.filter((w) => w.length >= 2 && !STOP_WORDS.has(w));
}

export function extractCharNgrams(text: string, n = 3): string[] {
  const clean = text.normalize('NFC').toLowerCase().replace(/\s+/g, ' ').trim();
  const chars = Array.from(clean);
  if (chars.length < n) return chars.length ? [clean] : [];
  const out: string[] = [];
  const limit = Math.min(chars.length - n + 1, 180);
  for (let i = 0; i < limit; i++) {
    out.push(chars.slice(i, i + n).join(''));
  }
  return out;
}

export function chunkDocumentText(
  text: string,
  chunkWords = 70,
  overlapWords = 15
): string[] {
  const clean = text.normalize('NFC').replace(/\s+/g, ' ').trim();
  if (!clean) return [];
  const words = clean.split(' ');
  if (words.length <= chunkWords) return [clean];

  const chunks: string[] = [];
  const step = Math.max(10, chunkWords - overlapWords);
  for (let i = 0; i < words.length; i += step) {
    const slice = words.slice(i, i + chunkWords).join(' ').trim();
    if (slice) chunks.push(slice);
    if (i + chunkWords >= words.length) break;
  }
  return chunks;
}

export function ingestDocumentToChunks(params: {
  docId: string;
  text: string;
  sourceLabel: string;
  sourceUrl?: string;
  topic: string;
  kind: MemoryChunk['kind'];
  approved?: boolean;
  version?: number;
}): MemoryChunk[] {
  const now = new Date().toISOString();
  const slices = chunkDocumentText(params.text);
  return slices.map((slice, idx) => ({
    id: `${params.docId}_ch${idx}`,
    docId: params.docId,
    text: slice,
    sourceLabel: params.sourceLabel,
    sourceUrl: params.sourceUrl,
    topic: params.topic,
    kind: params.kind,
    approved: params.approved ?? true,
    version: params.version ?? 1,
    createdAt: now,
    updatedAt: now,
    tokens: tokenizeForRag(slice),
    charGrams: extractCharNgrams(slice, 3),
  }));
}

/**
 * Hybrid BM25 + Character 3-gram cosine retrieval (supports English, Hindi, Hinglish).
 */
export function searchRagMemory(
  chunks: MemoryChunk[],
  query: string,
  opts: {
    topK?: number;
    topicFilter?: string;
    kindFilter?: MemoryChunk['kind'] | 'all';
    onlyApproved?: boolean;
  } = {}
): RagSearchHit[] {
  const topK = opts.topK ?? 6;
  const qTokens = tokenizeForRag(query);
  const qGrams = new Set(extractCharNgrams(query, 3));
  if (qTokens.length === 0 && qGrams.size === 0) return [];

  const filtered = chunks.filter((c) => {
    if (opts.onlyApproved !== false && !c.approved) return false;
    if (opts.kindFilter && opts.kindFilter !== 'all' && c.kind !== opts.kindFilter) return false;
    if (opts.topicFilter && opts.topicFilter.trim() && c.topic.toLowerCase() !== opts.topicFilter.trim().toLowerCase()) return false;
    return true;
  });

  if (filtered.length === 0) return [];

  // Document frequency for BM25 IDF
  const N = filtered.length;
  const df = new Map<string, number>();
  let totalLen = 0;
  for (const c of filtered) {
    totalLen += c.tokens.length;
    for (const t of new Set(c.tokens)) {
      df.set(t, (df.get(t) ?? 0) + 1);
    }
  }
  const avgLen = Math.max(1, totalLen / N);
  const k1 = 1.5;
  const b = 0.75;

  const hits: RagSearchHit[] = [];

  for (const c of filtered) {
    const tf = new Map<string, number>();
    for (const t of c.tokens) tf.set(t, (tf.get(t) ?? 0) + 1);

    let bm25 = 0;
    const matchedTerms: string[] = [];
    for (const qt of new Set(qTokens)) {
      const f = tf.get(qt) ?? 0;
      if (f > 0) {
        matchedTerms.push(qt);
        const docF = df.get(qt) ?? 0;
        const idf = Math.log(1 + (N - docF + 0.5) / (docF + 0.5));
        bm25 += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (c.tokens.length / avgLen))));
      }
    }

    // Character 3-gram overlap handles morphological variants (Hindi matras / Hinglish spellings)
    const cGramSet = new Set(c.charGrams);
    let gramHits = 0;
    for (const g of qGrams) {
      if (cGramSet.has(g)) gramHits++;
    }
    const gramScore = qGrams.size > 0 && cGramSet.size > 0
      ? gramHits / Math.sqrt(qGrams.size * cGramSet.size)
      : 0;

    const bm25Norm = bm25 > 0 ? Math.min(1, bm25 / (Math.max(1, qTokens.length) * 1.6)) : 0;
    const score = Number((0.68 * bm25Norm + 0.32 * gramScore).toFixed(4));

    if (score >= 0.08 || matchedTerms.length > 0) {
      hits.push({
        chunk: c,
        score,
        matchedTerms,
        method: 'hybrid-bm25-tfidf-ngram',
      });
    }
  }

  return hits.sort((a, b) => b.score - a.score).slice(0, topK);
}
