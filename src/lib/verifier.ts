import type {
  FactCitation,
  RawSourceDocument,
  VerificationStatus,
  VerifiedFact,
} from '../types';

const STOP_WORDS = new Set([
  'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of',
  'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'be', 'been', 'being',
  'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should',
  'may', 'might', 'can', 'this', 'that', 'these', 'those', 'it', 'its', 'they',
  'them', 'their', 'which', 'who', 'whom', 'what', 'when', 'where', 'why', 'how',
  'also', 'into', 'than', 'then', 'over', 'such', 'more', 'most', 'some', 'very',
  'about', 'using', 'used', 'based', 'between', 'through', 'during', 'before',
  'after', 'above', 'below', 'while', 'each', 'other', 'only', 'both', 'many',
  'much', 'well', 'even', 'new', 'one', 'two', 'first', 'second', 'there', 'here',
  'paper', 'study', 'article', 'research', 'we', 'our', 'results', 'show', 'shows',
]);

const NEGATION_MARKERS = new Set([
  'not', 'no', 'never', 'cannot', 'unlikely', 'false', 'incorrect', 'without',
  'failed', 'fails', 'contradicts', 'contrary', 'disproved', 'rejected', 'none',
]);

export function splitIntoSentences(text: string): string[] {
  if (!text) return [];
  const cleaned = text
    .replace(/\s+/g, ' ')
    .replace(/\[[0-9,\s-]+\]/g, '')
    .trim();
  if (!cleaned) return [];

  const raw = cleaned.split(/(?<=[.!?])\s+(?=[A-Z0-9"'])/);
  return raw
    .map((s) => s.trim())
    .filter((s) => s.length >= 35 && s.length <= 420 && /[a-zA-Z]{3,}/.test(s));
}

export function extractKeywords(text: string): Set<string> {
  const tokens = text
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .split(/\s+/)
    .map((w) => w.replace(/^-+|-+$/g, ''))
    .filter((w) => w.length >= 3 && !STOP_WORDS.has(w));
  return new Set(tokens);
}

export function extractNumbers(text: string): string[] {
  const matches = text.match(/\b\d+(?:[.,]\d+)?%?(?![a-zA-Z0-9])/g) ?? [];
  return Array.from(new Set(matches.map((m) => m.replace(/,/g, ''))));
}

export function hasNegation(text: string): boolean {
  const words = text.toLowerCase().match(/\b[a-z']+\b/g) ?? [];
  return words.some((w) => NEGATION_MARKERS.has(w));
}

export function computeKeywordOverlap(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let shared = 0;
  for (const token of a) {
    if (b.has(token)) shared++;
  }
  const union = a.size + b.size - shared;
  const jaccard = union > 0 ? shared / union : 0;
  const containment = shared / Math.min(a.size, b.size);
  return 0.45 * jaccard + 0.55 * containment;
}

export function detectNumericConflict(a: string, b: string): string | undefined {
  const numsA = extractNumbers(a).filter((n) => n.length <= 6);
  const numsB = extractNumbers(b).filter((n) => n.length <= 6);
  if (numsA.length === 0 || numsB.length === 0) return undefined;

  const pctA = numsA.filter((n) => n.endsWith('%'));
  const pctB = numsB.filter((n) => n.endsWith('%'));
  if (pctA.length > 0 && pctB.length > 0) {
    const valA = parseFloat(pctA[0]);
    const valB = parseFloat(pctB[0]);
    if (Number.isFinite(valA) && Number.isFinite(valB) && Math.abs(valA - valB) >= 15) {
      return `Different percentage figures cited (${pctA[0]} vs ${pctB[0]})`;
    }
  }

  const yearsA = numsA.filter((n) => /^(19|20)\d{2}$/.test(n));
  const yearsB = numsB.filter((n) => /^(19|20)\d{2}$/.test(n));
  if (yearsA.length === 1 && yearsB.length === 1 && yearsA[0] !== yearsB[0]) {
    const kwA = extractKeywords(a);
    const kwB = extractKeywords(b);
    if (computeKeywordOverlap(kwA, kwB) >= 0.42) {
      return `Different years cited (${yearsA[0]} vs ${yearsB[0]})`;
    }
  }

  return undefined;
}

function makeFactId(topic: string, idx: number, text: string): string {
  let hash = 5381;
  const seed = `${topic}:${idx}:${text.slice(0, 80)}`;
  for (let i = 0; i < seed.length; i++) {
    hash = ((hash << 5) + hash + seed.charCodeAt(i)) >>> 0;
  }
  return `fact_${hash.toString(36)}_${idx}`;
}

export interface CrossVerifyOptions {
  topic: string;
  maxFacts?: number;
  minSentenceLength?: number;
}

/**
 * Deterministically cross-verifies sentences extracted from multiple internet APIs.
 * Measures independent source corroboration, numeric agreement, and negation conflicts.
 */
export function crossVerifyDocuments(
  docs: RawSourceDocument[],
  options: CrossVerifyOptions
): VerifiedFact[] {
  const { topic, maxFacts = 40 } = options;
  const now = new Date().toISOString();

  interface Candidate {
    doc: RawSourceDocument;
    sentence: string;
    keywords: Set<string>;
    negated: boolean;
  }

  const candidates: Candidate[] = [];
  for (const doc of docs) {
    const sentences = splitIntoSentences(doc.snippet);
    const capped = sentences.slice(0, 5);
    for (const sentence of capped) {
      const keywords = extractKeywords(sentence);
      if (keywords.size < 4) continue;
      candidates.push({
        doc,
        sentence,
        keywords,
        negated: hasNegation(sentence),
      });
    }
  }

  // Deduplicate near-identical claims and group corroborating evidence across distinct docs/sources
  const clusters: Array<{
    primary: Candidate;
    matches: Candidate[];
    conflictNote?: string;
  }> = [];

  for (const cand of candidates) {
    let bestClusterIdx = -1;
    let bestScore = 0;

    for (let i = 0; i < clusters.length; i++) {
      const cluster = clusters[i];
      const overlap = computeKeywordOverlap(cand.keywords, cluster.primary.keywords);
      if (overlap >= 0.34 && overlap > bestScore) {
        bestScore = overlap;
        bestClusterIdx = i;
      }
    }

    if (bestClusterIdx >= 0) {
      const cluster = clusters[bestClusterIdx];
      const alreadySameUrl = cluster.matches.some((m) => m.doc.url === cand.doc.url);
      if (!alreadySameUrl) {
        cluster.matches.push(cand);
      }
      const numConflict = detectNumericConflict(cluster.primary.sentence, cand.sentence);
      if (numConflict && !cluster.conflictNote) {
        cluster.conflictNote = numConflict;
      } else if (
        bestScore >= 0.5 &&
        cluster.primary.negated !== cand.negated &&
        !cluster.conflictNote
      ) {
        cluster.conflictNote = 'Sources use opposing phrasing or negation on this claim';
      }
    } else {
      clusters.push({ primary: cand, matches: [cand] });
    }
  }

  const facts: VerifiedFact[] = clusters.map((cluster, idx) => {
    const citationsMap = new Map<string, FactCitation>();
    const distinctSourceIds = new Set<string>();

    for (const m of cluster.matches) {
      distinctSourceIds.add(m.doc.source);
      const key = `${m.doc.source}:${m.doc.url}`;
      if (!citationsMap.has(key)) {
        citationsMap.set(key, {
          source: m.doc.source,
          sourceLabel: m.doc.sourceLabel,
          title: m.doc.title,
          url: m.doc.url,
          excerpt: m.sentence,
        });
      }
    }

    const corroborationCount = citationsMap.size;
    const distinctSources = distinctSourceIds.size;

    let status: VerificationStatus;
    let confidence: number;

    if (cluster.conflictNote) {
      status = 'conflict';
      confidence = Math.max(25, Math.min(54, 42 + distinctSources * 4));
    } else if (distinctSources >= 2) {
      status = 'verified';
      confidence = Math.min(98, 72 + distinctSources * 8 + Math.min(10, corroborationCount * 3));
    } else if (corroborationCount >= 2) {
      status = 'partial';
      confidence = Math.min(78, 56 + corroborationCount * 6);
    } else {
      status = 'single';
      const hasRichDetail = cluster.primary.keywords.size >= 8 ? 6 : 0;
      const isAuthoritative =
        cluster.primary.doc.source === 'wikipedia' ||
        cluster.primary.doc.source === 'arxiv' ||
        cluster.primary.doc.source === 'openalex' ||
        cluster.primary.doc.source === 'websearch';
      confidence = (isAuthoritative ? 48 : 38) + hasRichDetail;
    }

    return {
      id: makeFactId(topic, idx, cluster.primary.sentence),
      topic,
      statement: cluster.primary.sentence,
      status,
      confidence,
      corroborationCount,
      distinctSources,
      citations: Array.from(citationsMap.values()),
      conflictNote: cluster.conflictNote,
      approved: status === 'verified' || status === 'partial',
      addedAt: now,
    };
  });

  // Sort: verified first, then partial, then single, then conflict; within status by confidence desc
  const rank: Record<VerificationStatus, number> = {
    verified: 0,
    partial: 1,
    single: 2,
    conflict: 3,
  };

  return facts
    .sort((a, b) => rank[a.status] - rank[b.status] || b.confidence - a.confidence)
    .slice(0, maxFacts);
}

export function buildTrainingCorpus(
  facts: VerifiedFact[],
  minConfidence = 50,
  onlyApproved = true
): { text: string; factCount: number; wordCount: number; citations: Array<{ title: string; url: string; sourceLabel: string }> } {
  const usable = facts.filter(
    (f) =>
      f.status !== 'conflict' &&
      f.confidence >= minConfidence &&
      (!onlyApproved || f.approved)
  );

  const lines = usable.map((f) => f.statement.trim()).filter(Boolean);
  const text = lines.join('\n');
  const wordCount = text ? text.split(/\s+/).filter(Boolean).length : 0;

  const seenUrls = new Set<string>();
  const citations: Array<{ title: string; url: string; sourceLabel: string }> = [];
  for (const f of usable) {
    for (const c of f.citations) {
      if (c.url && !seenUrls.has(c.url)) {
        seenUrls.add(c.url);
        citations.push({ title: c.title, url: c.url, sourceLabel: c.sourceLabel });
      }
    }
  }

  return { text, factCount: usable.length, wordCount, citations };
}

export function estimateBytes(value: unknown): number {
  const str = typeof value === 'string' ? value : JSON.stringify(value);
  return new TextEncoder().encode(str).length;
}
