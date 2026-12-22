import type { VerifiedFact } from '../types';
import { trainBpeTokenizer, BpeTokenizer } from './bpeTokenizer';

export type DetectedLanguage = 'en' | 'hi' | 'mixed' | 'other';

export interface ProcessedDocument {
  id: string;
  topic: string;
  sourceLabel: string;
  originalText: string;
  cleanText: string;
  language: DetectedLanguage;
  qualityScore: number; // 0..100
  tokenCount: number;
  piiRedacted: boolean;
  piiTypes: string[];
  split: 'train' | 'val' | 'test';
}

export interface RejectedRecord {
  id: string;
  reason: 'empty' | 'too-short' | 'corrupted' | 'exact-duplicate' | 'near-duplicate' | 'low-quality';
  preview: string;
}

export interface DatasetQualityReport {
  versionId: string;
  createdAt: string;
  rawDocuments: number;
  cleanDocuments: number;
  rejectedCount: number;
  exactDuplicateCount: number;
  nearDuplicateCount: number;
  duplicatePct: number;
  piiRedactedCount: number;
  totalTokens: number;
  avgQualityScore: number;
  languageDistribution: Record<DetectedLanguage, number>;
  sourceDistribution: Record<string, number>;
  splitCounts: { train: number; val: number; test: number };
  documents: ProcessedDocument[];
  rejected: RejectedRecord[];
  tokenizerVocabSize: number;
  tokenizerFingerprint: string;
}

const EMAIL_RE = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b/g;
const PHONE_RE = /(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)\d{3}[\s-]?\d{4}\b/g;
const AADHAAR_RE = /\b\d{4}\s\d{4}\s\d{4}\b/g;
const API_KEY_RE = /\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|ghp_[A-Za-z0-9]{20,})\b/g;

export function stripHtmlAndBoilerplate(raw: string): string {
  return raw
    .replace(/<script[\s\S]*?<\/script>/gi, ' ')
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/https?:\/\/\S+/g, ' ')
    .replace(/cookie policy|all rights reserved|subscribe to our newsletter/gi, ' ')
    .normalize('NFC')
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function detectLanguage(text: string): DetectedLanguage {
  const devanagari = (text.match(/[\u0900-\u097F]/g) ?? []).length;
  const latin = (text.match(/[A-Za-z]/g) ?? []).length;
  const total = devanagari + latin;
  if (total === 0) return 'other';
  const hiRatio = devanagari / total;
  const enRatio = latin / total;
  if (hiRatio >= 0.7) return 'hi';
  if (enRatio >= 0.7) return 'en';
  if (hiRatio >= 0.15 && enRatio >= 0.15) return 'mixed';
  return 'other';
}

export function redactPii(text: string): { text: string; types: string[] } {
  const types: string[] = [];
  let out = text;
  if (API_KEY_RE.test(out)) {
    types.push('api_key');
    out = out.replace(API_KEY_RE, '[REDACTED_KEY]');
  }
  API_KEY_RE.lastIndex = 0;
  if (EMAIL_RE.test(out)) {
    types.push('email');
    out = out.replace(EMAIL_RE, '[REDACTED_EMAIL]');
  }
  EMAIL_RE.lastIndex = 0;
  if (AADHAAR_RE.test(out)) {
    types.push('id_number');
    out = out.replace(AADHAAR_RE, '[REDACTED_ID]');
  }
  AADHAAR_RE.lastIndex = 0;
  if (PHONE_RE.test(out)) {
    types.push('phone');
    out = out.replace(PHONE_RE, '[REDACTED_PHONE]');
  }
  PHONE_RE.lastIndex = 0;
  return { text: out, types };
}

export function isCorruptedText(text: string): boolean {
  if (!text) return true;
  const replacementCount = (text.match(/\uFFFD/g) ?? []).length;
  if (replacementCount >= 2 || replacementCount / text.length > 0.03) return true;
  // Detect excessive symbol noise (e.g., mojibake / binary dump)
  const validChars = (text.match(/[\p{L}\p{M}\p{N}\s.,!?;:'"()\-–—/%।]/gu) ?? []).length;
  return validChars / text.length < 0.65;
}

export function computeQualityScore(text: string, piiCount: number, isVerifiedSource: boolean): number {
  let score = 50;
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length >= 8 && words.length <= 120) score += 20;
  else if (words.length >= 5) score += 10;

  // Unique word diversity rewards informative prose over spam repetition
  const uniqueRatio = words.length > 0 ? new Set(words.map((w) => w.toLowerCase())).size / words.length : 0;
  if (uniqueRatio >= 0.7) score += 15;
  else if (uniqueRatio >= 0.5) score += 8;
  else score -= 18;

  if (/[.!?।]$/.test(text)) score += 8;
  if (isVerifiedSource) score += 12;
  if (piiCount > 0) score -= 5;
  return Math.max(0, Math.min(100, Math.round(score)));
}

function shingleSet(text: string): Set<string> {
  const words = text.toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
  const set = new Set<string>();
  if (words.length <= 3) {
    words.forEach((w) => set.add(w));
    return set;
  }
  for (let i = 0; i <= words.length - 3; i++) {
    set.add(`${words[i]} ${words[i + 1]} ${words[i + 2]}`);
  }
  return set;
}

export function jaccardSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  const [small, big] = a.size <= b.size ? [a, b] : [b, a];
  for (const item of small) {
    if (big.has(item)) inter++;
  }
  const union = a.size + b.size - inter;
  return union === 0 ? 0 : inter / union;
}

/**
 * Deterministic document-level split (zero sliding-window leakage across splits).
 */
export function assignDeterministicSplit(docKey: string): 'train' | 'val' | 'test' {
  let hash = 0x811c9dc5;
  for (let i = 0; i < docKey.length; i++) {
    hash ^= docKey.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  const bucket = (hash >>> 0) % 100;
  if (bucket < 80) return 'train';
  if (bucket < 90) return 'val';
  return 'test';
}

/**
 * Runs the complete real data cleaning, deduplication, PII protection, Unicode/Hindi
 * normalization, BPE token counting, and leak-free Train/Val/Test split pipeline.
 */
export function processDatasetPipeline(
  facts: VerifiedFact[],
  options: { nearDupThreshold?: number; minQualityScore?: number; targetBpeVocab?: number } = {}
): DatasetQualityReport {
  const nearDupThreshold = options.nearDupThreshold ?? 0.8;
  const minQualityScore = options.minQualityScore ?? 35;

  const exactSeen = new Set<string>();
  const keptShingles: Set<string>[] = [];
  const rejected: RejectedRecord[] = [];
  const cleanDrafts: Array<{
    fact: VerifiedFact;
    cleanText: string;
    language: DetectedLanguage;
    qualityScore: number;
    piiTypes: string[];
  }> = [];

  let exactDuplicateCount = 0;
  let nearDuplicateCount = 0;
  let piiRedactedCount = 0;

  for (const fact of facts) {
    const cleanedRaw = stripHtmlAndBoilerplate(fact.statement || '');
    if (!cleanedRaw) {
      rejected.push({ id: fact.id, reason: 'empty', preview: '' });
      continue;
    }
    if (cleanedRaw.length < 16) {
      rejected.push({ id: fact.id, reason: 'too-short', preview: cleanedRaw.slice(0, 80) });
      continue;
    }
    if (isCorruptedText(cleanedRaw)) {
      rejected.push({ id: fact.id, reason: 'corrupted', preview: cleanedRaw.slice(0, 80) });
      continue;
    }

    const pii = redactPii(cleanedRaw);
    if (pii.types.length > 0) piiRedactedCount++;

    const exactKey = pii.text.toLowerCase();
    if (exactSeen.has(exactKey)) {
      exactDuplicateCount++;
      rejected.push({ id: fact.id, reason: 'exact-duplicate', preview: pii.text.slice(0, 80) });
      continue;
    }

    const sh = shingleSet(pii.text);
    const isNearDup = keptShingles.some((prev) => jaccardSimilarity(sh, prev) >= nearDupThreshold);
    if (isNearDup) {
      nearDuplicateCount++;
      rejected.push({ id: fact.id, reason: 'near-duplicate', preview: pii.text.slice(0, 80) });
      continue;
    }

    const isVerifiedSource = fact.status === 'verified' && fact.distinctSources >= 2;
    const qualityScore = computeQualityScore(pii.text, pii.types.length, isVerifiedSource);
    if (qualityScore < minQualityScore) {
      rejected.push({ id: fact.id, reason: 'low-quality', preview: pii.text.slice(0, 80) });
      continue;
    }

    exactSeen.add(exactKey);
    keptShingles.push(sh);
    cleanDrafts.push({
      fact,
      cleanText: pii.text,
      language: detectLanguage(pii.text),
      qualityScore,
      piiTypes: pii.types,
    });
  }

  // Train a reproducible BPE tokenizer on the clean corpus to get REAL token counts
  const bpeArtifact = trainBpeTokenizer(
    cleanDrafts.map((d) => d.cleanText),
    options.targetBpeVocab ?? 1024
  );
  const tokenizer = new BpeTokenizer(bpeArtifact);

  const langDist: Record<DetectedLanguage, number> = { en: 0, hi: 0, mixed: 0, other: 0 };
  const sourceDist: Record<string, number> = {};
  const splitCounts = { train: 0, val: 0, test: 0 };
  let totalTokens = 0;
  let qualitySum = 0;

  const documents: ProcessedDocument[] = cleanDrafts.map((d, idx) => {
    const tokenCount = tokenizer.encode(d.cleanText, { addBos: true, addEos: true }).length;
    totalTokens += tokenCount;
    qualitySum += d.qualityScore;
    langDist[d.language]++;

    const src = d.fact.citations[0]?.sourceLabel || d.fact.aiNote?.replace(/^Imported from /, '') || 'Manual/Local';
    sourceDist[src] = (sourceDist[src] ?? 0) + 1;

    const split = assignDeterministicSplit(`${d.fact.id}:${d.cleanText.slice(0, 48)}`);
    splitCounts[split]++;

    return {
      id: d.fact.id || `doc_${idx}`,
      topic: d.fact.topic,
      sourceLabel: src,
      originalText: d.fact.statement,
      cleanText: d.cleanText,
      language: d.language,
      qualityScore: d.qualityScore,
      tokenCount,
      piiRedacted: d.piiTypes.length > 0,
      piiTypes: d.piiTypes,
      split,
    };
  });

  // Ensure val & test are non-empty when corpus has >= 6 clean documents (strictly document-level)
  if (documents.length >= 6) {
    if (splitCounts.val === 0) {
      const target = documents[documents.length - 1];
      splitCounts[target.split]--;
      target.split = 'val';
      splitCounts.val++;
    }
    if (splitCounts.test === 0 && documents.length >= 7) {
      const target = documents[documents.length - 2];
      splitCounts[target.split]--;
      target.split = 'test';
      splitCounts.test++;
    }
  }

  const dupTotal = exactDuplicateCount + nearDuplicateCount;
  const duplicatePct = facts.length > 0 ? Number(((dupTotal / facts.length) * 100).toFixed(1)) : 0;

  return {
    versionId: `ds_${Date.now().toString(36)}`,
    createdAt: new Date().toISOString(),
    rawDocuments: facts.length,
    cleanDocuments: documents.length,
    rejectedCount: rejected.length,
    exactDuplicateCount,
    nearDuplicateCount,
    duplicatePct,
    piiRedactedCount,
    totalTokens,
    avgQualityScore: documents.length > 0 ? Math.round(qualitySum / documents.length) : 0,
    languageDistribution: langDist,
    sourceDistribution: sourceDist,
    splitCounts,
    documents,
    rejected: rejected.slice(0, 100),
    tokenizerVocabSize: bpeArtifact.vocabSize,
    tokenizerFingerprint: bpeArtifact.fingerprint,
  };
}
