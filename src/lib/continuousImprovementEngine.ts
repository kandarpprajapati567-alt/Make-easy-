import type { EvalMetrics, SavedModel, VerifiedFact } from '../types';
import {
  assignDeterministicSplit,
  computeQualityScore,
  detectLanguage,
  isCorruptedText,
  jaccardSimilarity,
  redactPii,
  stripHtmlAndBoilerplate,
} from './dataEngine';
import { computeTransparentEvalScore, measureRepetitionRatio, type ModelRegistryEntry } from './evalLab';
import { GPU_HARDWARE_PROFILES } from './modelScaling';
import {
  buildTrainingSamples,
  NeuralLanguageModel,
  WordTokenizer,
} from './neuralEngine';

export type ImprovementMethod =
  | 'continued-pretrain'
  | 'sft-finetuned'
  | 'lora-adapter'
  | 'qlora-adapter'
  | 'browser-continue-train';

export type CapabilityGapSeverity = 'high' | 'medium' | 'low';

export type CapabilityGapKind =
  | 'unmeasured-eval'
  | 'weak-tokens'
  | 'high-loss'
  | 'overfitting'
  | 'repetition'
  | 'thin-corpus'
  | 'regression-trend'
  | 'language-gap';

export interface CapabilityGap {
  id: string;
  kind: CapabilityGapKind;
  severity: CapabilityGapSeverity;
  title: string;
  evidence: string;
  metricValue?: number;
  targetThreshold?: number;
  suggestedMethod: ImprovementMethod;
  collectionQueries: string[];
}

export interface GapAnalysisResult {
  modelId: string;
  modelName: string;
  analyzedAt: string;
  shouldRetrain: boolean;
  reason: string;
  healthScore: number | null;
  gaps: CapabilityGap[];
}

export interface ImprovementDatasetRef {
  datasetId: string;
  fingerprint: string;
  createdAt: string;
  topic: string;
  rawCount: number;
  acceptedCount: number;
  rejectedCount: number;
  duplicateCount: number;
  piiRedactedCount: number;
  sourceUrls: string[];
  trainCount: number;
  newTestCount: number;
  avgQualityScore: number;
  rejectedReasons: Record<string, number>;
  sampleStatements: string[];
}

export interface PreparedImprovementDataset {
  datasetRef: ImprovementDatasetRef;
  acceptedFacts: VerifiedFact[];
  trainFacts: VerifiedFact[];
  newTestFacts: VerifiedFact[];
  rejected: Array<{ preview: string; reason: string }>;
}

export interface DualEvalMetrics {
  valLoss: number;
  valPerplexity: number;
  top1Accuracy: number;
  top5Accuracy: number;
  sampleCount: number;
  repetitionRatio: number;
  weakTokens: string[];
  evaluatedAt: string;
}

export interface PromotionPolicy {
  minNewAccGainPct: number;
  minNewLossImprovement: number;
  maxOldAccDropPct: number;
  maxOldLossIncreasePct: number;
  maxRepetitionRatio: number;
  requireMeasuredBothSets: boolean;
}

export const DEFAULT_PROMOTION_POLICY: PromotionPolicy = {
  minNewAccGainPct: 1.0,
  minNewLossImprovement: 0.05,
  maxOldAccDropPct: 3.0,
  maxOldLossIncreasePct: 8.0,
  maxRepetitionRatio: 0.45,
  requireMeasuredBothSets: true,
};

export type PromotionVerdict =
  | 'promote'
  | 'reject-regression'
  | 'reject-forgetting'
  | 'reject-insufficient-gain'
  | 'reject-repetition'
  | 'reject-unmeasured';

export interface PromotionEvaluation {
  verdict: PromotionVerdict;
  passed: boolean;
  summary: string;
  reasons: string[];
  forgettingDetected: boolean;
  regressionDetected: boolean;
  oldSetDeltas: {
    accDeltaPct: number | null;
    lossDelta: number | null;
    lossIncreasePct: number | null;
    repDelta: number | null;
  };
  newSetDeltas: {
    accDeltaPct: number | null;
    lossDelta: number | null;
    lossIncreasePct: number | null;
    repDelta: number | null;
  };
}

export interface MethodRecommendation {
  method: ImprovementMethod;
  label: string;
  rationale: string;
  requiresGpuWorker: boolean;
  precisionHint: 'bf16' | 'fp16' | 'qlora-4bit' | 'fp32-browser';
  suggestedLr: number;
  estimatedVramNote: string;
  alternatives: ImprovementMethod[];
}

export interface PreservedModelSnapshot {
  snapshotId: string;
  modelId: string;
  modelName: string;
  version: number;
  createdAt: string;
  reason: string;
  metricsSummary: {
    valLoss?: number;
    top1Accuracy?: number;
    repetitionRatio?: number;
    qualityScore?: number;
  };
  modelData: SavedModel;
  driveBackupId?: string;
}

export interface ImprovementCycleRecord {
  cycleId: string;
  modelId: string;
  modelName: string;
  baselineVersion: number;
  candidateVersion: number;
  candidateModelId?: string;
  snapshotId?: string;
  method: ImprovementMethod;
  executionTarget: 'browser-local' | 'colab-gpu-worker';
  status: 'promoted' | 'rejected' | 'queued-gpu' | 'rolled-back' | 'failed';
  startedAt: string;
  completedAt: string;
  detectedGapIds: string[];
  detectedGapTitles: string[];
  datasetRef: ImprovementDatasetRef | null;
  oldTestBaseline: DualEvalMetrics | null;
  oldTestCandidate: DualEvalMetrics | null;
  newTestBaseline: DualEvalMetrics | null;
  newTestCandidate: DualEvalMetrics | null;
  promotion: PromotionEvaluation | null;
  policy: PromotionPolicy;
  workerJobId?: string;
  driveBackupStatus?: string;
  notes: string;
}

export const IMPROVEMENT_METHOD_META: Record<
  ImprovementMethod,
  { label: string; shortDesc: string; requiresGpuWorker: boolean; defaultLr: number }
> = {
  'browser-continue-train': {
    label: 'Browser Continue-Train',
    shortDesc: 'Real in-browser Adam continuation on small SavedModels with frozen dual-set eval.',
    requiresGpuWorker: false,
    defaultLr: 0.008,
  },
  'lora-adapter': {
    label: 'LoRA Adapter',
    shortDesc: 'Low-rank adapter updates (~1–2% trainable weights) to reduce forgetting on Colab GPU.',
    requiresGpuWorker: true,
    defaultLr: 2e-4,
  },
  'qlora-adapter': {
    label: '4-bit QLoRA',
    shortDesc: 'Memory-efficient 4-bit quantized base + LoRA adapters for larger models on free T4 GPU.',
    requiresGpuWorker: true,
    defaultLr: 1.5e-4,
  },
  'sft-finetuned': {
    label: 'Supervised Fine-Tuning (SFT)',
    shortDesc: 'Instruction/Q&A fine-tuning on verified, clean examples using a Colab GPU worker.',
    requiresGpuWorker: true,
    defaultLr: 5e-5,
  },
  'continued-pretrain': {
    label: 'Continued Pretraining',
    shortDesc: 'Broad domain knowledge expansion from the previous checkpoint on larger clean corpora.',
    requiresGpuWorker: true,
    defaultLr: 1e-4,
  },
};

export function computeContentHash(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, '0');
}

function roundTo(val: number, decimals = 4): number {
  const f = 10 ** decimals;
  return Math.round(val * f) / f;
}

function shingleSet(text: string): Set<string> {
  const words = text.toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
  const set = new Set<string>();
  if (words.length <= 3) {
    for (const w of words) set.add(w);
    return set;
  }
  for (let i = 0; i <= words.length - 3; i++) {
    set.add(`${words[i]} ${words[i + 1]} ${words[i + 2]}`);
  }
  return set;
}

/**
 * Identifies measurable knowledge and capability gaps from real evaluation metrics,
 * round history, corpus coverage, and generation repetition.
 * Explicitly warns against blind retraining when no measurable gap exists.
 */
export function identifyCapabilityGaps(params: {
  model: SavedModel;
  registryEntry?: ModelRegistryEntry;
  facts: VerifiedFact[];
  topicQuery?: string;
  maxQueries?: number;
}): GapAnalysisResult {
  const { model, registryEntry, facts } = params;
  const maxQueries = params.maxQueries ?? 6;
  const topic = (params.topicQuery || model.topic || model.name || 'general').trim();
  const gaps: CapabilityGap[] = [];
  const now = new Date().toISOString();

  const latestEval = registryEntry?.latestEval;
  const valLoss = typeof model.valLoss === 'number' ? model.valLoss : latestEval?.valLoss;
  const top1Acc =
    typeof model.top1Accuracy === 'number' ? model.top1Accuracy : latestEval?.top1Accuracy;
  const trainLoss =
    typeof model.finalLoss === 'number' ? model.finalLoss : latestEval?.trainLoss;
  const sampleText = model.sampleOutputs?.[0] || '';
  const repRatio = sampleText
    ? measureRepetitionRatio(sampleText)
    : latestEval?.repetitionRatio;

  const isLargeModel = model.parameterCount >= 1_000_000;
  const baseMethod: ImprovementMethod = isLargeModel
    ? model.parameterCount >= 500_000_000
      ? 'qlora-adapter'
      : 'lora-adapter'
    : 'browser-continue-train';

  const hasValLoss = typeof valLoss === 'number' && Number.isFinite(valLoss);
  const hasTop1 = typeof top1Acc === 'number' && Number.isFinite(top1Acc);

  let healthScore: number | null = null;
  if (hasValLoss || hasTop1) {
    const scored = computeTransparentEvalScore({
      valLoss: hasValLoss ? valLoss : undefined,
      trainLoss,
      top1Accuracy: hasTop1 ? top1Acc : undefined,
      repetitionRatio: typeof repRatio === 'number' ? repRatio : undefined,
      leakFreeSplit: latestEval?.leakFreeSplit ?? false,
      hasNonEmptyOutput: Boolean(sampleText.trim()),
    });
    healthScore = scored.score;
  }

  // 1. Missing held-out evaluation
  if (!hasValLoss && !hasTop1) {
    gaps.push({
      id: `gap_unmeasured_${model.id}`,
      kind: 'unmeasured-eval',
      severity: 'high',
      title: 'Missing held-out evaluation metrics',
      evidence: 'No validation loss or Top-1 accuracy is recorded. Measure before upgrading.',
      suggestedMethod: baseMethod,
      collectionQueries: [topic],
    });
  }

  // 2. High held-out loss
  if (hasValLoss && valLoss > 2.6) {
    gaps.push({
      id: `gap_loss_${model.id}`,
      kind: 'high-loss',
      severity: valLoss > 4.0 ? 'high' : 'medium',
      title: 'Elevated held-out loss',
      evidence: `Held-out loss is ${valLoss.toFixed(3)} (target ≤ 2.600). Model struggles to generalize.`,
      metricValue: roundTo(valLoss, 3),
      targetThreshold: 2.6,
      suggestedMethod: isLargeModel ? 'continued-pretrain' : 'browser-continue-train',
      collectionQueries: [`${topic} fundamentals overview`, `${topic} key concepts`],
    });
  }

  // 3. Overfitting (valLoss >> trainLoss)
  if (
    hasValLoss &&
    typeof trainLoss === 'number' &&
    trainLoss > 0 &&
    valLoss > trainLoss * 1.55 &&
    valLoss - trainLoss > 0.45
  ) {
    gaps.push({
      id: `gap_overfit_${model.id}`,
      kind: 'overfitting',
      severity: 'high',
      title: 'Generalization gap (overfitting)',
      evidence: `Val loss (${valLoss.toFixed(3)}) is substantially above train loss (${trainLoss.toFixed(3)}). Needs diverse new data rather than repeating old epochs.`,
      metricValue: roundTo(valLoss - trainLoss, 3),
      targetThreshold: 0.45,
      suggestedMethod: isLargeModel ? 'lora-adapter' : 'browser-continue-train',
      collectionQueries: [`${topic} examples applications`, `${topic} comparison analysis`],
    });
  }

  // 4. Weak tokens identified during evaluation
  const weakTokens = (model.weakTokens ?? []).filter((t) => t.trim().length >= 3);
  if (weakTokens.length > 0) {
    const preview = weakTokens.slice(0, 4).join(', ');
    gaps.push({
      id: `gap_weak_${model.id}`,
      kind: 'weak-tokens',
      severity: weakTokens.length >= 4 ? 'high' : 'medium',
      title: `Weak prediction tokens (${weakTokens.length})`,
      evidence: `Highest per-token loss observed on: ${preview}.`,
      metricValue: weakTokens.length,
      targetThreshold: 0,
      suggestedMethod: isLargeModel ? 'lora-adapter' : 'browser-continue-train',
      collectionQueries: weakTokens.slice(0, 3).map((tok) => `${topic} ${tok}`),
    });
  }

  // 5. Generation repetition
  if (typeof repRatio === 'number' && repRatio > 0.25) {
    gaps.push({
      id: `gap_rep_${model.id}`,
      kind: 'repetition',
      severity: repRatio > 0.45 ? 'high' : 'medium',
      title: 'Output repetition detected',
      evidence: `Sample bigram repetition ratio is ${(repRatio * 100).toFixed(1)}% (target ≤ 25%).`,
      metricValue: roundTo(repRatio, 3),
      targetThreshold: 0.25,
      suggestedMethod: isLargeModel ? 'sft-finetuned' : 'browser-continue-train',
      collectionQueries: [`${topic} detailed explanation`],
    });
  }

  // 6. Thin verified corpus coverage
  const approvedTopicFacts = facts.filter(
    (f) => f.approved && f.status !== 'conflict' && (!topic || f.topic.toLowerCase().includes(topic.toLowerCase()) || facts.length < 25)
  );
  if (approvedTopicFacts.length < 18) {
    gaps.push({
      id: `gap_corpus_${model.id}`,
      kind: 'thin-corpus',
      severity: approvedTopicFacts.length < 8 ? 'high' : 'medium',
      title: 'Thin verified training corpus',
      evidence: `Only ${approvedTopicFacts.length} approved non-conflicting facts cover "${topic}" (target ≥ 18).`,
      metricValue: approvedTopicFacts.length,
      targetThreshold: 18,
      suggestedMethod: isLargeModel ? 'continued-pretrain' : 'browser-continue-train',
      collectionQueries: [topic, `${topic} history and recent research`],
    });
  }

  // 7. Regression trend in round history
  const rounds = model.roundHistory ?? [];
  if (rounds.length >= 2) {
    const prev = rounds[rounds.length - 2];
    const last = rounds[rounds.length - 1];
    if (last.valLoss > prev.valLoss + 0.08 || last.top1Accuracy + 2 < prev.top1Accuracy) {
      gaps.push({
        id: `gap_trend_${model.id}`,
        kind: 'regression-trend',
        severity: 'high',
        title: 'Recent round regression trend',
        evidence: `Last round moved valLoss ${prev.valLoss.toFixed(3)} → ${last.valLoss.toFixed(3)} and Top-1 ${prev.top1Accuracy.toFixed(1)}% → ${last.top1Accuracy.toFixed(1)}%.`,
        metricValue: roundTo(last.valLoss - prev.valLoss, 3),
        targetThreshold: 0,
        suggestedMethod: isLargeModel ? 'lora-adapter' : 'browser-continue-train',
        collectionQueries: (last.weakTokens ?? []).slice(0, 2).map((w) => `${topic} ${w}`),
      });
    }
  }

  // 8. Language coverage gap (if Hindi/Hinglish corpus is under-represented)
  const mentionsHindi = /hindi|hinglish|multilingual|भारत|हिन्दी/i.test(
    `${model.name} ${model.topic}`
  );
  if (mentionsHindi) {
    const hiCount = approvedTopicFacts.filter((f) => {
      const lang = detectLanguage(f.statement);
      return lang === 'hi' || lang === 'mixed';
    }).length;
    if (hiCount < 5) {
      gaps.push({
        id: `gap_lang_${model.id}`,
        kind: 'language-gap',
        severity: 'medium',
        title: 'Low Hindi / Hinglish coverage',
        evidence: `Model targets multilingual/Hindi usage, but only ${hiCount} approved Hindi/mixed facts were found.`,
        metricValue: hiCount,
        targetThreshold: 5,
        suggestedMethod: isLargeModel ? 'sft-finetuned' : 'browser-continue-train',
        collectionQueries: [`${topic} hindi explanation`],
      });
    }
  }

  // Deduplicate collection queries and sort gaps by severity
  const sevRank: Record<CapabilityGapSeverity, number> = { high: 0, medium: 1, low: 2 };
  const sortedGaps = gaps
    .map((g) => ({
      ...g,
      collectionQueries: Array.from(new Set(g.collectionQueries.map((q) => q.trim()).filter(Boolean))).slice(
        0,
        maxQueries
      ),
    }))
    .sort((a, b) => sevRank[a.severity] - sevRank[b.severity]);

  const shouldRetrain = sortedGaps.length > 0;
  const reason = shouldRetrain
    ? `Detected ${sortedGaps.length} measurable capability gap${sortedGaps.length === 1 ? '' : 's'} warranting targeted data collection and evaluation-gated improvement.`
    : 'No measurable capability gap detected on current metrics. Avoid blind daily retraining until new evaluation failures or new domain requirements appear.';

  return {
    modelId: model.id,
    modelName: model.name,
    analyzedAt: now,
    shouldRetrain,
    reason,
    healthScore,
    gaps: sortedGaps,
  };
}

/**
 * Recommends the safest, hardware-realistic training method for an improvement cycle.
 * Never claims full scratch retraining of large models fits on a free T4 GPU.
 */
export function selectImprovementMethod(params: {
  model: SavedModel;
  gaps: CapabilityGap[];
  gpuId?: string;
  preferredMethod?: ImprovementMethod;
}): MethodRecommendation {
  const { model, gaps, gpuId = 't4-16', preferredMethod } = params;
  const gpu = GPU_HARDWARE_PROFILES.find((g) => g.id === gpuId) ?? GPU_HARDWARE_PROFILES[1];
  const paramsCount = model.parameterCount || 0;
  const hasGapKind = (k: CapabilityGapKind) => gaps.some((g) => g.kind === k);

  let method: ImprovementMethod;
  let rationale: string;

  if (preferredMethod) {
    method = preferredMethod;
    rationale = `Selected manually by user (${IMPROVEMENT_METHOD_META[method].label}).`;
  } else if (paramsCount < 1_000_000 && gpu.id === 'cpu') {
    method = 'browser-continue-train';
    rationale =
      'Small browser-native model runs honestly in-browser with full old/new test set evaluation.';
  } else if (paramsCount >= 500_000_000) {
    method = 'qlora-adapter';
    rationale = `Model has ${(paramsCount / 1e6).toFixed(0)}M params. 4-bit QLoRA minimizes VRAM and catastrophic forgetting on ${gpu.label}.`;
  } else if (hasGapKind('repetition') || hasGapKind('language-gap')) {
    method = paramsCount >= 1_000_000 ? 'sft-finetuned' : 'browser-continue-train';
    rationale =
      method === 'sft-finetuned'
        ? 'Format, language, and repetition gaps respond best to targeted SFT on curated examples.'
        : 'Runs targeted continuation in-browser with anti-repetition evaluation.';
  } else if (hasGapKind('weak-tokens') || hasGapKind('overfitting') || hasGapKind('regression-trend')) {
    method = paramsCount >= 1_000_000 ? 'lora-adapter' : 'browser-continue-train';
    rationale =
      method === 'lora-adapter'
        ? 'LoRA keeps base weights frozen and adapts low-rank matrices to limit catastrophic forgetting.'
        : 'Runs conservative low-learning-rate continuation in-browser with replay protection.';
  } else if (paramsCount >= 1_000_000 && gpu.vramGb >= 22) {
    method = 'continued-pretrain';
    rationale = `${gpu.label} (${gpu.vramGb} GB VRAM) supports continued pretraining from the previous checkpoint for broad domain expansion.`;
  } else if (paramsCount >= 1_000_000) {
    method = 'lora-adapter';
    rationale = `LoRA adapter tuning fits comfortably inside ${gpu.label} (${gpu.vramGb} GB VRAM) while preserving prior capabilities.`;
  } else {
    method = 'browser-continue-train';
    rationale =
      'Compact SavedModel can execute genuine continued training directly in the browser with dual held-out evaluation.';
  }

  const precisionHint: MethodRecommendation['precisionHint'] =
    method === 'browser-continue-train'
      ? 'fp32-browser'
      : method === 'qlora-adapter'
        ? 'qlora-4bit'
        : gpu.supportsBf16
          ? 'bf16'
          : 'fp16';

  const estimatedVramNote =
    method === 'browser-continue-train'
      ? 'Runs in browser RAM (zero GPU required).'
      : method === 'qlora-adapter'
        ? `Requires Colab GPU worker (${gpu.label} recommended for 4-bit base + adapter).`
        : method === 'lora-adapter'
          ? `Requires Colab GPU worker (~2–8 GB VRAM typical for <1B adapter tuning).`
          : `Requires Colab GPU worker (${gpu.vramGb >= 15 ? 'check VRAM before dispatch' : 'GPU required'}).`;

  const allMethods: ImprovementMethod[] = [
    'browser-continue-train',
    'lora-adapter',
    'qlora-adapter',
    'sft-finetuned',
    'continued-pretrain',
  ];

  return {
    method,
    label: IMPROVEMENT_METHOD_META[method].label,
    rationale,
    requiresGpuWorker: IMPROVEMENT_METHOD_META[method].requiresGpuWorker,
    precisionHint,
    suggestedLr: IMPROVEMENT_METHOD_META[method].defaultLr,
    estimatedVramNote,
    alternatives: allMethods.filter((m) => m !== method),
  };
}

/**
 * Cleans, redacts PII, verifies quality, deduplicates against both the existing corpus
 * and itself (exact + 3-word shingle Jaccard near-dup), and builds a leak-free split
 * separating new training facts from a fresh held-out NEW test set.
 */
export function prepareImprovementDataset(params: {
  existingFacts: VerifiedFact[];
  incomingFacts: VerifiedFact[];
  topic: string;
  minQualityScore?: number;
  minConfidence?: number;
  nearDupThreshold?: number;
}): PreparedImprovementDataset {
  const {
    existingFacts,
    incomingFacts,
    topic,
    minQualityScore = 35,
    minConfidence = 40,
    nearDupThreshold = 0.78,
  } = params;

  const existingExact = new Set<string>();
  const existingShingles: Set<string>[] = [];

  for (const f of existingFacts) {
    const clean = stripHtmlAndBoilerplate(f.statement || '').toLowerCase();
    if (!clean) continue;
    existingExact.add(clean);
    existingShingles.push(shingleSet(clean));
  }

  const rejected: Array<{ preview: string; reason: string }> = [];
  const rejectedReasons: Record<string, number> = {};
  const addReject = (reason: string, preview: string) => {
    rejectedReasons[reason] = (rejectedReasons[reason] ?? 0) + 1;
    if (rejected.length < 40) rejected.push({ preview: preview.slice(0, 90), reason });
  };

  let duplicateCount = 0;
  let piiRedactedCount = 0;
  let qualitySum = 0;
  const sourceUrlsSet = new Set<string>();
  const acceptedFacts: VerifiedFact[] = [];

  for (const rawFact of incomingFacts) {
    if (rawFact.status === 'conflict') {
      addReject('conflict', rawFact.statement || '');
      continue;
    }
    if (rawFact.confidence < minConfidence) {
      addReject('low-confidence', rawFact.statement || '');
      continue;
    }

    const cleanedRaw = stripHtmlAndBoilerplate(rawFact.statement || '');
    if (!cleanedRaw || cleanedRaw.length < 20) {
      addReject('too-short', cleanedRaw || rawFact.statement || '');
      continue;
    }
    if (isCorruptedText(cleanedRaw)) {
      addReject('corrupted', cleanedRaw);
      continue;
    }

    const pii = redactPii(cleanedRaw);
    if (pii.types.length > 0) piiRedactedCount += 1;

    const exactKey = pii.text.toLowerCase();
    if (existingExact.has(exactKey)) {
      duplicateCount += 1;
      addReject('exact-duplicate', pii.text);
      continue;
    }

    const sh = shingleSet(pii.text);
    const isNearDup = existingShingles.some(
      (prev) => jaccardSimilarity(sh, prev) >= nearDupThreshold
    );
    if (isNearDup) {
      duplicateCount += 1;
      addReject('near-duplicate', pii.text);
      continue;
    }

    const isVerified = rawFact.status === 'verified' && rawFact.distinctSources >= 2;
    const qScore = computeQualityScore(pii.text, pii.types.length, isVerified);
    if (qScore < minQualityScore) {
      addReject('low-quality', pii.text);
      continue;
    }

    existingExact.add(exactKey);
    existingShingles.push(sh);
    qualitySum += qScore;
    for (const c of rawFact.citations ?? []) {
      if (c.url) sourceUrlsSet.add(c.url);
    }

    acceptedFacts.push({
      ...rawFact,
      statement: pii.text,
      approved: true,
    });
  }

  // Deterministic leak-free split into trainFacts vs newTestFacts
  const trainFacts: VerifiedFact[] = [];
  const newTestFacts: VerifiedFact[] = [];

  for (const f of acceptedFacts) {
    const bucket = assignDeterministicSplit(`imp:${f.id}:${f.statement.slice(0, 48)}`);
    if (bucket === 'test' || bucket === 'val') {
      newTestFacts.push(f);
    } else {
      trainFacts.push(f);
    }
  }

  // Guarantee non-empty newTestFacts when at least 3 new verified facts exist
  if (acceptedFacts.length >= 3 && newTestFacts.length === 0) {
    const moved = trainFacts.pop();
    if (moved) newTestFacts.push(moved);
  }
  if (acceptedFacts.length >= 3 && trainFacts.length === 0) {
    const moved = newTestFacts.pop();
    if (moved) trainFacts.push(moved);
  }

  const fingerprintSeed = acceptedFacts
    .map((f) => `${f.id}:${f.statement}`)
    .sort()
    .join('\n');
  const fingerprint = `impds_${computeContentHash(fingerprintSeed || `${topic}:empty`)}`;
  const now = new Date().toISOString();

  return {
    datasetRef: {
      datasetId: `${fingerprint}_${Date.now().toString(36)}`,
      fingerprint,
      createdAt: now,
      topic,
      rawCount: incomingFacts.length,
      acceptedCount: acceptedFacts.length,
      rejectedCount: incomingFacts.length - acceptedFacts.length,
      duplicateCount,
      piiRedactedCount,
      sourceUrls: Array.from(sourceUrlsSet).slice(0, 30),
      trainCount: trainFacts.length,
      newTestCount: newTestFacts.length,
      avgQualityScore:
        acceptedFacts.length > 0 ? Math.round(qualitySum / acceptedFacts.length) : 0,
      rejectedReasons,
      sampleStatements: acceptedFacts.slice(0, 4).map((f) => f.statement),
    },
    acceptedFacts,
    trainFacts,
    newTestFacts,
    rejected,
  };
}

/**
 * Selects a deterministic frozen OLD test set from existing approved facts
 * so baseline and candidate models are compared on the exact same prior examples.
 */
export function buildFrozenTestCorpus(
  existingFacts: VerifiedFact[],
  maxItems = 12
): VerifiedFact[] {
  const usable = existingFacts.filter(
    (f) => f.approved && f.status !== 'conflict' && f.statement.trim().length >= 20
  );
  if (usable.length === 0) return [];
  const heldOut = usable.filter(
    (f) => assignDeterministicSplit(`oldtest:${f.id}:${f.statement.slice(0, 40)}`) === 'test'
  );
  const picked = heldOut.length >= 2 ? heldOut : usable.slice(-Math.min(maxItems, Math.max(2, Math.ceil(usable.length * 0.25))));
  return picked.slice(0, maxItems);
}

/**
 * Runs genuine forward evaluation of a NeuralLanguageModel on a specific fact corpus.
 */
export function evaluateModelOnCorpus(
  engine: NeuralLanguageModel,
  facts: VerifiedFact[],
  seedPrompt?: string
): DualEvalMetrics {
  const text = facts
    .map((f) => f.statement.trim())
    .filter(Boolean)
    .join('\n');
  const samples = text ? buildTrainingSamples(text, engine.tokenizer, engine.contextLen) : [];
  const metrics: EvalMetrics = engine.evaluate(samples, 0);

  const fallbackSeed =
    seedPrompt?.trim() ||
    engine.tokenizer.vocab.find((w) => w.length >= 4 && !w.startsWith('<')) ||
    'the';
  const generated =
    samples.length > 0 ? engine.generateText(fallbackSeed, 24, 0.05) : '';
  const repetitionRatio = generated ? measureRepetitionRatio(generated) : 0;

  return {
    valLoss: metrics.valLoss,
    valPerplexity: metrics.valPerplexity,
    top1Accuracy: metrics.top1Accuracy,
    top5Accuracy: metrics.top5Accuracy,
    sampleCount: metrics.valSampleCount,
    repetitionRatio,
    weakTokens: metrics.weakTokens,
    evaluatedAt: new Date().toISOString(),
  };
}

/**
 * Strictly gates model promotion by comparing BEFORE vs AFTER metrics
 * on BOTH the frozen OLD test set (detecting catastrophic forgetting)
 * and the fresh NEW test set (verifying measurable improvement).
 */
export function evaluateCandidateComparison(params: {
  oldBaseline: DualEvalMetrics | null;
  oldCandidate: DualEvalMetrics | null;
  newBaseline: DualEvalMetrics | null;
  newCandidate: DualEvalMetrics | null;
  policy?: PromotionPolicy;
}): PromotionEvaluation {
  const policy = params.policy ?? DEFAULT_PROMOTION_POLICY;
  const { oldBaseline, oldCandidate, newBaseline, newCandidate } = params;

  const hasOld =
    Boolean(oldBaseline && oldBaseline.sampleCount > 0) &&
    Boolean(oldCandidate && oldCandidate.sampleCount > 0);
  const hasNew =
    Boolean(newBaseline && newBaseline.sampleCount > 0) &&
    Boolean(newCandidate && newCandidate.sampleCount > 0);

  const calcDeltas = (b: DualEvalMetrics | null, c: DualEvalMetrics | null) => {
    if (!b || !c || b.sampleCount === 0 || c.sampleCount === 0) {
      return { accDeltaPct: null, lossDelta: null, lossIncreasePct: null, repDelta: null };
    }
    const lossDelta = roundTo(c.valLoss - b.valLoss, 4);
    const lossIncreasePct =
      b.valLoss > 0 ? roundTo(((c.valLoss - b.valLoss) / b.valLoss) * 100, 2) : null;
    return {
      accDeltaPct: roundTo(c.top1Accuracy - b.top1Accuracy, 2),
      lossDelta,
      lossIncreasePct,
      repDelta: roundTo(c.repetitionRatio - b.repetitionRatio, 3),
    };
  };

  const oldSetDeltas = calcDeltas(oldBaseline, oldCandidate);
  const newSetDeltas = calcDeltas(newBaseline, newCandidate);

  if (policy.requireMeasuredBothSets && (!hasOld || !hasNew)) {
    const missing: string[] = [];
    if (!hasOld) missing.push('OLD held-out test set');
    if (!hasNew) missing.push('NEW held-out test set');
    return {
      verdict: 'reject-unmeasured',
      passed: false,
      summary: `Cannot promote: missing measured evaluation on ${missing.join(' and ')}.`,
      reasons: [
        'Promotion requires real measured metrics on both old and new held-out test sets.',
      ],
      forgettingDetected: false,
      regressionDetected: false,
      oldSetDeltas,
      newSetDeltas,
    };
  }

  const reasons: string[] = [];
  let forgettingDetected = false;
  let regressionDetected = false;

  // Check catastrophic forgetting on OLD test set
  if (hasOld && oldSetDeltas.accDeltaPct !== null && oldSetDeltas.lossIncreasePct !== null) {
    if (oldSetDeltas.accDeltaPct < -policy.maxOldAccDropPct) {
      forgettingDetected = true;
      reasons.push(
        `Old test accuracy dropped ${Math.abs(oldSetDeltas.accDeltaPct).toFixed(1)}% (limit: ${policy.maxOldAccDropPct.toFixed(1)}%).`
      );
    }
    if (oldSetDeltas.lossIncreasePct > policy.maxOldLossIncreasePct) {
      forgettingDetected = true;
      reasons.push(
        `Old test loss increased ${oldSetDeltas.lossIncreasePct.toFixed(1)}% (limit: ${policy.maxOldLossIncreasePct.toFixed(1)}%).`
      );
    }
  }

  if (forgettingDetected) {
    return {
      verdict: 'reject-forgetting',
      passed: false,
      summary: 'Rejected: catastrophic forgetting detected on old held-out test set.',
      reasons,
      forgettingDetected: true,
      regressionDetected: false,
      oldSetDeltas,
      newSetDeltas,
    };
  }

  // Check regression on NEW test set
  if (hasNew && newSetDeltas.accDeltaPct !== null && newSetDeltas.lossDelta !== null) {
    if (newSetDeltas.lossDelta > 0.05 || (newSetDeltas.accDeltaPct < -0.5 && newSetDeltas.lossDelta >= 0)) {
      regressionDetected = true;
      reasons.push(
        `New test set regressed (loss Δ ${newSetDeltas.lossDelta >= 0 ? '+' : ''}${newSetDeltas.lossDelta.toFixed(3)}, acc Δ ${newSetDeltas.accDeltaPct >= 0 ? '+' : ''}${newSetDeltas.accDeltaPct.toFixed(1)}%).`
      );
    }
  }

  if (regressionDetected) {
    return {
      verdict: 'reject-regression',
      passed: false,
      summary: 'Rejected: regression detected on new held-out test set.',
      reasons,
      forgettingDetected: false,
      regressionDetected: true,
      oldSetDeltas,
      newSetDeltas,
    };
  }

  // Check repetition ceiling degradation
  if (
    newCandidate &&
    newBaseline &&
    newCandidate.repetitionRatio > policy.maxRepetitionRatio &&
    newCandidate.repetitionRatio > newBaseline.repetitionRatio + 0.05
  ) {
    return {
      verdict: 'reject-repetition',
      passed: false,
      summary: `Rejected: output repetition climbed to ${(newCandidate.repetitionRatio * 100).toFixed(0)}% (limit ${(policy.maxRepetitionRatio * 100).toFixed(0)}%).`,
      reasons: [
        `Repetition increased from ${(newBaseline.repetitionRatio * 100).toFixed(0)}% to ${(newCandidate.repetitionRatio * 100).toFixed(0)}%.`,
      ],
      forgettingDetected: false,
      regressionDetected: false,
      oldSetDeltas,
      newSetDeltas,
    };
  }

  // Verify measurable gain on NEW test set
  const accGain = newSetDeltas.accDeltaPct ?? 0;
  const lossImprovement = newSetDeltas.lossDelta !== null ? -newSetDeltas.lossDelta : 0;
  const metAccGain = accGain >= policy.minNewAccGainPct;
  const metLossGain = lossImprovement >= policy.minNewLossImprovement;

  if (!metAccGain && !metLossGain) {
    return {
      verdict: 'reject-insufficient-gain',
      passed: false,
      summary: 'Rejected: candidate did not achieve measurable gain on the new test set.',
      reasons: [
        `New acc Δ ${accGain >= 0 ? '+' : ''}${accGain.toFixed(1)}% (need ≥ +${policy.minNewAccGainPct.toFixed(1)}%) and loss improvement ${lossImprovement.toFixed(3)} (need ≥ ${policy.minNewLossImprovement.toFixed(3)}).`,
      ],
      forgettingDetected: false,
      regressionDetected: false,
      oldSetDeltas,
      newSetDeltas,
    };
  }

  const positiveNotes: string[] = [];
  if (metLossGain) positiveNotes.push(`new loss improved by ${lossImprovement.toFixed(3)}`);
  if (metAccGain) positiveNotes.push(`new Top-1 acc +${accGain.toFixed(1)}%`);
  if (oldSetDeltas.lossDelta !== null) {
    positiveNotes.push(
      `old loss Δ ${oldSetDeltas.lossDelta >= 0 ? '+' : ''}${oldSetDeltas.lossDelta.toFixed(3)}`
    );
  }

  return {
    verdict: 'promote',
    passed: true,
    summary: `Promoted: ${positiveNotes.join(' · ')} with no forgetting detected.`,
    reasons: positiveNotes,
    forgettingDetected: false,
    regressionDetected: false,
    oldSetDeltas,
    newSetDeltas,
  };
}

/**
 * Deep-clones a working SavedModel before any upgrade or continued training run.
 */
export function createCheckpointSnapshot(
  model: SavedModel,
  reason: string,
  driveBackupId?: string
): PreservedModelSnapshot {
  const cloned = JSON.parse(JSON.stringify(model)) as SavedModel;
  const sample = model.sampleOutputs?.[0] || '';
  return {
    snapshotId: `snap_${model.id}_v${model.version ?? 1}_${Date.now().toString(36)}`,
    modelId: model.id,
    modelName: model.name,
    version: model.version ?? 1,
    createdAt: new Date().toISOString(),
    reason,
    metricsSummary: {
      valLoss: model.valLoss,
      top1Accuracy: model.top1Accuracy,
      repetitionRatio: sample ? measureRepetitionRatio(sample) : undefined,
    },
    modelData: cloned,
    driveBackupId,
  };
}

/**
 * Restores a deep-cloned SavedModel from a preserved checkpoint snapshot.
 */
export function restoreModelFromSnapshot(snapshot: PreservedModelSnapshot): SavedModel {
  return JSON.parse(JSON.stringify(snapshot.modelData)) as SavedModel;
}

export interface BrowserCycleOutcome {
  candidateModel: SavedModel;
  oldTestBaseline: DualEvalMetrics;
  oldTestCandidate: DualEvalMetrics;
  newTestBaseline: DualEvalMetrics;
  newTestCandidate: DualEvalMetrics;
  promotion: PromotionEvaluation;
  stepsExecuted: number;
  finalTrainLoss: number;
}

/**
 * Executes a real in-browser continued training improvement cycle on a SavedModel:
 * 1. Measures baseline on frozen OLD test set + fresh NEW test set.
 * 2. Expands tokenizer preserving existing token IDs & weights.
 * 3. Trains on new trainFacts + optional anti-forgetting replay buffer.
 * 4. Measures candidate on the exact same OLD + NEW test sets.
 * 5. Applies strict promotion & catastrophic forgetting gates.
 */
export function runBrowserImprovementCycle(params: {
  baseModel: SavedModel;
  trainFacts: VerifiedFact[];
  oldTestFacts: VerifiedFact[];
  newTestFacts: VerifiedFact[];
  replayFacts?: VerifiedFact[];
  epochs?: number;
  learningRate?: number;
  policy?: PromotionPolicy;
  seed?: number;
}): BrowserCycleOutcome {
  const {
    baseModel,
    trainFacts,
    oldTestFacts,
    newTestFacts,
    replayFacts = [],
    epochs = 4,
    learningRate = 0.01,
    policy = DEFAULT_PROMOTION_POLICY,
    seed = 2025,
  } = params;

  const baseEngine = NeuralLanguageModel.fromSavedModel(baseModel);
  const oldTestBaseline = evaluateModelOnCorpus(baseEngine, oldTestFacts);
  const newTestBaseline = evaluateModelOnCorpus(baseEngine, newTestFacts);

  const combinedTrainFacts = [...trainFacts, ...replayFacts];
  const trainCorpusText = combinedTrainFacts
    .map((f) => f.statement.trim())
    .filter(Boolean)
    .join('\n');

  const candidateEngine = NeuralLanguageModel.continueFromSavedModel(
    baseModel,
    trainCorpusText,
    Math.max(4096, baseModel.vocabSize + 512),
    seed
  );

  // Also measure newTestBaseline with expanded tokenizer so comparisons are fair on vocab
  // (existing tokens preserve exact IDs; OOV tokens in base still map to <UNK>)
  const trainSamples = buildTrainingSamples(
    trainCorpusText,
    candidateEngine.tokenizer,
    candidateEngine.contextLen
  );
  if (trainSamples.length === 0) {
    throw new Error('No training token windows could be constructed from the new training facts.');
  }

  const batchSize = Math.max(4, Math.min(24, Math.ceil(trainSamples.length / 4)));
  const stepsPerEpoch = Math.max(1, Math.ceil(trainSamples.length / batchSize));
  const totalSteps = Math.min(160, stepsPerEpoch * Math.max(1, epochs));
  let finalTrainLoss = 0;

  for (let step = 0; step < totalSteps; step++) {
    const start = (step * batchSize) % trainSamples.length;
    const batch = trainSamples.slice(start, start + batchSize);
    finalTrainLoss = candidateEngine.trainBatch(batch.length > 0 ? batch : trainSamples, learningRate);
  }

  const oldTestCandidate = evaluateModelOnCorpus(candidateEngine, oldTestFacts);
  const newTestCandidate = evaluateModelOnCorpus(candidateEngine, newTestFacts);
  const promotion = evaluateCandidateComparison({
    oldBaseline: oldTestBaseline,
    oldCandidate: oldTestCandidate,
    newBaseline: newTestBaseline,
    newCandidate: newTestCandidate,
    policy,
  });

  const sampleSeed =
    candidateEngine.tokenizer.vocab.find((w) => w.length >= 4 && !w.startsWith('<')) || 'the';
  const sampleOutput = candidateEngine.generateText(sampleSeed, 24, 0.45);
  const weights = candidateEngine.serializeWeights(4);
  const tokJson = candidateEngine.tokenizer.toJSON();
  const nextVersion = (baseModel.version ?? 1) + 1;

  const candidateModel: SavedModel = {
    ...baseModel,
    id: `model_imp_${Date.now().toString(36)}`,
    parentModelId: baseModel.id,
    version: nextVersion,
    parameterCount: candidateEngine.getParameterCount(),
    vocabSize: candidateEngine.vocabSize,
    finalLoss: roundTo(finalTrainLoss, 4),
    finalPerplexity: roundTo(Math.exp(Math.min(10, finalTrainLoss)), 2),
    trainingSteps: (baseModel.trainingSteps ?? 0) + totalSteps,
    epochsCompleted: (baseModel.epochsCompleted ?? 0) + epochs,
    datasetFactCount: (baseModel.datasetFactCount ?? 0) + trainFacts.length,
    datasetWordCount:
      (baseModel.datasetWordCount ?? 0) +
      trainCorpusText.split(/\s+/).filter(Boolean).length,
    sizeBytes: JSON.stringify(weights).length + JSON.stringify(tokJson).length,
    createdAt: new Date().toISOString(),
    sampleOutputs: [sampleOutput, ...(baseModel.sampleOutputs ?? [])].slice(0, 4),
    tokenizer: tokJson,
    weights,
    valLoss: newTestCandidate.valLoss,
    valPerplexity: newTestCandidate.valPerplexity,
    top1Accuracy: newTestCandidate.top1Accuracy,
    top5Accuracy: newTestCandidate.top5Accuracy,
    weakTokens: newTestCandidate.weakTokens,
    roundHistory: [
      ...(baseModel.roundHistory ?? []),
      {
        round: (baseModel.roundHistory?.length ?? 0) + 1,
        focusQuery: `improvement:${trainFacts[0]?.topic || baseModel.topic}`,
        newFactsAdded: trainFacts.length,
        totalFacts: (baseModel.datasetFactCount ?? 0) + trainFacts.length,
        totalWords:
          (baseModel.datasetWordCount ?? 0) +
          trainCorpusText.split(/\s+/).filter(Boolean).length,
        trainLoss: roundTo(finalTrainLoss, 4),
        valLoss: newTestCandidate.valLoss,
        valPerplexity: newTestCandidate.valPerplexity,
        top1Accuracy: newTestCandidate.top1Accuracy,
        top5Accuracy: newTestCandidate.top5Accuracy,
        weakTokens: newTestCandidate.weakTokens,
        deltaValLoss: roundTo(newTestCandidate.valLoss - newTestBaseline.valLoss, 4),
        sampleOutput,
        timestamp: new Date().toISOString(),
      },
    ],
  };

  return {
    candidateModel,
    oldTestBaseline,
    oldTestCandidate,
    newTestBaseline,
    newTestCandidate,
    promotion,
    stepsExecuted: totalSteps,
    finalTrainLoss: roundTo(finalTrainLoss, 4),
  };
}

/**
 * Builds a truthful GPU worker training payload for Colab-executed improvement methods
 * (LoRA, QLoRA, SFT, Continued Pretraining).
 */
export function buildGpuImprovementPayload(params: {
  baseModel: SavedModel;
  method: ImprovementMethod;
  trainFacts: VerifiedFact[];
  datasetRef: ImprovementDatasetRef;
  learningRate: number;
  epochs: number;
  batchSize?: number;
  hfBaseModel?: string;
}) {
  const { baseModel, method, trainFacts, datasetRef, learningRate, epochs, batchSize = 8 } = params;
  const isAdapter = method === 'lora-adapter' || method === 'qlora-adapter';
  const rows = trainFacts.map((f) => {
    const statement =
      method === 'sft-finetuned'
        ? `User: Explain ${f.topic}.\nAssistant: ${f.statement}`
        : f.statement;
    return JSON.stringify({
      topic: f.topic,
      statement,
      confidence: f.confidence,
    });
  });

  return {
    jobName: `${baseModel.name}_v${(baseModel.version ?? 1) + 1}_${method}`,
    mode: (isAdapter ? 'lora-finetune' : 'scratch-transformer') as
      | 'lora-finetune'
      | 'scratch-transformer',
    baseModel: params.hfBaseModel || (isAdapter ? 'Qwen/Qwen2.5-0.5B-Instruct' : baseModel.name),
    architecture: baseModel.architecture,
    epochs,
    learningRate,
    batchSize,
    contextLen: Math.max(128, baseModel.contextLen),
    embedDim: Math.max(128, baseModel.embedDim),
    hiddenDim: Math.max(256, baseModel.hiddenDim),
    nLayers: 4,
    nHeads: 4,
    datasetJsonl: rows.join('\n'),
    useQlora: method === 'qlora-adapter',
    datasetHash: datasetRef.fingerprint,
    parentExperimentId: baseModel.id,
    modelVersion: (baseModel.version ?? 1) + 1,
    aiName: baseModel.name,
  };
}

export function summarizeImprovementHistory(history: ImprovementCycleRecord[]) {
  return {
    total: history.length,
    promoted: history.filter((h) => h.status === 'promoted').length,
    rejected: history.filter((h) => h.status === 'rejected').length,
    forgettingBlocked: history.filter((h) => h.promotion?.forgettingDetected).length,
    regressionBlocked: history.filter((h) => h.promotion?.regressionDetected).length,
    rolledBack: history.filter((h) => h.status === 'rolled-back').length,
    queuedGpu: history.filter((h) => h.status === 'queued-gpu').length,
  };
}
