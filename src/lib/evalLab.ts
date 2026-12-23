/**
 * Independent Model Registry & Transparent Evaluation Scorecard
 * Strictly distinguishes original scratch models from fine-tuned third-party base models.
 * Never claims a model is "intelligent" simply because training completed.
 */

export type ModelOriginType =
  | 'original-scratch'
  | 'continued-pretrain'
  | 'sft-finetuned'
  | 'lora-adapter'
  | 'qlora-adapter'
  | 'browser-experimental'
  | 'multimodal-browser'
  | 'action-classifier';

export type ModelFormatSupport = 'pt' | 'safetensors' | 'lora-zip' | 'json-weights' | 'gguf';

export interface EvaluationReport {
  id: string;
  modelId: string;
  evaluatedAt: string;
  trainLoss?: number;
  valLoss?: number;
  testLoss?: number;
  valPerplexity?: number;
  top1Accuracy?: number;
  top5Accuracy?: number;
  repetitionRatio?: number; // 0 (best) .. 1 (worst)
  hindiSampleOk?: boolean;
  englishSampleOk?: boolean;
  leakFreeSplit: boolean;
  qualityScore: number; // 0..100 weighted transparent score
  breakdown: Array<{ metric: string; weight: number; score: number; note: string }>;
  notes: string;
}

export interface ModelRegistryEntry {
  id: string;
  name: string;
  version: number;
  parentModelId?: string;
  architecture: string;
  parameterCount: number;
  origin: ModelOriginType;
  baseModelId?: string;
  trainingMethod: string;
  tokenizerFingerprint: string;
  tokenizerVocabSize: number;
  datasetVersionId?: string;
  storageAccountSlot?: 'A' | 'B' | 'local-browser' | 'colab-temp';
  driveFileId?: string;
  sha256?: string;
  sizeBytes: number;
  format: ModelFormatSupport;
  deploymentStatus: 'registered' | 'backed-up' | 'experimental' | 'archived';
  createdAt: string;
  latestEval?: EvaluationReport;
}

/**
 * Computes a transparent, measurable model quality score (0..100).
 * Penalizes missing held-out metrics, high repetition, and leaked splits honestly.
 */
export function computeTransparentEvalScore(input: {
  valLoss?: number;
  testLoss?: number;
  top1Accuracy?: number;
  repetitionRatio?: number;
  leakFreeSplit: boolean;
  hasNonEmptyOutput: boolean;
  trainLoss?: number;
}): { score: number; breakdown: EvaluationReport['breakdown'] } {
  const breakdown: EvaluationReport['breakdown'] = [];

  // 1. Generalization / Held-out Loss (35% weight)
  const refLoss = input.testLoss ?? input.valLoss;
  let lossScore = 0;
  let lossNote = 'No held-out loss recorded (0 pts).';
  if (typeof refLoss === 'number' && Number.isFinite(refLoss)) {
    // Loss <= 1.5 -> ~95+, 3.0 -> ~60, 5.0 -> ~20, >= 6.5 -> 0
    lossScore = Math.max(0, Math.min(100, Math.round((6.5 - refLoss) * 20)));
    lossNote = `Held-out loss ${refLoss.toFixed(3)}`;
  }
  breakdown.push({ metric: 'Held-out Loss', weight: 0.35, score: lossScore, note: lossNote });

  // 2. Accuracy (25% weight)
  let accScore = 0;
  let accNote = 'Not measured.';
  if (typeof input.top1Accuracy === 'number' && Number.isFinite(input.top1Accuracy)) {
    accScore = Math.max(0, Math.min(100, Math.round(input.top1Accuracy)));
    accNote = `Top-1 / Holdout ${accScore}%`;
  } else if (typeof refLoss === 'number') {
    accScore = Math.round(lossScore * 0.7);
    accNote = 'Derived proxy from held-out loss (no Top-1 eval run).';
  }
  breakdown.push({ metric: 'Prediction Accuracy', weight: 0.25, score: accScore, note: accNote });

  // 3. Anti-Repetition & Generation Health (20% weight)
  let genScore = input.hasNonEmptyOutput ? 60 : 0;
  let genNote = input.hasNonEmptyOutput ? 'Non-empty output generated.' : 'No output sample.';
  if (typeof input.repetitionRatio === 'number') {
    genScore = Math.max(0, Math.min(100, Math.round((1 - input.repetitionRatio) * 100)));
    genNote = `Repetition ${(input.repetitionRatio * 100).toFixed(0)}%`;
  }
  breakdown.push({ metric: 'Generation Fluency', weight: 0.2, score: genScore, note: genNote });

  // 4. Split Hygiene & Overfit Check (20% weight)
  let hygieneScore = input.leakFreeSplit ? 80 : 25;
  let hygieneNote = input.leakFreeSplit
    ? 'Document-level split prevents window leakage.'
    : 'Warning: sliding-window or train=val split may inflate metrics.';
  if (
    typeof input.trainLoss === 'number' &&
    typeof refLoss === 'number' &&
    refLoss > input.trainLoss * 1.8 &&
    refLoss > 2.5
  ) {
    hygieneScore = Math.max(0, hygieneScore - 30);
    hygieneNote += ' Overfitting detected (val >> train loss).';
  }
  breakdown.push({ metric: 'Eval Integrity', weight: 0.2, score: hygieneScore, note: hygieneNote });

  const total = Math.round(
    breakdown.reduce((sum, item) => sum + item.score * item.weight, 0)
  );
  return { score: Math.max(0, Math.min(100, total)), breakdown };
}

export function measureRepetitionRatio(text: string): number {
  const words = text.normalize('NFC').toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
  if (words.length < 4) return 0;
  const bigrams: string[] = [];
  for (let i = 0; i < words.length - 1; i++) bigrams.push(`${words[i]} ${words[i + 1]}`);
  const unique = new Set(bigrams).size;
  return Number(Math.max(0, Math.min(1, 1 - unique / bigrams.length)).toFixed(3));
}
