import type { TrainingModality } from './engineArchitecture';

export type LrSchedulerType = 'cosine' | 'linear' | 'constant';

export interface MiniGptTrainConfig {
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  embedDim: number;
  hiddenDim: number;
  contextLen: number;
  vocabSize: number;
  dropout: number;
  useRope: boolean;
  useRmsNorm: boolean;
  useSwiGlu: boolean;
  tieEmbeddings: boolean;
  gradientCheckpointing: boolean;
  useByteBpe: boolean;
  epochs: number;
  maxSteps: number | null; // null = run full epochs
  batchSize: number;
  gradAccumSteps: number;
  learningRate: number;
  minLrRatio: number;
  scheduler: LrSchedulerType;
  warmupSteps: number;
  weightDecay: number;
  maxGradNorm: number;
  seed: number;
  valRatio: number;
  testRatio: number;
  evalEverySteps: number;
  ckptEverySteps: number;
}

export interface GenerationConfig {
  temperature: number;
  topK: number;
  topP: number;
  repetitionPenalty: number;
  maxTokens: number;
  seed: number | null;
  stopOnEos: boolean;
}

export interface EpochMetricRecord {
  epoch: number;
  step: number;
  trainLoss: number;
  valLoss: number;
  valPerplexity: number;
  top1Accuracy?: number;
  top5Accuracy?: number;
  learningRate: number;
  gradNorm?: number;
  tokensSeen?: number;
  elapsedSec?: number;
}

export interface ExperimentRun {
  id: string;
  jobId?: string;
  engineId: string;
  modality: TrainingModality;
  modelName: string;
  modelVersion: number;
  parentExperimentId?: string;
  aiType?: string;
  language?: string;
  status: 'queued' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled';
  config: MiniGptTrainConfig;
  configHash: string;
  seed: number;
  datasetHash: string;
  datasetDocs: number;
  datasetWords: number;
  tokenizerFingerprint?: string;
  paramCount?: number;
  bestValLoss?: number;
  finalTrainLoss?: number;
  finalValLoss?: number;
  testLoss?: number;
  valPerplexity?: number;
  testPerplexity?: number;
  valTop1Accuracy?: number;
  valTop5Accuracy?: number;
  overfitGap?: number;
  epochMetrics: EpochMetricRecord[];
  checkpointPath?: string;
  checkpointSha256?: string;
  createdAt: string;
  updatedAt: string;
  notes?: string;
}

export const DEFAULT_MINIGPT_TRAIN_CONFIG: MiniGptTrainConfig = {
  nLayers: 4,
  nHeads: 6,
  nKvHeads: 3,
  embedDim: 192,
  hiddenDim: 768,
  contextLen: 128,
  vocabSize: 1536,
  dropout: 0.1,
  useRope: true,
  useRmsNorm: true,
  useSwiGlu: true,
  tieEmbeddings: true,
  gradientCheckpointing: true,
  useByteBpe: true,
  epochs: 8,
  maxSteps: null,
  batchSize: 16,
  gradAccumSteps: 2,
  learningRate: 0.0006,
  minLrRatio: 0.1,
  scheduler: 'cosine',
  warmupSteps: 20,
  weightDecay: 0.01,
  maxGradNorm: 1.0,
  seed: 42,
  valRatio: 0.1,
  testRatio: 0.1,
  evalEverySteps: 25,
  ckptEverySteps: 50,
};

export const DEFAULT_GENERATION_CONFIG: GenerationConfig = {
  temperature: 0.75,
  topK: 40,
  topP: 0.9,
  repetitionPenalty: 1.15,
  maxTokens: 120,
  seed: null,
  stopOnEos: true,
};

export function validateMiniGptConfig(cfg: MiniGptTrainConfig): {
  valid: boolean;
  errors: string[];
  warnings: string[];
} {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (cfg.nLayers < 1 || cfg.nLayers > 48) errors.push('Layers must be between 1 and 48.');
  if (cfg.nHeads < 1 || cfg.nHeads > 64) errors.push('Attention heads must be between 1 and 64.');
  if (cfg.embedDim < 64 || cfg.embedDim > 4096) errors.push('Embedding dim must be 64–4096.');
  if (cfg.embedDim % Math.max(1, cfg.nHeads) !== 0) {
    errors.push(`Embedding dim (${cfg.embedDim}) must be divisible by attention heads (${cfg.nHeads}).`);
  }
  if (cfg.nKvHeads < 1 || cfg.nKvHeads > cfg.nHeads || cfg.nHeads % Math.max(1, cfg.nKvHeads) !== 0) {
    errors.push(`GQA KV heads (${cfg.nKvHeads}) must evenly divide attention heads (${cfg.nHeads}).`);
  }
  if (cfg.hiddenDim < cfg.embedDim) {
    warnings.push('FFN hidden dim is smaller than embedding dim; model capacity may be bottlenecked.');
  }
  if (cfg.contextLen < 32 || cfg.contextLen > 4096) errors.push('Context length must be 32–4096.');
  if (cfg.vocabSize < 260 && cfg.useByteBpe) {
    errors.push('Byte-fallback BPE requires vocabSize >= 260 (4 special + 256 UTF-8 bytes).');
  }
  if (cfg.dropout < 0 || cfg.dropout >= 0.6) errors.push('Dropout must be in [0, 0.6).');
  if (cfg.epochs < 1 || cfg.epochs > 200) errors.push('Epochs must be 1–200.');
  if (cfg.maxSteps !== null && (cfg.maxSteps < 1 || cfg.maxSteps > 200000)) {
    errors.push('maxSteps must be 1–200000 or null.');
  }
  if (cfg.batchSize < 1 || cfg.batchSize > 128) errors.push('Batch size must be 1–128.');
  if (cfg.gradAccumSteps < 1 || cfg.gradAccumSteps > 64) errors.push('Gradient accumulation must be 1–64.');
  if (cfg.learningRate <= 0 || cfg.learningRate >= 0.1) errors.push('Learning rate must be between 0 and 0.1.');
  if (cfg.minLrRatio < 0 || cfg.minLrRatio > 1) errors.push('minLrRatio must be between 0 and 1.');
  if (cfg.maxGradNorm <= 0 || cfg.maxGradNorm > 20) errors.push('Gradient clipping norm must be in (0, 20].');
  if (cfg.valRatio < 0.05 || cfg.valRatio > 0.35) errors.push('Validation ratio must be 0.05–0.35.');
  if (cfg.testRatio < 0 || cfg.testRatio > 0.3) errors.push('Test ratio must be 0–0.30.');
  if (cfg.valRatio + cfg.testRatio >= 0.5) {
    errors.push('valRatio + testRatio must stay under 0.50 so enough data remains for training.');
  }

  return { valid: errors.length === 0, errors, warnings };
}

export function validateGenerationConfig(raw: Partial<GenerationConfig>): GenerationConfig {
  const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n));
  return {
    temperature:
      typeof raw.temperature === 'number' && Number.isFinite(raw.temperature)
        ? Number(clamp(raw.temperature, 0.05, 2.0).toFixed(2))
        : DEFAULT_GENERATION_CONFIG.temperature,
    topK:
      typeof raw.topK === 'number' && Number.isFinite(raw.topK)
        ? Math.round(clamp(raw.topK, 0, 200))
        : DEFAULT_GENERATION_CONFIG.topK,
    topP:
      typeof raw.topP === 'number' && Number.isFinite(raw.topP)
        ? Number(clamp(raw.topP, 0.05, 1.0).toFixed(2))
        : DEFAULT_GENERATION_CONFIG.topP,
    repetitionPenalty:
      typeof raw.repetitionPenalty === 'number' && Number.isFinite(raw.repetitionPenalty)
        ? Number(clamp(raw.repetitionPenalty, 1.0, 2.0).toFixed(2))
        : DEFAULT_GENERATION_CONFIG.repetitionPenalty,
    maxTokens:
      typeof raw.maxTokens === 'number' && Number.isFinite(raw.maxTokens)
        ? Math.round(clamp(raw.maxTokens, 1, 512))
        : DEFAULT_GENERATION_CONFIG.maxTokens,
    seed:
      typeof raw.seed === 'number' && Number.isFinite(raw.seed)
        ? Math.abs(Math.floor(raw.seed))
        : null,
    stopOnEos: typeof raw.stopOnEos === 'boolean' ? raw.stopOnEos : true,
  };
}

function stableSortValue(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stableSortValue);
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value as Record<string, unknown>).sort()) {
      out[k] = stableSortValue((value as Record<string, unknown>)[k]);
    }
    return out;
  }
  return value;
}

export function canonicalizeRunConfig(cfg: MiniGptTrainConfig): string {
  return JSON.stringify(stableSortValue(cfg));
}

function fnv1a64Hex(input: string): string {
  // Two deterministic 32-bit FNV-1a lanes for fast sync browser/Node reproducible fingerprints
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const c = input.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= c + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0');
}

export function computeConfigHash(cfg: MiniGptTrainConfig): string {
  return `cfg_${fnv1a64Hex(canonicalizeRunConfig(cfg))}`;
}

export function computeDatasetHash(texts: string[]): string {
  const joined = texts.map((t) => t.trim()).filter(Boolean).join('\n');
  return `ds_${fnv1a64Hex(joined)}`;
}

export function getNextModelVersion(existing: ExperimentRun[], modelName: string): number {
  const normalized = modelName.trim().toLowerCase();
  let maxV = 0;
  for (const exp of existing) {
    if (exp.modelName.trim().toLowerCase() === normalized) {
      maxV = Math.max(maxV, exp.modelVersion || 1);
    }
  }
  return maxV + 1;
}

export function createExperimentRecord(input: {
  modelName: string;
  engineId: string;
  modality?: TrainingModality;
  config: MiniGptTrainConfig;
  datasetTexts: string[];
  datasetWords: number;
  existing: ExperimentRun[];
  parentExperimentId?: string;
  jobId?: string;
  aiType?: string;
  language?: string;
  paramCount?: number;
  notes?: string;
}): ExperimentRun {
  const now = new Date().toISOString();
  const modelVersion = getNextModelVersion(input.existing, input.modelName);
  const configHash = computeConfigHash(input.config);
  const datasetHash = computeDatasetHash(input.datasetTexts);
  return {
    id: `exp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`,
    jobId: input.jobId,
    engineId: input.engineId,
    modality: input.modality ?? 'text',
    modelName: input.modelName.trim() || 'MiniGPT Model',
    modelVersion,
    parentExperimentId: input.parentExperimentId,
    aiType: input.aiType,
    language: input.language,
    status: 'queued',
    config: { ...input.config },
    configHash,
    seed: input.config.seed,
    datasetHash,
    datasetDocs: input.datasetTexts.length,
    datasetWords: input.datasetWords,
    paramCount: input.paramCount,
    epochMetrics: [],
    createdAt: now,
    updatedAt: now,
    notes: input.notes,
  };
}

export function updateExperimentFromPoll(
  exp: ExperimentRun,
  poll: {
    status: string;
    trainLoss?: number;
    valLoss?: number;
    testLoss?: number;
    valPerplexity?: number;
    testPerplexity?: number;
    valTop1Accuracy?: number;
    valTop5Accuracy?: number;
    bestValLoss?: number;
    paramCount?: number;
    tokenizerFingerprint?: string;
    checkpointPath?: string;
    checkpointSha256?: string;
    epochMetrics?: EpochMetricRecord[];
  }
): ExperimentRun {
  const mappedStatus: ExperimentRun['status'] =
    poll.status === 'completed'
      ? 'completed'
      : poll.status === 'failed'
        ? 'failed'
        : poll.status === 'cancelled'
          ? 'cancelled'
          : poll.status === 'paused'
            ? 'paused'
            : poll.status === 'queued'
              ? 'queued'
              : 'running';

  const nextTrain = poll.trainLoss ?? exp.finalTrainLoss;
  const nextVal = poll.valLoss ?? exp.finalValLoss;
  const overfitGap =
    typeof nextTrain === 'number' && typeof nextVal === 'number'
      ? Number((nextVal - nextTrain).toFixed(4))
      : exp.overfitGap;

  return {
    ...exp,
    status: mappedStatus,
    paramCount: poll.paramCount ?? exp.paramCount,
    tokenizerFingerprint: poll.tokenizerFingerprint ?? exp.tokenizerFingerprint,
    finalTrainLoss: nextTrain,
    finalValLoss: nextVal,
    testLoss: poll.testLoss ?? exp.testLoss,
    valPerplexity:
      poll.valPerplexity ??
      (typeof nextVal === 'number' ? Number(Math.exp(Math.min(10, nextVal)).toFixed(2)) : exp.valPerplexity),
    testPerplexity:
      poll.testPerplexity ??
      (typeof poll.testLoss === 'number' ? Number(Math.exp(Math.min(10, poll.testLoss)).toFixed(2)) : exp.testPerplexity),
    valTop1Accuracy: poll.valTop1Accuracy ?? exp.valTop1Accuracy,
    valTop5Accuracy: poll.valTop5Accuracy ?? exp.valTop5Accuracy,
    bestValLoss: poll.bestValLoss ?? exp.bestValLoss,
    overfitGap,
    checkpointPath: poll.checkpointPath ?? exp.checkpointPath,
    checkpointSha256: poll.checkpointSha256 ?? exp.checkpointSha256,
    epochMetrics: Array.isArray(poll.epochMetrics) && poll.epochMetrics.length > 0 ? poll.epochMetrics : exp.epochMetrics,
    updatedAt: new Date().toISOString(),
  };
}

export function compareExperiments(a: ExperimentRun, b: ExperimentRun): {
  valLossDelta: number | null;
  winner: string | null;
  sameConfig: boolean;
  sameDataset: boolean;
} {
  const va = a.bestValLoss ?? a.finalValLoss;
  const vb = b.bestValLoss ?? b.finalValLoss;
  if (typeof va !== 'number' || typeof vb !== 'number') {
    return {
      valLossDelta: null,
      winner: null,
      sameConfig: a.configHash === b.configHash,
      sameDataset: a.datasetHash === b.datasetHash,
    };
  }
  const delta = Number((vb - va).toFixed(4));
  return {
    valLossDelta: delta,
    winner: delta < 0 ? `${b.modelName} v${b.modelVersion}` : delta > 0 ? `${a.modelName} v${a.modelVersion}` : 'tie',
    sameConfig: a.configHash === b.configHash,
    sameDataset: a.datasetHash === b.datasetHash,
  };
}

export function computeScheduledLr(
  step: number,
  totalSteps: number,
  baseLr: number,
  warmupSteps: number,
  scheduler: LrSchedulerType,
  minLrRatio = 0.1
): number {
  const s = Math.max(0, step);
  const tot = Math.max(1, totalSteps);
  const wu = Math.max(0, Math.min(warmupSteps, tot));
  if (wu > 0 && s < wu) {
    return baseLr * ((s + 1) / wu);
  }
  if (scheduler === 'constant') return baseLr;
  const progress = Math.min(1, Math.max(0, (s - wu) / Math.max(1, tot - wu)));
  if (scheduler === 'linear') {
    return baseLr * Math.max(minLrRatio, 1 - progress * (1 - minLrRatio));
  }
  // cosine decay
  const cosDecay = 0.5 * (1 + Math.cos(Math.PI * progress));
  return baseLr * (minLrRatio + (1 - minLrRatio) * cosDecay);
}
