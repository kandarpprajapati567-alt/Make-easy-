export type NavSection =
  | 'overview'
  | 'studio'
  | 'data'
  | 'train'
  | 'registry'
  | 'agents'
  | 'storage'
  | 'security';

export type ArchitectureType = 'mlp' | 'transformer' | 'gru';

export type SourceId =
  | 'wikipedia'
  | 'openalex'
  | 'arxiv'
  | 'hackernews'
  | 'websearch';

export interface SourceStatus {
  id: SourceId;
  label: string;
  ok: boolean;
  count: number;
  latencyMs: number;
  error?: string;
}

export interface RawSourceDocument {
  id: string;
  source: SourceId;
  sourceLabel: string;
  title: string;
  url: string;
  snippet: string;
  publishedAt?: string;
  fetchedAt: string;
}

export type VerificationStatus =
  | 'verified'
  | 'partial'
  | 'single'
  | 'conflict';

export interface FactCitation {
  source: SourceId;
  sourceLabel: string;
  title: string;
  url: string;
  excerpt: string;
}

export interface VerifiedFact {
  id: string;
  topic: string;
  statement: string;
  status: VerificationStatus;
  confidence: number; // 0..100
  corroborationCount: number;
  distinctSources: number;
  citations: FactCitation[];
  conflictNote?: string;
  approved: boolean;
  addedAt: string;
  aiNote?: string;
}

export interface StorageAccount {
  id: string;
  name: string;
  provider: string;
  role: 'Primary Active' | 'Secondary Active' | 'Mirror Backup' | 'Archive';
  capacityGb: number;
  usedGb: number;
  trackedMb: number;
  region: string;
  endpointLabel: string;
  connected: boolean;
  createdAt: string;
}

export type AllocationStrategy = 'auto-shard' | 'fill-primary' | 'mirror-backup';

export interface DatasetShard {
  id: string;
  name: string;
  topic: string;
  factCount: number;
  sizeBytes: number;
  accountId: string;
  createdAt: string;
}

export interface TrainingConfig {
  modelName: string;
  topic: string;
  architecture: ArchitectureType;
  contextLen: number;
  embedDim: number;
  hiddenDim: number;
  learningRate: number;
  epochs: number;
  batchSize: number;
  minConfidence: number;
  assignedAccountId: string;
  maxVocab?: number;
}

export interface LossPoint {
  step: number;
  epoch: number;
  loss: number;
  perplexity: number;
  valLoss?: number;
  valPerplexity?: number;
}

export interface EvalMetrics {
  valLoss: number;
  valPerplexity: number;
  top1Accuracy: number; // 0..100
  top5Accuracy: number; // 0..100
  trainSampleCount: number;
  valSampleCount: number;
  weakTokens: string[];
}

export interface RoundMetric {
  round: number;
  focusQuery: string;
  newFactsAdded: number;
  totalFacts: number;
  totalWords: number;
  trainLoss: number;
  valLoss: number;
  valPerplexity: number;
  top1Accuracy: number;
  top5Accuracy: number;
  weakTokens: string[];
  deltaValLoss: number | null;
  sampleOutput: string;
  timestamp: string;
}

export interface AutoLoopLogEntry {
  id: string;
  time: string;
  round: number;
  stage: 'collect' | 'verify' | 'split' | 'train' | 'eval' | 'improve' | 'done' | 'error';
  message: string;
  tone: 'info' | 'success' | 'warn' | 'error';
}

export interface TokenizerData {
  vocab: string[];
  bosToken: string;
  eosToken: string;
  unkToken: string;
}

export interface SerializedWeights {
  architecture: ArchitectureType;
  vocabSize: number;
  contextLen: number;
  embedDim: number;
  hiddenDim: number;
  // Compact flat arrays rounded for fast export and local execution
  arrays: Record<string, number[]>;
}

export interface SavedModel {
  id: string;
  name: string;
  topic: string;
  architecture: ArchitectureType;
  parameterCount: number;
  vocabSize: number;
  contextLen: number;
  embedDim: number;
  hiddenDim: number;
  finalLoss: number;
  finalPerplexity: number;
  trainingSteps: number;
  epochsCompleted: number;
  datasetFactCount: number;
  datasetWordCount: number;
  sizeBytes: number;
  assignedAccountId: string;
  createdAt: string;
  lossHistory: LossPoint[];
  sampleOutputs: string[];
  tokenizer: TokenizerData;
  weights: SerializedWeights;
  citations: Array<{ title: string; url: string; sourceLabel: string }>;
  // Real held-out evaluation & versioning
  version?: number;
  parentModelId?: string;
  valLoss?: number;
  valPerplexity?: number;
  top1Accuracy?: number;
  top5Accuracy?: number;
  trainSampleCount?: number;
  valSampleCount?: number;
  weakTokens?: string[];
  roundHistory?: RoundMetric[];
}

export interface NextTokenPrediction {
  token: string;
  probability: number;
}

export type PipelineStage =
  | 'idle'
  | 'collecting'
  | 'verifying'
  | 'sharding'
  | 'training'
  | 'evaluating'
  | 'improving'
  | 'saving'
  | 'completed'
  | 'error';

export interface PipelineState {
  stage: PipelineStage;
  topic: string;
  progress: number; // 0..100
  message: string;
  error?: string;
}

export interface GpuWorkerStatus {
  online: boolean;
  device: string;
  gpuName?: string;
  vramGb?: number;
  vramFreeGb?: number;
  ramTotalGb?: number;
  ramFreeGb?: number;
  diskTotalGb?: number;
  diskFreeGb?: number;
  torchVersion?: string;
  cudaVersion?: string | null;
  supportsBf16?: boolean;
  authRequired?: boolean;
  authenticated?: boolean;
  busy?: boolean;
  activeJobId?: string | null;
  lastJobId?: string | null;
  progress?: number;
  statusMessage?: string;
  uptimeSec?: number;
  hasLoadedModel?: boolean;
  modelParams?: number;
  lastError?: string;
}
