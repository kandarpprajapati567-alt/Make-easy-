import type { VerifiedFact } from '../types';
import type { CollectedMediaPack } from './parallelAgentWorkflow';
import {
  createPhasedTrainingPlan,
  estimatePhasedResources,
  formatGbOrMb,
  formatHoursOrMins,
  getGpuProfile,
  getStrategiesForModality,
  type PhasedModality,
  type PhasedResourceEstimate,
  type PhasedTrainingPlan,
  type PhaseDatasetRef,
} from './phasedTrainingEngine';
import type { GapAnalysisResult } from './continuousImprovementEngine';

export type UnifiedStageId =
  | 'planning'
  | 'collecting'
  | 'validating'
  | 'architecture'
  | 'feasibility'
  | 'training'
  | 'evaluating'
  | 'improving';

export type UnifiedStageStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'needs-action'
  | 'failed'
  | 'skipped';

export interface UnifiedStageState {
  id: UnifiedStageId;
  label: string;
  status: UnifiedStageStatus;
  progress: number; // 0..100 for this stage
  summary: string;
  detail?: string;
  error?: string;
  startedAt?: string;
  finishedAt?: string;
}

export interface UnifiedArchitectureChoice {
  modality: PhasedModality;
  strategyId: string;
  strategyLabel: string;
  engineType: string;
  executionMode: 'browser-and-gpu' | 'colab-gpu-only';
  phaseCount: number;
  totalEpochs: number;
  stepsPerEpoch: number;
  batchSize: number;
  learningRate: number;
  estimatedParams: number;
  rationale: string;
}

export interface UnifiedFeasibilitySummary {
  gpuProfileId: string;
  gpuLabel: string;
  compatible: boolean;
  vramRequiredGb: number;
  vramAvailableGb: number;
  checkpointSizeGb: number;
  estimatedTimeText: string;
  estimatedStorageText: string;
  warnings: string[];
  blockers: string[];
  raw: PhasedResourceEstimate;
}

export interface UnifiedCreationRun {
  runId: string;
  aiName: string;
  description: string;
  modality: PhasedModality;
  task?: string;
  gpuProfileId: string;
  status: 'idle' | 'running' | 'completed' | 'paused-needs-gpu' | 'needs-attention' | 'failed';
  createdAt: string;
  updatedAt: string;
  stages: UnifiedStageState[];
  architecture?: UnifiedArchitectureChoice;
  feasibility?: UnifiedFeasibilitySummary;
  phasedPlanId?: string;
  trainedModelId?: string;
  mediaSummary?: string;
  datasetFingerprint?: string;
  datasetAcceptedCount?: number;
  datasetRejectedCount?: number;
  datasetDuplicateCount?: number;
  friendlyErrors: string[];
  gapAnalysisSummary?: {
    shouldRetrain: boolean;
    gapCount: number;
    healthScore: number | null;
    reason: string;
  };
  workerJobId?: string;
}

export const UNIFIED_MODALITIES: ReadonlyArray<{
  id: PhasedModality;
  label: string;
  shortDesc: string;
  hardwareHint: string;
}> = [
  {
    id: 'text',
    label: 'Text',
    shortDesc: 'Chatbots, tutors, Q&A, Hindi/English writers',
    hardwareHint: 'Runs small starter in browser or full ModernGPT/LoRA on Colab GPU',
  },
  {
    id: 'image',
    label: 'Image',
    shortDesc: 'Generate images (SD LoRA) & visual AI',
    hardwareHint: 'Collects CC images & captions; trains SD 1.5/SDXL LoRA on Colab GPU',
  },
  {
    id: 'audio',
    label: 'Audio',
    shortDesc: 'Generate music/voice (LoRA) & sound AI',
    hardwareHint: 'Collects open audio clips & captions; trains MusicGen/TTS on Colab GPU',
  },
  {
    id: 'video',
    label: 'Video',
    shortDesc: 'Generate videos (Video LoRA) & motion AI',
    hardwareHint: 'Collects open video clips; trains AnimateDiff/CogVideoX on Colab GPU',
  },
  {
    id: 'multimodal',
    label: 'Multimodal',
    shortDesc: 'Text + image generation & multi-input AI',
    hardwareHint: 'Combines text, image & audio models on Colab GPU',
  },
];

export const UNIFIED_STAGE_ORDER: ReadonlyArray<{ id: UnifiedStageId; label: string }> = [
  { id: 'planning', label: 'Planning' },
  { id: 'collecting', label: 'Data Collection' },
  { id: 'validating', label: 'Metadata Validation' },
  { id: 'architecture', label: 'Model Preparation' },
  { id: 'feasibility', label: 'GPU Setup' },
  { id: 'training', label: 'Training' },
  { id: 'evaluating', label: 'Evaluation' },
  { id: 'improving', label: 'Improvement' },
];

export function deriveAiNameFromDescription(description: string, modality: PhasedModality): string {
  const cleaned = description
    .replace(/[^\p{L}\p{N}\s-]/gu, ' ')
    .trim()
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !/^(make|build|create|want|need|that|with|for|the|and|this|from|my|an?)$/i.test(w))
    .slice(0, 3)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ');
  const modLabel = modality.charAt(0).toUpperCase() + modality.slice(1);
  return cleaned ? `${cleaned} ${modLabel} AI` : `My ${modLabel} AI`;
}

export function createInitialUnifiedRun(params: {
  description: string;
  modality: PhasedModality;
  task?: string;
  gpuProfileId: string;
  aiName?: string;
}): UnifiedCreationRun {
  const now = new Date().toISOString();
  const cleanDesc = params.description.trim();
  return {
    runId: `uni_${Date.now().toString(36)}`,
    aiName: params.aiName?.trim() || deriveAiNameFromDescription(cleanDesc, params.modality),
    description: cleanDesc,
    modality: params.modality,
    task: params.task,
    gpuProfileId: params.gpuProfileId,
    status: 'running',
    createdAt: now,
    updatedAt: now,
    stages: UNIFIED_STAGE_ORDER.map((s) => ({
      id: s.id,
      label: s.label,
      status: 'pending',
      progress: 0,
      summary: 'Waiting to start',
    })),
    friendlyErrors: [],
  };
}

export function updateUnifiedStage(
  run: UnifiedCreationRun,
  stageId: UnifiedStageId,
  patch: Partial<UnifiedStageState>
): UnifiedCreationRun {
  const now = new Date().toISOString();
  const stages = run.stages.map((st) => {
    if (st.id !== stageId) return st;
    return {
      ...st,
      ...patch,
      startedAt: patch.status === 'running' && !st.startedAt ? now : st.startedAt,
      finishedAt:
        (patch.status === 'completed' ||
          patch.status === 'failed' ||
          patch.status === 'needs-action' ||
          patch.status === 'skipped') &&
        !st.finishedAt
          ? now
          : st.finishedAt,
    };
  });
  return {
    ...run,
    updatedAt: now,
    stages,
  };
}

/**
 * Computes honest overall progress strictly from executed stages.
 * Unexecuted or paused stages never count as 100% complete.
 */
export function computeUnifiedOverallProgress(stages: UnifiedStageState[]): number {
  if (stages.length === 0) return 0;
  let total = 0;
  for (const s of stages) {
    if (s.status === 'completed' || s.status === 'skipped') total += 100;
    else if (s.status === 'running') total += Math.max(5, Math.min(95, s.progress));
    else if (s.status === 'needs-action') total += Math.max(0, Math.min(75, s.progress));
  }
  return Math.round(total / stages.length);
}

/**
 * Translates technical network/API/metadata/worker errors into simple, calm beginner language.
 */
export function humanizeErrorMessage(rawError: unknown, context?: string): string {
  const msg = rawError instanceof Error ? rawError.message : String(rawError ?? '').trim();
  const lower = msg.toLowerCase();
  const prefix = context ? `${context}: ` : '';

  if (!msg) return `${prefix}Something went wrong. Please try again.`;
  if (lower.includes('failed to fetch') || lower.includes('networkerror') || lower.includes('enotfound')) {
    return `${prefix}Could not connect to the internet source right now. Check your connection and try again.`;
  }
  if (lower.includes('econnrefused') || lower.includes('err_connection_refused') || lower.includes('worker offline')) {
    return `${prefix}Your Colab GPU worker is not connected yet. Your plan is saved so you can resume anytime on another day.`;
  }
  if (lower.includes('401') || lower.includes('unauthorized') || lower.includes('token')) {
    return `${prefix}The GPU worker rejected the access token. Double-check the token printed in your Colab notebook.`;
  }
  if (lower.includes('429') || lower.includes('rate limit')) {
    return `${prefix}Too many requests were sent in a short time. Wait a few seconds and click again.`;
  }
  if (lower.includes('timeout') || lower.includes('timed out') || lower.includes('aborted')) {
    return `${prefix}A data source took too long to answer. Partial results were kept safely.`;
  }
  if (lower.includes('metadata') || lower.includes('partial')) {
    return `${prefix}Some online files were missing license or size details, so they were flagged instead of guessed.`;
  }
  if (lower.includes('not enough training text') || lower.includes('no training token windows')) {
    return `${prefix}Not enough clean text was found to train yet. Try a clearer topic or add a few sentences in the Data tab.`;
  }
  return `${prefix}${msg.slice(0, 180)}`;
}

/**
 * Selects an honest, hardware-appropriate architecture strategy for any of the 5 modalities.
 */
export function selectDefaultArchitectureForModality(params: {
  modality: PhasedModality;
  description: string;
  gpuProfileId: string;
  task?: string;
}): UnifiedArchitectureChoice {
  const { modality, description, gpuProfileId, task } = params;
  const strategies = getStrategiesForModality(modality);
  const wantsFineTune = /fine[\s-]?tune|lora|qlora|chat|assistant|tutor|hindi|hinglish/i.test(description);
  const wantsSdxl = /sdxl|1024|photoreal|ultra/i.test(description);
  const wantsCogVideo = /cogvideo|dit|high[\s-]?res/i.test(description);
  const wantsVoice = task === 'voice-tts' || /\b(voice|speech|tts|speak|narrat)\b/i.test(description);
  const wantsClassify =
    task === 'classification' ||
    task === 'recognition' ||
    task === 'sound-classification' ||
    task === 'speech-prep' ||
    task === 'action-recognition' ||
    task === 'clip-tagging' ||
    (!task && /\b(classif|detect|recogni|tag|defect|label|sort)\b/i.test(description));
  const isFreeT4 = gpuProfileId === 't4-16' || gpuProfileId === 'cpu';

  let picked = strategies[0];
  if (modality === 'text' && wantsFineTune) {
    picked =
      strategies.find((s) => s.id === (isFreeT4 ? 'text-lora-sft' : 'text-qlora-4bit')) ??
      strategies[0];
  } else if (modality === 'image') {
    if (wantsClassify) {
      picked = strategies.find((s) => s.id === 'image-cnn-scratch') ?? strategies[0];
    } else if (wantsSdxl && !isFreeT4) {
      picked = strategies.find((s) => s.id === 'image-sdxl-lora') ?? strategies[0];
    } else {
      picked = strategies.find((s) => s.id === 'image-sd15-lora') ?? strategies[0];
    }
  } else if (modality === 'audio') {
    if (wantsClassify) {
      picked = strategies.find((s) => s.id === 'audio-crnn-mel') ?? strategies[0];
    } else if (wantsVoice) {
      picked = strategies.find((s) => s.id === 'audio-tts-finetune') ?? strategies[0];
    } else {
      picked = strategies.find((s) => s.id === 'audio-musicgen-lora') ?? strategies[0];
    }
  } else if (modality === 'video') {
    if (wantsClassify) {
      picked = strategies.find((s) => s.id === 'video-3dcnn-clips') ?? strategies[0];
    } else if (wantsCogVideo && !isFreeT4) {
      picked = strategies.find((s) => s.id === 'video-cogvideox-lora') ?? strategies[0];
    } else {
      picked = strategies.find((s) => s.id === 'video-animatediff-lora') ?? strategies[0];
    }
  } else if (modality === 'multimodal') {
    picked = strategies.find((s) => s.id === 'multimodal-clip-joint') ?? strategies[0];
  }

  const executionMode: UnifiedArchitectureChoice['executionMode'] =
    modality === 'text' ? 'browser-and-gpu' : 'colab-gpu-only';

  const rationale =
    modality === 'text'
      ? executionMode === 'browser-and-gpu' && gpuProfileId === 'cpu'
        ? 'Starter Text AI runs directly in your browser using real backpropagation. Switch to a Colab GPU anytime for larger ModernGPT or LoRA runs.'
        : `Selected ${picked.label} based on your goal and ${gpuProfileId.toUpperCase()} hardware target.`
      : `Selected ${picked.label} (${picked.engineType}). Real ${modality} ${wantsClassify ? 'recognition' : 'generation'} training runs on your Colab GPU worker in resumable checkpointed phases.`;

  return {
    modality,
    strategyId: picked.id,
    strategyLabel: picked.label,
    engineType: picked.engineType,
    executionMode,
    phaseCount: picked.defaultPhaseCount,
    totalEpochs: picked.defaultEpochs,
    stepsPerEpoch: modality === 'text' ? 25 : 20,
    batchSize: picked.defaultBatchSize,
    learningRate: picked.defaultLearningRate,
    estimatedParams: picked.defaultParamCount,
    rationale,
  };
}

/**
 * Estimates VRAM, checkpoint storage, and realistic training duration honestly
 * (never implies splitting into phases reduces total compute).
 */
export function evaluateUnifiedFeasibility(params: {
  architecture: UnifiedArchitectureChoice;
  gpuProfileId: string;
  datasetItemCount: number;
}): UnifiedFeasibilitySummary {
  const { architecture, gpuProfileId, datasetItemCount } = params;
  const raw = estimatePhasedResources({
    modality: architecture.modality,
    strategyId: architecture.strategyId,
    gpuProfileId,
    phaseCount: architecture.phaseCount,
    totalEpochs: architecture.totalEpochs,
    stepsPerEpoch: architecture.stepsPerEpoch,
    batchSize: architecture.batchSize,
    baseLearningRate: architecture.learningRate,
    datasetTokensOrSamples: Math.max(100, datasetItemCount),
    contextLen: 256,
    embedDim: 256,
    hiddenDim: 768,
    nLayers: 6,
    nHeads: 8,
    vocabSize: 4096,
  });

  const gpuLabels: Record<string, string> = {
    cpu: 'CPU Only (Browser / No GPU)',
    't4-16': 'Colab Free Tesla T4 (15 GB)',
    'l4-24': 'Colab Pro L4 (22.5 GB)',
    'a100-40': 'Colab A100 (40 GB)',
    'a100-80': 'Colab A100 (80 GB)',
  };

  const gpuProfile = getGpuProfile(gpuProfileId);

  return {
    gpuProfileId,
    gpuLabel: gpuLabels[gpuProfileId] ?? raw.gpuLabel ?? gpuProfileId,
    compatible: raw.compatible,
    vramRequiredGb: raw.peakVramGb,
    vramAvailableGb: gpuProfile.vramGb,
    checkpointSizeGb: raw.singleCheckpointGb,
    estimatedTimeText: formatHoursOrMins(raw.totalHoursWithOverhead),
    estimatedStorageText: formatGbOrMb(raw.keepAllStorageGb),
    warnings: raw.warnings,
    blockers: raw.blockers,
    raw,
  };
}

/**
 * Creates a real persistent PhasedTrainingPlan tied to the collected dataset reference.
 * Allows pausing and resuming across multiple days.
 */
export function buildUnifiedPhasedPlan(params: {
  aiName: string;
  architecture: UnifiedArchitectureChoice;
  gpuProfileId: string;
  datasetLabel: string;
  datasetHash?: string;
  itemCount: number;
  facts?: VerifiedFact[];
  mediaPack?: CollectedMediaPack | null;
}): PhasedTrainingPlan {
  const wordOrTokenEstimate = params.facts
    ? params.facts.reduce((sum, f) => sum + f.statement.split(/\s+/).filter(Boolean).length, 0)
    : params.itemCount;

  const datasetRef: PhaseDatasetRef = {
    id: `unids_${Date.now().toString(36)}`,
    label: params.datasetLabel,
    kind:
      params.architecture.modality === 'text'
        ? 'corpus-facts'
        : params.mediaPack
          ? 'media-pack'
          : 'custom-ref',
    itemCount: params.itemCount,
    wordOrTokenEstimate: Math.max(100, wordOrTokenEstimate),
    hash: params.datasetHash,
  };

  return createPhasedTrainingPlan({
    name: `${params.aiName} — Phased Plan`,
    config: {
      modality: params.architecture.modality,
      strategyId: params.architecture.strategyId,
      gpuProfileId: params.gpuProfileId,
      totalEpochs: params.architecture.totalEpochs,
      stepsPerEpoch: params.architecture.stepsPerEpoch,
      batchSize: params.architecture.batchSize,
      baseLearningRate: params.architecture.learningRate,
      lrDecayPerPhase: 0.88,
      contextLen: 256,
      embedDim: 256,
      hiddenDim: 768,
      nLayers: 6,
      nHeads: 8,
      vocabSize: 4096,
      numClasses: 10,
      imageSize: 64,
      numFrames: 8,
      melBands: 64,
      embedDimMm: 128,
    },
    phaseCount: params.architecture.phaseCount,
    datasetRef,
    autoRunSequential: false,
    keepAllCheckpoints: true,
  });
}

export function summarizeGapAnalysis(result: GapAnalysisResult) {
  return {
    shouldRetrain: result.shouldRetrain,
    gapCount: result.gaps.length,
    healthScore: result.healthScore,
    reason: result.reason,
  };
}
