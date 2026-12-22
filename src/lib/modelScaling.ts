export type ModelFamily = 'modern-decoder' | 'gpt-classic';
export type PrecisionMode = 'bf16' | 'fp16' | 'fp32' | 'qlora-4bit';
export type TrainingStageLabel =
  | 'Stage 1: Pipeline Validation (1M–99M)'
  | 'Stage 2: Experimental Scale (100M–500M)'
  | 'Stage 3: Compact LLM (501M–1.5B)'
  | 'Stage 4: Target Scale (1.5B–5B+)';

export interface ModelArchitectureConfig {
  name: string;
  family: ModelFamily;
  contextLen: number;
  vocabSize: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number; // Grouped Query Attention (equals nHeads for MHA)
  embedDim: number;
  hiddenDim: number; // FFN intermediate dim
  tieEmbeddings: boolean;
  useRope: boolean;
  useRmsNorm: boolean;
  useSwiGlu: boolean;
  gradientCheckpointing: boolean;
  precision: PrecisionMode;
  microBatchSize: number;
  gradAccumSteps: number;
  learningRate: number;
  warmupSteps: number;
  weightDecay: number;
  maxSteps: number;
  evalInterval: number;
  checkpointInterval: number;
  scheduler: 'cosine' | 'linear' | 'constant';
  trainingMethod: 'scratch' | 'continued-pretrain' | 'sft' | 'lora' | 'qlora';
  baseModelId?: string;
}

export interface GpuHardwareProfile {
  id: string;
  label: string;
  vramGb: number;
  ramGb: number;
  tflopsFp16: number;
  supportsBf16: boolean;
  colabTier: string;
}

export const GPU_HARDWARE_PROFILES: ReadonlyArray<GpuHardwareProfile> = [
  { id: 'cpu', label: 'CPU Only (No GPU)', vramGb: 0, ramGb: 12, tflopsFp16: 0.4, supportsBf16: false, colabTier: 'Colab Free CPU' },
  { id: 't4-16', label: 'NVIDIA Tesla T4 (15 GB usable)', vramGb: 15, ramGb: 12.7, tflopsFp16: 65, supportsBf16: false, colabTier: 'Colab Free GPU' },
  { id: 'l4-24', label: 'NVIDIA L4 (22.5 GB usable)', vramGb: 22.5, ramGb: 53, tflopsFp16: 121, supportsBf16: true, colabTier: 'Colab Pro' },
  { id: 'a100-40', label: 'NVIDIA A100 40GB', vramGb: 39.5, ramGb: 83, tflopsFp16: 312, supportsBf16: true, colabTier: 'Colab Pro+' },
  { id: 'a100-80', label: 'NVIDIA A100 80GB', vramGb: 79, ramGb: 167, tflopsFp16: 312, supportsBf16: true, colabTier: 'Colab Pro+ High-RAM' },
];

export interface ArchitecturePreset {
  id: string;
  label: string;
  stage: TrainingStageLabel;
  summary: string;
  config: Partial<ModelArchitectureConfig>;
}

export const ARCHITECTURE_PRESETS: ReadonlyArray<ArchitecturePreset> = [
  {
    id: 'mf-5m-smoke',
    label: 'MF-5M Smoke Test (Scratch)',
    stage: 'Stage 1: Pipeline Validation (1M–99M)',
    summary: 'Validates BPE tokenizer, RoPE/GQA/SwiGLU, resume & eval fast on T4.',
    config: {
      family: 'modern-decoder',
      nLayers: 6, nHeads: 8, nKvHeads: 4, embedDim: 256, hiddenDim: 768,
      contextLen: 256, vocabSize: 4096, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: true, precision: 'fp16', microBatchSize: 8, gradAccumSteps: 2,
      maxSteps: 400, learningRate: 6e-4, warmupSteps: 40,
    },
  },
  {
    id: 'mf-15m-colab',
    label: 'MF-15M Colab T4 (Scratch)',
    stage: 'Stage 1: Pipeline Validation (1M–99M)',
    summary: 'Strong small experiment for testing multilingual BPE & domain corpora on T4.',
    config: {
      family: 'modern-decoder',
      nLayers: 8, nHeads: 8, nKvHeads: 4, embedDim: 384, hiddenDim: 1024,
      contextLen: 512, vocabSize: 8192, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: true, precision: 'fp16', microBatchSize: 8, gradAccumSteps: 4,
      maxSteps: 1000, learningRate: 4e-4, warmupSteps: 80,
    },
  },
  {
    id: 'mf-125m-exp',
    label: 'MF-125M Experimental',
    stage: 'Stage 2: Experimental Scale (100M–500M)',
    summary: 'Needs ~100M+ clean tokens and multi-hour GPU time. Tight on T4 with checkpointing.',
    config: {
      family: 'modern-decoder',
      nLayers: 12, nHeads: 12, nKvHeads: 4, embedDim: 768, hiddenDim: 2048,
      contextLen: 1024, vocabSize: 16384, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: true, gradientCheckpointing: true, precision: 'bf16',
      microBatchSize: 2, gradAccumSteps: 16, maxSteps: 5000, learningRate: 3e-4, warmupSteps: 250,
    },
  },
  {
    id: 'mf-500m-exp',
    label: 'MF-500M Compact Pretrain',
    stage: 'Stage 2: Experimental Scale (100M–500M)',
    summary: 'Requires L4/A100 GPU and multi-GB clean corpora. Exceeds free T4 for full AdamW.',
    config: {
      family: 'modern-decoder',
      nLayers: 24, nHeads: 16, nKvHeads: 4, embedDim: 1024, hiddenDim: 2816,
      contextLen: 2048, vocabSize: 32000, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: true, gradientCheckpointing: true, precision: 'bf16',
      microBatchSize: 2, gradAccumSteps: 16, maxSteps: 15000, learningRate: 2.5e-4, warmupSteps: 500,
    },
  },
  {
    id: 'mf-1b-target',
    label: 'MF-1B Experiment',
    stage: 'Stage 3: Compact LLM (501M–1.5B)',
    summary: 'A100 40/80GB territory for full pretraining; T4 can only do QLoRA fine-tuning.',
    config: {
      family: 'modern-decoder',
      nLayers: 22, nHeads: 16, nKvHeads: 4, embedDim: 2048, hiddenDim: 5632,
      contextLen: 2048, vocabSize: 32000, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: false, gradientCheckpointing: true, precision: 'bf16',
      microBatchSize: 1, gradAccumSteps: 32, maxSteps: 25000, learningRate: 2e-4, warmupSteps: 1000,
    },
  },
  {
    id: 'mf-2.7b-blueprint',
    label: 'MF-2.7B Blueprint (Stage 4)',
    stage: 'Stage 4: Target Scale (1.5B–5B+)',
    summary: 'Long-term scratch goal. Requires multi-GPU cluster for pretraining; QLoRA works on T4/L4.',
    config: {
      family: 'modern-decoder',
      nLayers: 32, nHeads: 20, nKvHeads: 4, embedDim: 2560, hiddenDim: 6912,
      contextLen: 4096, vocabSize: 32000, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: false, gradientCheckpointing: true, precision: 'bf16',
      microBatchSize: 1, gradAccumSteps: 32, maxSteps: 50000, learningRate: 1.5e-4, warmupSteps: 2000,
    },
  },
  {
    id: 'mf-4.8b-blueprint',
    label: 'MF-4.8B Blueprint (Stage 4)',
    stage: 'Stage 4: Target Scale (1.5B–5B+)',
    summary: 'Exceeds single Colab GPU for full scratch AdamW. Needs A100 80GB+/multi-GPU or QLoRA.',
    config: {
      family: 'modern-decoder',
      nLayers: 32, nHeads: 32, nKvHeads: 8, embedDim: 3584, hiddenDim: 9728,
      contextLen: 4096, vocabSize: 32000, useRope: true, useRmsNorm: true, useSwiGlu: true,
      tieEmbeddings: false, gradientCheckpointing: true, precision: 'bf16',
      microBatchSize: 1, gradAccumSteps: 32, maxSteps: 80000, learningRate: 1.2e-4, warmupSteps: 2500,
    },
  },
];

export interface ScalingEstimate {
  parameterCount: number;
  stage: TrainingStageLabel;
  weightMemoryGb: number;
  gradientMemoryGb: number;
  optimizerMemoryGb: number;
  activationMemoryGb: number;
  cudaOverheadGb: number;
  totalVramGb: number;
  checkpointSizeGb: number;
  datasetTokensTarget: number;
  plannedTokensPerRun: number;
  estimatedFlops: number;
  estimatedHours: number;
  compatible: boolean;
  warnings: string[];
  blockers: string[];
  alternatives: string[];
}

export function computeModernTransformerParams(cfg: ModelArchitectureConfig): number {
  const {
    vocabSize: V,
    contextLen: C,
    nLayers: L,
    nHeads,
    embedDim: D,
    hiddenDim: H,
    tieEmbeddings,
    useRope,
    useRmsNorm,
    useSwiGlu,
    family,
  } = cfg;

  const kvHeads = Math.max(1, Math.min(nHeads, cfg.nKvHeads || nHeads));
  const headDim = Math.floor(D / Math.max(1, nHeads));
  const kvDim = kvHeads * headDim;
  const qDim = nHeads * headDim;

  const tokEmb = V * D;
  const posEmb = useRope && family === 'modern-decoder' ? 0 : C * D;

  const normParams = useRmsNorm ? D : 2 * D;
  const useBias = family === 'gpt-classic';

  // Attention: Q, K, V, O
  const attnProj =
    D * qDim + (useBias ? qDim : 0) +
    D * kvDim + (useBias ? kvDim : 0) +
    D * kvDim + (useBias ? kvDim : 0) +
    qDim * D + (useBias ? D : 0);

  // FFN: SwiGLU (gate + up + down) or Classic (up + down)
  const ffnParams = useSwiGlu
    ? D * H + D * H + H * D + (useBias ? 2 * H + D : 0)
    : D * H + H * D + (useBias ? H + D : 0);

  const perBlock = normParams + attnProj + normParams + ffnParams;
  const finalNorm = normParams;
  const head = tieEmbeddings ? 0 : D * V + (useBias ? V : 0);

  return tokEmb + posEmb + L * perBlock + finalNorm + head;
}

export function classifyStage(params: number): TrainingStageLabel {
  if (params < 100_000_000) return 'Stage 1: Pipeline Validation (1M–99M)';
  if (params <= 500_000_000) return 'Stage 2: Experimental Scale (100M–500M)';
  if (params <= 1_500_000_000) return 'Stage 3: Compact LLM (501M–1.5B)';
  return 'Stage 4: Target Scale (1.5B–5B+)';
}

/**
 * Estimates honest GPU memory, checkpoint size, compute FLOPs, duration, and compatibility
 * for a given Transformer configuration and GPU profile.
 */
export function estimateTrainingFeasibility(
  cfg: ModelArchitectureConfig,
  gpu: GpuHardwareProfile,
  availableDatasetTokens = 0
): ScalingEstimate {
  const params = computeModernTransformerParams(cfg);
  const stage = classifyStage(params);
  const isLora = cfg.trainingMethod === 'lora' || cfg.trainingMethod === 'qlora';
  const isQlora = cfg.trainingMethod === 'qlora' || cfg.precision === 'qlora-4bit';

  const bytesPerParamWeight = isQlora ? 0.55 : cfg.precision === 'fp32' ? 4 : 2;
  const trainableFraction = isLora ? 0.015 : 1.0;

  const weightMemoryGb = (params * bytesPerParamWeight) / 1e9;
  const gradientMemoryGb = (params * trainableFraction * 2) / 1e9;
  // Standard AdamW stores fp32 master/m/v states (~12 bytes/trainable param for full; ~8 for bf16+fp32 states)
  const optimizerMemoryGb = (params * trainableFraction * (cfg.precision === 'fp32' ? 8 : 12)) / 1e9;

  // Approximate activation memory per micro-batch: ~10 * B * S * D * L bytes (with ckpt ~2.5x reduced sq)
  const B = Math.max(1, cfg.microBatchSize);
  const S = Math.max(16, cfg.contextLen);
  const D = Math.max(64, cfg.embedDim);
  const L = Math.max(1, cfg.nLayers);
  const actFactor = cfg.gradientCheckpointing ? 2.5 : 10.0;
  const activationMemoryGb = (actFactor * B * S * D * L * 2) / 1e9;
  const cudaOverheadGb = gpu.vramGb > 0 ? 1.2 : 0;

  const totalVramGb =
    weightMemoryGb + gradientMemoryGb + optimizerMemoryGb + activationMemoryGb + cudaOverheadGb;

  // Full checkpoint saves weights + optimizer states if full training; adapter only if LoRA
  const checkpointSizeGb = isLora
    ? Math.max(0.02, (params * trainableFraction * 2) / 1e9)
    : weightMemoryGb + (optimizerMemoryGb * 0.67);

  // Chinchilla rule-of-thumb for scratch pretraining ≈ 20 tokens / param
  const datasetTokensTarget = isLora ? Math.max(50_000, availableDatasetTokens) : params * 20;
  const effectiveBatchTokens = B * Math.max(1, cfg.gradAccumSteps) * S;
  const plannedTokensPerRun = effectiveBatchTokens * Math.max(1, cfg.maxSteps);

  // 6*N*D FLOPs for full training; ~2.2*N*D for LoRA
  const flopsFactor = isLora ? 2.2 : 6;
  const estimatedFlops = flopsFactor * params * plannedTokensPerRun;
  // Realistic sustained utilization (~30% MFU on Colab GPUs)
  const effectiveFlopsPerSec = gpu.tflopsFp16 * 1e12 * 0.30;
  const estimatedHours = effectiveFlopsPerSec > 0 ? estimatedFlops / effectiveFlopsPerSec / 3600 : 0;

  const warnings: string[] = [];
  const blockers: string[] = [];
  const alternatives: string[] = [];

  if (cfg.embedDim % cfg.nHeads !== 0) {
    blockers.push(`Embedding dim (${cfg.embedDim}) must be divisible by attention heads (${cfg.nHeads}).`);
  }
  if (cfg.nHeads % Math.max(1, cfg.nKvHeads) !== 0) {
    blockers.push(`Attention heads (${cfg.nHeads}) must be divisible by GQA KV heads (${cfg.nKvHeads}).`);
  }
  if (cfg.precision === 'bf16' && !gpu.supportsBf16) {
    warnings.push(`${gpu.label} does not natively accelerate bf16; switch to fp16 + GradScaler.`);
  }
  if (gpu.vramGb === 0) {
    if (params > 20_000_000) {
      blockers.push('CPU-only runtime cannot practically train models above ~20M parameters.');
      alternatives.push('Switch Google Colab runtime to T4 GPU or run Stage 1 smoke test (<10M params).');
    } else {
      warnings.push('Training on CPU is 20x–100x slower than a Tesla T4 GPU.');
    }
  } else if (totalVramGb > gpu.vramGb) {
    blockers.push(
      `Estimated VRAM (${totalVramGb.toFixed(1)} GB) exceeds ${gpu.label} capacity (${gpu.vramGb} GB).`
    );
    if (!cfg.gradientCheckpointing) {
      alternatives.push('Enable Gradient Checkpointing to cut activation memory ~3–4x.');
    }
    if (B > 1) {
      alternatives.push('Reduce microBatchSize to 1 and increase gradAccumSteps.');
    }
    if (!isQlora && params >= 500_000_000) {
      alternatives.push('Switch from scratch full AdamW to 4-bit QLoRA fine-tuning on a pretrained base model.');
      alternatives.push('Or select a smaller Stage 1/2 architecture (5M–50M) for scratch pipeline testing on T4.');
    }
  } else if (totalVramGb > gpu.vramGb * 0.85) {
    warnings.push(
      `Tight VRAM headroom (${totalVramGb.toFixed(1)} / ${gpu.vramGb} GB). Enable gradient checkpointing to prevent OOM spikes.`
    );
  }

  if (!isLora && availableDatasetTokens > 0 && availableDatasetTokens < params * 2) {
    warnings.push(
      `Dataset has ${availableDatasetTokens.toLocaleString()} tokens, far below Chinchilla target (~${datasetTokensTarget.toLocaleString()} tokens for ${(params / 1e6).toFixed(1)}M params). Model will overfit quickly.`
    );
    alternatives.push('Collect/upload a larger clean corpus or use LoRA/SFT on a pretrained base model.');
  }

  if (estimatedHours > 10 && gpu.colabTier.includes('Free')) {
    warnings.push(
      `Estimated run (~${estimatedHours.toFixed(1)} hrs) approaches free Colab session limits (~12h max / idle disconnects). Ensure Drive checkpoint recovery is active.`
    );
  }

  return {
    parameterCount: params,
    stage,
    weightMemoryGb: Number(weightMemoryGb.toFixed(2)),
    gradientMemoryGb: Number(gradientMemoryGb.toFixed(2)),
    optimizerMemoryGb: Number(optimizerMemoryGb.toFixed(2)),
    activationMemoryGb: Number(activationMemoryGb.toFixed(2)),
    cudaOverheadGb,
    totalVramGb: Number(totalVramGb.toFixed(2)),
    checkpointSizeGb: Number(checkpointSizeGb.toFixed(3)),
    datasetTokensTarget,
    plannedTokensPerRun,
    estimatedFlops,
    estimatedHours: Number(estimatedHours.toFixed(2)),
    compatible: blockers.length === 0,
    warnings,
    blockers,
    alternatives,
  };
}
