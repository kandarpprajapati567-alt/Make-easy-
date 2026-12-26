import {
  GPU_HARDWARE_PROFILES,
  estimateTrainingFeasibility,
  type GpuHardwareProfile,
  type ModelArchitectureConfig,
} from './modelScaling';

export type PhasedModality = 'text' | 'image' | 'audio' | 'video' | 'multimodal';

export type PhaseStatus =
  | 'pending'
  | 'queued'
  | 'running'
  | 'paused'
  | 'interrupted'
  | 'completed'
  | 'failed';

export interface ModalityStrategy {
  id: string;
  modality: PhasedModality;
  label: string;
  engineType: string;
  description: string;
  supportsExactResume: boolean;
  defaultEpochs: number;
  defaultBatchSize: number;
  defaultLearningRate: number;
  defaultPhaseCount: number;
  checkpointOverheadSec: number;
  /** Approximate parameter count for non-text specialized PyTorch architectures */
  defaultParamCount: number;
  defaultLrDecayPerPhase: number;
  recommendedNotes: string;
}

export const MODALITY_STRATEGIES: ReadonlyArray<ModalityStrategy> = [
  {
    id: 'text-scratch-moderngpt',
    modality: 'text',
    label: 'ModernGPT Scratch Pretraining',
    engineType: 'ModernGPT-v3 (PyTorch)',
    description: 'Continues full weights + AdamW optimizer + scheduler + RNG state from exact .pt checkpoints across phases.',
    supportsExactResume: true,
    defaultEpochs: 12,
    defaultBatchSize: 8,
    defaultLearningRate: 5e-4,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 35,
    defaultParamCount: 4_850_000,
    defaultLrDecayPerPhase: 0.9,
    recommendedNotes: 'Best for Stage 1–2 experiments (5M–125M). Phase chaining uses /jobs/resume with tokenizer fingerprint verification.',
  },
  {
    id: 'text-lora-sft',
    modality: 'text',
    label: 'LoRA Fine-Tuning (SFT)',
    engineType: 'HF-PEFT LoRA (PyTorch)',
    description: 'Trains low-rank adapters sequentially across curated instruction/domain dataset phases.',
    supportsExactResume: true,
    defaultEpochs: 6,
    defaultBatchSize: 4,
    defaultLearningRate: 2e-4,
    defaultPhaseCount: 3,
    checkpointOverheadSec: 25,
    defaultParamCount: 500_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Memory-efficient on T4 GPU. Keep tokenizer and base model identical across all phases.',
  },
  {
    id: 'text-qlora-4bit',
    modality: 'text',
    label: 'QLoRA 4-bit Fine-Tuning',
    engineType: 'HF-BitsAndBytes QLoRA (PyTorch)',
    description: '4-bit quantized base weights with phased adapter checkpointing for larger compact LLMs on single T4.',
    supportsExactResume: true,
    defaultEpochs: 6,
    defaultBatchSize: 2,
    defaultLearningRate: 1.5e-4,
    defaultPhaseCount: 3,
    checkpointOverheadSec: 30,
    defaultParamCount: 1_500_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Requires bitsandbytes on CUDA GPU. Reduces VRAM footprint vs full fine-tuning, not total training tokens.',
  },
  {
    id: 'image-sd15-lora',
    modality: 'image',
    label: 'SD 1.5 Text-to-Image LoRA',
    engineType: 'Diffusers UNet LoRA (SD 1.5 fp16)',
    description: 'Fine-tunes Stable Diffusion 1.5 LoRA adapters from image+caption pairs to generate new images on Colab T4 GPU.',
    supportsExactResume: true,
    defaultEpochs: 8,
    defaultBatchSize: 1,
    defaultLearningRate: 1e-4,
    defaultPhaseCount: 3,
    checkpointOverheadSec: 35,
    defaultParamCount: 860_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Fits free Colab T4 (15 GB) in fp16 with gradient checkpointing. Requires diffusers, peft & accelerate.',
  },
  {
    id: 'image-sdxl-lora',
    modality: 'image',
    label: 'SDXL Image Generation LoRA',
    engineType: 'Diffusers UNet LoRA (SDXL fp16)',
    description: 'High-resolution 1024px image generation LoRA fine-tuning for custom styles, products, and characters.',
    supportsExactResume: true,
    defaultEpochs: 8,
    defaultBatchSize: 1,
    defaultLearningRate: 8e-5,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 45,
    defaultParamCount: 2_600_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Tight on free T4 (use L4 24 GB or A100 for reliable 1024px SDXL LoRA runs).',
  },
  {
    id: 'image-cnn-scratch',
    modality: 'image',
    label: 'Image CNN Progressive Phases',
    engineType: 'SimpleImageCNN (PyTorch Conv2d+BN)',
    description: 'Trains Conv2d+BatchNorm classifier sequentially across phases resuming full weights & AdamW moments.',
    supportsExactResume: true,
    defaultEpochs: 20,
    defaultBatchSize: 16,
    defaultLearningRate: 1e-3,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 15,
    defaultParamCount: 98_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Supports lower-resolution warmup to full imageSize refinement while preserving optimizer state.',
  },
  {
    id: 'image-cnn-curriculum',
    modality: 'image',
    label: 'Image Curriculum Fine-Tuning',
    engineType: 'SimpleImageCNN (Curriculum)',
    description: 'Splits image dataset rounds into coarse-to-fine LR decay phases with checkpoint safety at each boundary.',
    supportsExactResume: true,
    defaultEpochs: 24,
    defaultBatchSize: 16,
    defaultLearningRate: 8e-4,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 15,
    defaultParamCount: 98_000,
    defaultLrDecayPerPhase: 0.8,
    recommendedNotes: 'Classification/tagging model. Pick SD 1.5 LoRA above for generating new images.',
  },
  {
    id: 'audio-musicgen-lora',
    modality: 'audio',
    label: 'MusicGen Audio Generation LoRA',
    engineType: 'Transformers MusicGen-Small LoRA',
    description: 'Fine-tunes a compact text-to-audio/music model using audio clips and text descriptions on Colab GPU.',
    supportsExactResume: true,
    defaultEpochs: 8,
    defaultBatchSize: 1,
    defaultLearningRate: 1e-4,
    defaultPhaseCount: 3,
    checkpointOverheadSec: 30,
    defaultParamCount: 300_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Fits free Colab T4 (15 GB) in fp16. Requires transformers, peft & torchaudio on the GPU worker.',
  },
  {
    id: 'audio-tts-finetune',
    modality: 'audio',
    label: 'Voice / Speech Generation (TTS LoRA)',
    engineType: 'SpeechT5 / TTS Adapter (fp16)',
    description: 'Fine-tunes text-to-speech voice generation adapters from clean speech clips and transcripts.',
    supportsExactResume: true,
    defaultEpochs: 10,
    defaultBatchSize: 2,
    defaultLearningRate: 1e-4,
    defaultPhaseCount: 3,
    checkpointOverheadSec: 25,
    defaultParamCount: 145_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Fits free Colab T4 (15 GB). Keep transcripts clean and match sample rate (16 kHz / 24 kHz).',
  },
  {
    id: 'audio-crnn-mel',
    modality: 'audio',
    label: 'Audio CRNN (Log-Mel + BiGRU)',
    engineType: 'SimpleAudioCRNN (PyTorch)',
    description: 'Trains 2D-CNN + BiGRU spectrogram classifier across phases with full AdamW & epoch resume.',
    supportsExactResume: true,
    defaultEpochs: 20,
    defaultBatchSize: 16,
    defaultLearningRate: 1e-3,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 18,
    defaultParamCount: 162_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Classification model. Pick MusicGen LoRA or Voice/TTS above for generating audio.',
  },
  {
    id: 'audio-crnn-multiphase',
    modality: 'audio',
    label: 'Audio Long-Run Recovery',
    engineType: 'SimpleAudioCRNN (Resumable)',
    description: 'Breaks multi-hour audio classification runs into short checkpointed segments safe for free Colab disconnects.',
    supportsExactResume: true,
    defaultEpochs: 30,
    defaultBatchSize: 16,
    defaultLearningRate: 7e-4,
    defaultPhaseCount: 5,
    checkpointOverheadSec: 18,
    defaultParamCount: 162_000,
    defaultLrDecayPerPhase: 0.88,
    recommendedNotes: 'Full speech-to-text / TTS voice cloning requires pretrained Whisper/TTS weights on GPU.',
  },
  {
    id: 'video-animatediff-lora',
    modality: 'video',
    label: 'AnimateDiff Video Generation LoRA',
    engineType: 'Diffusers AnimateDiff Motion LoRA (fp16)',
    description: 'Fine-tunes motion LoRA adapters on top of SD 1.5 + AnimateDiff to generate short 16-frame video clips.',
    supportsExactResume: true,
    defaultEpochs: 6,
    defaultBatchSize: 1,
    defaultLearningRate: 8e-5,
    defaultPhaseCount: 3,
    checkpointOverheadSec: 45,
    defaultParamCount: 1_500_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Fits free Colab T4 (15 GB) in fp16 with attention slicing & 16 frames @ 512px (slow per phase).',
  },
  {
    id: 'video-cogvideox-lora',
    modality: 'video',
    label: 'CogVideoX-2B Video Generation LoRA',
    engineType: 'Diffusers CogVideoX DiT LoRA',
    description: 'Higher-fidelity text-to-video / image-to-video DiT LoRA fine-tuning for smooth multi-second clips.',
    supportsExactResume: true,
    defaultEpochs: 6,
    defaultBatchSize: 1,
    defaultLearningRate: 5e-5,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 60,
    defaultParamCount: 2_000_000_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Needs ~19.5 GB VRAM — recommended for Colab L4 (24 GB) or A100 (40/80 GB), not free T4.',
  },
  {
    id: 'video-3dcnn-clips',
    modality: 'video',
    label: 'Video 3D-CNN Action Phases',
    engineType: 'SimpleVideo3DCNN (PyTorch Conv3d)',
    description: 'Trains spatiotemporal Conv3d clip model sequentially across phases saving weights, AdamW state & step count.',
    supportsExactResume: true,
    defaultEpochs: 16,
    defaultBatchSize: 8,
    defaultLearningRate: 8e-4,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 25,
    defaultParamCount: 22_000,
    defaultLrDecayPerPhase: 0.85,
    recommendedNotes: 'Action recognition classifier. Pick AnimateDiff / CogVideoX LoRA above for generating video.',
  },
  {
    id: 'video-temporal-progressive',
    modality: 'video',
    label: 'Video Progressive Clip Schedule',
    engineType: 'SimpleVideo3DCNN (Progressive)',
    description: 'Splits video action epochs into recoverable phases with decaying LR and strict checkpoint validation.',
    supportsExactResume: true,
    defaultEpochs: 20,
    defaultBatchSize: 4,
    defaultLearningRate: 6e-4,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 25,
    defaultParamCount: 22_000,
    defaultLrDecayPerPhase: 0.82,
    recommendedNotes: 'Action classification model. Full text-to-video generation uses AnimateDiff / CogVideoX LoRA.',
  },
  {
    id: 'multimodal-clip-joint',
    modality: 'multimodal',
    label: 'CLIP Dual-Encoder Contrastive',
    engineType: 'DualEncoderCLIP (Symmetric InfoNCE)',
    description: 'Aligns vision and text projectors across phases resuming both encoders, logit_scale, and AdamW state.',
    supportsExactResume: true,
    defaultEpochs: 20,
    defaultBatchSize: 16,
    defaultLearningRate: 1e-3,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 20,
    defaultParamCount: 66_000,
    defaultLrDecayPerPhase: 0.88,
    recommendedNotes: 'Higher batch sizes improve InfoNCE negative pairs; keep embedDim identical across phases.',
  },
  {
    id: 'multimodal-progressive-unfreeze',
    modality: 'multimodal',
    label: 'Multimodal Progressive Alignment',
    engineType: 'DualEncoderCLIP (Phased LR)',
    description: 'Warmup alignment in early phases followed by lower-LR refinement phases with atomic checkpoint handoff.',
    supportsExactResume: true,
    defaultEpochs: 24,
    defaultBatchSize: 16,
    defaultLearningRate: 1e-3,
    defaultPhaseCount: 4,
    checkpointOverheadSec: 20,
    defaultParamCount: 66_000,
    defaultLrDecayPerPhase: 0.78,
    recommendedNotes: 'Splitting alignment into phases adds checkpoint I/O overhead but protects against Colab timeouts.',
  },
];

export function getStrategiesForModality(modality: PhasedModality): ModalityStrategy[] {
  return MODALITY_STRATEGIES.filter((s) => s.modality === modality);
}

export interface PhaseDatasetRef {
  id: string;
  label: string;
  kind: 'corpus-facts' | 'media-pack' | 'drive-shard' | 'custom-ref';
  itemCount?: number;
  wordOrTokenEstimate?: number;
  hash?: string;
}

export interface PhaseCheckpointRef {
  filename: string;
  path?: string;
  sha256?: string | null;
  sizeBytes?: number;
  savedAt: string;
  modality: PhasedModality;
  epochCompleted: number;
  globalStepCompleted: number;
  paramCount?: number;
  tokenizerFingerprint?: string;
  resumedFrom?: string;
}

export interface PhaseMetrics {
  finalTrainLoss?: number;
  finalValLoss?: number;
  bestValLoss?: number;
  valPerplexity?: number;
  valTop1Accuracy?: number;
  elapsedSec: number;
  lossHistory?: Array<{ step: number; epoch?: number; trainLoss: number; valLoss?: number }>;
}

export interface TrainingPhase {
  phaseNumber: number;
  label: string;
  status: PhaseStatus;
  targetEpochs: number;
  targetSteps: number;
  completedEpochs: number;
  completedSteps: number;
  learningRate: number;
  datasetRef: PhaseDatasetRef;
  resumedFromCheckpoint: string | null;
  checkpointRef: PhaseCheckpointRef | null;
  workerJobId: string | null;
  metrics: PhaseMetrics;
  startedAt: string | null;
  pausedAt: string | null;
  completedAt: string | null;
  error: string | null;
}

export interface PhasedResourceEstimate {
  modality: PhasedModality;
  strategyId: string;
  gpuProfileId: string;
  gpuLabel: string;
  parameterCount: number;
  weightMemoryGb: number;
  gradientMemoryGb: number;
  optimizerMemoryGb: number;
  activationMemoryGb: number;
  cudaOverheadGb: number;
  peakVramGb: number;
  singleCheckpointGb: number;
  rollingStorageGb: number;
  keepAllStorageGb: number;
  unphasedTotalFlops: number;
  unphasedTotalHours: number;
  checkpointOverheadMinutes: number;
  totalHoursWithOverhead: number;
  perPhaseAvgHours: number;
  compatible: boolean;
  warnings: string[];
  blockers: string[];
  computeConservationNote: string;
}

export interface PhasedTrainingConfig {
  modality: PhasedModality;
  strategyId: string;
  gpuProfileId: string;
  totalEpochs: number;
  stepsPerEpoch: number;
  batchSize: number;
  baseLearningRate: number;
  lrDecayPerPhase: number;
  // Text-specific options (optional)
  baseModel?: string;
  contextLen?: number;
  embedDim?: number;
  hiddenDim?: number;
  nLayers?: number;
  nHeads?: number;
  vocabSize?: number;
  // Modality-specific options (optional)
  numClasses?: number;
  imageSize?: number;
  numFrames?: number;
  melBands?: number;
  embedDimMm?: number;
}

export interface PhasedTrainingPlan {
  id: string;
  schema: 'modelfoundry-phased-plan-v1';
  name: string;
  modality: PhasedModality;
  strategyId: string;
  config: PhasedTrainingConfig;
  datasetRef: PhaseDatasetRef;
  phaseCount: number;
  totalTargetEpochs: number;
  totalTargetSteps: number;
  cumulativeCompletedEpochs: number;
  cumulativeCompletedSteps: number;
  currentPhaseNumber: number;
  autoRunSequential: boolean;
  keepAllCheckpoints: boolean;
  phases: TrainingPhase[];
  estimate: PhasedResourceEstimate;
  latestCheckpoint: PhaseCheckpointRef | null;
  status: 'ready' | 'running' | 'paused' | 'interrupted' | 'completed' | 'failed';
  createdAt: string;
  updatedAt: string;
}

export interface EstimatePhasedInput {
  modality: PhasedModality;
  strategyId: string;
  gpuProfileId: string;
  phaseCount: number;
  totalEpochs: number;
  stepsPerEpoch: number;
  batchSize: number;
  baseLearningRate: number;
  datasetTokensOrSamples?: number;
  // Optional architecture overrides
  contextLen?: number;
  embedDim?: number;
  hiddenDim?: number;
  nLayers?: number;
  nHeads?: number;
  vocabSize?: number;
  numClasses?: number;
  imageSize?: number;
  numFrames?: number;
  melBands?: number;
  embedDimMm?: number;
}

export function getGpuProfile(gpuProfileId: string): GpuHardwareProfile {
  return GPU_HARDWARE_PROFILES.find((p) => p.id === gpuProfileId) ?? GPU_HARDWARE_PROFILES[1];
}

export function estimatePhasedResources(input: EstimatePhasedInput): PhasedResourceEstimate {
  const gpu = getGpuProfile(input.gpuProfileId);
  const strategy =
    MODALITY_STRATEGIES.find((s) => s.id === input.strategyId) ??
    getStrategiesForModality(input.modality)[0];
  const safePhases = Math.max(1, Math.min(24, Math.round(input.phaseCount || 1)));
  const totalEpochs = Math.max(1, Math.round(input.totalEpochs || strategy.defaultEpochs));
  const stepsPerEpoch = Math.max(1, Math.round(input.stepsPerEpoch || 25));
  const totalSteps = totalEpochs * stepsPerEpoch;
  const batchSize = Math.max(1, Math.round(input.batchSize || strategy.defaultBatchSize));
  const overheadMinutes = Number(
    (((safePhases) * strategy.checkpointOverheadSec) / 60).toFixed(2)
  );
  const computeConservationNote =
    `Splitting training into ${safePhases} phases enables safe pause/resume across sessions & days, ` +
    `but does NOT reduce total compute FLOPs or GPU time (adds ~${overheadMinutes} min checkpoint I/O overhead).`;

  if (input.modality === 'text') {
    const isLora = strategy.id === 'text-lora-sft';
    const isQlora = strategy.id === 'text-qlora-4bit';
    const archCfg: ModelArchitectureConfig = {
      name: strategy.label,
      family: 'modern-decoder',
      contextLen: input.contextLen ?? (isLora || isQlora ? 512 : 256),
      vocabSize: input.vocabSize ?? (isLora || isQlora ? 32000 : 1536),
      nLayers: input.nLayers ?? (isQlora ? 24 : isLora ? 24 : 6),
      nHeads: input.nHeads ?? (isQlora ? 14 : isLora ? 14 : 8),
      nKvHeads: isQlora || isLora ? 2 : 4,
      embedDim: input.embedDim ?? (isQlora ? 896 : isLora ? 896 : 256),
      hiddenDim: input.hiddenDim ?? (isQlora ? 4864 : isLora ? 4864 : 1024),
      tieEmbeddings: true,
      useRope: true,
      useRmsNorm: true,
      useSwiGlu: true,
      gradientCheckpointing: isLora || isQlora,
      precision: isQlora ? 'qlora-4bit' : gpu.supportsBf16 ? 'bf16' : 'fp16',
      microBatchSize: Math.max(1, Math.min(batchSize, 16)),
      gradAccumSteps: 2,
      learningRate: input.baseLearningRate || strategy.defaultLearningRate,
      warmupSteps: Math.max(10, Math.round(totalSteps * 0.05)),
      weightDecay: 0.01,
      maxSteps: totalSteps,
      evalInterval: Math.max(10, Math.round(totalSteps / 10)),
      checkpointInterval: stepsPerEpoch,
      scheduler: 'cosine',
      trainingMethod: isQlora ? 'qlora' : isLora ? 'lora' : 'scratch',
    };
    const textEst = estimateTrainingFeasibility(archCfg, gpu, input.datasetTokensOrSamples ?? 0);
    const singleCkptGb = Math.max(0.005, textEst.checkpointSizeGb);
    const totalHoursWithOverhead = Number(
      (textEst.estimatedHours + overheadMinutes / 60).toFixed(3)
    );
    return {
      modality: 'text',
      strategyId: strategy.id,
      gpuProfileId: gpu.id,
      gpuLabel: gpu.label,
      parameterCount: textEst.parameterCount,
      weightMemoryGb: textEst.weightMemoryGb,
      gradientMemoryGb: textEst.gradientMemoryGb,
      optimizerMemoryGb: textEst.optimizerMemoryGb,
      activationMemoryGb: textEst.activationMemoryGb,
      cudaOverheadGb: textEst.cudaOverheadGb,
      peakVramGb: textEst.totalVramGb,
      singleCheckpointGb: Number(singleCkptGb.toFixed(3)),
      rollingStorageGb: Number((singleCkptGb * 2).toFixed(3)),
      keepAllStorageGb: Number((singleCkptGb * safePhases).toFixed(3)),
      unphasedTotalFlops: textEst.estimatedFlops,
      unphasedTotalHours: Number(textEst.estimatedHours.toFixed(3)),
      checkpointOverheadMinutes: overheadMinutes,
      totalHoursWithOverhead,
      perPhaseAvgHours: Number((totalHoursWithOverhead / safePhases).toFixed(3)),
      compatible: textEst.compatible,
      warnings: textEst.warnings,
      blockers: textEst.blockers,
      computeConservationNote,
    };
  }

  // Realistic fp16 LoRA resource accounting for Image / Audio / Video Generation strategies
  const generativeProfiles: Record<
    string,
    {
      baseVramGb: number;
      adapterParams: number;
      ckptGb: number;
      secPerStepT4: number;
      note: string;
    }
  > = {
    'image-sd15-lora': {
      baseVramGb: 6.4,
      adapterParams: 12_000_000,
      ckptGb: 0.095,
      secPerStepT4: 1.4,
      note: 'SD 1.5 fp16 LoRA fits free Colab T4 (15 GB) with gradient checkpointing.',
    },
    'image-sdxl-lora': {
      baseVramGb: 13.8,
      adapterParams: 28_000_000,
      ckptGb: 0.22,
      secPerStepT4: 3.6,
      note: 'SDXL 1024px LoRA is tight on T4; L4 (24 GB) or A100 is recommended.',
    },
    'audio-musicgen-lora': {
      baseVramGb: 5.2,
      adapterParams: 8_000_000,
      ckptGb: 0.065,
      secPerStepT4: 1.1,
      note: 'MusicGen-Small fp16 LoRA fits free Colab T4 (15 GB).',
    },
    'audio-tts-finetune': {
      baseVramGb: 4.0,
      adapterParams: 5_000_000,
      ckptGb: 0.045,
      secPerStepT4: 0.8,
      note: 'SpeechT5 / TTS fp16 LoRA fits free Colab T4 (15 GB).',
    },
    'video-animatediff-lora': {
      baseVramGb: 10.8,
      adapterParams: 18_000_000,
      ckptGb: 0.145,
      secPerStepT4: 4.8,
      note: 'AnimateDiff 16-frame Motion LoRA fits T4 in fp16 with attention slicing.',
    },
    'video-cogvideox-lora': {
      baseVramGb: 19.5,
      adapterParams: 42_000_000,
      ckptGb: 0.34,
      secPerStepT4: 9.5,
      note: 'CogVideoX-2B LoRA needs ~19.5 GB VRAM — use L4 (24 GB) or A100.',
    },
  };

  const genProfile = generativeProfiles[strategy.id];
  if (genProfile) {
    const baseWeightsGb = (strategy.defaultParamCount * 2) / 1e9;
    const gradGb = (genProfile.adapterParams * 2) / 1e9;
    const optGb = (genProfile.adapterParams * 8) / 1e9;
    const actGb = Math.max(0.8, genProfile.baseVramGb - baseWeightsGb - gradGb - optGb - 0.9) * Math.max(1, batchSize * 0.65);
    const cudaOverheadGb = gpu.vramGb > 0 ? 0.9 : 0;
    const totalVramGb = baseWeightsGb + gradGb + optGb + actGb + cudaOverheadGb;
    const t4SpeedFactor = Math.max(0.25, gpu.tflopsFp16 / 65);
    const unphasedTotalHours = (totalSteps * genProfile.secPerStepT4) / t4SpeedFactor / 3600;
    const totalHoursWithOverhead = unphasedTotalHours + overheadMinutes / 60;
    const warnings: string[] = [genProfile.note];
    const blockers: string[] = [];
    if (gpu.vramGb === 0) {
      blockers.push(`Generative ${input.modality} LoRA training requires a CUDA GPU (connect free Colab T4 or L4).`);
    } else if (totalVramGb > gpu.vramGb) {
      blockers.push(
        `Estimated VRAM (${totalVramGb.toFixed(1)} GB) exceeds ${gpu.label} (${gpu.vramGb} GB). Switch to a larger GPU or pick a smaller LoRA strategy.`
      );
    }
    return {
      modality: input.modality,
      strategyId: strategy.id,
      gpuProfileId: gpu.id,
      gpuLabel: gpu.label,
      parameterCount: strategy.defaultParamCount,
      weightMemoryGb: Number(baseWeightsGb.toFixed(3)),
      gradientMemoryGb: Number(gradGb.toFixed(3)),
      optimizerMemoryGb: Number(optGb.toFixed(3)),
      activationMemoryGb: Number(actGb.toFixed(3)),
      cudaOverheadGb,
      peakVramGb: Number(totalVramGb.toFixed(2)),
      singleCheckpointGb: genProfile.ckptGb,
      rollingStorageGb: Number((genProfile.ckptGb * 2).toFixed(3)),
      keepAllStorageGb: Number((genProfile.ckptGb * safePhases).toFixed(3)),
      unphasedTotalFlops: strategy.defaultParamCount * 6 * totalSteps * batchSize * 256,
      unphasedTotalHours: Number(unphasedTotalHours.toFixed(4)),
      checkpointOverheadMinutes: overheadMinutes,
      totalHoursWithOverhead: Number(totalHoursWithOverhead.toFixed(4)),
      perPhaseAvgHours: Number((totalHoursWithOverhead / safePhases).toFixed(4)),
      compatible: blockers.length === 0,
      warnings,
      blockers,
      computeConservationNote,
    };
  }

  // Genuine parameter/VRAM/FLOPs accounting for Image, Audio, Video, and Multimodal PyTorch architectures
  const numClasses = Math.max(2, input.numClasses ?? 4);
  const imageSize = Math.max(16, input.imageSize ?? 64);
  const numFrames = Math.max(2, input.numFrames ?? 8);
  const melBands = Math.max(16, input.melBands ?? 40);
  const embedDimMm = Math.max(16, input.embedDimMm ?? 128);

  let params = strategy.defaultParamCount;
  let actBytesPerSample = 2 * 1024 * 1024;
  let flopsPerSample = 1e7;

  if (input.modality === 'image') {
    // SimpleImageCNN: Conv2d(3,32,3)+BN + Conv2d(32,64,3)+BN + Conv2d(64,128,3)+BN + Linear(128,C)
    params = (3 * 32 * 9 + 96) + (32 * 64 * 9 + 192) + (64 * 128 * 9 + 384) + (128 * numClasses + numClasses);
    actBytesPerSample = imageSize * imageSize * (32 + 64 + 128) * 2;
    flopsPerSample = 6 * params * (imageSize / 16) ** 2;
  } else if (input.modality === 'audio') {
    // SimpleAudioCRNN: Conv2d(1,16,3)+Conv2d(16,32,3)+Linear(128,64)+BiGRU(64,64)+Linear(128,C)
    params = (1 * 16 * 9 + 48) + (16 * 32 * 9 + 96) + (128 * 64 + 64) + 2 * (3 * (64 * 64 + 64 * 64 + 128)) + (128 * numClasses + numClasses);
    actBytesPerSample = melBands * 64 * 48 * 2;
    flopsPerSample = 6 * params * Math.max(1, melBands / 20);
  } else if (input.modality === 'video') {
    // SimpleVideo3DCNN: Conv3d(3,16,3)+BN + Conv3d(16,32,3)+BN + Linear(32,C)
    params = (3 * 16 * 27 + 48) + (16 * 32 * 27 + 96) + (32 * numClasses + numClasses);
    actBytesPerSample = numFrames * imageSize * imageSize * 48 * 2;
    flopsPerSample = 6 * params * numFrames * (imageSize / 16) ** 2;
  } else {
    // DualEncoderCLIP: img_proj(128,E)+LN + txt_proj(128,E)+LN + logit_scale
    params = 2 * (128 * embedDimMm + embedDimMm + 2 * embedDimMm) + 1;
    actBytesPerSample = (128 + embedDimMm) * 32 * 4;
    flopsPerSample = 6 * params * 4;
  }

  const weightMemoryGb = (params * 4) / 1e9;
  const gradientMemoryGb = (params * 4) / 1e9;
  const optimizerMemoryGb = (params * 8) / 1e9;
  const activationMemoryGb = (batchSize * actBytesPerSample) / 1e9;
  const cudaOverheadGb = gpu.vramGb > 0 ? 0.65 : 0;
  const totalVramGb = weightMemoryGb + gradientMemoryGb + optimizerMemoryGb + activationMemoryGb + cudaOverheadGb;
  // Saved .pt checkpoint includes float32 model weights + AdamW states (~12 bytes/param) + small metadata
  const singleCkptGb = Math.max(0.001, (params * 12) / 1e9 + 0.001);

  const samplesProcessed = totalSteps * batchSize;
  const unphasedTotalFlops = flopsPerSample * samplesProcessed;
  const effectiveFlopsPerSec = Math.max(1e9, gpu.tflopsFp16 * 1e12 * 0.2);
  const unphasedTotalHours = unphasedTotalFlops / effectiveFlopsPerSec / 3600;
  const totalHoursWithOverhead = unphasedTotalHours + overheadMinutes / 60;

  const warnings: string[] = [];
  const blockers: string[] = [];
  if (gpu.vramGb > 0 && totalVramGb > gpu.vramGb) {
    blockers.push(
      `Estimated VRAM (${totalVramGb.toFixed(2)} GB) exceeds ${gpu.label} (${gpu.vramGb} GB). Lower batchSize or imageSize/numFrames.`
    );
  }
  if (gpu.vramGb === 0) {
    warnings.push('CPU-only mode works for small experiments, but GPU (Colab T4) is strongly recommended for faster phases.');
  }
  if (input.modality === 'video' && numFrames >= 16 && imageSize >= 128) {
    warnings.push('High frame count + resolution increases 3D-CNN activation memory sharply.');
  }

  return {
    modality: input.modality,
    strategyId: strategy.id,
    gpuProfileId: gpu.id,
    gpuLabel: gpu.label,
    parameterCount: params,
    weightMemoryGb: Number(weightMemoryGb.toFixed(4)),
    gradientMemoryGb: Number(gradientMemoryGb.toFixed(4)),
    optimizerMemoryGb: Number(optimizerMemoryGb.toFixed(4)),
    activationMemoryGb: Number(activationMemoryGb.toFixed(4)),
    cudaOverheadGb,
    peakVramGb: Number(totalVramGb.toFixed(3)),
    singleCheckpointGb: Number(singleCkptGb.toFixed(3)),
    rollingStorageGb: Number((singleCkptGb * 2).toFixed(3)),
    keepAllStorageGb: Number((singleCkptGb * safePhases).toFixed(3)),
    unphasedTotalFlops,
    unphasedTotalHours: Number(unphasedTotalHours.toFixed(4)),
    checkpointOverheadMinutes: overheadMinutes,
    totalHoursWithOverhead: Number(totalHoursWithOverhead.toFixed(4)),
    perPhaseAvgHours: Number((totalHoursWithOverhead / safePhases).toFixed(4)),
    compatible: blockers.length === 0,
    warnings,
    blockers,
    computeConservationNote,
  };
}

export interface CreatePhasedPlanInput {
  name: string;
  config: PhasedTrainingConfig;
  phaseCount: number;
  datasetRef: PhaseDatasetRef;
  phaseDatasetRefs?: PhaseDatasetRef[];
  autoRunSequential?: boolean;
  keepAllCheckpoints?: boolean;
}

/**
 * Splits a training plan into configurable sequential phases with exact epoch/step allocations,
 * LR decay schedule across phases, dataset references, and honest compute/VRAM estimates.
 */
export function createPhasedTrainingPlan(input: CreatePhasedPlanInput): PhasedTrainingPlan {
  const cleanName = input.name.trim();
  if (cleanName.length < 2) {
    throw new Error('Provide a plan name with at least 2 characters.');
  }
  const safePhaseCount = Math.max(1, Math.min(24, Math.round(input.phaseCount)));
  const totalEpochs = Math.max(safePhaseCount, Math.round(input.config.totalEpochs));
  const stepsPerEpoch = Math.max(1, Math.round(input.config.stepsPerEpoch));
  const totalSteps = totalEpochs * stepsPerEpoch;

  const baseEpochsPerPhase = Math.floor(totalEpochs / safePhaseCount);
  const remainder = totalEpochs % safePhaseCount;

  const phases: TrainingPhase[] = [];
  for (let i = 0; i < safePhaseCount; i++) {
    const phaseNumber = i + 1;
    const targetEpochs = baseEpochsPerPhase + (i < remainder ? 1 : 0);
    const targetSteps = targetEpochs * stepsPerEpoch;
    const decayFactor = Math.pow(
      Math.max(0.4, Math.min(1, input.config.lrDecayPerPhase || 0.9)),
      i
    );
    const lr = Number((input.config.baseLearningRate * decayFactor).toExponential(3));
    const phaseDataset = input.phaseDatasetRefs?.[i] ?? input.datasetRef;
    phases.push({
      phaseNumber,
      label: `Phase ${phaseNumber}/${safePhaseCount}`,
      status: 'pending',
      targetEpochs,
      targetSteps,
      completedEpochs: 0,
      completedSteps: 0,
      learningRate: lr,
      datasetRef: { ...phaseDataset },
      resumedFromCheckpoint: null,
      checkpointRef: null,
      workerJobId: null,
      metrics: { elapsedSec: 0 },
      startedAt: null,
      pausedAt: null,
      completedAt: null,
      error: null,
    });
  }

  const estimate = estimatePhasedResources({
    modality: input.config.modality,
    strategyId: input.config.strategyId,
    gpuProfileId: input.config.gpuProfileId,
    phaseCount: safePhaseCount,
    totalEpochs,
    stepsPerEpoch,
    batchSize: input.config.batchSize,
    baseLearningRate: input.config.baseLearningRate,
    datasetTokensOrSamples: input.datasetRef.wordOrTokenEstimate ?? input.datasetRef.itemCount ?? 0,
    contextLen: input.config.contextLen,
    embedDim: input.config.embedDim,
    hiddenDim: input.config.hiddenDim,
    nLayers: input.config.nLayers,
    nHeads: input.config.nHeads,
    vocabSize: input.config.vocabSize,
    numClasses: input.config.numClasses,
    imageSize: input.config.imageSize,
    numFrames: input.config.numFrames,
    melBands: input.config.melBands,
    embedDimMm: input.config.embedDimMm,
  });

  const now = new Date().toISOString();
  return {
    id: `phaseplan_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    schema: 'modelfoundry-phased-plan-v1',
    name: cleanName,
    modality: input.config.modality,
    strategyId: input.config.strategyId,
    config: { ...input.config, totalEpochs, stepsPerEpoch },
    datasetRef: { ...input.datasetRef },
    phaseCount: safePhaseCount,
    totalTargetEpochs: totalEpochs,
    totalTargetSteps: totalSteps,
    cumulativeCompletedEpochs: 0,
    cumulativeCompletedSteps: 0,
    currentPhaseNumber: 1,
    autoRunSequential: Boolean(input.autoRunSequential),
    keepAllCheckpoints: input.keepAllCheckpoints ?? true,
    phases,
    estimate,
    latestCheckpoint: null,
    status: 'ready',
    createdAt: now,
    updatedAt: now,
  };
}

export function canStartPhase(
  plan: PhasedTrainingPlan,
  phaseNumber: number
): { allowed: boolean; reason?: string; resumeCheckpoint: PhaseCheckpointRef | null } {
  const phase = plan.phases.find((p) => p.phaseNumber === phaseNumber);
  if (!phase) {
    return { allowed: false, reason: `Phase ${phaseNumber} does not exist.`, resumeCheckpoint: null };
  }
  if (phase.status === 'completed') {
    return { allowed: false, reason: `Phase ${phaseNumber} is already completed.`, resumeCheckpoint: null };
  }
  if (phase.status === 'running') {
    return { allowed: false, reason: `Phase ${phaseNumber} is already running.`, resumeCheckpoint: null };
  }
  if (plan.phases.some((p) => p.status === 'running')) {
    return { allowed: false, reason: 'Another phase in this plan is currently running.', resumeCheckpoint: null };
  }
  if (phaseNumber === 1) {
    return { allowed: true, resumeCheckpoint: phase.checkpointRef };
  }
  const prev = plan.phases.find((p) => p.phaseNumber === phaseNumber - 1);
  if (!prev || prev.status !== 'completed') {
    return {
      allowed: false,
      reason: `Phase ${phaseNumber - 1} must genuinely complete before starting Phase ${phaseNumber}.`,
      resumeCheckpoint: null,
    };
  }
  if (!prev.checkpointRef || !prev.checkpointRef.filename) {
    return {
      allowed: false,
      reason: `Phase ${phaseNumber - 1} has no verified checkpoint file to resume from.`,
      resumeCheckpoint: null,
    };
  }
  return { allowed: true, resumeCheckpoint: phase.checkpointRef ?? prev.checkpointRef };
}

function recomputePlanTotals(plan: PhasedTrainingPlan): PhasedTrainingPlan {
  const completedEpochs = plan.phases.reduce((s, p) => s + p.completedEpochs, 0);
  const completedSteps = plan.phases.reduce((s, p) => s + p.completedSteps, 0);
  const anyRunning = plan.phases.some((p) => p.status === 'running' || p.status === 'queued');
  const allCompleted = plan.phases.every((p) => p.status === 'completed');
  const anyPaused = plan.phases.some((p) => p.status === 'paused');
  const anyInterrupted = plan.phases.some((p) => p.status === 'interrupted');
  const anyFailed = plan.phases.some((p) => p.status === 'failed');

  const firstIncomplete = plan.phases.find((p) => p.status !== 'completed');
  const latestCkpt = [...plan.phases]
    .reverse()
    .find((p) => p.checkpointRef && p.checkpointRef.filename)?.checkpointRef ?? plan.latestCheckpoint;

  let status: PhasedTrainingPlan['status'] = 'ready';
  if (allCompleted) status = 'completed';
  else if (anyRunning) status = 'running';
  else if (anyPaused) status = 'paused';
  else if (anyInterrupted) status = 'interrupted';
  else if (anyFailed) status = 'failed';

  return {
    ...plan,
    cumulativeCompletedEpochs: completedEpochs,
    cumulativeCompletedSteps: completedSteps,
    currentPhaseNumber: firstIncomplete?.phaseNumber ?? plan.phaseCount,
    latestCheckpoint: latestCkpt,
    status,
    updatedAt: new Date().toISOString(),
  };
}

export function recordPhaseStarted(
  plan: PhasedTrainingPlan,
  phaseNumber: number,
  workerJobId: string,
  resumedFromCheckpoint: string | null
): PhasedTrainingPlan {
  const check = canStartPhase(plan, phaseNumber);
  if (!check.allowed) {
    throw new Error(check.reason || `Cannot start Phase ${phaseNumber}`);
  }
  const now = new Date().toISOString();
  const nextPhases = plan.phases.map((p) =>
    p.phaseNumber === phaseNumber
      ? {
          ...p,
          status: 'running' as const,
          workerJobId,
          resumedFromCheckpoint,
          startedAt: p.startedAt ?? now,
          pausedAt: null,
          error: null,
        }
      : p
  );
  return recomputePlanTotals({ ...plan, phases: nextPhases });
}

export function recordPhaseProgress(
  plan: PhasedTrainingPlan,
  phaseNumber: number,
  update: {
    completedEpochs?: number;
    completedSteps?: number;
    trainLoss?: number;
    valLoss?: number;
    bestValLoss?: number;
    valPerplexity?: number;
    valTop1Accuracy?: number;
    elapsedSec?: number;
    lossHistory?: Array<{ step: number; epoch?: number; trainLoss: number; valLoss?: number }>;
    checkpointRef?: PhaseCheckpointRef | null;
  }
): PhasedTrainingPlan {
  const nextPhases = plan.phases.map((p) => {
    if (p.phaseNumber !== phaseNumber) return p;
    return {
      ...p,
      completedEpochs:
        typeof update.completedEpochs === 'number'
          ? Math.max(p.completedEpochs, update.completedEpochs)
          : p.completedEpochs,
      completedSteps:
        typeof update.completedSteps === 'number'
          ? Math.max(p.completedSteps, update.completedSteps)
          : p.completedSteps,
      checkpointRef: update.checkpointRef ?? p.checkpointRef,
      metrics: {
        ...p.metrics,
        finalTrainLoss:
          typeof update.trainLoss === 'number' && Number.isFinite(update.trainLoss)
            ? update.trainLoss
            : p.metrics.finalTrainLoss,
        finalValLoss:
          typeof update.valLoss === 'number' && Number.isFinite(update.valLoss)
            ? update.valLoss
            : p.metrics.finalValLoss,
        bestValLoss:
          typeof update.bestValLoss === 'number' && Number.isFinite(update.bestValLoss)
            ? update.bestValLoss
            : p.metrics.bestValLoss,
        valPerplexity: update.valPerplexity ?? p.metrics.valPerplexity,
        valTop1Accuracy: update.valTop1Accuracy ?? p.metrics.valTop1Accuracy,
        elapsedSec:
          typeof update.elapsedSec === 'number' && update.elapsedSec >= 0
            ? update.elapsedSec
            : p.metrics.elapsedSec,
        lossHistory: update.lossHistory ?? p.metrics.lossHistory,
      },
    };
  });
  return recomputePlanTotals({ ...plan, phases: nextPhases });
}

export function recordPhasePaused(
  plan: PhasedTrainingPlan,
  phaseNumber: number,
  reason?: string
): PhasedTrainingPlan {
  const now = new Date().toISOString();
  const nextPhases = plan.phases.map((p) =>
    p.phaseNumber === phaseNumber
      ? {
          ...p,
          status: 'paused' as const,
          pausedAt: now,
          error: reason ?? null,
        }
      : p
  );
  return recomputePlanTotals({ ...plan, phases: nextPhases });
}

export interface PhaseCompletionEvidence {
  actualEpochsCompleted: number;
  actualStepsCompleted: number;
  finalTrainLoss: number;
  finalValLoss?: number;
  bestValLoss?: number;
  valPerplexity?: number;
  valTop1Accuracy?: number;
  elapsedSec: number;
  checkpointRef: PhaseCheckpointRef;
  lossHistory?: Array<{ step: number; epoch?: number; trainLoss: number; valLoss?: number }>;
}

/**
 * Marks a phase complete ONLY when verified actual training evidence + a saved checkpoint exist.
 * Refuses placeholder or zero-step completions.
 */
export function recordPhaseCompleted(
  plan: PhasedTrainingPlan,
  phaseNumber: number,
  evidence: PhaseCompletionEvidence
): PhasedTrainingPlan {
  if (!Number.isFinite(evidence.actualStepsCompleted) || evidence.actualStepsCompleted <= 0) {
    throw new Error(`Refusing to mark Phase ${phaseNumber} complete: zero actual training steps recorded.`);
  }
  if (!Number.isFinite(evidence.finalTrainLoss)) {
    throw new Error(`Refusing to mark Phase ${phaseNumber} complete: missing valid training loss metric.`);
  }
  if (!evidence.checkpointRef || !evidence.checkpointRef.filename.trim()) {
    throw new Error(`Refusing to mark Phase ${phaseNumber} complete: no saved checkpoint file verified.`);
  }
  if (evidence.checkpointRef.modality !== plan.modality) {
    throw new Error(
      `Checkpoint modality mismatch: expected ${plan.modality}, received ${evidence.checkpointRef.modality}.`
    );
  }
  const now = new Date().toISOString();
  const nextPhases = plan.phases.map((p) =>
    p.phaseNumber === phaseNumber
      ? {
          ...p,
          status: 'completed' as const,
          completedEpochs: Math.max(evidence.actualEpochsCompleted, p.completedEpochs),
          completedSteps: Math.max(evidence.actualStepsCompleted, p.completedSteps),
          checkpointRef: { ...evidence.checkpointRef },
          metrics: {
            finalTrainLoss: evidence.finalTrainLoss,
            finalValLoss: evidence.finalValLoss,
            bestValLoss: evidence.bestValLoss ?? evidence.finalValLoss,
            valPerplexity: evidence.valPerplexity,
            valTop1Accuracy: evidence.valTop1Accuracy,
            elapsedSec: Math.max(0, evidence.elapsedSec),
            lossHistory: evidence.lossHistory ?? p.metrics.lossHistory,
          },
          completedAt: now,
          pausedAt: null,
          error: null,
        }
      : p
  );
  return recomputePlanTotals({ ...plan, phases: nextPhases });
}

export function recordPhaseFailed(
  plan: PhasedTrainingPlan,
  phaseNumber: number,
  errorMessage: string,
  interrupted = false
): PhasedTrainingPlan {
  const nextPhases = plan.phases.map((p) =>
    p.phaseNumber === phaseNumber
      ? {
          ...p,
          status: (interrupted ? 'interrupted' : 'failed') as PhaseStatus,
          error: errorMessage.slice(0, 280),
        }
      : p
  );
  return recomputePlanTotals({ ...plan, phases: nextPhases });
}

/**
 * Recovers plans left "running" or "queued" after browser reloads, disconnects, or multi-day gaps
 * so the user can resume cleanly from the last verified checkpoint.
 */
export function recoverInterruptedPlans(plans: PhasedTrainingPlan[]): PhasedTrainingPlan[] {
  return plans.map((plan) => {
    let changed = false;
    const nextPhases = plan.phases.map((p) => {
      if (p.status === 'running' || p.status === 'queued') {
        changed = true;
        return {
          ...p,
          status: 'interrupted' as const,
          error:
            p.error ||
            'Session ended before completion. Reconnect your GPU worker to resume from the last saved checkpoint.',
        };
      }
      return p;
    });
    return changed ? recomputePlanTotals({ ...plan, phases: nextPhases }) : plan;
  });
}

export type PhasedDispatchDescriptor =
  | {
      endpoint: '/train';
      modality: 'text';
      phaseNumber: number;
      resumeFrom: null;
      payload: Record<string, unknown>;
    }
  | {
      endpoint: '/jobs/resume';
      modality: 'text';
      phaseNumber: number;
      resumeFrom: string;
      payload: {
        checkpointFilename: string;
        datasetJsonl: string;
        extraEpochs: number;
        maxSteps: number | null;
        learningRate: number;
        jobName: string;
      };
    }
  | {
      endpoint: '/multimodal/train';
      modality: 'image' | 'audio' | 'video' | 'multimodal';
      phaseNumber: number;
      resumeFrom: string | null;
      payload: {
        modality: 'image' | 'audio' | 'video' | 'multimodal';
        task: string;
        jobName: string;
        epochs: number;
        learningRate: number;
        batchSize: number;
        numClasses: number;
        embedDim: number;
        imageSize: number;
        numFrames: number;
        melBands: number;
        phaseNumber: number;
        resumeCheckpointFilename?: string;
        datasetHash?: string;
      };
    };

/**
 * Prepares the exact worker HTTP payload for the next phase, chaining checkpoints
 * strictly from Phase N-1 into Phase N without duplicating worker logic.
 */
export function preparePhaseDispatchPayload(
  plan: PhasedTrainingPlan,
  phaseNumber: number,
  datasetJsonl: string
): PhasedDispatchDescriptor {
  const gate = canStartPhase(plan, phaseNumber);
  if (!gate.allowed) {
    throw new Error(gate.reason || `Phase ${phaseNumber} is not eligible to start.`);
  }
  const phase = plan.phases.find((p) => p.phaseNumber === phaseNumber)!;
  const slug = plan.name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '').slice(0, 28) || 'plan';
  const jobName = `${slug}_p${phaseNumber}of${plan.phaseCount}`;

  if (plan.modality === 'text') {
    if (gate.resumeCheckpoint?.filename) {
      return {
        endpoint: '/jobs/resume',
        modality: 'text',
        phaseNumber,
        resumeFrom: gate.resumeCheckpoint.filename,
        payload: {
          checkpointFilename: gate.resumeCheckpoint.filename,
          datasetJsonl,
          extraEpochs: phase.targetEpochs,
          maxSteps: phase.targetSteps,
          learningRate: phase.learningRate,
          jobName,
        },
      };
    }
    const isLora = plan.strategyId === 'text-lora-sft' || plan.strategyId === 'text-qlora-4bit';
    return {
      endpoint: '/train',
      modality: 'text',
      phaseNumber,
      resumeFrom: null,
      payload: {
        jobName,
        mode: isLora ? 'lora-finetune' : 'scratch-transformer',
        baseModel: plan.config.baseModel || 'Qwen/Qwen2.5-0.5B-Instruct',
        architecture: 'transformer',
        epochs: phase.targetEpochs,
        learningRate: phase.learningRate,
        batchSize: plan.config.batchSize,
        contextLen: plan.config.contextLen ?? 256,
        embedDim: plan.config.embedDim ?? 256,
        hiddenDim: plan.config.hiddenDim ?? 1024,
        nLayers: plan.config.nLayers ?? 6,
        nHeads: plan.config.nHeads ?? 8,
        vocabSize: plan.config.vocabSize ?? 1536,
        useQlora: plan.strategyId === 'text-qlora-4bit',
        useByteBpe: true,
        datasetJsonl,
        aiName: plan.name,
        modelVersion: phaseNumber,
        datasetHash: phase.datasetRef.hash,
      },
    };
  }

  return {
    endpoint: '/multimodal/train',
    modality: plan.modality,
    phaseNumber,
    resumeFrom: gate.resumeCheckpoint?.filename ?? null,
    payload: {
      modality: plan.modality,
      task: plan.strategyId,
      jobName,
      epochs: phase.targetEpochs,
      learningRate: phase.learningRate,
      batchSize: plan.config.batchSize,
      numClasses: plan.config.numClasses ?? 4,
      embedDim: plan.config.embedDimMm ?? 128,
      imageSize: plan.config.imageSize ?? 64,
      numFrames: plan.config.numFrames ?? 8,
      melBands: plan.config.melBands ?? 40,
      phaseNumber,
      ...(gate.resumeCheckpoint?.filename
        ? { resumeCheckpointFilename: gate.resumeCheckpoint.filename }
        : {}),
      ...(phase.datasetRef.hash ? { datasetHash: phase.datasetRef.hash } : {}),
    },
  };
}

export function exportPhasedPlanManifest(plan: PhasedTrainingPlan): string {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      schema: plan.schema,
      plan,
      note: 'Contains zero API keys or worker Bearer tokens.',
    },
    null,
    2
  );
}

export function formatHoursOrMins(hours: number): string {
  if (!Number.isFinite(hours) || hours <= 0) return '< 1 min';
  const mins = hours * 60;
  if (mins < 1) return `${Math.max(1, Math.round(hours * 3600))} sec`;
  if (mins < 60) return `${mins.toFixed(1)} min`;
  return `${hours.toFixed(2)} hr`;
}

export function formatGbOrMb(gb: number): string {
  if (!Number.isFinite(gb) || gb <= 0) return '< 1 MB';
  if (gb < 1) return `${(gb * 1024).toFixed(1)} MB`;
  return `${gb.toFixed(2)} GB`;
}
