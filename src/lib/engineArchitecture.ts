/**
 * Modular Training Engine Plugin Registry
 * Cleanly separates active Text/LLM training engines from future planned modalities
 * (Image Diffusion, Video Generation, Audio Generation, Multimodal).
 * Planned engines are explicitly marked implemented=false and cannot be falsely launched.
 */

export type TrainingModality =
  | 'text'
  | 'image-diffusion'
  | 'video-generation'
  | 'audio-generation'
  | 'multimodal';

export type EnginePluginStatus = 'active' | 'planned';

export interface EngineCapabilities {
  configurableArchitecture: boolean;
  bpeTokenizer: boolean;
  epochTraining: boolean;
  checkpointResume: boolean;
  advancedSampling: boolean;
  loraFinetune: boolean;
  evaluationMetrics: boolean;
  gpuRequired: boolean;
}

export interface TrainingEnginePlugin {
  id: string;
  name: string;
  modality: TrainingModality;
  status: EnginePluginStatus;
  implemented: boolean;
  version: string;
  summary: string;
  supportedBackends: string[];
  supportedArtifacts: string[];
  capabilities: EngineCapabilities;
  unsupportedReason?: string;
}

export const TRAINING_ENGINE_REGISTRY: ReadonlyArray<TrainingEnginePlugin> = [
  {
    id: 'text-minigpt-scratch',
    name: 'MiniGPT / ModernGPT (From Scratch)',
    modality: 'text',
    status: 'active',
    implemented: true,
    version: '3.0.0',
    summary:
      'Configurable decoder-only Transformer (RoPE/RMSNorm/GQA/SwiGLU/Dropout) with multilingual byte-fallback BPE, genuine epoch training, full resumable checkpoints, and top-k/top-p/repetition-penalty sampling.',
    supportedBackends: ['pytorch-cuda', 'pytorch-mps', 'pytorch-cpu'],
    supportedArtifacts: ['.pt', '.json'],
    capabilities: {
      configurableArchitecture: true,
      bpeTokenizer: true,
      epochTraining: true,
      checkpointResume: true,
      advancedSampling: true,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: false,
    },
  },
  {
    id: 'text-lora-qlora',
    name: 'HF Causal LM LoRA / 4-bit QLoRA',
    modality: 'text',
    status: 'active',
    implemented: true,
    version: '2.0.0',
    summary:
      'Parameter-efficient fine-tuning of allowlisted HuggingFace pretrained language models with held-out validation loss and adapter ZIP exports.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.zip', '.safetensors'],
    capabilities: {
      configurableArchitecture: false,
      bpeTokenizer: false,
      epochTraining: true,
      checkpointResume: false,
      advancedSampling: true,
      loraFinetune: true,
      evaluationMetrics: true,
      gpuRequired: true,
    },
  },
  {
    id: 'image-diffusion',
    name: 'Image Diffusion Engine (UNet / DiT)',
    modality: 'image-diffusion',
    status: 'planned',
    implemented: false,
    version: '0.1.0-plan',
    summary:
      'Reserved plugin interface for latent diffusion and LoRA image training pipelines.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.safetensors', '.pt'],
    capabilities: {
      configurableArchitecture: false,
      bpeTokenizer: false,
      epochTraining: false,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: false,
      gpuRequired: true,
    },
    unsupportedReason: 'Not yet implemented — planned future module.',
  },
  {
    id: 'video-generation',
    name: 'Video Generation Engine (Spatiotemporal DiT)',
    modality: 'video-generation',
    status: 'planned',
    implemented: false,
    version: '0.1.0-plan',
    summary:
      'Reserved plugin interface for frame-sequence diffusion / video adapter fine-tuning.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.safetensors', '.pt'],
    capabilities: {
      configurableArchitecture: false,
      bpeTokenizer: false,
      epochTraining: false,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: false,
      gpuRequired: true,
    },
    unsupportedReason: 'Not yet implemented — requires multi-GPU VRAM beyond free Colab T4.',
  },
  {
    id: 'audio-generation',
    name: 'Audio & Speech Engine (Codec / TTS)',
    modality: 'audio-generation',
    status: 'planned',
    implemented: false,
    version: '0.1.0-plan',
    summary:
      'Reserved plugin interface for spectrogram, neural audio codec, and TTS training.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.pt', '.safetensors'],
    capabilities: {
      configurableArchitecture: false,
      bpeTokenizer: false,
      epochTraining: false,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: false,
      gpuRequired: true,
    },
    unsupportedReason: 'Not yet implemented — planned future module.',
  },
  {
    id: 'multimodal-vlm',
    name: 'Multimodal Engine (Vision + Audio + Text)',
    modality: 'multimodal',
    status: 'planned',
    implemented: false,
    version: '0.1.0-plan',
    summary:
      'Reserved plugin interface for cross-modal projectors fusing vision/audio encoders with LLM decoders.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.safetensors', '.pt'],
    capabilities: {
      configurableArchitecture: false,
      bpeTokenizer: false,
      epochTraining: false,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: false,
      gpuRequired: true,
    },
    unsupportedReason: 'Not yet implemented — planned future module.',
  },
];

export function listEnginesByModality(modality?: TrainingModality): TrainingEnginePlugin[] {
  if (!modality) return [...TRAINING_ENGINE_REGISTRY];
  return TRAINING_ENGINE_REGISTRY.filter((e) => e.modality === modality);
}

export function listActiveEngines(): TrainingEnginePlugin[] {
  return TRAINING_ENGINE_REGISTRY.filter((e) => e.implemented && e.status === 'active');
}

export function listPlannedEngines(): TrainingEnginePlugin[] {
  return TRAINING_ENGINE_REGISTRY.filter((e) => !e.implemented || e.status === 'planned');
}

export function getEnginePlugin(engineId: string): TrainingEnginePlugin | undefined {
  return TRAINING_ENGINE_REGISTRY.find((e) => e.id === engineId);
}

export function assertEngineRunnable(engineId: string): TrainingEnginePlugin {
  const plugin = getEnginePlugin(engineId);
  if (!plugin) {
    throw new Error(`Unknown training engine: "${engineId}".`);
  }
  if (!plugin.implemented || plugin.status !== 'active') {
    throw new Error(
      `${plugin.name} is not implemented yet (${plugin.unsupportedReason || 'planned module'}).`
    );
  }
  return plugin;
}
