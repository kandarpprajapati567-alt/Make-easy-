/**
 * Modular Multimodal Training Engine Plugin Registry
 * Truthfully distinguishes:
 * - 'active':        End-to-end implemented & trainable right now (browser + Colab PyTorch)
 * - 'colab-recipe':  Genuine PyTorch architecture/config available for Colab GPU worker (requires GPU packages)
 * - 'planned':       Not yet runnable; honestly blocked from fake launch
 */

export type TrainingModality =
  | 'text'
  | 'image'
  | 'audio'
  | 'video'
  | 'multimodal'
  // Backward-compatible legacy aliases
  | 'image-diffusion'
  | 'video-generation'
  | 'audio-generation';

export type EnginePluginStatus = 'active' | 'colab-recipe' | 'planned';

export interface EngineCapabilities {
  configurableArchitecture: boolean;
  bpeTokenizer: boolean;
  epochTraining: boolean;
  checkpointResume: boolean;
  advancedSampling: boolean;
  loraFinetune: boolean;
  evaluationMetrics: boolean;
  gpuRequired: boolean;
  localBrowserTrainable?: boolean;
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
  // ---- TEXT ENGINE ----
  {
    id: 'text-minigpt-scratch',
    name: 'MiniGPT / ModernGPT (From Scratch)',
    modality: 'text',
    status: 'active',
    implemented: true,
    version: '3.0.0',
    summary:
      'Configurable decoder-only Transformer (RoPE/RMSNorm/GQA/SwiGLU/Dropout) with multilingual byte-fallback BPE, genuine epoch training, full resumable checkpoints, and top-k/top-p/repetition-penalty sampling.',
    supportedBackends: ['pytorch-cuda', 'pytorch-mps', 'pytorch-cpu', 'browser-neural-lite'],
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
      localBrowserTrainable: true,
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
      localBrowserTrainable: false,
    },
  },

  // ---- IMAGE ENGINE ----
  {
    id: 'image-classifier',
    name: 'Image Classifier (SpatialEdgeMLP / PyTorch CNN)',
    modality: 'image',
    status: 'active',
    implemented: true,
    version: '1.0.0',
    summary:
      'Real bilinear resize, Sobel edge + RGB histogram features, flip/brightness augmentation, trainable neural classifier with stratified Macro-F1 & confusion matrix locally, plus Conv2d+BatchNorm CNN on Colab GPU.',
    supportedBackends: ['browser-adam', 'pytorch-cuda'],
    supportedArtifacts: ['.json', '.pt'],
    capabilities: {
      configurableArchitecture: true,
      bpeTokenizer: false,
      epochTraining: true,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: false,
      localBrowserTrainable: true,
    },
  },
  {
    id: 'image-detection-seg',
    name: 'Object Detection & Segmentation (IoU/Dice + Colab DETR/UNet)',
    modality: 'image',
    status: 'colab-recipe',
    implemented: false,
    version: '0.5.0-colab',
    summary:
      'Bounding-box IoU & binary-mask Dice/Pixel-Accuracy evaluation are active locally. Full DETR/YOLOv8/UNet training requires Colab GPU torchvision/ultralytics packages.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.pt', '.onnx'],
    capabilities: {
      configurableArchitecture: true,
      bpeTokenizer: false,
      epochTraining: false,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: true,
      localBrowserTrainable: false,
    },
    unsupportedReason: 'Evaluation metrics (IoU/Dice) work locally; full detector/segmentation training runs on Colab GPU with torchvision/ultralytics.',
  },
  {
    id: 'image-diffusion',
    name: 'Image Diffusion Generation (UNet / DiT / SDXL LoRA)',
    modality: 'image-diffusion',
    status: 'planned',
    implemented: false,
    version: '0.1.0-plan',
    summary:
      'Planned Diffusers LoRA image generation pipeline requiring Colab GPU VRAM and installed diffusers/accelerate packages.',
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
      localBrowserTrainable: false,
    },
    unsupportedReason: 'Full latent diffusion generation is not yet executed end-to-end inside this worker.',
  },

  // ---- AUDIO & VOICE ENGINE ----
  {
    id: 'audio-classifier',
    name: 'Audio & Acoustic Classifier (Log-Mel + MFCC / PyTorch CRNN)',
    modality: 'audio',
    status: 'active',
    implemented: true,
    version: '1.0.0',
    summary:
      'Real Hann window + Cooley-Tukey Radix-2 FFT + triangular Mel filterbank + DCT-II MFCC extraction, PCM .wav decoder, trainable spectral classifier with Macro-F1 locally, plus 2D-CNN+BiGRU CRNN on Colab GPU.',
    supportedBackends: ['browser-adam', 'pytorch-cuda'],
    supportedArtifacts: ['.json', '.pt'],
    capabilities: {
      configurableArchitecture: true,
      bpeTokenizer: false,
      epochTraining: true,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: false,
      localBrowserTrainable: true,
    },
  },
  {
    id: 'audio-generation',
    name: 'Speech-to-Text (Whisper LoRA) & Voice/TTS (SpeechT5/XTTS)',
    modality: 'audio-generation',
    status: 'planned',
    implemented: false,
    version: '0.2.0-plan',
    summary:
      'Honest WER & CER evaluation metrics are implemented locally. Full Whisper LoRA ASR and neural TTS waveform training require Colab GPU + torchaudio/whisper.',
    supportedBackends: ['pytorch-cuda'],
    supportedArtifacts: ['.pt', '.safetensors'],
    capabilities: {
      configurableArchitecture: false,
      bpeTokenizer: false,
      epochTraining: false,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: true,
      localBrowserTrainable: false,
    },
    unsupportedReason: 'WER/CER metrics are live locally; Whisper/TTS training requires Colab GPU packages.',
  },

  // ---- VIDEO ENGINE ----
  {
    id: 'video-action-classifier',
    name: 'Video Action Recognition (TemporalMotionPool / PyTorch Conv3d)',
    modality: 'video',
    status: 'active',
    implemented: true,
    version: '1.0.0',
    summary:
      'Uniform frame sampling, inter-frame motion energy & directional centroid velocity tracking, trainable temporal-pooling action classifier (Top-1/Top-5/Macro-F1) locally, plus Conv3d spatiotemporal network on Colab GPU.',
    supportedBackends: ['browser-adam', 'pytorch-cuda'],
    supportedArtifacts: ['.json', '.pt'],
    capabilities: {
      configurableArchitecture: true,
      bpeTokenizer: false,
      epochTraining: true,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: false,
      localBrowserTrainable: true,
    },
  },
  {
    id: 'video-generation',
    name: 'Video Generation Engine (Spatiotemporal DiT / CogVideoX)',
    modality: 'video-generation',
    status: 'planned',
    implemented: false,
    version: '0.1.0-plan',
    summary:
      'Reserved plugin interface for frame-sequence diffusion / video generation fine-tuning.',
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
      localBrowserTrainable: false,
    },
    unsupportedReason: 'Requires multi-GPU VRAM beyond free Colab T4.',
  },

  // ---- MULTIMODAL ENGINE ----
  {
    id: 'multimodal-clip',
    name: 'Tri-Modal Contrastive Alignment (Text + Image + Audio CLIP-Lite)',
    modality: 'multimodal',
    status: 'active',
    implemented: true,
    version: '1.0.0',
    summary:
      'Real CLIP-style projection heads mapping Text, Image & Audio into a shared L2-normalized embedding space using symmetric InfoNCE contrastive loss, cosine similarity matrix, and Recall@1 evaluation (local + Colab PyTorch DualEncoderCLIP).',
    supportedBackends: ['browser-infonce', 'pytorch-cuda'],
    supportedArtifacts: ['.json', '.pt'],
    capabilities: {
      configurableArchitecture: true,
      bpeTokenizer: false,
      epochTraining: true,
      checkpointResume: false,
      advancedSampling: false,
      loraFinetune: false,
      evaluationMetrics: true,
      gpuRequired: false,
      localBrowserTrainable: true,
    },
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
  return TRAINING_ENGINE_REGISTRY.filter((e) => !e.implemented || e.status !== 'active');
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
