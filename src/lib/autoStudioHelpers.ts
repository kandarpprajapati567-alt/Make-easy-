import type { PhasedModality } from './phasedTrainingEngine';

export interface BeginnerTemplate {
  id: string;
  label: string;
  modality: PhasedModality;
  taskId: string;
  aiName: string;
  description: string;
  starterPrompt: string;
}

export const BEGINNER_TEMPLATES: BeginnerTemplate[] = [
  {
    id: 'solar-tutor',
    label: 'Solar Energy Tutor',
    modality: 'text',
    taskId: 'tutor',
    aiName: 'Solar Guru AI',
    description: 'A friendly solar energy tutor explaining solar panels, batteries, and clean electricity in simple language',
    starterPrompt: 'solar energy',
  },
  {
    id: 'hinglish-helper',
    label: 'Hindi / Hinglish Buddy',
    modality: 'text',
    taskId: 'hindi',
    aiName: 'Mera Study Dost',
    description: 'Science and space facts explained clearly in simple English and Hinglish for students',
    starterPrompt: 'earth atmosphere',
  },
  {
    id: 'watercolor-image',
    label: 'Watercolor Art Generator',
    modality: 'image',
    taskId: 'text-to-image',
    aiName: 'Watercolor Studio AI',
    description: 'Dreamy watercolor landscape and mountain sunset image generator (Stable Diffusion 1.5 LoRA)',
    starterPrompt: 'A sunset mountain lake in soft watercolor style',
  },
  {
    id: 'lofi-audio',
    label: 'Lo-fi Flute Music AI',
    modality: 'audio',
    taskId: 'text-to-audio',
    aiName: 'Calm Flute Music AI',
    description: 'Relaxing acoustic flute and soft rain ambient music generator (MusicGen)',
    starterPrompt: 'Relaxing bamboo flute melody with gentle rain',
  },
  {
    id: 'ocean-video',
    label: 'Ocean Sunset Video AI',
    modality: 'video',
    taskId: 'text-to-video',
    aiName: 'Ocean Clip AI',
    description: 'Smooth golden hour ocean waves and drifting clouds short video generator (AnimateDiff)',
    starterPrompt: 'Golden sunlight over calm ocean waves drifting gently',
  },
  {
    id: 'story-art',
    label: 'Story + Art Studio',
    modality: 'multimodal',
    taskId: 'text-to-image-chat',
    aiName: 'StoryCraft Studio',
    description: 'Short creative space adventure stories paired with matching visual art descriptions',
    starterPrompt: 'mars explorer',
  },
];

export interface TrainingQualityVerdict {
  level: 'strong' | 'starter' | 'needs-data';
  headline: string;
  explanation: string;
  lossDropPct: number;
  nextAction: string;
}

/**
 * Generates an honest, plain-language readiness verdict based strictly on measured training loss,
 * repetition ratio, and compute target — never exaggerating small starter models.
 */
export function buildHonestTrainingVerdict(input: {
  startLoss: number | null;
  finalLoss: number | null;
  valLoss: number | null;
  repetitionRatio: number;
  datasetCount: number;
  trainedOnGpu: boolean;
  modality: PhasedModality;
}): TrainingQualityVerdict {
  const dropPct =
    input.startLoss !== null && input.finalLoss !== null && input.startLoss > 0
      ? Math.max(0, Math.round(((input.startLoss - input.finalLoss) / input.startLoss) * 100))
      : 0;

  if (input.datasetCount < 5 && input.modality === 'text') {
    return {
      level: 'needs-data',
      headline: 'More training data needed',
      explanation: `Only ${input.datasetCount} text items were available, so the model can memorize words instead of generalizing.`,
      lossDropPct: dropPct,
      nextAction: 'Collect more web facts or paste 15+ clean sentences and retrain.',
    };
  }

  if (input.trainedOnGpu && dropPct >= 25 && input.repetitionRatio < 0.45) {
    return {
      level: 'strong',
      headline: `Real GPU learning verified (loss dropped ${dropPct}%)`,
      explanation: `Your Colab PyTorch weights reduced loss from ${input.startLoss?.toFixed(2) ?? '—'} to ${input.finalLoss?.toFixed(2) ?? '—'} with a saved checkpoint.`,
      lossDropPct: dropPct,
      nextAction: 'Test prompts right below, or run Improve with more topic data.',
    };
  }

  if (input.trainedOnGpu) {
    return {
      level: 'starter',
      headline: `GPU run finished (loss dropped ${dropPct}%)`,
      explanation:
        'Real weights were trained and checkpointed on Colab. Adding more varied sentences or training more epochs will noticeably improve fluency.',
      lossDropPct: dropPct,
      nextAction: 'Collect more facts and run Phase 2 or Improve.',
    };
  }

  return {
    level: 'starter',
    headline: `Starter prototype trained in browser (loss dropped ${dropPct}%)`,
    explanation:
      'This proves real gradient descent worked inside your browser, but a small browser MLP is NOT ChatGPT-level yet. For a real 500M–1.5B working AI (or real image/audio/video), run Qwen2.5 LoRA on your connected Colab T4 GPU (Quick Cell v7).',
    lossDropPct: dropPct,
    nextAction: 'Connect Quick Colab GPU v7 and train Qwen2.5-0.5B or 1.5B LoRA for real fluent answers.',
  };
}

/**
 * Turns cryptic HTTP 400/401/404/422/network worker failures into clear, actionable guidance.
 */
export function explainGpuTrainingError(err: unknown): string {
  const raw = err instanceof Error ? err.message : String(err ?? 'Training failed.');
  if (/http 422|validation/i.test(raw)) {
    return `Your Colab tab rejected the training config (${raw}). Copy the updated Quick Cell v7 from Settings → GPU Worker and re-run it in Colab.`;
  }
  if (/switch colab|cpu.*not gpu|cuda gpu required|http 400/i.test(raw)) {
    return 'Your Colab runtime is on CPU (not T4 GPU), so Image / Audio / Video generation (and Qwen2.5 LoRA) cannot run yet. In Colab tap Runtime → Change runtime type → T4 GPU, save, re-run Quick Cell v7, and tap the green Connect button!';
  }
  if (/runwayml\/stable-diffusion/i.test(raw)) {
    return 'Your Colab tab is using an older Stable Diffusion link that was removed from Hugging Face. Copy the updated Quick Cell v7 in Settings → GPU Worker and re-run it in Colab.';
  }
  if (/524|504|gateway timeout/i.test(raw)) {
    return 'Colab took longer than Cloudflare\'s 100s timeout (usually while downloading the model for the first time). Wait 1 minute and click Generate again — cached runs are much faster!';
  }
  if (/404|not found/i.test(raw)) {
    return 'Your connected Colab tab is running an older Quick Cell (missing /train or /jobs/resume). Copy the NEW Quick Cell v7 in Settings → GPU Worker, re-run it in Colab, and tap the green Connect button!';
  }
  if (/401|token/i.test(raw)) {
    return 'Pairing token expired after page refresh. Tap the green "TAP HERE TO CONNECT GPU" button inside Colab to reconnect immediately.';
  }
  if (/failed to fetch|network|timeout/i.test(raw)) {
    return 'Lost connection to Colab while starting training. Make sure the Colab tab is still open and printed "GPU READY v7!", then retry.';
  }
  return raw;
}

export function formatElapsed(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}m ${rem}s`;
}
