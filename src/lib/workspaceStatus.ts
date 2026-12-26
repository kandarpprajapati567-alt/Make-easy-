import type { GpuWorkerStatus, SavedModel } from '../types';
import type { SavedActionModel } from './actionEngine';
import type { PreservedModelSnapshot } from './continuousImprovementEngine';
import type { ModelBackupRecord } from './mirrorBackup';
import type { PhasedModality, PhasedTrainingPlan } from './phasedTrainingEngine';
import type { UnifiedCreationRun } from './unifiedCreationEngine';

export type PrimaryNavId = 'create' | 'models' | 'data' | 'resources';

export type ExecutionStatus = 'pending' | 'running' | 'paused' | 'failed' | 'completed';

export type GpuConnectionStatus = 'not-checked' | 'checking' | 'connected' | 'offline';

export interface GpuHealthState {
  status: GpuConnectionStatus;
  workerUrl: string;
  lastCheckedAt: string | null;
  lastSuccessfulHealthCheckAt: string | null;
  info: GpuWorkerStatus | null;
  error: string | null;
}

export interface GpuWorkerBadgeInfo {
  status: GpuConnectionStatus;
  isConnected: boolean;
  label: string;
  detail: string;
}

export interface ModelExecutionStatusResult {
  status: ExecutionStatus;
  label: string;
  progressPct: number;
  detail: string;
  checkpointVerified: boolean;
  checkpointLabel: string;
  linkedPlanId: string | null;
  hasEvaluation: boolean;
}

export const EXECUTION_STATUS_META: Record<
  ExecutionStatus,
  { label: string; badgeClass: string; barClass: string }
> = {
  pending: {
    label: 'Pending',
    badgeClass: 'bg-slate-100 text-slate-700 border-slate-200',
    barClass: 'bg-slate-400',
  },
  running: {
    label: 'Running',
    badgeClass: 'bg-blue-50 text-blue-800 border-blue-200',
    barClass: 'bg-blue-600',
  },
  paused: {
    label: 'Paused',
    badgeClass: 'bg-amber-50 text-amber-800 border-amber-200',
    barClass: 'bg-amber-500',
  },
  failed: {
    label: 'Failed',
    badgeClass: 'bg-rose-50 text-rose-800 border-rose-200',
    barClass: 'bg-rose-500',
  },
  completed: {
    label: 'Completed',
    badgeClass: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    barClass: 'bg-emerald-600',
  },
};

export interface ModalityTaskOption {
  id: string;
  label: string;
  hint: string;
}

export const MODALITY_TASK_OPTIONS: Record<PhasedModality, ReadonlyArray<ModalityTaskOption>> = {
  text: [
    { id: 'qa-chatbot', label: 'Q&A Chatbot', hint: 'Answers questions clearly' },
    { id: 'tutor', label: 'Subject Tutor', hint: 'Teaches a topic step by step' },
    { id: 'writing', label: 'Writer / Summarizer', hint: 'Drafts & summarizes text' },
    { id: 'hindi-hinglish', label: 'Hindi / Hinglish AI', hint: 'Multilingual chat & explanations' },
  ],
  image: [
    { id: 'text-to-image', label: 'Image Generation (SD LoRA)', hint: 'Creates new images from text prompts' },
    { id: 'style-lora', label: 'Style / Character LoRA', hint: 'Learns a custom art style or subject' },
    { id: 'classification', label: 'Image Classification', hint: 'Sorts photos into categories' },
    { id: 'recognition', label: 'Object / Defect Tagging', hint: 'Identifies visual features' },
  ],
  audio: [
    { id: 'text-to-audio', label: 'Audio / Music Generation', hint: 'Generates music & sound clips from prompts' },
    { id: 'voice-tts', label: 'Voice / Speech Generation (TTS)', hint: 'Generates spoken audio from text' },
    { id: 'sound-classification', label: 'Sound Classification', hint: 'Recognizes audio clips & sounds' },
    { id: 'speech-prep', label: 'Speech-to-Text Prep', hint: 'Spectrogram & transcription modeling' },
  ],
  video: [
    { id: 'text-to-video', label: 'Video Generation (LoRA)', hint: 'Generates short video clips from text' },
    { id: 'image-to-video', label: 'Image-to-Video Animation', hint: 'Animates a still image into video' },
    { id: 'action-recognition', label: 'Action Recognition', hint: 'Detects motions & activities' },
    { id: 'clip-tagging', label: 'Clip Tagging', hint: 'Labels short video segments' },
  ],
  multimodal: [
    { id: 'text-image-gen', label: 'Text + Image Generation', hint: 'Writes captions & generates visuals' },
    { id: 'visual-qa', label: 'Image + Text Alignment', hint: 'Connects visuals with captions' },
    { id: 'multi-assistant', label: 'Multi-Input Classifier', hint: 'Combines text, image & audio' },
  ],
};

export function createUncheckedGpuHealth(workerUrl: string): GpuHealthState {
  return {
    status: 'not-checked',
    workerUrl,
    lastCheckedAt: null,
    lastSuccessfulHealthCheckAt: null,
    info: null,
    error: null,
  };
}

/**
 * Never reports a GPU worker as connected unless a live /health check succeeded
 * and recorded both online=true and a verification timestamp.
 */
export function deriveGpuWorkerBadge(health: GpuHealthState): GpuWorkerBadgeInfo {
  const verifiedOnline =
    health.status === 'connected' &&
    Boolean(health.info?.online) &&
    Boolean(health.lastSuccessfulHealthCheckAt);

  if (verifiedOnline) {
    const gpuText = health.info?.gpuName || health.info?.device || 'GPU';
    const vramText =
      typeof health.info?.vramGb === 'number' && health.info.vramGb > 0
        ? ` (${health.info.vramGb.toFixed(1)} GB VRAM)`
        : '';
    return {
      status: 'connected',
      isConnected: true,
      label: 'Connected',
      detail: `${gpuText}${vramText}`,
    };
  }

  if (health.status === 'checking') {
    return {
      status: 'checking',
      isConnected: false,
      label: 'Checking...',
      detail: 'Running live /health check on worker URL',
    };
  }

  if (health.status === 'offline') {
    return {
      status: 'offline',
      isConnected: false,
      label: 'Offline',
      detail: health.error || 'Worker did not respond to health check',
    };
  }

  return {
    status: 'not-checked',
    isConnected: false,
    label: 'Not Verified',
    detail: 'Run a live health check before dispatching GPU training',
  };
}

/**
 * Extracts a worker URL and Bearer access token from a pasted Colab output block
 * (supports pasting the entire banner, just a URL, or just a token).
 */
export function parseColabConnectionSnippet(raw: string): {
  url: string | null;
  token: string | null;
} {
  const text = raw.trim();
  if (!text) return { url: null, token: null };

  let url: string | null = null;
  let hashToken: string | null = null;
  if (/[?#].*gpu=/i.test(text)) {
    try {
      const parsed = new URL(text);
      const hashParams = new URLSearchParams(parsed.hash.replace(/^#/, ''));
      const nested = parsed.searchParams.get('gpu') || hashParams.get('gpu');
      if (nested) {
        url = nested.trim().replace(/[.,;]+$/, '').replace(/\/+$/, '');
      }
      const rawHashToken = hashParams.get('gpu_token');
      if (rawHashToken) hashToken = rawHashToken.trim();
    } catch {
      // fall through to regex parsing
    }
  }

  if (!url) {
    const tunnelMatch = text.match(/https:\/\/[a-zA-Z0-9-]+\.trycloudflare\.com/);
    const genericUrlMatch =
      tunnelMatch ??
      text.match(/https?:\/\/[^\s"'<>)]+/i);
    url = genericUrlMatch
      ? genericUrlMatch[0].replace(/[.,;]+$/, '').replace(/\/+$/, '')
      : null;
  }

  const mfTokenMatch = text.match(/\bmf_[a-fA-F0-9]{12,}\b/);
  const labeledTokenMatch = text.match(/(?:access\s*token|bearer|token)\s*[:=]\s*([^\s"'<>]+)/i);
  const token =
    hashToken ??
    (mfTokenMatch
      ? mfTokenMatch[0]
      : labeledTokenMatch
        ? labeledTokenMatch[1].replace(/[.,;]+$/, '')
        : null);

  return { url, token };
}

/**
 * Derives an honest execution status for a saved text model.
 * Never marks training as "Completed" merely because the SavedModel object exists.
 */
export function deriveModelExecutionStatus(params: {
  model: SavedModel;
  phasedPlans: PhasedTrainingPlan[];
  unifiedRuns: UnifiedCreationRun[];
  modelSnapshots: PreservedModelSnapshot[];
  modelBackups: ModelBackupRecord[];
}): ModelExecutionStatusResult {
  const { model, phasedPlans, unifiedRuns, modelSnapshots, modelBackups } = params;

  const linkedRun = unifiedRuns.find((r) => r.trainedModelId === model.id) ?? null;
  const linkedPlan =
    (linkedRun?.phasedPlanId
      ? phasedPlans.find((p) => p.id === linkedRun.phasedPlanId)
      : null) ??
    phasedPlans.find(
      (p) =>
        p.status !== 'completed' &&
        p.name.toLowerCase().includes(model.name.toLowerCase())
    ) ??
    null;

  // Checkpoint verification: only verified when SHA-256 or confirmed mirror backup exists
  const verifiedBackup = modelBackups.find(
    (b) => b.modelId === model.id && b.status === 'completed' && Boolean(b.sha256)
  );
  const completedPhaseWithHash = linkedPlan?.phases.find(
    (ph) => ph.status === 'completed' && Boolean(ph.checkpointRef?.sha256)
  );
  const hasSnapshot = modelSnapshots.some((s) => s.modelId === model.id);
  const hasLocalWeights =
    model.trainingSteps > 0 &&
    Boolean(model.weights?.arrays) &&
    Object.keys(model.weights.arrays).length > 0;

  let checkpointVerified = false;
  let checkpointLabel = 'No checkpoint yet';
  if (verifiedBackup) {
    checkpointVerified = true;
    checkpointLabel = 'Verified mirror backup';
  } else if (completedPhaseWithHash) {
    checkpointVerified = true;
    checkpointLabel = 'Verified checkpoint (SHA-256)';
  } else if (hasSnapshot) {
    checkpointVerified = false;
    checkpointLabel = 'Local snapshot (unverified)';
  } else if (hasLocalWeights) {
    checkpointVerified = false;
    checkpointLabel = 'Local weights (unverified)';
  }

  const hasEvaluation =
    typeof model.valLoss === 'number' && Number.isFinite(model.valLoss) && model.valLoss > 0;

  // Evaluate linked phased plan first if active/incomplete
  if (linkedPlan && linkedPlan.phases.length > 0) {
    const total = linkedPlan.phases.length;
    const doneCount = linkedPlan.phases.filter((p) => p.status === 'completed').length;
    const hasRunning = linkedPlan.phases.some((p) => p.status === 'running' || p.status === 'queued');
    const hasFailed = linkedPlan.phases.some((p) => p.status === 'failed');
    const hasPaused = linkedPlan.phases.some(
      (p) => p.status === 'paused' || p.status === 'interrupted'
    );
    const pct = Math.round((doneCount / total) * 100);

    if (hasRunning) {
      return {
        status: 'running',
        label: 'Running',
        progressPct: Math.max(5, Math.min(99, pct)),
        detail: `GPU phase running (${doneCount}/${total} completed)`,
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan.id,
        hasEvaluation,
      };
    }
    if (hasFailed) {
      return {
        status: 'failed',
        label: 'Failed',
        progressPct: pct,
        detail: `A training phase failed (${doneCount}/${total} completed)`,
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan.id,
        hasEvaluation,
      };
    }
    if (hasPaused) {
      return {
        status: 'paused',
        label: 'Paused',
        progressPct: pct,
        detail: `Paused — resume from phase ${doneCount + 1}/${total}`,
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan.id,
        hasEvaluation,
      };
    }
    if (doneCount === total) {
      return {
        status: 'completed',
        label: 'Completed',
        progressPct: 100,
        detail: `All ${total} phases finished${hasEvaluation ? ` · Val loss ${model.valLoss!.toFixed(3)}` : ''}`,
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan.id,
        hasEvaluation,
      };
    }
    // Plan exists with pending phases — only count model as completed if it has its own completed training + eval
    if (model.trainingSteps > 0 && hasEvaluation) {
      return {
        status: 'completed',
        label: 'Completed',
        progressPct: 100,
        detail: `Starter trained (${model.trainingSteps} steps · Val loss ${model.valLoss!.toFixed(3)}). ${total}-phase GPU plan ready.`,
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan.id,
        hasEvaluation,
      };
    }
  }

  // Linked unified run without phased completion
  if (linkedRun) {
    if (linkedRun.status === 'failed') {
      return {
        status: 'failed',
        label: 'Failed',
        progressPct: 0,
        detail: linkedRun.friendlyErrors[0] || 'Training run failed',
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan?.id ?? null,
        hasEvaluation,
      };
    }
    if (linkedRun.status === 'running') {
      return {
        status: 'running',
        label: 'Running',
        progressPct: 25,
        detail: 'Creation & training pipeline is running',
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan?.id ?? null,
        hasEvaluation,
      };
    }
    if (linkedRun.status === 'paused-needs-gpu' && !(model.trainingSteps > 0 && hasEvaluation)) {
      return {
        status: 'paused',
        label: 'Paused',
        progressPct: 15,
        detail: 'Saved and waiting for Colab GPU worker',
        checkpointVerified,
        checkpointLabel,
        linkedPlanId: linkedPlan?.id ?? null,
        hasEvaluation,
      };
    }
  }

  // Strict requirement: SavedModel alone is NOT Completed without real steps AND real evaluation
  if (model.trainingSteps > 0 && hasEvaluation) {
    return {
      status: 'completed',
      label: 'Completed',
      progressPct: 100,
      detail: `${model.trainingSteps} steps trained · Val loss ${model.valLoss!.toFixed(3)}`,
      checkpointVerified,
      checkpointLabel,
      linkedPlanId: linkedPlan?.id ?? null,
      hasEvaluation: true,
    };
  }

  if (model.trainingSteps > 0 && !hasEvaluation) {
    return {
      status: 'pending',
      label: 'Pending',
      progressPct: 50,
      detail: `${model.trainingSteps} steps recorded — awaiting held-out evaluation`,
      checkpointVerified,
      checkpointLabel,
      linkedPlanId: linkedPlan?.id ?? null,
      hasEvaluation: false,
    };
  }

  return {
    status: 'pending',
    label: 'Pending',
    progressPct: 0,
    detail: 'Model created — no training steps completed yet',
    checkpointVerified: false,
    checkpointLabel: 'No checkpoint yet',
    linkedPlanId: linkedPlan?.id ?? null,
    hasEvaluation: false,
  };
}

export function deriveActionModelStatus(model: SavedActionModel): ModelExecutionStatusResult {
  const hasSteps = model.trainingSteps > 0;
  const hasVal =
    typeof model.validationAccuracy === 'number' && Number.isFinite(model.validationAccuracy);
  const hasWeights = Boolean(model.weights) && model.parameterCount > 0;

  if (hasSteps && hasVal && hasWeights) {
    return {
      status: 'completed',
      label: 'Completed',
      progressPct: 100,
      detail: `${model.trainingSteps} epochs · Held-out val acc ${model.validationAccuracy}%`,
      checkpointVerified: false,
      checkpointLabel: hasWeights ? 'Local weights (unverified)' : 'No checkpoint yet',
      linkedPlanId: null,
      hasEvaluation: true,
    };
  }
  return {
    status: 'pending',
    label: 'Pending',
    progressPct: hasSteps ? 50 : 0,
    detail: hasSteps ? 'Trained — awaiting validation' : 'Not trained yet',
    checkpointVerified: false,
    checkpointLabel: 'No checkpoint yet',
    linkedPlanId: null,
    hasEvaluation: false,
  };
}

export function deriveUnifiedRunBadgeStatus(
  status: UnifiedCreationRun['status']
): ExecutionStatus {
  if (status === 'completed') return 'completed';
  if (status === 'failed') return 'failed';
  if (status === 'paused-needs-gpu' || status === 'needs-attention') return 'paused';
  if (status === 'running') return 'running';
  return 'pending';
}
