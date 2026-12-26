import type { ArchitectureType, GpuWorkerStatus } from '../types';
import { buildWorkerPythonScript } from './workerScriptTemplate';

export type AiGoalId =
  | 'qa-assistant'
  | 'hindi-hinglish'
  | 'coding-helper'
  | 'domain-expert'
  | 'story-writer'
  | 'custom';

export type AiLanguage = 'English' | 'Hindi (हिन्दी)' | 'Hinglish' | 'Multilingual';

export interface AiGoalPreset {
  id: AiGoalId;
  label: string;
  shortDesc: string;
  defaultAiName: string;
  defaultLanguage: AiLanguage;
  defaultPrompt: string;
  defaultSystemPrompt: string;
  defaultHfBase: string;
}

export const AI_LANGUAGES: AiLanguage[] = [
  'English',
  'Hindi (हिन्दी)',
  'Hinglish',
  'Multilingual',
];

export const AI_GOAL_PRESETS: AiGoalPreset[] = [
  {
    id: 'qa-assistant',
    label: 'Q&A Chatbot',
    shortDesc: 'Answers questions clearly in chat format',
    defaultAiName: 'My Q&A Assistant',
    defaultLanguage: 'English',
    defaultPrompt: 'User: Explain solar energy simply\nAssistant:',
    defaultSystemPrompt: 'Answer clearly, accurately, and step by step based on learned facts.',
    defaultHfBase: 'Qwen/Qwen2.5-0.5B-Instruct',
  },
  {
    id: 'hindi-hinglish',
    label: 'Hindi / Hinglish AI',
    shortDesc: 'Replies in natural Hindi or Hinglish',
    defaultAiName: 'Mera Hindi Dost',
    defaultLanguage: 'Hinglish',
    defaultPrompt: 'User: Solar energy kaise kaam karta hai?\nAssistant:',
    defaultSystemPrompt: 'Reply in simple, friendly Hinglish or Hindi using clear everyday words.',
    defaultHfBase: 'Qwen/Qwen2.5-0.5B-Instruct',
  },
  {
    id: 'domain-expert',
    label: 'Topic Expert',
    shortDesc: 'Specialist trained deeply on one subject',
    defaultAiName: 'Domain Expert AI',
    defaultLanguage: 'English',
    defaultPrompt: 'Topic summary:',
    defaultSystemPrompt: 'Give factual, well-structured answers focused strictly on the trained subject.',
    defaultHfBase: 'Qwen/Qwen2.5-0.5B',
  },
  {
    id: 'coding-helper',
    label: 'Coding Helper',
    shortDesc: 'Explains syntax, scripts & code patterns',
    defaultAiName: 'CodeMate Mini',
    defaultLanguage: 'English',
    defaultPrompt: 'Question: How do I write a loop?\nAnswer:',
    defaultSystemPrompt: 'Explain programming concepts clearly with concise working examples.',
    defaultHfBase: 'Qwen/Qwen2.5-Coder-0.5B-Instruct',
  },
  {
    id: 'story-writer',
    label: 'Story Writer',
    shortDesc: 'Creative writing & narrative continuation',
    defaultAiName: 'StoryCraft AI',
    defaultLanguage: 'English',
    defaultPrompt: 'Once upon a time',
    defaultSystemPrompt: 'Write vivid, engaging stories with natural flow and clear scenes.',
    defaultHfBase: 'Qwen/Qwen2.5-0.5B',
  },
  {
    id: 'custom',
    label: 'Custom AI',
    shortDesc: 'Define your own role, language & rules',
    defaultAiName: 'My Custom AI',
    defaultLanguage: 'English',
    defaultPrompt: 'Hello',
    defaultSystemPrompt: 'Follow the custom role and training data closely.',
    defaultHfBase: 'Qwen/Qwen2.5-0.5B',
  },
];

export interface GpuTrainPayload {
  jobName: string;
  mode: 'scratch-transformer' | 'lora-finetune';
  baseModel: string;
  architecture: ArchitectureType;
  epochs: number;
  learningRate: number;
  batchSize: number;
  contextLen: number;
  embedDim: number;
  hiddenDim: number;
  nLayers: number;
  nHeads: number;
  datasetJsonl: string;
  // AI identity & goal metadata (optional for backward compatibility)
  aiName?: string;
  aiType?: AiGoalId;
  aiGoal?: string;
  language?: AiLanguage;
  systemPrompt?: string;
}

/**
 * Formats approved facts into structured JSONL training examples tailored to the
 * chosen AI goal, language, and system instructions so even a general base worker
 * trains in the right style (Q&A chat, Hindi/Hinglish, Topic Expert, Story, etc.).
 */
export function buildGoalDatasetJsonl(
  facts: Array<{ topic: string; statement: string; confidence: number }>,
  opts: {
    aiName: string;
    aiType: AiGoalId;
    language: AiLanguage;
    systemPrompt: string;
  }
): string {
  const { aiName, aiType, language, systemPrompt } = opts;
  const rows: string[] = [];

  if (systemPrompt.trim()) {
    rows.push(
      JSON.stringify({
        topic: 'identity',
        statement: `AI Name: ${aiName}. Language: ${language}. Role: ${systemPrompt.trim()}`,
        confidence: 100,
      })
    );
  }

  for (const f of facts) {
    const clean = f.statement.trim();
    if (!clean) continue;
    let formatted = clean;
    if (aiType === 'qa-assistant') {
      formatted = `User: What should I know about ${f.topic}?\nAssistant: ${clean}`;
    } else if (aiType === 'hindi-hinglish') {
      formatted = `User: ${f.topic} ke baare me batao.\nAssistant (${language}): ${clean}`;
    } else if (aiType === 'coding-helper') {
      formatted = `Question: Explain ${f.topic}.\nAnswer: ${clean}`;
    } else if (aiType === 'story-writer') {
      formatted = `Chapter — ${f.topic}: ${clean}`;
    } else if (aiType === 'domain-expert') {
      formatted = `[${f.topic}] ${clean}`;
    }
    rows.push(
      JSON.stringify({
        topic: f.topic,
        statement: formatted,
        confidence: f.confidence,
      })
    );
  }

  return rows.join('\n');
}

export interface GpuModelPreset {
  id: 'minigpt-1.8m' | 'minigpt-5m' | 'minigpt-14m';
  label: string;
  badge: string;
  nLayers: number;
  nHeads: number;
  embedDim: number;
  hiddenDim: number;
  contextLen: number;
  batchSize: number;
  learningRate: number;
  recommendedEpochs: number;
}

export const GPU_MODEL_PRESETS: GpuModelPreset[] = [
  {
    id: 'minigpt-1.8m',
    label: 'MiniGPT 1.8M (Min 1M+)',
    badge: '1.8M params',
    nLayers: 4,
    nHeads: 6,
    embedDim: 192,
    hiddenDim: 768,
    contextLen: 128,
    batchSize: 16,
    learningRate: 0.0006,
    recommendedEpochs: 8,
  },
  {
    id: 'minigpt-5m',
    label: 'MiniGPT 4.9M (Colab T4)',
    badge: '4.9M params',
    nLayers: 6,
    nHeads: 8,
    embedDim: 256,
    hiddenDim: 1024,
    contextLen: 256,
    batchSize: 16,
    learningRate: 0.0005,
    recommendedEpochs: 10,
  },
  {
    id: 'minigpt-14m',
    label: 'MiniGPT 14.4M (Pro T4)',
    badge: '14.4M params',
    nLayers: 8,
    nHeads: 8,
    embedDim: 384,
    hiddenDim: 1536,
    contextLen: 256,
    batchSize: 12,
    learningRate: 0.00035,
    recommendedEpochs: 12,
  },
];

/**
 * Computes the exact parameter count of MiniGPT(vocab, ctx, embed, hidden, layers)
 * matching the PyTorch module architecture in modelfoundry_worker.py.
 */
export function computeMiniGptParams(cfg: {
  vocabSize: number;
  contextLen: number;
  embedDim: number;
  hiddenDim: number;
  nLayers: number;
}): number {
  const { vocabSize, contextLen, embedDim, hiddenDim, nLayers } = cfg;
  const tokEmb = vocabSize * embedDim;
  const posEmb = contextLen * embedDim;
  const perBlock =
    2 * embedDim + // ln1
    embedDim * (3 * embedDim) +
    3 * embedDim + // qkv
    embedDim * embedDim +
    embedDim + // proj
    2 * embedDim + // ln2
    embedDim * hiddenDim +
    hiddenDim + // ffn[0]
    hiddenDim * embedDim +
    embedDim; // ffn[2]
  const lnFinal = 2 * embedDim;
  const head = embedDim * vocabSize + vocabSize;
  return tokEmb + posEmb + nLayers * perBlock + lnFinal + head;
}

export function formatParamCount(params: number): string {
  if (params >= 1_000_000) return `${(params / 1_000_000).toFixed(2)}M`;
  if (params >= 1_000) return `${(params / 1_000).toFixed(1)}K`;
  return String(params);
}

/**
 * Validates that a GPU worker URL is strictly local (localhost / 127.0.0.1)
 * or encrypted HTTPS to avoid unsafe plain-text remote credentials.
 */
export function isSafeWorkerUrl(raw: string): boolean {
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol === 'https:') return true;
    if (
      parsed.protocol === 'http:' &&
      (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1')
    ) {
      return true;
    }
    return false;
  } catch {
    return false;
  }
}

function normalizeUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, '');
}

function buildAuthHeaders(token?: string, extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = { ...extra };
  const cleaned = (token ?? '').trim();
  if (cleaned) {
    headers.Authorization = `Bearer ${cleaned}`;
  }
  return headers;
}

export async function checkGpuWorkerHealth(rawUrl: string, token?: string): Promise<GpuWorkerStatus> {
  if (!isSafeWorkerUrl(rawUrl)) {
    throw new Error('Use http://localhost:8787 (local GPU) or an https://...trycloudflare.com link.');
  }
  const cleanUrl = normalizeUrl(rawUrl);
  const controller = new AbortController();
  const timeoutId = globalThis.setTimeout(() => controller.abort(), 12000);
  let res: Response;
  try {
    res = await fetch(`${cleanUrl}/health`, {
      method: 'GET',
      headers: buildAuthHeaders(token, { Accept: 'application/json' }),
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === 'AbortError') {
      throw new Error(
        'Colab GPU timed out (12s). Keep your Colab tab open and wait until it prints "GPU READY!".'
      );
    }
    throw new Error(
      'Cannot reach Colab URL (notebook stopped, wrong link, or old cell blocked by browser). Copy the NEW Quick Cell, run it in Colab, then tap the green "TAP HERE TO CONNECT GPU" button!'
    );
  } finally {
    globalThis.clearTimeout(timeoutId);
  }
  if (res.status === 401) {
    throw new Error(
      'Token mismatch (phone refreshed the page while Colab was starting). Tap the green "TAP HERE TO CONNECT GPU" button inside Colab, or paste the Token / 1-Click Link directly into the box!'
    );
  }
  if (res.status === 502 || res.status === 503 || res.status === 530) {
    throw new Error(
      `Colab tunnel is open, but the GPU server isn't responding yet (HTTP ${res.status}). Re-run the Colab cell until it prints "GPU READY!".`
    );
  }
  if (!res.ok) throw new Error(`Worker responded HTTP ${res.status}.`);
  const contentType = res.headers.get('content-type') || '';
  if (!contentType.includes('application/json')) {
    throw new Error(
      'Colab link returned a web page instead of the GPU server. Make sure you pasted the live trycloudflare.com URL from a running cell.'
    );
  }
  const data = (await res.json()) as Partial<GpuWorkerStatus>;
  return {
    online: true,
    device: data.device || 'cpu',
    gpuName: data.gpuName || 'Unknown GPU',
    vramGb: typeof data.vramGb === 'number' ? data.vramGb : undefined,
    vramFreeGb: typeof data.vramFreeGb === 'number' ? data.vramFreeGb : undefined,
    ramTotalGb: typeof data.ramTotalGb === 'number' ? data.ramTotalGb : undefined,
    ramFreeGb: typeof data.ramFreeGb === 'number' ? data.ramFreeGb : undefined,
    diskTotalGb: typeof data.diskTotalGb === 'number' ? data.diskTotalGb : undefined,
    diskFreeGb: typeof data.diskFreeGb === 'number' ? data.diskFreeGb : undefined,
    torchVersion: data.torchVersion,
    cudaVersion: data.cudaVersion ?? null,
    supportsBf16: Boolean(data.supportsBf16),
    authRequired: Boolean(data.authRequired),
    authenticated: Boolean(data.authenticated),
    busy: Boolean(data.busy),
    activeJobId: data.activeJobId ?? null,
    lastJobId: data.lastJobId ?? null,
    progress: typeof data.progress === 'number' ? data.progress : 0,
    statusMessage: data.statusMessage || 'Ready',
    uptimeSec: typeof data.uptimeSec === 'number' ? data.uptimeSec : undefined,
    hasLoadedModel: Boolean(data.hasLoadedModel),
    modelParams: typeof data.modelParams === 'number' ? data.modelParams : undefined,
  };
}

export interface GpuWorkerCheckpointInfo {
  filename: string;
  jobId?: string;
  format: string;
  sizeBytes: number;
  sha256?: string | null;
  epoch?: number;
  totalEpochs?: number;
  globalStep?: number;
  totalSteps?: number;
  bestValLoss?: number | null;
  paramCount?: number;
  tokenizerFingerprint?: string;
  configHash?: string;
  modelVersion?: number;
  aiName?: string;
  canResumeFull?: boolean;
  modifiedAt?: string;
}

export async function submitGpuTrainingJob(
  rawUrl: string,
  payload: GpuTrainPayload & {
    nKvHeads?: number;
    vocabSize?: number;
    dropout?: number;
    useRope?: boolean;
    useRmsNorm?: boolean;
    useSwiGlu?: boolean;
    tieEmbeddings?: boolean;
    gradientCheckpointing?: boolean;
    gradAccumSteps?: number;
    warmupSteps?: number;
    maxSteps?: number | null;
    minLrRatio?: number;
    scheduler?: 'cosine' | 'linear' | 'constant';
    weightDecay?: number;
    maxGradNorm?: number;
    seed?: number;
    valRatio?: number;
    testRatio?: number;
    evalEverySteps?: number;
    ckptEverySteps?: number;
    useQlora?: boolean;
    useBpe?: boolean;
    useByteBpe?: boolean;
    engineId?: string;
    experimentId?: string;
    modelVersion?: number;
    configHash?: string;
    datasetHash?: string;
    parentExperimentId?: string;
  },
  token?: string
): Promise<{ jobId: string }> {
  if (!isSafeWorkerUrl(rawUrl)) {
    throw new Error('Invalid worker URL. Use localhost or HTTPS.');
  }
  const res = await fetch(`${normalizeUrl(rawUrl)}/train`, {
    method: 'POST',
    headers: buildAuthHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
  const data = (await res.json().catch(() => ({}))) as { jobId?: string; detail?: unknown; error?: unknown };
  if (!res.ok || !data.jobId) {
    throw new Error(formatWorkerErrorDetail(data.error ?? data.detail, `Training worker failed (HTTP ${res.status})`));
  }
  return { jobId: data.jobId };
}

function formatWorkerErrorDetail(raw: unknown, fallback: string): string {
  if (typeof raw === 'string' && raw.trim()) return raw.trim();
  if (Array.isArray(raw)) {
    const parts = raw
      .map((item) => {
        if (typeof item === 'string') return item;
        if (item && typeof item === 'object') {
          const obj = item as { loc?: unknown[]; msg?: string };
          const field = Array.isArray(obj.loc) ? obj.loc.slice(1).join('.') : '';
          return field ? `${field}: ${obj.msg || 'invalid'}` : obj.msg || '';
        }
        return '';
      })
      .filter(Boolean);
    if (parts.length > 0) return parts.join('; ');
  }
  return fallback;
}

export async function resumeGpuTrainingFromCheckpoint(
  rawUrl: string,
  checkpointFilename: string,
  datasetJsonl: string,
  opts: {
    extraEpochs?: number;
    maxSteps?: number | null;
    learningRate?: number;
    jobName?: string;
  } = {},
  token?: string
): Promise<{ jobId: string; resumedFrom: string }> {
  if (!isSafeWorkerUrl(rawUrl)) {
    throw new Error('Invalid worker URL. Use localhost or HTTPS.');
  }
  const res = await fetch(`${normalizeUrl(rawUrl)}/jobs/resume`, {
    method: 'POST',
    headers: buildAuthHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      checkpointFilename,
      datasetJsonl,
      extraEpochs: opts.extraEpochs ?? 2,
      maxSteps: opts.maxSteps ?? null,
      learningRate: opts.learningRate,
      jobName: opts.jobName,
    }),
  });
  const data = (await res.json().catch(() => ({}))) as {
    jobId?: string;
    resumedFrom?: string;
    detail?: unknown;
    error?: unknown;
  };
  if (!res.ok || !data.jobId) {
    throw new Error(formatWorkerErrorDetail(data.error ?? data.detail, `Resume failed (HTTP ${res.status})`));
  }
  return { jobId: data.jobId, resumedFrom: data.resumedFrom || checkpointFilename };
}

export async function loadGpuWorkerModel(
  rawUrl: string,
  checkpointFilename: string,
  token?: string
): Promise<{ ok: boolean; paramCount: number; format: string; tokenizerFingerprint?: string }> {
  const res = await fetch(`${normalizeUrl(rawUrl)}/models/load`, {
    method: 'POST',
    headers: buildAuthHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify({ checkpointFilename }),
  });
  const data = (await res.json().catch(() => ({}))) as {
    ok?: boolean;
    paramCount?: number;
    format?: string;
    tokenizerFingerprint?: string;
    detail?: string;
  };
  if (!res.ok) throw new Error(data.detail || `Failed loading model (HTTP ${res.status})`);
  return {
    ok: Boolean(data.ok),
    paramCount: data.paramCount ?? 0,
    format: data.format || 'unknown',
    tokenizerFingerprint: data.tokenizerFingerprint,
  };
}

export async function listGpuWorkerCheckpoints(
  rawUrl: string,
  token?: string
): Promise<GpuWorkerCheckpointInfo[]> {
  const res = await fetch(`${normalizeUrl(rawUrl)}/checkpoints`, {
    method: 'GET',
    headers: buildAuthHeaders(token, { Accept: 'application/json' }),
  });
  if (!res.ok) throw new Error(`Failed listing checkpoints (HTTP ${res.status})`);
  const data = (await res.json()) as { checkpoints?: GpuWorkerCheckpointInfo[] };
  return data.checkpoints ?? [];
}

export async function listGpuWorkerExperiments(
  rawUrl: string,
  token?: string
): Promise<Array<Record<string, unknown>>> {
  const res = await fetch(`${normalizeUrl(rawUrl)}/experiments`, {
    method: 'GET',
    headers: buildAuthHeaders(token, { Accept: 'application/json' }),
  });
  if (!res.ok) throw new Error(`Failed listing worker experiments (HTTP ${res.status})`);
  const data = (await res.json()) as { experiments?: Array<Record<string, unknown>> };
  return data.experiments ?? [];
}

export async function controlGpuJob(
  rawUrl: string,
  jobId: string,
  action: 'pause' | 'resume' | 'cancel',
  token?: string
): Promise<{ status: string; message?: string }> {
  const res = await fetch(
    `${normalizeUrl(rawUrl)}/jobs/${encodeURIComponent(jobId)}/${action}`,
    { method: 'POST', headers: buildAuthHeaders(token, { Accept: 'application/json' }) }
  );
  const data = (await res.json().catch(() => ({}))) as { status?: string; detail?: string; message?: string };
  if (!res.ok) throw new Error(data.detail || `Job ${action} failed (HTTP ${res.status})`);
  return { status: data.status || action, message: data.message };
}

export async function pollGpuJobStatus(
  rawUrl: string,
  jobId: string,
  token?: string
): Promise<{
  status: 'queued' | 'initializing' | 'running' | 'paused' | 'interrupted' | 'recovering' | 'completed' | 'failed' | 'cancelled';
  progress: number;
  message: string;
  engineId?: string;
  modality?: string;
  epoch?: number;
  totalEpochs?: number;
  trainLoss?: number;
  valLoss?: number;
  testLoss?: number;
  valPerplexity?: number;
  testPerplexity?: number;
  valTop1Accuracy?: number;
  valTop5Accuracy?: number;
  bestValLoss?: number;
  overfitGap?: number;
  gradNorm?: number;
  tokensSeen?: number;
  bpeUnkRate?: number;
  learningRate?: number;
  paramCount?: number;
  step?: number;
  totalSteps?: number;
  stepsPerSec?: number;
  tokensPerSec?: number;
  etaSec?: number;
  checkpointSha256?: string;
  checkpointPath?: string;
  checkpointFilename?: string;
  bestCheckpointPath?: string;
  phaseNumber?: number;
  tokenizerFingerprint?: string;
  configHash?: string;
  resumedFrom?: string;
  gpuUtilPct?: number;
  vramUsedGb?: number;
  liveSample?: string;
  liveLogs?: string[];
  lossHistory?: Array<{ step: number; epoch?: number; trainLoss: number; valLoss?: number }>;
  epochMetrics?: Array<{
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
  }>;
  error?: string;
  artifactReady?: boolean;
}> {
  const res = await fetch(
    `${normalizeUrl(rawUrl)}/jobs/${encodeURIComponent(jobId)}`,
    { method: 'GET', headers: buildAuthHeaders(token, { Accept: 'application/json' }) }
  );
  if (!res.ok) throw new Error(`Failed polling job (HTTP ${res.status})`);
  return res.json();
}

export async function downloadGpuArtifactBlob(
  rawUrl: string,
  jobId: string,
  token?: string
): Promise<{ blob: Blob; filename: string }> {
  const res = await fetch(
    `${normalizeUrl(rawUrl)}/jobs/${encodeURIComponent(jobId)}/download`,
    { method: 'GET', headers: buildAuthHeaders(token) }
  );
  if (!res.ok) throw new Error(`Artifact download failed (HTTP ${res.status})`);
  const disp = res.headers.get('content-disposition') || '';
  const match = disp.match(/filename="?([^"]+)"?/i);
  const filename = match ? match[1] : `${jobId}.pt`;
  return { blob: await res.blob(), filename };
}

export async function listGpuWorkerModels(
  rawUrl: string,
  token?: string
): Promise<Array<{ id: string; filename: string; sizeBytes: number; sha256?: string; format: string }>> {
  const res = await fetch(`${normalizeUrl(rawUrl)}/models`, {
    method: 'GET',
    headers: buildAuthHeaders(token, { Accept: 'application/json' }),
  });
  if (!res.ok) throw new Error(`Failed listing worker models (HTTP ${res.status})`);
  const data = (await res.json()) as { models?: Array<{ id: string; filename: string; sizeBytes: number; sha256?: string; format: string }> };
  return data.models ?? [];
}

export async function generateWithGpuWorker(
  rawUrl: string,
  prompt: string,
  maxTokens = 120,
  opts: {
    token?: string;
    temperature?: number;
    topK?: number;
    topP?: number;
    repetitionPenalty?: number;
    seed?: number | null;
    stopOnEos?: boolean;
    systemPrompt?: string;
  } = {}
): Promise<string> {
  const res = await fetch(`${normalizeUrl(rawUrl)}/generate`, {
    method: 'POST',
    headers: buildAuthHeaders(opts.token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      prompt,
      maxTokens,
      temperature: opts.temperature ?? 0.75,
      topK: opts.topK ?? 40,
      topP: opts.topP ?? 0.9,
      repetitionPenalty: opts.repetitionPenalty ?? 1.15,
      seed: opts.seed ?? null,
      stopOnEos: opts.stopOnEos ?? true,
      systemPrompt: opts.systemPrompt ?? '',
    }),
  });
  const data = (await res.json().catch(() => ({}))) as { text?: string; detail?: string; error?: string };
  if (!res.ok) throw new Error(data.error || data.detail || `Generation failed (HTTP ${res.status})`);
  return data.text || '';
}

export async function runGpuWorkerEval(
  rawUrl: string,
  token?: string
): Promise<{
  ok: boolean;
  valLoss?: number;
  testLoss?: number;
  perplexity?: number;
  top1Accuracy?: number;
  top5Accuracy?: number;
  repetitionRatio?: number;
  bpeUnkRate?: number;
  englishSample?: string;
  hindiSample?: string;
  notes?: string;
}> {
  const res = await fetch(`${normalizeUrl(rawUrl)}/eval`, {
    method: 'POST',
    headers: buildAuthHeaders(token, { Accept: 'application/json' }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error((data as { detail?: string }).detail || `Eval failed (HTTP ${res.status})`);
  return data;
}

/**
 * Generates the hardened, self-contained PyTorch GPU Training Worker.
 * Features: Bearer auth token, strict CORS, baseModel allowlist, GPU mutex & job cleanup,
 * ModernGPT (RMSNorm + RoPE + GQA + SwiGLU + SDPA + Gradient Checkpointing),
 * reproducible BPE tokenizer (<PAD>/<UNK>/<BOS>/<EOS>), bf16 or fp16+GradScaler,
 * atomic resumable checkpoints with optimizer/scheduler/scaler/RNG + SHA-256,
 * LoRA/QLoRA validation + zip download, and independent /eval endpoint.
 */
export function generateGpuWorkerScript(): string {
  return buildWorkerPythonScript();
}

export function generateLauncherScript(osKind: 'sh' | 'bat'): string {
  if (osKind === 'bat') {
    return `@echo off
echo Installing ModelFoundry GPU Worker dependencies (first run only)...
pip install -q fastapi uvicorn torch pydantic transformers peft accelerate safetensors
echo Starting Secured GPU Worker on http://localhost:8787 ...
python modelfoundry_worker.py
pause
`;
  }
  return `#!/usr/bin/env bash
set -e
echo "Installing ModelFoundry GPU Worker dependencies (first run only)..."
pip install -q fastapi uvicorn torch pydantic transformers peft accelerate safetensors
echo "Starting Secured GPU Worker on http://localhost:8787 ..."
python3 modelfoundry_worker.py
`;
}

function toNotebookLines(text: string): string[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  return lines.map((line, i) => (i < lines.length - 1 ? `${line}\n` : line));
}

export function generateColabNotebook(options?: {
  pairingToken?: string;
  appOrigin?: string;
  saveToDrive?: boolean;
}): string {
  const workerCode = `%%writefile modelfoundry_worker.py\n${generateGpuWorkerScript()}`;
  const cleanPairToken = options?.pairingToken?.trim() || '';
  const cleanOrigin = (options?.appOrigin || '').trim().replace(/\/+$/, '');
  const safeOrigin = /^https?:\/\//i.test(cleanOrigin) ? cleanOrigin : '';
  const saveToDrive = Boolean(options?.saveToDrive);

  const tunnelLauncher = [
    'import html, os, re, secrets, subprocess, sys, threading, time, urllib.request',
    'from urllib.parse import quote',
    '',
    '# Pre-paired per-session Bearer token (keeps tunnel secured — HTTP 401 for unauthorized requests)',
    cleanPairToken
      ? `API_TOKEN = os.environ.get("MODELFOUNDRY_API_TOKEN") or ${JSON.stringify(cleanPairToken)}`
      : 'API_TOKEN = os.environ.get("MODELFOUNDRY_API_TOKEN") or f"mf_{secrets.token_hex(24)}"',
    'os.environ["MODELFOUNDRY_API_TOKEN"] = API_TOKEN',
    `APP_ORIGIN = ${JSON.stringify(safeOrigin)}`,
    '',
    '# Optional: Save checkpoints permanently in Google Drive (off by default for fast phone setup)',
    `SAVE_TO_DRIVE = ${saveToDrive ? 'True' : 'False'}`,
    'if SAVE_TO_DRIVE:',
    '    try:',
    '        from google.colab import drive',
    '        drive.mount("/content/drive", force_remount=False)',
    '        os.environ["MODELFOUNDRY_OUT_DIR"] = "/content/drive/MyDrive/ModelFoundry_Runs"',
    '        print("Checkpoints auto-save to Google Drive: MyDrive/ModelFoundry_Runs")',
    '    except Exception as e:',
    '        print(f"Skipping Google Drive mount ({e}). Saving to ./modelfoundry_runs")',
    'else:',
    '    os.environ["MODELFOUNDRY_OUT_DIR"] = "/content/modelfoundry_runs"',
    '    print("Fast mode: saving checkpoints locally (no Google Drive popup needed).")',
    '',
    'def _stream_worker(proc):',
    '    for line in proc.stdout:',
    '        if any(k in line for k in ("ERROR", "Error", "Traceback", "Uvicorn running", "SECURITY", "Address already in use")):',
    '            print("[Worker]", line.rstrip())',
    '',
    'def start_worker():',
    '    p = subprocess.Popen(',
    '        [sys.executable, "modelfoundry_worker.py"],',
    '        stdout=subprocess.PIPE,',
    '        stderr=subprocess.STDOUT,',
    '        text=True,',
    '        env=os.environ.copy(),',
    '    )',
    '    threading.Thread(target=_stream_worker, args=(p,), daemon=True).start()',
    '    return p',
    '',
    'worker_proc = start_worker()',
    'for _ in range(30):',
    '    try:',
    '        req = urllib.request.Request("http://127.0.0.1:8787/health", headers={"Authorization": f"Bearer {API_TOKEN}"})',
    '        urllib.request.urlopen(req, timeout=2).read()',
    '        print("[OK] Local worker verified on port 8787")',
    '        break',
    '    except Exception:',
    '        if worker_proc.poll() is not None:',
    '            print("[ERROR] modelfoundry_worker.py exited early — check [Worker] logs above.")',
    '            break',
    '        time.sleep(0.5)',
    '',
    'cf_bin = "/tmp/cloudflared"',
    'if not os.path.exists(cf_bin):',
    '    urllib.request.urlretrieve(',
    '        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",',
    '        cf_bin,',
    '    )',
    '    os.chmod(cf_bin, 0o755)',
    '',
    'def run_tunnel_forever():',
    '    global worker_proc',
    '    while True:',
    '        if worker_proc.poll() is not None:',
    '            print("[Worker] Restarting modelfoundry_worker.py...")',
    '            worker_proc = start_worker()',
    '            time.sleep(2)',
    '        tunnel_proc = subprocess.Popen(',
    '            [cf_bin, "tunnel", "--url", "http://127.0.0.1:8787", "--no-autoupdate"],',
    '            stdout=subprocess.PIPE,',
    '            stderr=subprocess.STDOUT,',
    '            text=True,',
    '        )',
    '        public_url = None',
    '        last_beat = time.time()',
    '        for line in tunnel_proc.stdout:',
    '            match = re.search(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", line)',
    '            if match and not public_url:',
    '                public_url = match.group(0)',
    '                magic = f"{APP_ORIGIN}/?gpu={quote(public_url, safe=\'\')}#gpu_token={quote(API_TOKEN, safe=\'\')}" if APP_ORIGIN else ""',
    '                if magic:',
    '                    try:',
    '                        from IPython.display import display, HTML',
    '                        display(HTML(f"<a href=\'{html.escape(magic, True)}\' target=\'_blank\' style=\'display:inline-block;background:#16a34a;color:#fff;font-weight:700;padding:14px 20px;border-radius:10px;text-decoration:none;font-size:15px\'>TAP HERE TO CONNECT GPU</a>"))',
    '                    except Exception:',
    '                        pass',
    '                print("\\n" + "=" * 72)',
    '                print("GPU READY! MODELFOUNDRY COLAB WORKER IS LIVE!")',
    '                print(f"Tunnel URL:   {public_url}")',
    '                print(f"Access Token: {API_TOKEN}")',
    '                if magic:',
    '                    print("\\nOR 1-CLICK LINK:\\n" + magic)',
    '                print("DO NOT share your Access Token publicly.")',
    '                print("=" * 72 + "\\n")',
    '            if time.time() - last_beat >= 60:',
    '                last_beat = time.time()',
    '                try:',
    '                    req = urllib.request.Request("http://127.0.0.1:8787/health", headers={"Authorization": f"Bearer {API_TOKEN}"})',
    '                    with urllib.request.urlopen(req, timeout=4) as r:',
    '                        print(f"[Keep-Alive OK] worker={r.status} url={public_url or \'connecting...\'}")',
    '                except Exception:',
    '                    print("[Keep-Alive] Checking worker health...")',
    '        print("[Tunnel] Disconnected — restarting in 3s...")',
    '        time.sleep(3)',
    '',
    'run_tunnel_forever()',
  ].join('\n');

  const notebook = {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      colab: { name: 'ModelFoundry_GPU_Worker.ipynb', provenance: [] },
      kernelspec: { name: 'python3', display_name: 'Python 3' },
      language_info: { name: 'python' },
      accelerator: 'GPU',
    },
    cells: [
      {
        cell_type: 'markdown',
        metadata: {},
        source: toNotebookLines(
          [
            '# ModelFoundry Secured GPU Worker v3 — Colab (Configurable ModernGPT + Byte-Fallback BPE + True Epochs + Full Resume + LoRA/QLoRA)',
            '',
            '1. Select **Runtime → Change runtime type → T4 / L4 / A100 GPU**.',
            '2. Click **Runtime → Run all**.',
            cleanPairToken
              ? '3. **Zero Token Copy:** Just paste the printed **Tunnel URL** (or tap the **1-Click Link**) in ModelFoundry!'
              : '3. Copy BOTH the printed **Tunnel URL** and **Access Token** (`mf_...`) into **ModelFoundry → Training & GPU**.',
            '4. Token stays strictly in your browser memory — unauthorized tunnel visitors are rejected with HTTP 401.',
            '5. Checkpoints save fast locally (Google Drive mount is optional so phones avoid extra popups).',
          ].join('\n')
        ),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toNotebookLines(
          '!pip install -q fastapi uvicorn pydantic torch transformers peft accelerate safetensors diffusers scipy pillow'
        ),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toNotebookLines(workerCode),
      },
      {
        cell_type: 'code',
        execution_count: null,
        metadata: {},
        outputs: [],
        source: toNotebookLines(tunnelLauncher),
      },
    ],
  };

  return JSON.stringify(notebook, null, 2);
}

export interface WorkerCapabilitiesResponse {
  workerVersion: string;
  device: string;
  gpuName?: string;
  vramGb?: number | null;
  vramFreeGb?: number | null;
  supportsBf16?: boolean;
  modalities: Record<string, { supported: boolean; engines: string[]; [k: string]: unknown }>;
  packages: Record<string, boolean>;
}

export async function fetchWorkerCapabilities(
  baseUrl: string,
  token: string
): Promise<WorkerCapabilitiesResponse> {
  const clean = normalizeUrl(baseUrl);
  if (!isSafeWorkerUrl(clean)) throw new Error('Unsafe worker URL. Use localhost HTTP or HTTPS.');
  const res = await fetch(`${clean}/capabilities`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) throw new Error(`Capabilities check failed (HTTP ${res.status}).`);
  return (await res.json()) as WorkerCapabilitiesResponse;
}

export async function submitMultimodalGpuJob(
  baseUrl: string,
  token: string,
  payload: {
    modality: 'image' | 'audio' | 'video' | 'multimodal';
    task?: string;
    jobName: string;
    epochs: number;
    learningRate: number;
    batchSize: number;
    numClasses?: number;
    embedDim?: number;
    imageSize?: number;
    numFrames?: number;
    melBands?: number;
    phaseNumber?: number;
    resumeCheckpointFilename?: string;
    datasetHash?: string;
    hfModelId?: string;
  }
): Promise<{ jobId: string; status: string; modality: string; phaseNumber?: number }> {
  const clean = normalizeUrl(baseUrl);
  if (!isSafeWorkerUrl(clean)) throw new Error('Unsafe worker URL. Use localhost HTTP or HTTPS.');
  const res = await fetch(`${clean}/multimodal/train`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const rawBody = await res.text().catch(() => '');
    let msg = rawBody.slice(0, 180);
    try {
      const parsed = JSON.parse(rawBody) as { detail?: unknown; error?: unknown };
      msg = formatWorkerErrorDetail(parsed.error ?? parsed.detail, msg);
    } catch {
      // keep raw snippet
    }
    throw new Error(`Multimodal job failed (HTTP ${res.status}): ${msg}`);
  }
  return (await res.json()) as { jobId: string; status: string; modality: string; phaseNumber?: number };
}

export interface GeneratedMediaResponse {
  mimeType: string;
  dataBase64: string;
  modelId: string;
  width?: number;
  height?: number;
  sampleRate?: number;
  numFrames?: number;
}

export async function generateMediaOnWorker(
  baseUrl: string,
  token: string,
  modality: 'image' | 'audio' | 'video',
  payload: {
    prompt: string;
    negativePrompt?: string;
    steps?: number;
    guidanceScale?: number;
    width?: number;
    height?: number;
    numFrames?: number;
    durationSec?: number;
    modelId?: string;
    loraFilename?: string;
  }
): Promise<GeneratedMediaResponse> {
  const clean = normalizeUrl(baseUrl);
  if (!isSafeWorkerUrl(clean)) throw new Error('Unsafe worker URL. Use localhost HTTP or HTTPS.');
  const res = await fetch(`${clean}/generate/${modality}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const rawBody = await res.text().catch(() => '');
    let detail = rawBody.slice(0, 220);
    try {
      const parsed = JSON.parse(rawBody) as { detail?: unknown; error?: unknown };
      detail = formatWorkerErrorDetail(parsed.error ?? parsed.detail, detail);
    } catch {
      // keep raw text snippet
    }
    throw new Error(`${modality} generation failed (HTTP ${res.status})${detail ? `: ${detail}` : ''}`);
  }
  return (await res.json()) as GeneratedMediaResponse;
}
