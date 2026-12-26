export type GpuProviderId =
  | 'kaggle'
  | 'lightning'
  | 'colab'
  | 'huggingface'
  | 'runpod'
  | 'local';

export interface GpuProviderOption {
  id: GpuProviderId;
  name: string;
  tierLabel: string;
  gpuSpec: string;
  bestFor: string;
  launchUrl: string;
  setupHint: string;
  recommended?: boolean;
}

export const GPU_PROVIDERS: GpuProviderOption[] = [
  {
    id: 'kaggle',
    name: 'Kaggle Notebooks',
    tierLabel: 'Free · ~30 hrs/week',
    gpuSpec: 'Dual T4 (30 GB) or P100 (16 GB)',
    bestFor: 'Best free Colab alternative — runs Quick Cell v7 & Qwen2.5-1.5B LoRA cleanly',
    launchUrl: 'https://www.kaggle.com/code',
    setupHint: 'Create notebook → Settings → Accelerator: GPU T4 x2 + Internet: On → paste Quick Cell v7.',
    recommended: true,
  },
  {
    id: 'lightning',
    name: 'Lightning AI Studios',
    tierLabel: 'Free monthly credits',
    gpuSpec: 'T4 (16 GB) / L4 (24 GB)',
    bestFor: 'Persistent VS Code-like cloud studio with fewer random disconnects',
    launchUrl: 'https://lightning.ai/studios',
    setupHint: 'Start a Studio → switch hardware to T4/L4 → run the Quick Cell v7 Python file.',
    recommended: true,
  },
  {
    id: 'colab',
    name: 'Google Colab',
    tierLabel: 'Free tier',
    gpuSpec: 'T4 (15 GB VRAM)',
    bestFor: 'Quickest mobile setup with 1-tap connect button',
    launchUrl: 'https://colab.research.google.com/',
    setupHint: 'Runtime → Change runtime type → T4 GPU → paste & run Quick Cell v7.',
  },
  {
    id: 'runpod',
    name: 'RunPod / Vast.ai',
    tierLabel: 'Low-cost · ~$0.20–$0.70/hr',
    gpuSpec: 'RTX 4090 (24 GB) / A100 (80 GB)',
    bestFor: 'Serious long training & fast video/image generation without free-tier cutoffs',
    launchUrl: 'https://www.runpod.io/console/gpu-cloud',
    setupHint: 'Launch a PyTorch pod → run the Quick Cell v7 Python file in Jupyter terminal.',
  },
  {
    id: 'huggingface',
    name: 'Hugging Face Spaces',
    tierLabel: 'Free CPU / Paid GPU',
    gpuSpec: 'T4 / A10G (on demand)',
    bestFor: 'Hosting trained models & running live demos continuously',
    launchUrl: 'https://huggingface.co/spaces',
    setupHint: 'Create a Space with GPU hardware and expose the worker endpoint securely.',
  },
  {
    id: 'local',
    name: 'Your Own PC / Local GPU',
    tierLabel: 'Free · Unlimited',
    gpuSpec: 'NVIDIA RTX / Workstation',
    bestFor: 'Private unlimited training with zero timeouts',
    launchUrl: '',
    setupHint: 'Download worker.py or Quick Cell v7 and run on localhost:8787.',
  },
];

export interface GpuPoolWorker {
  id: string;
  label: string;
  provider: GpuProviderId;
  url: string;
  lastStatus: 'unchecked' | 'checking' | 'connected' | 'offline';
  device: 'cuda' | 'cpu' | 'unknown';
  gpuName: string | null;
  vramGb: number | null;
  busy: boolean;
  lastCheckedAt: string | null;
  error: string | null;
}

export interface PoolComputeSummary {
  totalWorkers: number;
  onlineWorkers: number;
  onlineCudaWorkers: number;
  totalVerifiedVramGb: number;
}

export interface AgentShardAssignment {
  workerId: string;
  workerLabel: string;
  provider: GpuProviderId;
  agentRole: string;
  taskSummary: string;
  itemStart: number;
  itemEnd: number;
  itemCount: number;
  vramGb: number;
  sharePct: number;
}

export const GPU_POOL_STORAGE_KEY = 'modelfoundry.gpuWorkerPool.v1';

/**
 * Strips any secrets and persists only safe worker metadata in localStorage.
 * Bearer tokens stay strictly in RAM.
 */
export function serializePoolWorkers(workers: GpuPoolWorker[]): string {
  const safe = workers.map((w) => ({
    id: w.id,
    label: w.label,
    provider: w.provider,
    url: w.url,
    lastStatus: 'unchecked' as const,
    device: 'unknown' as const,
    gpuName: null,
    vramGb: null,
    busy: false,
    lastCheckedAt: null,
    error: null,
  }));
  return JSON.stringify(safe);
}

export function loadPoolWorkers(raw: string | null): GpuPoolWorker[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((item): item is Partial<GpuPoolWorker> & { id: string; url: string } =>
        Boolean(item && typeof item === 'object' && typeof (item as { id?: unknown }).id === 'string' && typeof (item as { url?: unknown }).url === 'string')
      )
      .map((item) => ({
        id: item.id,
        label: typeof item.label === 'string' && item.label.trim() ? item.label.trim() : 'GPU Worker',
        provider: GPU_PROVIDERS.some((p) => p.id === item.provider)
          ? (item.provider as GpuProviderId)
          : 'colab',
        url: item.url.trim(),
        // Never restore stale Connected status across reloads — always require a live /health check
        lastStatus: 'unchecked' as const,
        device: 'unknown' as const,
        gpuName: null,
        vramGb: null,
        busy: false,
        lastCheckedAt: null,
        error: null,
      }));
  } catch {
    return [];
  }
}

export function summarizePoolCompute(workers: GpuPoolWorker[]): PoolComputeSummary {
  const online = workers.filter((w) => w.lastStatus === 'connected');
  const onlineCuda = online.filter((w) => w.device === 'cuda');
  const totalVram = onlineCuda.reduce(
    (sum, w) => sum + (typeof w.vramGb === 'number' && w.vramGb > 0 ? w.vramGb : 0),
    0
  );
  return {
    totalWorkers: workers.length,
    onlineWorkers: online.length,
    onlineCudaWorkers: onlineCuda.length,
    totalVerifiedVramGb: Number(totalVram.toFixed(1)),
  };
}

/**
 * Splits a training dataset & agent tasks across genuinely verified online workers,
 * weighted proportionally by each worker's verified VRAM.
 */
export function buildAgentTaskSplitPlan(
  totalItems: number,
  workers: GpuPoolWorker[]
): AgentShardAssignment[] {
  const cleanTotal = Math.max(1, Math.floor(totalItems));
  const online = workers.filter((w) => w.lastStatus === 'connected');
  if (online.length === 0) return [];

  // Prefer CUDA workers for training weight shares; keep CPU workers as validator/collector if present
  const cudaFirst = [...online].sort((a, b) => {
    if (a.device === 'cuda' && b.device !== 'cuda') return -1;
    if (a.device !== 'cuda' && b.device === 'cuda') return 1;
    return (b.vramGb ?? 0) - (a.vramGb ?? 0);
  });

  const weights = cudaFirst.map((w) =>
    w.device === 'cuda' ? Math.max(4, w.vramGb ?? 12) : 2
  );
  const weightSum = weights.reduce((a, b) => a + b, 0);

  let cursor = 0;
  return cudaFirst.map((w, idx) => {
    const isLast = idx === cudaFirst.length - 1;
    const rawCount = isLast
      ? cleanTotal - cursor
      : Math.max(1, Math.round((cleanTotal * weights[idx]) / weightSum));
    const count = Math.max(0, Math.min(cleanTotal - cursor, rawCount));
    const start = cursor;
    const end = cursor + count;
    cursor = end;

    const agentRole =
      cudaFirst.length === 1
        ? 'Primary Trainer + Evaluator Agent'
        : idx === 0
          ? 'Trainer Agent (Shard 1)'
          : idx === cudaFirst.length - 1
            ? 'Evaluator & Media Agent'
            : `Trainer Agent (Shard ${idx + 1})`;

    const taskSummary =
      cudaFirst.length === 1
        ? `Trains all ${count} items and runs evaluation + live generation.`
        : idx === 0
          ? `Fine-tunes primary LoRA shard (${count} items) on highest VRAM worker.`
          : idx === cudaFirst.length - 1
            ? `Handles validation, benchmark prompts, and shard ${idx + 1} (${count} items).`
            : `Trains parallel data shard ${idx + 1} (${count} items) independently.`;

    return {
      workerId: w.id,
      workerLabel: w.label,
      provider: w.provider,
      agentRole,
      taskSummary,
      itemStart: start,
      itemEnd: end,
      itemCount: count,
      vramGb: typeof w.vramGb === 'number' ? w.vramGb : 0,
      sharePct: Math.round((weights[idx] / weightSum) * 100),
    };
  });
}
