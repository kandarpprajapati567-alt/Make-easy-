import { useEffect, useMemo, useState } from 'react';
import {
  Check,
  Copy,
  Cpu,
  ExternalLink,
  Layers,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import {
  buildAgentTaskSplitPlan,
  GPU_POOL_STORAGE_KEY,
  GPU_PROVIDERS,
  loadPoolWorkers,
  serializePoolWorkers,
  summarizePoolCompute,
  type GpuPoolWorker,
  type GpuProviderId,
} from '../lib/gpuClusterPlanner';
import { checkGpuWorkerHealth } from '../lib/gpuWorkerBridge';
import { extractWorkerUrlOnly } from '../lib/gpuPairing';

interface MultiGpuPoolPanelProps {
  onCopyQuickCell: () => Promise<void> | void;
  onSelectPrimaryWorker: (url: string, token: string) => void;
  primaryWorkerUrl: string;
  primaryWorkerToken: string;
}

export function MultiGpuPoolPanel({
  onCopyQuickCell,
  onSelectPrimaryWorker,
  primaryWorkerUrl,
  primaryWorkerToken,
}: MultiGpuPoolPanelProps) {
  const [workers, setWorkers] = useState<GpuPoolWorker[]>(() => {
    try {
      return loadPoolWorkers(localStorage.getItem(GPU_POOL_STORAGE_KEY));
    } catch {
      return [];
    }
  });
  // Bearer tokens live strictly in RAM — never stored in localStorage
  const [workerTokens, setWorkerTokens] = useState<Record<string, string>>({});

  const [label, setLabel] = useState('');
  const [provider, setProvider] = useState<GpuProviderId>('kaggle');
  const [urlInput, setUrlInput] = useState('');
  const [tokenInput, setTokenInput] = useState('');
  const [formMsg, setFormMsg] = useState<string | null>(null);
  const [checkingAll, setCheckingAll] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [plannedItems, setPlannedItems] = useState(120);

  useEffect(() => {
    try {
      localStorage.setItem(GPU_POOL_STORAGE_KEY, serializePoolWorkers(workers));
    } catch {
      // ignore storage quota errors
    }
  }, [workers]);

  const summary = useMemo(() => summarizePoolCompute(workers), [workers]);
  const splitPlan = useMemo(
    () => buildAgentTaskSplitPlan(plannedItems, workers),
    [plannedItems, workers]
  );

  const probeWorker = async (worker: GpuPoolWorker, tokenOverride?: string) => {
    const token = (tokenOverride ?? workerTokens[worker.id] ?? primaryWorkerToken).trim();
    setWorkers((prev) =>
      prev.map((w) => (w.id === worker.id ? { ...w, lastStatus: 'checking', error: null } : w))
    );
    try {
      const info = await checkGpuWorkerHealth(worker.url, token);
      setWorkers((prev) =>
        prev.map((w) =>
          w.id === worker.id
            ? {
                ...w,
                lastStatus: 'connected',
                device: info.device === 'cuda' ? 'cuda' : 'cpu',
                gpuName: info.gpuName || info.device,
                vramGb: typeof info.vramGb === 'number' ? info.vramGb : null,
                busy: Boolean(info.busy),
                lastCheckedAt: new Date().toISOString(),
                error: null,
              }
            : w
        )
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Health check failed';
      setWorkers((prev) =>
        prev.map((w) =>
          w.id === worker.id
            ? {
                ...w,
                lastStatus: 'offline',
                device: 'unknown',
                gpuName: null,
                vramGb: null,
                busy: false,
                lastCheckedAt: new Date().toISOString(),
                error: msg,
              }
            : w
        )
      );
    }
  };

  const handleAddWorker = async (e: React.FormEvent) => {
    e.preventDefault();
    setFormMsg(null);
    const cleanUrl = extractWorkerUrlOnly(urlInput) || urlInput.trim().replace(/\/+$/, '');
    if (!/^https?:\/\//i.test(cleanUrl)) {
      setFormMsg('Paste a valid https:// worker URL (or localhost HTTP URL).');
      return;
    }
    const id = `wrk_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    const providerObj = GPU_PROVIDERS.find((p) => p.id === provider);
    const nextWorker: GpuPoolWorker = {
      id,
      label: label.trim() || `${providerObj?.name || 'GPU'} Worker`,
      provider,
      url: cleanUrl,
      lastStatus: 'unchecked',
      device: 'unknown',
      gpuName: null,
      vramGb: null,
      busy: false,
      lastCheckedAt: null,
      error: null,
    };
    const tok = tokenInput.trim() || primaryWorkerToken.trim();
    setWorkers((prev) => [...prev, nextWorker]);
    if (tok) {
      setWorkerTokens((prev) => ({ ...prev, [id]: tok }));
    }
    setLabel('');
    setUrlInput('');
    setTokenInput('');
    await probeWorker(nextWorker, tok);
  };

  const handleCheckAll = async () => {
    if (workers.length === 0) return;
    setCheckingAll(true);
    try {
      await Promise.all(workers.map((w) => probeWorker(w)));
    } finally {
      setCheckingAll(false);
    }
  };

  const handleRemove = (id: string) => {
    setWorkers((prev) => prev.filter((w) => w.id !== id));
    setWorkerTokens((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  const handleCopyForProvider = async (id: string) => {
    await onCopyQuickCell();
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 2500);
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-5">
      <div className="space-y-1">
        <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
          <Layers className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
          Colab Alternatives &amp; Multi-GPU Worker Pool
        </h2>
        <p className="text-xs text-slate-600">
          Connect legitimate GPU workers from <strong>different providers</strong> (Kaggle + Lightning AI + Colab + RunPod + your own PC)
          so AI agents can split data shards &amp; evaluation work across verified GPUs.
        </p>
        <p className="text-[11px] text-amber-900 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
          <strong>Important:</strong> Use <strong>one account per platform</strong> (e.g., Kaggle 30 hrs/wk + Lightning AI + Colab).
          Rotating multiple email accounts on the same provider violates their terms and risks bans — combining separate providers safely gives you more VRAM and uptime.
        </p>
      </div>

      {/* Real Colab Alternatives Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {GPU_PROVIDERS.map((p) => (
          <div
            key={p.id}
            className="rounded-lg border border-slate-200 bg-slate-50/60 p-3.5 flex flex-col justify-between gap-2.5 text-xs"
          >
            <div className="space-y-1">
              <div className="flex items-start justify-between gap-2">
                <p className="font-bold text-slate-900">{p.name}</p>
                {p.recommended && (
                  <span className="rounded border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-800 whitespace-nowrap">
                    Top Pick
                  </span>
                )}
              </div>
              <p className="text-[11px] font-semibold text-blue-800">{p.tierLabel} · {p.gpuSpec}</p>
              <p className="text-[11px] text-slate-600 leading-relaxed">{p.bestFor}</p>
              <p className="text-[11px] text-slate-500">{p.setupHint}</p>
            </div>
            <div className="flex flex-wrap gap-2 pt-1">
              <button
                type="button"
                onClick={() => void handleCopyForProvider(p.id)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-800 hover:bg-slate-100 whitespace-nowrap"
              >
                {copiedId === p.id ? <Check className="h-3 w-3 text-emerald-600" /> : <Copy className="h-3 w-3" />}
                {copiedId === p.id ? 'Copied v7' : 'Copy Cell v7'}
              </button>
              {p.launchUrl && (
                <a
                  href={p.launchUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1 rounded-md bg-slate-900 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  Open <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Add Worker to Pool */}
      <form onSubmit={(e) => void handleAddWorker(e)} className="rounded-lg border border-slate-200 p-3.5 space-y-3 bg-slate-50/40">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-xs font-bold text-slate-900">Add a GPU Worker to Your Pool</p>
          <span className="text-[11px] text-slate-600 tabular-nums">
            Verified: <strong>{summary.onlineCudaWorkers} CUDA</strong> / {summary.totalWorkers} listed ·{' '}
            <strong>{summary.totalVerifiedVramGb.toFixed(1)} GB VRAM</strong>
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs">
          <input
            type="text"
            aria-label="Worker label"
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            placeholder="Label (e.g. Kaggle T4 #1)"
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
          />
          <select
            aria-label="GPU provider"
            value={provider}
            onChange={(e) => setProvider(e.target.value as GpuProviderId)}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
          >
            {GPU_PROVIDERS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
          <input
            type="url"
            aria-label="Pool worker URL"
            value={urlInput}
            onChange={(e) => setUrlInput(e.target.value)}
            placeholder="https://xxxx.trycloudflare.com"
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
          />
          <input
            type="password"
            aria-label="Pool worker bearer token (RAM only)"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            placeholder="Token (RAM only, optional)"
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            Add &amp; Verify Worker
          </button>
          {workers.length > 0 && (
            <button
              type="button"
              disabled={checkingAll}
              onClick={() => void handleCheckAll()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
            >
              {checkingAll ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
              Check All Workers
            </button>
          )}
          {formMsg && <span className="text-[11px] text-rose-700">{formMsg}</span>}
        </div>
      </form>

      {/* Registered Worker Pool List */}
      {workers.length > 0 && (
        <div className="divide-y divide-slate-200 rounded-lg border border-slate-200 overflow-hidden">
          {workers.map((w) => {
            const isPrimary = w.url.replace(/\/+$/, '') === primaryWorkerUrl.replace(/\/+$/, '');
            const statusStyle =
              w.lastStatus === 'connected' && w.device === 'cuda'
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : w.lastStatus === 'connected'
                  ? 'border-amber-200 bg-amber-50 text-amber-900'
                  : w.lastStatus === 'offline'
                    ? 'border-rose-200 bg-rose-50 text-rose-800'
                    : w.lastStatus === 'checking'
                      ? 'border-blue-200 bg-blue-50 text-blue-800'
                      : 'border-slate-200 bg-slate-100 text-slate-700';

            return (
              <div
                key={w.id}
                className="p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 text-xs bg-white"
              >
                <div className="min-w-0 space-y-0.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <Cpu className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                    <span className="font-bold text-slate-900 truncate">{w.label}</span>
                    <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${statusStyle}`}>
                      {w.lastStatus === 'connected'
                        ? w.device === 'cuda'
                          ? `CUDA · ${w.vramGb?.toFixed(1) ?? '?'} GB`
                          : 'Connected (CPU)'
                        : w.lastStatus === 'checking'
                          ? 'Checking...'
                          : w.lastStatus === 'offline'
                            ? 'Offline'
                            : 'Not Verified'}
                    </span>
                    {isPrimary && (
                      <span className="rounded border border-blue-200 bg-blue-50 px-1.5 py-0.5 text-[10px] font-semibold text-blue-800">
                        Primary
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] font-mono text-slate-500 truncate">{w.url}</p>
                  {w.error && <p className="text-[11px] text-rose-700">{w.error}</p>}
                </div>

                <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => void probeWorker(w)}
                    className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    Test
                  </button>
                  {w.lastStatus === 'connected' && !isPrimary && (
                    <button
                      type="button"
                      onClick={() => onSelectPrimaryWorker(w.url, workerTokens[w.id] || primaryWorkerToken)}
                      className="rounded bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700"
                    >
                      Use as Primary
                    </button>
                  )}
                  <button
                    type="button"
                    aria-label={`Remove ${w.label}`}
                    onClick={() => handleRemove(w.id)}
                    className="rounded border border-slate-200 p-1 text-slate-500 hover:text-rose-700 hover:border-rose-200"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Agent Work-Splitting Plan Preview */}
      <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 space-y-2.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="font-bold text-slate-900">AI Agent Multi-GPU Work Split Plan</p>
          <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
            Dataset rows:
            <input
              type="number"
              min={10}
              max={100000}
              value={plannedItems}
              onChange={(e) => setPlannedItems(Math.max(10, Number(e.target.value) || 100))}
              className="w-20 rounded border border-slate-300 bg-white px-2 py-0.5 text-xs font-mono text-slate-900"
            />
          </label>
        </div>

        {splitPlan.length === 0 ? (
          <p className="text-[11px] text-slate-600">
            Add and verify 1 or more workers above (e.g., Kaggle T4 + Lightning L4) to see how agents divide data shards, LoRA training, and evaluation automatically.
          </p>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {splitPlan.map((task) => (
              <div key={task.workerId} className="rounded-md border border-slate-200 bg-white p-2.5 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-bold text-slate-900 truncate">{task.agentRole}</span>
                  <span className="text-[11px] font-mono text-blue-700 shrink-0 tabular-nums">
                    {task.sharePct}% · {task.itemCount} rows
                  </span>
                </div>
                <p className="text-[11px] text-slate-600">
                  Worker: <strong>{task.workerLabel}</strong> ({task.vramGb > 0 ? `${task.vramGb.toFixed(1)} GB VRAM` : 'CPU'})
                </p>
                <p className="text-[11px] text-slate-500">{task.taskSummary}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
