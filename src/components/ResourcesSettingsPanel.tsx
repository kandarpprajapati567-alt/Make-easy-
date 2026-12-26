import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ClipboardPaste,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  KeyRound,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  generateColabNotebook,
  generateGpuWorkerScript,
  generateLauncherScript,
} from '../lib/gpuWorkerBridge';
import {
  buildQuickColabCell,
  extractWorkerUrlOnly,
  generatePairingToken,
} from '../lib/gpuPairing';
import { downloadTextFile } from '../lib/exporters';
import {
  deriveGpuWorkerBadge,
  parseColabConnectionSnippet,
  type GpuHealthState,
} from '../lib/workspaceStatus';
import { MultiGpuPoolPanel } from './MultiGpuPoolPanel';

interface ResourcesSettingsPanelProps {
  workerUrl: string;
  workerToken: string;
  gpuHealth: GpuHealthState;
  onChangeWorkerUrl: (url: string) => void;
  onChangeWorkerToken: (token: string) => void;
  onTestConnection: (override?: { url?: string; token?: string }) => Promise<GpuHealthState>;
  onResetConnection: () => void;
}

export function ResourcesSettingsPanel({
  workerUrl,
  workerToken,
  gpuHealth,
  onChangeWorkerUrl,
  onChangeWorkerToken,
  onTestConnection,
  onResetConnection,
}: ResourcesSettingsPanelProps) {
  const [urlInput, setUrlInput] = useState<string>(
    /^https?:\/\/(localhost|127\.0\.0\.1)/i.test(workerUrl) ? '' : workerUrl
  );
  const [copiedCell, setCopiedCell] = useState(false);
  const [copyNote, setCopyNote] = useState<string | null>(null);
  const [pasteFeedback, setPasteFeedback] = useState<string | null>(null);
  const [saveToDrive, setSaveToDrive] = useState(false);
  const [legacyPaste, setLegacyPaste] = useState('');
  const [legacyMessage, setLegacyMessage] = useState<string | null>(null);

  const badge = deriveGpuWorkerBadge(gpuHealth);
  const appOrigin = useMemo(
    () => (typeof window !== 'undefined' ? window.location.origin : ''),
    []
  );
  const isHttpsPage =
    typeof window !== 'undefined' && window.location.protocol === 'https:';
  const isLocalhostSaved = /^https?:\/\/(localhost|127\.0\.0\.1)/i.test(workerUrl.trim());
  const hasPairingToken = workerToken.trim().length >= 12;

  useEffect(() => {
    if (!/^https?:\/\/(localhost|127\.0\.0\.1)/i.test(workerUrl) && workerUrl.trim()) {
      setUrlInput(workerUrl.trim());
    }
  }, [workerUrl]);

  const ensurePairingToken = (): string => {
    if (workerToken.trim().length >= 12) return workerToken.trim();
    const fresh = generatePairingToken();
    onChangeWorkerToken(fresh);
    return fresh;
  };

  const badgeClass =
    badge.status === 'connected'
      ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
      : badge.status === 'offline'
        ? 'bg-rose-50 text-rose-800 border-rose-200'
        : badge.status === 'checking'
          ? 'bg-blue-50 text-blue-800 border-blue-200'
          : 'bg-slate-100 text-slate-700 border-slate-200';

  const handleCopyQuickCell = async () => {
    const token = ensurePairingToken();
    const cell = buildQuickColabCell({
      pairingToken: token,
      appOrigin,
      saveToDrive,
    });
    try {
      await navigator.clipboard.writeText(cell);
      setCopiedCell(true);
      setCopyNote('Quick Colab Cell copied! Now tap "Open Blank Colab", paste & run. No token copy needed later.');
      window.setTimeout(() => setCopiedCell(false), 3000);
    } catch {
      downloadTextFile('modelfoundry_quick_gpu.py', cell, 'text/x-python;charset=utf-8');
      setCopyNote('Clipboard blocked — downloaded modelfoundry_quick_gpu.py instead.');
    }
  };

  const handleDownloadPairedNotebook = () => {
    const token = ensurePairingToken();
    downloadTextFile(
      'ModelFoundry_Colab_GPU.ipynb',
      generateColabNotebook({ pairingToken: token, appOrigin, saveToDrive }),
      'application/x-ipynb+json;charset=utf-8'
    );
    setCopyNote('Pre-paired notebook downloaded — when it finishes, paste ONLY the Tunnel URL below!');
  };

  const handlePasteUrlFromClipboard = async () => {
    setPasteFeedback(null);
    try {
      const text = await navigator.clipboard.readText();
      if (!text.trim()) {
        setPasteFeedback('Clipboard is empty — copy the https://...trycloudflare.com link from Colab first.');
        return;
      }
      const parsed = parseColabConnectionSnippet(text);
      const url = extractWorkerUrlOnly(text) ?? parsed.url;
      if (url) {
        setUrlInput(url);
        onChangeWorkerUrl(url);
        if (parsed.token) onChangeWorkerToken(parsed.token);
        setPasteFeedback('URL pasted! Tap "Connect GPU" below.');
      } else {
        setPasteFeedback('No valid https:// link found in clipboard.');
      }
    } catch {
      setPasteFeedback('Tap inside the URL box and paste directly from your phone keyboard.');
    }
  };

  const handleUrlInputChange = (val: string) => {
    setUrlInput(val);
    setPasteFeedback(null);
    const parsed = parseColabConnectionSnippet(val);
    const clean = extractWorkerUrlOnly(val) ?? parsed.url;
    if (clean) {
      onChangeWorkerUrl(clean);
      if (val.includes('\n') || val.includes('#gpu_token=') || val.length > clean.length + 10) {
        setUrlInput(clean);
      }
    } else {
      onChangeWorkerUrl(val.trim());
    }
    if (parsed.token) {
      onChangeWorkerToken(parsed.token);
      setPasteFeedback('Link + Pairing Token detected! Tap "Connect GPU".');
    }
  };

  const handleConnectUrlOnly = async () => {
    const source = urlInput.trim() || workerUrl.trim();
    const parsed = parseColabConnectionSnippet(source);
    const urlToUse = extractWorkerUrlOnly(source) ?? parsed.url ?? source;
    const tokenToUse = parsed.token || workerToken;
    if (urlToUse) {
      setUrlInput(urlToUse);
      onChangeWorkerUrl(urlToUse);
    }
    if (parsed.token) {
      onChangeWorkerToken(parsed.token);
    }
    await onTestConnection({ url: urlToUse, token: tokenToUse });
  };

  const handleLegacyPaste = (value: string) => {
    setLegacyPaste(value);
    const parsed = parseColabConnectionSnippet(value);
    if (parsed.url) {
      setUrlInput(parsed.url);
      onChangeWorkerUrl(parsed.url);
    }
    if (parsed.token) onChangeWorkerToken(parsed.token);
    if (parsed.url && parsed.token) {
      setLegacyMessage('Detected URL and Access Token. Tap "Connect GPU" above.');
    } else if (parsed.url) {
      setLegacyMessage('Detected URL.');
    } else if (parsed.token) {
      setLegacyMessage('Detected Access Token.');
    } else {
      setLegacyMessage(null);
    }
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
      {/* Header + Honest Live Status */}
      <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-slate-900 flex items-center gap-2">
            <Zap className="h-5 w-5 text-blue-600 shrink-0" aria-hidden="true" />
            2-Tap Colab GPU Connect
          </h2>
          <p className="mt-1 text-xs text-slate-600">
            <strong>No Access Token copy.</strong> No Google Drive popup. No file upload required on phone.
            Status turns <strong>Connected</strong> only after a live <code>/health</code> check succeeds.
          </p>
        </div>
        <span
          className={`self-start inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-xs font-semibold whitespace-nowrap ${badgeClass}`}
        >
          {badge.status === 'connected' && <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
          {badge.status === 'checking' && <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" aria-hidden="true" />}
          {badge.status === 'offline' && <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
          {badge.status === 'not-checked' && <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />}
          {badge.label}
        </span>
      </div>

      {/* 2-Step Zero-Token-Copy Mobile Flow */}
      <ol className="space-y-3">
        {/* Step 1: Copy Quick Cell & Open Blank Colab */}
        <li className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
          <div className="flex items-start gap-2.5">
            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-slate-900 text-xs font-bold text-white shrink-0">
              1
            </span>
            <div className="min-w-0">
              <p className="text-sm font-bold text-slate-900">
                Copy Quick Cell &amp; Run in Colab
              </p>
              <p className="text-xs text-slate-600 mt-0.5">
                Tap <strong>Copy Quick Cell</strong> (Quick Cell v7 — already paired to your phone!), open Google Colab,
                turn on <strong>T4 GPU</strong>, paste &amp; tap <strong>Run</strong>.
                Includes <strong>real Qwen2.5-0.5B / 1.5B LoRA fine-tuning</strong> plus Image, Audio &amp; Video generation.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pl-0 sm:pl-8">
            <button
              type="button"
              onClick={() => void handleCopyQuickCell()}
              className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-bold text-white hover:bg-slate-800 whitespace-nowrap flex-1 sm:flex-none"
            >
              {copiedCell ? (
                <>
                  <Check className="h-4 w-4 text-emerald-400" aria-hidden="true" />
                  Copied!
                </>
              ) : (
                <>
                  <Copy className="h-4 w-4" aria-hidden="true" />
                  Copy Quick Cell
                </>
              )}
            </button>
            <a
              href="https://colab.research.google.com/"
              target="_blank"
              rel="noreferrer"
              className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-bold text-slate-800 hover:bg-slate-50 whitespace-nowrap flex-1 sm:flex-none"
            >
              <ExternalLink className="h-4 w-4" aria-hidden="true" />
              Open Google Colab
            </a>
          </div>

          {copyNote && (
            <p
              className={`pl-0 sm:pl-8 text-[11px] font-medium rounded-md px-3 py-1.5 border ${
                copyNote.toLowerCase().includes('blocked')
                  ? 'text-amber-900 bg-amber-50 border-amber-200'
                  : 'text-emerald-800 bg-emerald-50 border-emerald-200'
              }`}
            >
              {copyNote}
            </p>
          )}

          <details className="pl-0 sm:pl-8 text-[11px] text-slate-600">
            <summary className="cursor-pointer font-medium text-slate-700 hover:text-slate-900">
              Colab itself showing &ldquo;Failed to fetch&rdquo;?
            </summary>
            <ul className="mt-1.5 list-disc pl-4 space-y-0.5 text-slate-600">
              <li>
                That error comes from <strong>Google Colab&rsquo;s own page</strong> (not ModelFoundry).
                Open Colab in the full <strong>Chrome app</strong> (not an in-app tab) and tap{' '}
                <strong>New notebook</strong>.
              </li>
              <li>
                Turn off <strong>AdBlock / VPN / Private DNS</strong> for Colab, and wait until the
                green <strong>RAM / Disk</strong> bar connects before running the cell.
              </li>
              <li>
                If it disconnects on mobile data, refresh Colab or switch Wi-Fi ↔ 4G/5G and re-run.
              </li>
            </ul>
          </details>

          <div className="pl-0 sm:pl-8 flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-600">
            <label className="inline-flex items-center gap-1.5 cursor-pointer select-none">
              <input
                type="checkbox"
                checked={saveToDrive}
                onChange={(e) => setSaveToDrive(e.target.checked)}
                className="rounded border-slate-300 text-blue-600"
              />
              Also mount Google Drive (optional)
            </label>
            <button
              type="button"
              onClick={handleDownloadPairedNotebook}
              className="inline-flex items-center gap-1 font-semibold text-blue-700 hover:underline"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Full .ipynb (Training)
            </button>
          </div>
        </li>

        {/* Step 2: URL ONLY (Zero Token Copy!) */}
        <li className="rounded-xl border border-blue-200 bg-blue-50/50 p-4 space-y-3">
          <div className="flex items-start gap-2.5">
            <span className="flex h-6 w-6 items-center justify-center rounded-full bg-blue-600 text-xs font-bold text-white shrink-0">
              2
            </span>
            <div className="min-w-0">
              <p className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <Sparkles className="h-4 w-4 text-blue-600 shrink-0" aria-hidden="true" />
                Paste ONLY the URL (No Token!)
              </p>
              <p className="text-xs text-slate-600 mt-0.5">
                Tap the green <strong>TAP HERE TO CONNECT GPU</strong> button inside Colab —{' '}
                <strong>or</strong> paste the <code>trycloudflare.com</code> URL (or full link) below.
              </p>
            </div>
          </div>

          <div className="pl-0 sm:pl-8 space-y-2.5">
            <div className="flex gap-2">
              <input
                id="gpu-quick-url"
                aria-label="Colab Tunnel URL"
                type="url"
                value={urlInput}
                onChange={(e) => handleUrlInputChange(e.target.value)}
                placeholder="https://...trycloudflare.com"
                className="flex-1 min-w-0 min-h-[42px] rounded-lg border border-blue-300 bg-white px-3 py-2 text-xs font-mono text-slate-900 focus:border-blue-600 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void handlePasteUrlFromClipboard()}
                className="inline-flex min-h-[42px] items-center gap-1 rounded-lg border border-blue-300 bg-white px-3 py-2 text-xs font-semibold text-blue-800 hover:bg-blue-50 whitespace-nowrap shrink-0"
              >
                <ClipboardPaste className="h-3.5 w-3.5" aria-hidden="true" />
                Paste
              </button>
            </div>

            {pasteFeedback && (
              <p className="text-[11px] font-medium text-blue-800">{pasteFeedback}</p>
            )}

            <p className="text-[11px] text-slate-600">
              {hasPairingToken
                ? 'Pairing token active in RAM — just paste the URL and tap Connect GPU.'
                : 'Tap "Copy Quick Cell" in Step 1 first so you never have to copy a token.'}
            </p>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void handleConnectUrlOnly()}
                disabled={gpuHealth.status === 'checking' || !(urlInput.trim() || workerUrl.trim())}
                className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-5 py-2 text-xs font-bold text-white hover:bg-blue-700 disabled:opacity-50 flex-1 sm:flex-none"
              >
                {gpuHealth.status === 'checking' ? (
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                ) : (
                  <RefreshCw className="h-4 w-4" aria-hidden="true" />
                )}
                Connect GPU
              </button>
              <button
                type="button"
                onClick={() => {
                  setUrlInput('');
                  setPasteFeedback(null);
                  setCopyNote(null);
                  onResetConnection();
                }}
                className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Reset
              </button>
            </div>
          </div>
        </li>
      </ol>

      {/* Helpful Phone Warning if old localhost default is present */}
      {isLocalhostSaved && isHttpsPage && !urlInput.trim() && (
        <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
          <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" aria-hidden="true" />
          <p>
            <strong>Phone tip:</strong> <code>localhost:8787</code> only works on a PC running Python.
            Use the 2-tap <strong>Colab</strong> link above on mobile.
          </p>
        </div>
      )}

      {/* Honest Live Status Card */}
      <div
        className={`rounded-lg border p-3.5 text-xs space-y-2 ${
          badge.status === 'offline'
            ? 'border-rose-200 bg-rose-50/70'
            : badge.isConnected
              ? 'border-emerald-200 bg-emerald-50/60'
              : 'border-slate-200 bg-slate-50/80'
        }`}
      >
        <p className="font-semibold text-slate-900 flex items-start gap-1.5">
          <Cpu className="h-3.5 w-3.5 text-slate-600 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{badge.detail}</span>
        </p>
        {badge.status === 'offline' && (
          <ul className="list-disc pl-5 text-[11px] text-rose-900 space-y-0.5">
            <li>
              <strong>Best fix on phone:</strong> Inside Colab output, tap the big green{' '}
              <strong>TAP HERE TO CONNECT GPU</strong> button (even if this page refreshed!).
            </li>
            <li>
              <strong>Using an older Colab cell?</strong> Re-tap <strong>Copy Quick Cell</strong> above
              and re-run — the new cell starts in ~10s and works on <code>modelfoundry-1.ai.studio</code>.
            </li>
            <li>
              Keep the Colab tab running and wait until it prints <strong>GPU READY!</strong>.
            </li>
          </ul>
        )}
        {badge.isConnected && gpuHealth.info && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1 text-[11px] text-slate-700 tabular-nums">
            <div>
              <span className="text-slate-500 block">Device</span>
              <strong>{gpuHealth.info.gpuName || gpuHealth.info.device}</strong>
            </div>
            <div>
              <span className="text-slate-500 block">VRAM</span>
              <strong>
                {typeof gpuHealth.info.vramGb === 'number'
                  ? `${gpuHealth.info.vramGb.toFixed(1)} GB`
                  : 'Unknown'}
              </strong>
            </div>
            <div>
              <span className="text-slate-500 block">PyTorch / CUDA</span>
              <strong>
                {gpuHealth.info.torchVersion || '—'} / {gpuHealth.info.cudaVersion || 'CPU'}
              </strong>
            </div>
            <div>
              <span className="text-slate-500 block">Worker State</span>
              <strong>{gpuHealth.info.busy ? 'Busy' : 'Ready'}</strong>
            </div>
          </div>
        )}
        {gpuHealth.lastCheckedAt && (
          <p className="text-[11px] text-slate-500">
            Last checked: {new Date(gpuHealth.lastCheckedAt).toLocaleString()}
            {gpuHealth.lastSuccessfulHealthCheckAt
              ? ` · Verified: ${new Date(gpuHealth.lastSuccessfulHealthCheckAt).toLocaleString()}`
              : ''}
          </p>
        )}
      </div>

      {/* Advanced / Manual Token & PC Setup (Cleanly tucked away) */}
      <details className="rounded-lg border border-slate-200 bg-white">
        <summary className="cursor-pointer px-4 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 rounded-lg">
          Advanced: Manual Token / Paste Full Block / Local PC
        </summary>
        <div className="px-4 pb-4 pt-3 space-y-4 border-t border-slate-100">
          <div className="space-y-1.5">
            <label htmlFor="legacy-colab-paste" className="block text-xs font-semibold text-slate-800">
              Smart Paste (already have a running Colab block?)
            </label>
            <textarea
              id="legacy-colab-paste"
              rows={2}
              value={legacyPaste}
              onChange={(e) => handleLegacyPaste(e.target.value)}
              placeholder="Tunnel URL: https://... Access Token: mf_..."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono text-slate-900 focus:border-blue-600 focus:outline-none"
            />
            {legacyMessage && <p className="text-[11px] text-blue-700">{legacyMessage}</p>}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <label htmlFor="gpu-worker-url" className="block text-xs font-semibold text-slate-800">
                Worker Base URL
              </label>
              <input
                id="gpu-worker-url"
                type="url"
                value={workerUrl}
                onChange={(e) => {
                  setUrlInput(e.target.value);
                  onChangeWorkerUrl(e.target.value);
                }}
                placeholder="https://xxxx.trycloudflare.com"
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
              />
            </div>

            <div className="space-y-1.5">
              <label htmlFor="gpu-worker-token" className="block text-xs font-semibold text-slate-800">
                Bearer Access Token (RAM only)
              </label>
              <div className="relative">
                <KeyRound
                  className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-2.5 pointer-events-none"
                  aria-hidden="true"
                />
                <input
                  id="gpu-worker-token"
                  type="password"
                  value={workerToken}
                  onChange={(e) => onChangeWorkerToken(e.target.value)}
                  placeholder="Auto-generated pairing token"
                  className="w-full rounded-lg border border-slate-300 bg-white pl-8 pr-3.5 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>
              <p className="text-[11px] text-slate-500">Never saved on disk or in backups.</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <span className="text-[11px] text-slate-500">Running on your own PC?</span>
            <button
              type="button"
              onClick={() => downloadTextFile('modelfoundry_worker.py', generateGpuWorkerScript(), 'text/x-python;charset=utf-8')}
              className="rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
            >
              Download worker.py
            </button>
            <button
              type="button"
              onClick={() => downloadTextFile('start_worker.bat', generateLauncherScript('bat'))}
              className="rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
            >
              Windows .bat
            </button>
            <button
              type="button"
              onClick={() => downloadTextFile('start_worker.sh', generateLauncherScript('sh'))}
              className="rounded border border-slate-300 bg-slate-50 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
            >
              Mac/Linux .sh
            </button>
          </div>
        </div>
      </details>

      {/* Multi-Provider Colab Alternatives & Agent Work-Splitting Pool */}
      <MultiGpuPoolPanel
        onCopyQuickCell={handleCopyQuickCell}
        primaryWorkerUrl={workerUrl}
        primaryWorkerToken={workerToken}
        onSelectPrimaryWorker={(url, tok) => {
          setUrlInput(url);
          onChangeWorkerUrl(url);
          if (tok) onChangeWorkerToken(tok);
          void onTestConnection({ url, token: tok });
        }}
      />
    </section>
  );
}
