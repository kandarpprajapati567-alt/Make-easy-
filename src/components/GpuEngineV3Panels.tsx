import { useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  FlaskConical,
  History,
  Play,
  RefreshCw,
  SlidersHorizontal,
} from 'lucide-react';
import {
  computeConfigHash,
  validateMiniGptConfig,
  type ExperimentRun,
  type GenerationConfig,
  type LrSchedulerType,
  type MiniGptTrainConfig,
} from '../lib/experimentTracker';
import {
  listActiveEngines,
  listPlannedEngines,
} from '../lib/engineArchitecture';
import {
  computeMiniGptParams,
  formatParamCount,
  type GpuWorkerCheckpointInfo,
} from '../lib/gpuWorkerBridge';

interface AdvancedMiniGptPanelProps {
  config: MiniGptTrainConfig;
  onChange: (next: MiniGptTrainConfig) => void;
  disabled?: boolean;
}

export function AdvancedMiniGptPanel({
  config,
  onChange,
  disabled = false,
}: AdvancedMiniGptPanelProps) {
  const [open, setOpen] = useState(false);
  const validation = validateMiniGptConfig(config);
  const configHash = computeConfigHash(config);
  const exactParams = computeMiniGptParams({
    vocabSize: config.vocabSize,
    contextLen: config.contextLen,
    embedDim: config.embedDim,
    hiddenDim: config.hiddenDim,
    nLayers: config.nLayers,
  });

  const setField = <K extends keyof MiniGptTrainConfig>(k: K, v: MiniGptTrainConfig[K]) => {
    onChange({ ...config, [k]: v });
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="w-full flex items-center justify-between gap-2 px-4 py-2.5 text-left text-xs hover:bg-slate-50 transition-colors"
      >
        <span className="inline-flex items-center gap-2 font-bold text-slate-900">
          <SlidersHorizontal className="h-3.5 w-3.5 text-blue-600" aria-hidden="true" />
          Advanced MiniGPT v3 Config (Architecture, Epochs, Scheduler, Seed)
        </span>
        <span className="inline-flex items-center gap-2 shrink-0">
          <span className="hidden sm:inline font-mono text-[10px] text-slate-500">
            {configHash} · {formatParamCount(exactParams)}
          </span>
          {open ? <ChevronUp className="h-4 w-4 text-slate-500" /> : <ChevronDown className="h-4 w-4 text-slate-500" />}
        </span>
      </button>

      {open && (
        <div className="border-t border-slate-200 p-4 space-y-4 text-xs">
          {/* Architecture */}
          <div>
            <p className="font-semibold text-slate-700 mb-2">Transformer Architecture</p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              {(
                [
                  ['nLayers', 'Layers', 1, 48, 1],
                  ['nHeads', 'Attn Heads', 1, 64, 1],
                  ['nKvHeads', 'GQA KV Heads', 1, 64, 1],
                  ['embedDim', 'Embed Dim', 64, 4096, 64],
                  ['hiddenDim', 'FFN Hidden', 128, 16384, 128],
                  ['contextLen', 'Context Len', 32, 4096, 32],
                  ['vocabSize', 'BPE Vocab', 260, 16384, 128],
                  ['dropout', 'Dropout', 0, 0.5, 0.05],
                ] as const
              ).map(([field, label, min, max, step]) => (
                <div key={field}>
                  <label htmlFor={`mgpt-${field}`} className="block text-[11px] text-slate-600 mb-0.5">
                    {label}
                  </label>
                  <input
                    id={`mgpt-${field}`}
                    type="number"
                    disabled={disabled}
                    min={min}
                    max={max}
                    step={step}
                    value={config[field]}
                    onChange={(e) => setField(field, Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                  />
                </div>
              ))}
            </div>
          </div>

          {/* Training Schedule */}
          <div>
            <p className="font-semibold text-slate-700 mb-2">Epoch Training, Optimizer &amp; Reproducibility</p>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div>
                <label htmlFor="mgpt-sched" className="block text-[11px] text-slate-600 mb-0.5">
                  LR Scheduler
                </label>
                <select
                  id="mgpt-sched"
                  disabled={disabled}
                  value={config.scheduler}
                  onChange={(e) => setField('scheduler', e.target.value as LrSchedulerType)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="cosine">Cosine Decay</option>
                  <option value="linear">Linear Decay</option>
                  <option value="constant">Constant</option>
                </select>
              </div>
              <div>
                <label htmlFor="mgpt-lr" className="block text-[11px] text-slate-600 mb-0.5">
                  Learning Rate
                </label>
                <input
                  id="mgpt-lr"
                  type="number"
                  disabled={disabled}
                  step={0.0001}
                  min={0.00001}
                  max={0.05}
                  value={config.learningRate}
                  onChange={(e) => setField('learningRate', Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
              <div>
                <label htmlFor="mgpt-minlr" className="block text-[11px] text-slate-600 mb-0.5">
                  Min LR Ratio
                </label>
                <input
                  id="mgpt-minlr"
                  type="number"
                  disabled={disabled}
                  step={0.05}
                  min={0}
                  max={1}
                  value={config.minLrRatio}
                  onChange={(e) => setField('minLrRatio', Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
              <div>
                <label htmlFor="mgpt-warmup" className="block text-[11px] text-slate-600 mb-0.5">
                  Warmup Steps
                </label>
                <input
                  id="mgpt-warmup"
                  type="number"
                  disabled={disabled}
                  min={0}
                  max={5000}
                  value={config.warmupSteps}
                  onChange={(e) => setField('warmupSteps', Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
              <div>
                <label htmlFor="mgpt-accum" className="block text-[11px] text-slate-600 mb-0.5">
                  Grad Accum Steps
                </label>
                <input
                  id="mgpt-accum"
                  type="number"
                  disabled={disabled}
                  min={1}
                  max={64}
                  value={config.gradAccumSteps}
                  onChange={(e) => setField('gradAccumSteps', Math.max(1, Number(e.target.value) || 1))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
              <div>
                <label htmlFor="mgpt-clip" className="block text-[11px] text-slate-600 mb-0.5">
                  Grad Clip Norm
                </label>
                <input
                  id="mgpt-clip"
                  type="number"
                  disabled={disabled}
                  step={0.1}
                  min={0.1}
                  max={20}
                  value={config.maxGradNorm}
                  onChange={(e) => setField('maxGradNorm', Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
              <div>
                <label htmlFor="mgpt-maxsteps" className="block text-[11px] text-slate-600 mb-0.5">
                  Max Steps (blank=auto)
                </label>
                <input
                  id="mgpt-maxsteps"
                  type="number"
                  disabled={disabled}
                  min={1}
                  max={200000}
                  value={config.maxSteps ?? ''}
                  placeholder="Full epochs"
                  onChange={(e) =>
                    setField('maxSteps', e.target.value.trim() ? Number(e.target.value) : null)
                  }
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
              <div>
                <label htmlFor="mgpt-seed" className="block text-[11px] text-slate-600 mb-0.5">
                  Random Seed
                </label>
                <input
                  id="mgpt-seed"
                  type="number"
                  disabled={disabled}
                  min={0}
                  value={config.seed}
                  onChange={(e) => setField('seed', Math.max(0, Number(e.target.value) || 0))}
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums text-xs"
                />
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-x-4 gap-y-2 pt-2 border-t border-slate-100 text-[11px]">
            {(
              [
                ['useByteBpe', 'Byte-Fallback BPE v2 (Hindi+English, 0 <UNK>)'],
                ['useRope', 'RoPE'],
                ['useRmsNorm', 'RMSNorm'],
                ['useSwiGlu', 'SwiGLU'],
                ['tieEmbeddings', 'Tie Embeddings'],
                ['gradientCheckpointing', 'Grad Checkpointing'],
              ] as const
            ).map(([k, label]) => (
              <label key={k} className="inline-flex items-center gap-1.5 cursor-pointer text-slate-700">
                <input
                  type="checkbox"
                  disabled={disabled}
                  checked={config[k]}
                  onChange={(e) => setField(k, e.target.checked)}
                  className="accent-blue-600"
                />
                {label}
              </label>
            ))}
          </div>

          {!validation.valid && (
            <div className="rounded-lg bg-red-50 border border-red-200 px-3 py-2 text-[11px] text-red-800 space-y-0.5">
              {validation.errors.map((err, i) => (
                <p key={i}>• {err}</p>
              ))}
            </div>
          )}
          {validation.warnings.length > 0 && (
            <div className="rounded-lg bg-amber-50 border border-amber-200 px-3 py-2 text-[11px] text-amber-800 space-y-0.5">
              {validation.warnings.map((w, i) => (
                <p key={i}>• {w}</p>
              ))}
            </div>
          )}
          <p className="text-[10px] font-mono text-slate-500">
            Reproducible Config Hash: {configHash} · Val Split {(config.valRatio * 100).toFixed(0)}% · Test Split {(config.testRatio * 100).toFixed(0)}%
          </p>
        </div>
      )}
    </div>
  );
}

interface SamplingControlsPanelProps {
  sampling: GenerationConfig;
  onChange: (next: GenerationConfig) => void;
}

export function SamplingControlsPanel({ sampling, onChange }: SamplingControlsPanelProps) {
  const setNum = (key: keyof GenerationConfig, val: number) =>
    onChange({ ...sampling, [key]: val });

  return (
    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 rounded-lg border border-slate-200 bg-slate-50 p-3 text-[11px]">
      <div>
        <label htmlFor="gen-temp" className="block text-slate-600 font-medium mb-0.5">
          Temp ({sampling.temperature})
        </label>
        <input
          id="gen-temp"
          type="range"
          min={0.1}
          max={1.8}
          step={0.05}
          value={sampling.temperature}
          onChange={(e) => setNum('temperature', Number(e.target.value))}
          className="w-full accent-blue-600"
        />
      </div>
      <div>
        <label htmlFor="gen-topk" className="block text-slate-600 font-medium mb-0.5">
          Top-K ({sampling.topK})
        </label>
        <input
          id="gen-topk"
          type="range"
          min={0}
          max={120}
          step={5}
          value={sampling.topK}
          onChange={(e) => setNum('topK', Number(e.target.value))}
          className="w-full accent-blue-600"
        />
      </div>
      <div>
        <label htmlFor="gen-topp" className="block text-slate-600 font-medium mb-0.5">
          Top-P ({sampling.topP})
        </label>
        <input
          id="gen-topp"
          type="range"
          min={0.1}
          max={1.0}
          step={0.05}
          value={sampling.topP}
          onChange={(e) => setNum('topP', Number(e.target.value))}
          className="w-full accent-blue-600"
        />
      </div>
      <div>
        <label htmlFor="gen-rep" className="block text-slate-600 font-medium mb-0.5">
          Rep Penalty ({sampling.repetitionPenalty})
        </label>
        <input
          id="gen-rep"
          type="range"
          min={1.0}
          max={1.8}
          step={0.05}
          value={sampling.repetitionPenalty}
          onChange={(e) => setNum('repetitionPenalty', Number(e.target.value))}
          className="w-full accent-blue-600"
        />
      </div>
      <div>
        <label htmlFor="gen-max" className="block text-slate-600 font-medium mb-0.5">
          Max Tokens
        </label>
        <input
          id="gen-max"
          type="number"
          min={16}
          max={256}
          value={sampling.maxTokens}
          onChange={(e) => setNum('maxTokens', Math.max(16, Math.min(256, Number(e.target.value) || 120)))}
          className="w-full rounded border border-slate-300 bg-white px-2 py-1 font-mono tabular-nums text-xs"
        />
      </div>
    </div>
  );
}

interface CheckpointResumePanelProps {
  checkpoints: GpuWorkerCheckpointInfo[];
  loading: boolean;
  onRefresh: () => void;
  onResume: (filename: string) => void;
  onLoadForInference: (filename: string) => void;
  disabled?: boolean;
}

export function CheckpointResumePanel({
  checkpoints,
  loading,
  onRefresh,
  onResume,
  onLoadForInference,
  disabled = false,
}: CheckpointResumePanelProps) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
          <History className="h-3.5 w-3.5 text-slate-700" aria-hidden="true" />
          Worker Checkpoints &amp; Recovery ({checkpoints.length})
        </span>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-3 w-3 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>
      {checkpoints.length === 0 ? (
        <p className="text-[11px] text-slate-500">
          No saved checkpoints found on the connected worker yet. Complete or pause a run to inspect resumable <code>.pt</code> files.
        </p>
      ) : (
        <div className="space-y-1.5 max-h-48 overflow-y-auto">
          {checkpoints.map((ck) => (
            <div
              key={ck.filename}
              className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-[11px]"
            >
              <div className="min-w-0">
                <p className="font-mono font-semibold text-slate-900 truncate">{ck.filename}</p>
                <p className="text-slate-600 tabular-nums">
                  {ck.format} · {(ck.sizeBytes / (1024 * 1024)).toFixed(2)} MB
                  {typeof ck.epoch === 'number' ? ` · ep ${ck.epoch}` : ''}
                  {typeof ck.globalStep === 'number' ? ` · step ${ck.globalStep}` : ''}
                  {typeof ck.bestValLoss === 'number' ? ` · best val ${ck.bestValLoss.toFixed(3)}` : ''}
                  {ck.sha256 ? ` · ${ck.sha256.slice(0, 8)}` : ''}
                </p>
              </div>
              <div className="flex gap-1.5 shrink-0">
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onLoadForInference(ck.filename)}
                  className="rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-100"
                >
                  Load
                </button>
                {ck.canResumeFull && (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => onResume(ck.filename)}
                    className="inline-flex items-center gap-1 rounded bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700"
                  >
                    <Play className="h-3 w-3" />
                    Resume
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

interface ExperimentTrackerPanelProps {
  experiments: ExperimentRun[];
  onClear?: () => void;
}

export function ExperimentTrackerPanel({ experiments }: ExperimentTrackerPanelProps) {
  const active = listActiveEngines();
  const planned = listPlannedEngines();

  return (
    <div className="space-y-3 pt-2 border-t border-slate-200">
      {/* Experiment Ledger */}
      <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
        <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
            <FlaskConical className="h-3.5 w-3.5 text-blue-600" aria-hidden="true" />
            Experiment Runs &amp; Versioning ({experiments.length})
          </span>
          <span className="text-[10px] text-slate-500">Reproducible config hash &amp; real val metrics</span>
        </div>
        {experiments.length === 0 ? (
          <p className="p-4 text-[11px] text-slate-500">
            No GPU training experiments recorded yet. Launching a MiniGPT v3 or LoRA run records its seed, config hash, dataset hash, version, and validation metrics here.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px]">
              <thead className="bg-white text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-3 py-2 font-medium">Model</th>
                  <th className="px-3 py-2 font-medium">Status</th>
                  <th className="px-3 py-2 font-medium">Config</th>
                  <th className="px-3 py-2 font-medium text-right">Params</th>
                  <th className="px-3 py-2 font-medium text-right">Train / Val / Test</th>
                  <th className="px-3 py-2 font-medium text-right">PPL / Top-1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {experiments.slice(0, 12).map((exp) => (
                  <tr key={exp.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-semibold text-slate-900 whitespace-nowrap">
                      {exp.modelName} <span className="text-slate-500 font-mono">v{exp.modelVersion}</span>
                    </td>
                    <td className="px-3 py-2 whitespace-nowrap">
                      <span
                        className={`font-semibold ${
                          exp.status === 'completed'
                            ? 'text-emerald-700'
                            : exp.status === 'failed'
                              ? 'text-red-700'
                              : 'text-blue-700'
                        }`}
                      >
                        {exp.status}
                      </span>
                    </td>
                    <td className="px-3 py-2 font-mono text-slate-600 whitespace-nowrap">
                      {exp.configHash.slice(0, 10)} · s{exp.seed}
                    </td>
                    <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {exp.paramCount ? formatParamCount(exp.paramCount) : '—'}
                    </td>
                    <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {exp.finalTrainLoss?.toFixed(2) ?? '—'} / {exp.finalValLoss?.toFixed(2) ?? '—'} / {exp.testLoss?.toFixed(2) ?? '—'}
                    </td>
                    <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                      {exp.valPerplexity?.toFixed(1) ?? '—'} / {exp.valTop1Accuracy !== undefined ? `${exp.valTop1Accuracy.toFixed(1)}%` : '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Modular Engine Registry (Honest Status) */}
      <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-[11px] space-y-1.5">
        <p className="inline-flex items-center gap-1.5 font-bold text-slate-800">
          <Cpu className="h-3.5 w-3.5 text-slate-600" aria-hidden="true" />
          Modular Training Engine Plugins
        </p>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-slate-700">
          {active.map((eng) => (
            <span key={eng.id}>
              <strong className="text-emerald-700">Active:</strong> {eng.name} ({eng.version})
            </span>
          ))}
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-slate-500">
          {planned.map((eng) => (
            <span key={eng.id}>
              <strong>Planned (not implemented):</strong> {eng.modality}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
