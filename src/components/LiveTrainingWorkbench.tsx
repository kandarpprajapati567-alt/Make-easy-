import { PauseCircle, Play, Square, Terminal } from 'lucide-react';
import type { LossPoint } from '../types';
import { LossChart } from './LossChart';
import { formatElapsed, type TrainingQualityVerdict } from '../lib/autoStudioHelpers';

export interface LiveTrainingTelemetry {
  active: boolean;
  source: 'browser' | 'colab-gpu';
  status: 'idle' | 'running' | 'paused' | 'completed' | 'failed' | 'cancelled';
  step: number;
  totalSteps: number;
  epoch: number;
  totalEpochs: number;
  trainLoss: number | null;
  valLoss: number | null;
  startLoss: number | null;
  top1Accuracy: number | null;
  stepsPerSec: number | null;
  etaSec: number | null;
  currentBatchText: string | null;
  sampleBefore: string | null;
  sampleMid: string | null;
  sampleAfter: string | null;
  checkpointHash: string | null;
  lossPoints: LossPoint[];
  logs: string[];
  error: string | null;
  verdict: TrainingQualityVerdict | null;
}

export const EMPTY_LIVE_TELEMETRY: LiveTrainingTelemetry = {
  active: false,
  source: 'browser',
  status: 'idle',
  step: 0,
  totalSteps: 0,
  epoch: 0,
  totalEpochs: 0,
  trainLoss: null,
  valLoss: null,
  startLoss: null,
  top1Accuracy: null,
  stepsPerSec: null,
  etaSec: null,
  currentBatchText: null,
  sampleBefore: null,
  sampleMid: null,
  sampleAfter: null,
  checkpointHash: null,
  lossPoints: [],
  logs: [],
  error: null,
  verdict: null,
};

interface LiveTrainingWorkbenchProps {
  telemetry: LiveTrainingTelemetry;
  isCollecting?: boolean;
  onPause?: () => void;
  onResume?: () => void;
  onStop?: () => void;
}

export function LiveTrainingWorkbench({
  telemetry,
  isCollecting = false,
  onPause,
  onResume,
  onStop,
}: LiveTrainingWorkbenchProps) {
  if (telemetry.status === 'idle' && telemetry.lossPoints.length === 0 && telemetry.logs.length === 0) {
    return null;
  }

  const pct =
    telemetry.totalSteps > 0
      ? Math.min(100, Math.round((telemetry.step / telemetry.totalSteps) * 100))
      : telemetry.status === 'completed'
        ? 100
        : 0;

  const lossDeltaPct =
    telemetry.startLoss !== null && telemetry.trainLoss !== null && telemetry.startLoss > 0
      ? Math.round(((telemetry.startLoss - telemetry.trainLoss) / telemetry.startLoss) * 100)
      : null;

  const statusText = isCollecting
    ? 'Collecting real open data before training'
    : telemetry.status === 'running'
      ? telemetry.source === 'colab-gpu'
        ? 'Training live on Colab GPU'
        : 'Training live in browser'
      : telemetry.status === 'paused'
        ? 'Paused'
        : telemetry.status === 'completed'
          ? 'Finished'
          : telemetry.status === 'cancelled'
            ? 'Stopped'
            : 'Failed';

  return (
    <section className="rounded-xl border border-slate-200 bg-white overflow-hidden">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3 sm:px-5">
        <div className="min-w-0">
          <p className="text-sm font-bold text-slate-900">
            Live Training Monitor
          </p>
          <p className="text-xs text-slate-500">
            {isCollecting
              ? statusText
              : `${statusText} · ${telemetry.source === 'colab-gpu' ? 'PyTorch GPU' : 'Local Browser MLP'}${telemetry.checkpointHash ? ` · Checkpoint ${telemetry.checkpointHash.slice(0, 10)}` : ''}`}
          </p>
        </div>

        {!isCollecting && (
          <div className="flex items-center gap-2 shrink-0">
            {telemetry.status === 'running' && onPause && (
              <button
                type="button"
                onClick={onPause}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
              >
                <PauseCircle className="h-3.5 w-3.5" aria-hidden="true" />
                Pause
              </button>
            )}
            {telemetry.status === 'paused' && onResume && (
              <button
                type="button"
                onClick={onResume}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                Resume
              </button>
            )}
            {(telemetry.status === 'running' || telemetry.status === 'paused') && onStop && (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-800 hover:bg-rose-100 whitespace-nowrap"
              >
                <Square className="h-3 w-3" aria-hidden="true" />
                Stop
              </button>
            )}
          </div>
        )}
      </div>

      {/* Progress Hairline Bar */}
      <div className="h-1.5 w-full bg-slate-100">
        <div
          className={`h-full transition-all duration-200 ${
            telemetry.status === 'failed'
              ? 'bg-rose-600'
              : telemetry.status === 'completed'
                ? 'bg-emerald-600'
                : 'bg-blue-600'
          }`}
          style={{ width: `${pct}%` }}
        />
      </div>

      <div className="p-4 sm:p-5 space-y-5">
        {/* Flat Numeric Strip (Single-Elevation, Tabular Numerals) */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-b border-slate-100 pb-4 tabular-nums">
          <div>
            <span className="text-[11px] text-slate-500 block">Progress</span>
            <span className="text-base font-bold font-mono text-slate-900">
              {telemetry.step} / {telemetry.totalSteps || '—'}
            </span>
            <span className="text-[11px] text-slate-500 block">
              {pct}% · Epoch {telemetry.epoch}/{telemetry.totalEpochs || 1}
            </span>
          </div>
          <div>
            <span className="text-[11px] text-slate-500 block">Train Loss</span>
            <span className="text-base font-bold font-mono text-slate-900">
              {telemetry.trainLoss !== null ? telemetry.trainLoss.toFixed(3) : '—'}
            </span>
            <span className="text-[11px] text-slate-500 block">
              {lossDeltaPct !== null
                ? lossDeltaPct >= 0
                  ? `Down ${lossDeltaPct}% from start`
                  : `Up ${Math.abs(lossDeltaPct)}%`
                : 'Measuring...'}
            </span>
          </div>
          <div>
            <span className="text-[11px] text-slate-500 block">Validation</span>
            <span className="text-base font-bold font-mono text-slate-900">
              {telemetry.valLoss !== null ? telemetry.valLoss.toFixed(3) : '—'}
            </span>
            <span className="text-[11px] text-slate-500 block">
              {telemetry.top1Accuracy !== null
                ? `Top-1 Acc ${telemetry.top1Accuracy.toFixed(1)}%`
                : 'Held-out check'}
            </span>
          </div>
          <div>
            <span className="text-[11px] text-slate-500 block">Speed / ETA</span>
            <span className="text-base font-bold font-mono text-slate-900">
              {telemetry.etaSec !== null ? formatElapsed(telemetry.etaSec) : '—'}
            </span>
            <span className="text-[11px] text-slate-500 block">
              {telemetry.stepsPerSec !== null ? `${telemetry.stepsPerSec.toFixed(1)} steps/s` : 'Running'}
            </span>
          </div>
        </div>

        {/* Real Live Loss Curve */}
        {isCollecting ? (
          <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50/70 px-4 py-8 text-center text-xs text-slate-600">
            Fetching, cleaning, and deduplicating real training data — loss curve starts automatically right after.
          </div>
        ) : (
          <LossChart points={telemetry.lossPoints} height={175} />
        )}

        {/* Actual Data Being Learned Right Now */}
        {telemetry.currentBatchText && telemetry.status === 'running' && (
          <div className="border-t border-slate-100 pt-3">
            <span className="text-[11px] font-semibold text-slate-500 block mb-1">
              Currently learning from
            </span>
            <p className="text-xs font-mono text-slate-800 bg-slate-50 rounded-md px-3 py-2 break-words">
              {telemetry.currentBatchText}
            </p>
          </div>
        )}

        {/* Before vs. Mid vs. After Real Output Evolution */}
        {(telemetry.sampleBefore || telemetry.sampleAfter) && (
          <div className="border-t border-slate-100 pt-4 space-y-2.5">
            <p className="text-xs font-bold text-slate-900">
              Actual Model Output Evolution (Before vs. After Training)
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg bg-slate-50 p-3 space-y-1">
                <span className="text-[11px] font-semibold text-slate-500 block">
                  Step 0 · Untrained
                </span>
                <p className="text-slate-600 leading-relaxed break-words">
                  {telemetry.sampleBefore ? `“${telemetry.sampleBefore}”` : '—'}
                </p>
              </div>
              <div className="rounded-lg bg-slate-50 p-3 space-y-1">
                <span className="text-[11px] font-semibold text-slate-600 block">
                  Mid-Training
                </span>
                <p className="text-slate-700 leading-relaxed break-words">
                  {telemetry.sampleMid ? `“${telemetry.sampleMid}”` : 'Pending...'}
                </p>
              </div>
              <div className="rounded-lg bg-emerald-50/70 p-3 space-y-1">
                <span className="text-[11px] font-semibold text-emerald-800 block">
                  After Training
                </span>
                <p className="text-emerald-950 font-medium leading-relaxed break-words">
                  {telemetry.sampleAfter ? `“${telemetry.sampleAfter}”` : 'Training in progress...'}
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Honest Plain-Language Quality Verdict */}
        {telemetry.verdict && (
          <div
            className={`rounded-lg border px-3.5 py-3 text-xs space-y-1 ${
              telemetry.verdict.level === 'strong'
                ? 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
                : telemetry.verdict.level === 'needs-data'
                  ? 'border-amber-200 bg-amber-50/70 text-amber-950'
                  : 'border-slate-200 bg-slate-50 text-slate-800'
            }`}
          >
            <p className="font-bold">{telemetry.verdict.headline}</p>
            <p>{telemetry.verdict.explanation}</p>
            <p className="text-[11px] opacity-80">Next: {telemetry.verdict.nextAction}</p>
          </div>
        )}

        {/* Error Box */}
        {telemetry.error && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-900">
            <strong>Stopped:</strong> {telemetry.error}
          </div>
        )}

        {/* Live Actual Step Log */}
        {telemetry.logs.length > 0 && (
          <div className="border-t border-slate-100 pt-3 space-y-1.5">
            <p className="text-[11px] font-semibold text-slate-500 flex items-center gap-1.5">
              <Terminal className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              Live Execution Log ({telemetry.logs.length})
            </p>
            <div className="max-h-40 overflow-y-auto rounded-lg bg-slate-900 p-3 font-mono text-[11px] leading-relaxed text-slate-100 space-y-0.5">
              {telemetry.logs.map((line, i) => (
                <div key={i} className="break-words">
                  {line}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
