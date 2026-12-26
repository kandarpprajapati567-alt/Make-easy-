import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Cpu,
  Download,
  Layers,
  Loader2,
  PauseCircle,
  Play,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { SavedModel } from '../types';
import type { SavedActionModel } from '../lib/actionEngine';
import type { PreservedModelSnapshot } from '../lib/continuousImprovementEngine';
import type { ModelBackupRecord } from '../lib/mirrorBackup';
import type { PhasedTrainingPlan } from '../lib/phasedTrainingEngine';
import type { PersistedMultimodalArtifacts } from '../lib/storageDb';
import type { UnifiedCreationRun } from '../lib/unifiedCreationEngine';
import {
  deriveActionModelStatus,
  deriveModelExecutionStatus,
  deriveUnifiedRunBadgeStatus,
  EXECUTION_STATUS_META,
  type ExecutionStatus,
} from '../lib/workspaceStatus';
import { formatParamCount } from '../lib/gpuWorkerBridge';
import { downloadTextFile, exportJsonWeights, slugify } from '../lib/exporters';
import { exportActionModelJson } from '../lib/actionExporters';

interface MyModelsStatusPanelProps {
  textModels: SavedModel[];
  actionModels: SavedActionModel[];
  multimodalArtifacts: PersistedMultimodalArtifacts;
  phasedPlans: PhasedTrainingPlan[];
  unifiedRuns: UnifiedCreationRun[];
  modelSnapshots: PreservedModelSnapshot[];
  modelBackups: ModelBackupRecord[];
  onOpenRunModel: (id: string, kind: 'text' | 'action') => void;
  onOpenPhasedEngine: () => void;
  onOpenImprovement: () => void;
  onOpenCreateNew: () => void;
}

function StatusBadge({ status, label }: { status: ExecutionStatus; label: string }) {
  const meta = EXECUTION_STATUS_META[status];
  return (
    <span
      className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-semibold whitespace-nowrap ${meta.badgeClass}`}
    >
      {status === 'completed' && <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />}
      {status === 'running' && <Loader2 className="h-3 w-3 animate-spin shrink-0" aria-hidden="true" />}
      {status === 'paused' && <PauseCircle className="h-3 w-3 shrink-0" aria-hidden="true" />}
      {status === 'failed' && <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />}
      {status === 'pending' && <Clock className="h-3 w-3 shrink-0" aria-hidden="true" />}
      {label}
    </span>
  );
}

export function MyModelsStatusPanel({
  textModels,
  actionModels,
  multimodalArtifacts,
  phasedPlans,
  unifiedRuns,
  modelSnapshots,
  modelBackups,
  onOpenRunModel,
  onOpenPhasedEngine,
  onOpenImprovement,
  onOpenCreateNew,
}: MyModelsStatusPanelProps) {
  const mmItems = [
    ...multimodalArtifacts.image.map((i) => ({ ...i, modality: 'image' as const })),
    ...multimodalArtifacts.audio.map((i) => ({ ...i, modality: 'audio' as const })),
    ...multimodalArtifacts.video.map((i) => ({ ...i, modality: 'video' as const })),
    ...multimodalArtifacts.multimodal.map((i) => ({ ...i, modality: 'multimodal' as const })),
  ];

  const unlinkedPlans = phasedPlans.filter(
    (p) => !textModels.some((m) => p.name.toLowerCase().includes(m.name.toLowerCase()))
  );

  const totalCount = textModels.length + actionModels.length + mmItems.length;

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 sm:p-5">
        <div>
          <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">
            My Models Library
          </h1>
          <p className="mt-1 text-xs text-slate-600">
            Test capabilities, preview real outputs, improve with new data, or export your saved
            models. Models are marked <strong>Completed</strong> only after real training and
            evaluation.
          </p>
        </div>
        <button
          type="button"
          onClick={onOpenCreateNew}
          className="self-start sm:self-auto inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap shrink-0"
        >
          <Play className="h-3.5 w-3.5" aria-hidden="true" />
          Create New AI
        </button>
      </div>

      {/* Text Models */}
      {textModels.length > 0 && (
        <section className="space-y-2.5">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
            Language Models ({textModels.length})
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {textModels.map((model) => {
              const info = deriveModelExecutionStatus({
                model,
                phasedPlans,
                unifiedRuns,
                modelSnapshots,
                modelBackups,
              });
              const meta = EXECUTION_STATUS_META[info.status];
              const sample = model.sampleOutputs?.[0]?.trim();
              return (
                <article
                  key={model.id}
                  className="rounded-xl border border-slate-200 bg-white p-4 space-y-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="text-sm font-bold text-slate-900 truncate">
                        {model.name}{' '}
                        <span className="text-xs font-mono font-normal text-slate-500">
                          v{model.version ?? 1}
                        </span>
                      </h3>
                      <p className="text-[11px] text-slate-500 truncate">
                        {model.topic} · {formatParamCount(model.parameterCount)} params ·{' '}
                        {model.datasetFactCount} facts
                      </p>
                    </div>
                    <StatusBadge status={info.status} label={info.label} />
                  </div>

                  {/* Honest Progress Bar */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-slate-600 tabular-nums">
                      <span>{info.detail}</span>
                      <span className="font-mono font-semibold">{info.progressPct}%</span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full transition-all ${meta.barClass}`}
                        style={{ width: `${info.progressPct}%` }}
                      />
                    </div>
                  </div>

                  {/* Real Capabilities & Output Preview */}
                  <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-[11px] space-y-1">
                    <p className="font-semibold text-slate-700 flex items-center gap-1">
                      <Sparkles className="h-3 w-3 text-blue-600 shrink-0" aria-hidden="true" />
                      Capabilities &amp; Sample Output
                    </p>
                    <p className="text-slate-600 line-clamp-2 italic">
                      {sample
                        ? `“${sample}”`
                        : 'No sample output recorded yet — open Test & Output to try a prompt.'}
                    </p>
                    <p className="text-slate-500 tabular-nums">
                      Text generation ({model.architecture.toUpperCase()})
                      {typeof model.top1Accuracy === 'number'
                        ? ` · Top-1 Acc: ${model.top1Accuracy.toFixed(1)}%`
                        : ''}
                    </p>
                  </div>

                  {/* Checkpoint & Direct Actions */}
                  <div className="space-y-2 pt-1 border-t border-slate-100">
                    <span
                      className={`inline-flex items-center gap-1 text-[11px] font-medium ${
                        info.checkpointVerified ? 'text-emerald-700' : 'text-slate-500'
                      }`}
                    >
                      {info.checkpointVerified ? (
                        <ShieldCheck className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      ) : (
                        <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                      )}
                      {info.checkpointLabel}
                    </span>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onOpenRunModel(model.id, 'text')}
                        className="rounded-md bg-slate-900 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800"
                      >
                        Test &amp; Output
                      </button>
                      <button
                        type="button"
                        onClick={onOpenImprovement}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <RefreshCw className="h-3 w-3" aria-hidden="true" />
                        Improve
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          downloadTextFile(
                            `${slugify(model.name)}-v${model.version ?? 1}.json`,
                            exportJsonWeights(model),
                            'application/json;charset=utf-8'
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <Download className="h-3 w-3" aria-hidden="true" />
                        Export
                      </button>
                      {info.linkedPlanId && (
                        <button
                          type="button"
                          onClick={onOpenPhasedEngine}
                          className="rounded-md border border-blue-200 bg-blue-50 px-2.5 py-1.5 text-[11px] font-semibold text-blue-700 hover:bg-blue-100"
                        >
                          Phases
                        </button>
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* Action Models */}
      {actionModels.length > 0 && (
        <section className="space-y-2.5">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
            Action AI Models ({actionModels.length})
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {actionModels.map((model) => {
              const info = deriveActionModelStatus(model);
              const meta = EXECUTION_STATUS_META[info.status];
              return (
                <article
                  key={model.id}
                  className="rounded-xl border border-slate-200 bg-white p-4 space-y-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="text-sm font-bold text-slate-900 truncate">
                        {model.name}{' '}
                        <span className="text-xs font-mono font-normal text-slate-500">
                          v{model.version ?? 1}
                        </span>
                      </h3>
                      <p className="text-[11px] text-slate-500 truncate">
                        {model.actions.length} tools · {model.parameterCount.toLocaleString()} weights
                      </p>
                    </div>
                    <StatusBadge status={info.status} label={info.label} />
                  </div>
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px] text-slate-600 tabular-nums">
                      <span>{info.detail}</span>
                      <span className="font-mono font-semibold">{info.progressPct}%</span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                      <div
                        className={`h-full ${meta.barClass}`}
                        style={{ width: `${info.progressPct}%` }}
                      />
                    </div>
                  </div>
                  {/* Capabilities Preview */}
                  <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-[11px] space-y-1.5">
                    <p className="font-semibold text-slate-700">Trained Capabilities</p>
                    <p className="text-slate-600 leading-relaxed">
                      {model.actions.slice(0, 6).map((a) => a.label).join(' · ')}
                      {model.actions.length > 6 ? ` · +${model.actions.length - 6} more` : ''}
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-slate-100">
                    <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                      <ShieldAlert className="h-3.5 w-3.5 text-slate-400 shrink-0" aria-hidden="true" />
                      {info.checkpointLabel}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => onOpenRunModel(model.id, 'action')}
                        className="rounded-md bg-slate-900 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800"
                      >
                        Test &amp; Run
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          downloadTextFile(
                            `${slugify(model.name)}-action-v${model.version ?? 1}.json`,
                            exportActionModelJson(model),
                            'application/json;charset=utf-8'
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <Download className="h-3 w-3" aria-hidden="true" />
                        Export
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* Saved Resumable Phased Plans (including Image/Audio/Video/Multimodal waiting on GPU) */}
      {(unlinkedPlans.length > 0 || mmItems.length > 0) && (
        <section className="space-y-2.5">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500">
            Multimodal Artifacts &amp; Saved GPU Plans
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {unlinkedPlans.map((plan) => {
              const total = plan.phases.length || 1;
              const done = plan.phases.filter((p) => p.status === 'completed').length;
              const pct = Math.round((done / total) * 100);
              const linkedRun = unifiedRuns.find((r) => r.phasedPlanId === plan.id);
              const status: ExecutionStatus =
                plan.status === 'completed'
                  ? 'completed'
                  : plan.status === 'failed'
                    ? 'failed'
                    : plan.status === 'running'
                      ? 'running'
                      : plan.status === 'paused' || plan.status === 'interrupted'
                        ? 'paused'
                        : linkedRun
                          ? deriveUnifiedRunBadgeStatus(linkedRun.status)
                          : 'pending';
              const meta = EXECUTION_STATUS_META[status];
              return (
                <article
                  key={plan.id}
                  className="rounded-xl border border-slate-200 bg-white p-4 space-y-2.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="text-sm font-bold text-slate-900 truncate flex items-center gap-1.5">
                        <Layers className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                        {plan.name}
                      </h3>
                      <p className="text-[11px] text-slate-500 capitalize">
                        {plan.config.modality} · {done}/{total} phases completed ·{' '}
                        {plan.datasetRef.itemCount ?? 0} dataset item(s)
                      </p>
                    </div>
                    <StatusBadge status={status} label={meta.label} />
                  </div>
                  <div className="h-1.5 w-full rounded-full bg-slate-100 overflow-hidden">
                    <div className={`h-full ${meta.barClass}`} style={{ width: `${pct}%` }} />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <span className="text-slate-500">
                      {done > 0
                        ? `${done} phase checkpoint(s) saved`
                        : 'Dataset & plan saved — connect Colab GPU to train weights'}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={onOpenPhasedEngine}
                        className="rounded-md bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700"
                      >
                        Resume on GPU
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          downloadTextFile(
                            `${slugify(plan.name)}.json`,
                            JSON.stringify(plan, null, 2),
                            'application/json;charset=utf-8'
                          )
                        }
                        className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                      >
                        <Download className="h-3 w-3" aria-hidden="true" />
                        Export
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}

            {mmItems.map((item) => (
              <article
                key={item.id}
                className="rounded-xl border border-slate-200 bg-white p-4 space-y-2"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <h3 className="text-sm font-bold text-slate-900 truncate flex items-center gap-1.5">
                      <Cpu className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                      {item.name}
                    </h3>
                    <p className="text-[11px] text-slate-500 capitalize">
                      {item.modality} artifact · {item.summary}
                    </p>
                  </div>
                  <StatusBadge
                    status={item.summary ? 'completed' : 'pending'}
                    label={item.summary ? 'Completed' : 'Pending'}
                  />
                </div>
                <div className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="text-slate-500 flex items-center gap-1">
                    <ShieldAlert className="h-3.5 w-3.5 text-slate-400 shrink-0" aria-hidden="true" />
                    Saved locally ({new Date(item.createdAt).toLocaleDateString()})
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      downloadTextFile(
                        `${slugify(item.name)}-${item.modality}.json`,
                        item.payload,
                        'application/json;charset=utf-8'
                      )
                    }
                    className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" aria-hidden="true" />
                    Export
                  </button>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      {totalCount === 0 && unlinkedPlans.length === 0 && (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-600">
          No models yet. Open <strong>Create AI</strong> to build and train your first model.
        </div>
      )}
    </div>
  );
}
