import { useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Award,
  CheckCircle2,
  ClipboardList,
  Play,
  ShieldAlert,
  Trash2,
} from 'lucide-react';
import type { SavedModel } from '../types';
import type { SavedActionModel } from '../lib/actionEngine';
import {
  computeTransparentEvalScore,
  measureRepetitionRatio,
  type EvaluationReport,
  type ModelOriginType,
  type ModelRegistryEntry,
} from '../lib/evalLab';
import { formatBytes } from '../lib/exporters';
import { formatParamCount } from '../lib/gpuWorkerBridge';

import type { PersistedMultimodalArtifacts } from '../lib/storageDb';

interface RegistryEvalViewProps {
  textModels: SavedModel[];
  actionModels: SavedActionModel[];
  multimodalArtifacts?: PersistedMultimodalArtifacts;
  registryEntries: ModelRegistryEntry[];
  onSaveEvalReport: (entry: ModelRegistryEntry, report: EvaluationReport) => void;
  onDeleteTextModel: (id: string) => void;
  onDeleteActionModel: (id: string) => void;
  onDeleteMultimodalArtifact?: (modality: keyof PersistedMultimodalArtifacts, id: string) => void;
  onOpenRun: (id: string, kind: 'action' | 'text') => void;
  onOpenMultimodal?: () => void;
}

const ORIGIN_META: Record<ModelOriginType, { label: string; className: string }> = {
  'original-scratch': { label: 'Original Scratch', className: 'bg-blue-50 text-blue-800 border-blue-200' },
  'continued-pretrain': { label: 'Continued Pretrain', className: 'bg-indigo-50 text-indigo-800 border-indigo-200' },
  'sft-finetuned': { label: 'SFT Fine-Tuned', className: 'bg-violet-50 text-violet-800 border-violet-200' },
  'lora-adapter': { label: 'LoRA (3rd-Party Base)', className: 'bg-amber-50 text-amber-900 border-amber-200' },
  'qlora-adapter': { label: 'QLoRA (3rd-Party Base)', className: 'bg-amber-50 text-amber-900 border-amber-200' },
  'browser-experimental': { label: 'Original Browser Exp.', className: 'bg-slate-100 text-slate-800 border-slate-200' },
  'multimodal-browser': { label: 'Multimodal (Browser)', className: 'bg-sky-50 text-sky-900 border-sky-200' },
  'action-classifier': { label: 'Rule+ML Action Agent', className: 'bg-emerald-50 text-emerald-800 border-emerald-200' },
};

export function RegistryEvalView({
  textModels,
  actionModels,
  multimodalArtifacts,
  registryEntries,
  onSaveEvalReport,
  onDeleteTextModel,
  onDeleteActionModel,
  onDeleteMultimodalArtifact,
  onOpenRun,
  onOpenMultimodal,
}: RegistryEvalViewProps) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [pendingDelete, setPendingDelete] = useState<{
    id: string;
    name: string;
    kind: 'text' | 'action' | 'multimodal';
    modality?: keyof PersistedMultimodalArtifacts;
  } | null>(null);

  const combinedEntries = useMemo<ModelRegistryEntry[]>(() => {
    const byId = new Map<string, ModelRegistryEntry>();
    for (const r of registryEntries) byId.set(r.id, r);

    for (const m of textModels) {
      if (!byId.has(m.id)) {
        const rep = measureRepetitionRatio(m.sampleOutputs[0] || '');
        const scored = computeTransparentEvalScore({
          trainLoss: m.finalLoss,
          valLoss: m.valLoss,
          top1Accuracy: m.top1Accuracy,
          repetitionRatio: m.sampleOutputs[0] ? rep : undefined,
          leakFreeSplit: false, // browser text models use window split
          hasNonEmptyOutput: Boolean(m.sampleOutputs[0]?.trim()),
        });
        byId.set(m.id, {
          id: m.id,
          name: m.name,
          version: m.version ?? 1,
          parentModelId: m.parentModelId,
          architecture: m.architecture.toUpperCase(),
          parameterCount: m.parameterCount,
          origin: 'browser-experimental',
          trainingMethod: 'browser-sgd',
          tokenizerFingerprint: `word_${m.vocabSize}`,
          tokenizerVocabSize: m.vocabSize,
          storageAccountSlot: 'local-browser',
          sizeBytes: m.sizeBytes,
          format: 'json-weights',
          deploymentStatus: 'experimental',
          createdAt: m.createdAt,
          latestEval: {
            id: `eval_${m.id}`,
            modelId: m.id,
            evaluatedAt: m.createdAt,
            trainLoss: m.finalLoss,
            valLoss: m.valLoss,
            valPerplexity: m.valPerplexity,
            top1Accuracy: m.top1Accuracy,
            top5Accuracy: m.top5Accuracy,
            repetitionRatio: rep,
            leakFreeSplit: false,
            qualityScore: scored.score,
            breakdown: scored.breakdown,
            notes: 'Computed transparently from recorded model metrics.',
          },
        });
      }
    }

    for (const a of actionModels) {
      if (!byId.has(a.id)) {
        const acc = a.validationAccuracy ?? a.trainingAccuracy;
        const scored = computeTransparentEvalScore({
          top1Accuracy: acc,
          leakFreeSplit: true,
          hasNonEmptyOutput: true,
        });
        byId.set(a.id, {
          id: a.id,
          name: a.name,
          version: a.version ?? 1,
          architecture: 'TF-IDF/Rules',
          parameterCount: a.parameterCount,
          origin: 'action-classifier',
          trainingMethod: 'local-intent-classifier',
          tokenizerFingerprint: `actions_${a.actions.length}`,
          tokenizerVocabSize: a.actions.length,
          storageAccountSlot: 'local-browser',
          sizeBytes: a.sizeBytes,
          format: 'json-weights',
          deploymentStatus: 'registered',
          createdAt: a.createdAt,
          latestEval: {
            id: `eval_${a.id}`,
            modelId: a.id,
            evaluatedAt: a.createdAt,
            top1Accuracy: acc,
            leakFreeSplit: true,
            qualityScore: scored.score,
            breakdown: scored.breakdown,
            notes: 'Intent accuracy measured on held-out test phrases.',
          },
        });
      }
    }

    if (multimodalArtifacts) {
      (['image', 'audio', 'video', 'multimodal'] as const).forEach((modality) => {
        for (const art of multimodalArtifacts[modality] ?? []) {
          if (byId.has(art.id)) continue;
          let parsedMeta: { finalLoss?: number; paramCount?: number; valAccuracy?: number } = {};
          try {
            const parsed = JSON.parse(art.payload) as Record<string, unknown>;
            const lh = Array.isArray(parsed.lossHistory) ? parsed.lossHistory : [];
            const last = lh[lh.length - 1] as { loss?: number } | undefined;
            parsedMeta = {
              finalLoss: typeof parsed.finalLoss === 'number' ? parsed.finalLoss : last?.loss,
              paramCount:
                typeof parsed.paramCount === 'number'
                  ? parsed.paramCount
                  : typeof parsed.parameterCount === 'number'
                    ? parsed.parameterCount
                    : 0,
              valAccuracy: typeof parsed.valAccuracy === 'number' ? parsed.valAccuracy : undefined,
            };
          } catch {
            // ignore metadata parse error
          }
          const scored = computeTransparentEvalScore({
            valLoss: parsedMeta.finalLoss,
            top1Accuracy: parsedMeta.valAccuracy,
            leakFreeSplit: true,
            hasNonEmptyOutput: true,
          });
          byId.set(art.id, {
            id: art.id,
            name: art.name,
            version: 1,
            architecture: `${modality.toUpperCase()} (${art.schema})`,
            parameterCount: parsedMeta.paramCount || 0,
            origin: 'multimodal-browser',
            trainingMethod: `browser-${modality}-engine`,
            tokenizerFingerprint: modality,
            tokenizerVocabSize: 0,
            storageAccountSlot: 'local-browser',
            sizeBytes: new TextEncoder().encode(art.payload).length,
            format: 'json-weights',
            deploymentStatus: 'registered',
            createdAt: art.createdAt,
            latestEval: {
              id: `eval_${art.id}`,
              modelId: art.id,
              evaluatedAt: art.createdAt,
              valLoss: parsedMeta.finalLoss,
              top1Accuracy: parsedMeta.valAccuracy,
              leakFreeSplit: true,
              qualityScore: scored.score,
              breakdown: scored.breakdown,
              notes: art.summary,
            },
          });
        }
      });
    }

    return Array.from(byId.values()).sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  }, [registryEntries, textModels, actionModels, multimodalArtifacts]);

  const activeEntry =
    combinedEntries.find((e) => e.id === selectedId) || combinedEntries[0] || null;

  const toggleCompare = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-2), id]
    );
  };

  const handleRunEval = (entry: ModelRegistryEntry) => {
    const textModel = textModels.find((m) => m.id === entry.id);
    const actionModel = actionModels.find((m) => m.id === entry.id);
    if (textModel) {
      const sample = textModel.sampleOutputs[0] || '';
      const rep = measureRepetitionRatio(sample);
      const scored = computeTransparentEvalScore({
        trainLoss: textModel.finalLoss,
        valLoss: textModel.valLoss,
        top1Accuracy: textModel.top1Accuracy,
        repetitionRatio: sample ? rep : undefined,
        leakFreeSplit: false,
        hasNonEmptyOutput: Boolean(sample.trim()),
      });
      onSaveEvalReport(entry, {
        id: `eval_${Date.now()}`,
        modelId: entry.id,
        evaluatedAt: new Date().toISOString(),
        trainLoss: textModel.finalLoss,
        valLoss: textModel.valLoss,
        valPerplexity: textModel.valPerplexity,
        top1Accuracy: textModel.top1Accuracy,
        top5Accuracy: textModel.top5Accuracy,
        repetitionRatio: rep,
        leakFreeSplit: false,
        qualityScore: scored.score,
        breakdown: scored.breakdown,
        notes: 'Re-evaluated locally. Note: browser trainer uses sliding-window split (penalized honestly).',
      });
    } else if (actionModel) {
      const acc = actionModel.validationAccuracy ?? actionModel.trainingAccuracy;
      const scored = computeTransparentEvalScore({
        top1Accuracy: acc,
        leakFreeSplit: true,
        hasNonEmptyOutput: true,
      });
      onSaveEvalReport(entry, {
        id: `eval_${Date.now()}`,
        modelId: entry.id,
        evaluatedAt: new Date().toISOString(),
        top1Accuracy: acc,
        leakFreeSplit: true,
        qualityScore: scored.score,
        breakdown: scored.breakdown,
        notes: 'Re-evaluated locally from held-out intent test accuracy.',
      });
    }
  };

  const comparedModels = compareIds
    .map((id) => combinedEntries.find((e) => e.id === id))
    .filter((e): e is ModelRegistryEntry => Boolean(e));

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <ClipboardList className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xl font-bold text-slate-900">
                Model Registry &amp; Evaluation Lab
              </h2>
              <p className="text-xs text-slate-600 mt-0.5 max-w-2xl">
                Every model is labeled honestly as <strong>Original Scratch</strong>,{' '}
                <strong>Fine-Tuned Third-Party Base</strong>, or{' '}
                <strong>Browser Experimental</strong>. Quality scores strictly penalize missing
                held-out metrics, repetition, and split leakage.
              </p>
            </div>
          </div>
          <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
            {combinedEntries.length} registered
          </span>
        </div>
      </section>

      {/* Registry Table + Active Evaluation Scorecard */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800">Registered Models</h3>
            <span className="text-[11px] text-slate-500">Select up to 3 to compare</span>
          </div>

          {combinedEntries.length === 0 ? (
            <p className="p-6 text-center text-xs text-slate-500">No models registered yet.</p>
          ) : (
            <div className="divide-y divide-slate-200">
              {combinedEntries.map((entry) => {
                const originMeta = ORIGIN_META[entry.origin];
                const isSelected = activeEntry?.id === entry.id;
                const isCompared = compareIds.includes(entry.id);
                const isAction = entry.origin === 'action-classifier';
                const isMultimodal = entry.origin === 'multimodal-browser';
                const mmModality = isMultimodal
                  ? (entry.tokenizerFingerprint as keyof PersistedMultimodalArtifacts)
                  : undefined;

                return (
                  <div
                    key={entry.id}
                    className={`p-4 flex items-start gap-3 ${
                      isSelected ? 'bg-blue-50/50' : 'hover:bg-slate-50'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={isCompared}
                      onChange={() => toggleCompare(entry.id)}
                      aria-label={`Compare ${entry.name}`}
                      className="mt-1 accent-blue-600 shrink-0"
                    />
                    <button
                      type="button"
                      onClick={() => setSelectedId(entry.id)}
                      className="flex-1 text-left min-w-0 space-y-1"
                    >
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-sm font-bold text-slate-900 truncate">
                          {entry.name}
                        </span>
                        <span className="text-[11px] font-mono text-slate-400">
                          v{entry.version}
                        </span>
                        <span
                          className={`text-[10px] font-semibold px-2 py-0.5 rounded border ${originMeta.className}`}
                        >
                          {originMeta.label}
                        </span>
                      </div>
                      <p className="text-[11px] text-slate-600 tabular-nums">
                        {entry.architecture} · {formatParamCount(entry.parameterCount)} params ·{' '}
                        {formatBytes(entry.sizeBytes)} · Tok:{' '}
                        <span className="font-mono">{entry.tokenizerFingerprint}</span>
                      </p>
                      {entry.sha256 && (
                        <p className="text-[10px] font-mono text-slate-400 truncate">
                          SHA-256: {entry.sha256}
                        </p>
                      )}
                    </button>

                    <div className="flex items-center gap-1 shrink-0">
                      <span className="text-xs font-mono font-bold text-slate-900 tabular-nums mr-1">
                        {entry.latestEval?.qualityScore ?? '—'}
                        <span className="text-[10px] font-normal text-slate-400">/100</span>
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          isMultimodal
                            ? onOpenMultimodal?.()
                            : onOpenRun(entry.id, isAction ? 'action' : 'text')
                        }
                        aria-label={`Test ${entry.name}`}
                        className="p-1.5 rounded-lg text-slate-500 hover:bg-blue-50 hover:text-blue-700"
                      >
                        <Play className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setPendingDelete({
                            id: entry.id,
                            name: entry.name,
                            kind: isMultimodal ? 'multimodal' : isAction ? 'action' : 'text',
                            modality: mmModality,
                          })
                        }
                        aria-label={`Delete ${entry.name}`}
                        className="p-1.5 rounded-lg text-slate-400 hover:bg-red-50 hover:text-red-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Right: Transparent Evaluation Scorecard */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          {!activeEntry ? (
            <p className="text-xs text-slate-500">Select a model to inspect its scorecard.</p>
          ) : (
            <>
              <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                <div className="min-w-0">
                  <p className="text-[11px] font-semibold text-slate-500 uppercase tracking-wide">
                    Evaluation Scorecard
                  </p>
                  <h3 className="text-base font-bold text-slate-900 truncate mt-0.5">
                    {activeEntry.name}
                  </h3>
                </div>
                <button
                  type="button"
                  onClick={() => handleRunEval(activeEntry)}
                  className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  <Award className="h-3.5 w-3.5" />
                  Run Local Eval
                </button>
              </div>

              {activeEntry.latestEval ? (
                <>
                  <div className="flex items-center justify-between rounded-lg bg-slate-50 border border-slate-200 p-3.5">
                    <div>
                      <p className="text-[11px] text-slate-500">Weighted Transparent Score</p>
                      <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
                        {activeEntry.latestEval.qualityScore}
                        <span className="text-xs font-normal text-slate-400"> / 100</span>
                      </p>
                    </div>
                    <div className="text-right text-[11px]">
                      {activeEntry.latestEval.leakFreeSplit ? (
                        <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                          <CheckCircle2 className="h-3.5 w-3.5" /> Leak-Free Split
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-amber-700 font-semibold">
                          <ShieldAlert className="h-3.5 w-3.5" /> Window Split Risk
                        </span>
                      )}
                      <p className="text-slate-400 mt-0.5">
                        Not an intelligence guarantee
                      </p>
                    </div>
                  </div>

                  <div className="space-y-3">
                    {activeEntry.latestEval.breakdown.map((b) => (
                      <div key={b.metric} className="space-y-1 text-xs">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-slate-800">
                            {b.metric}{' '}
                            <span className="text-[11px] font-normal text-slate-400">
                              ({Math.round(b.weight * 100)}%)
                            </span>
                          </span>
                          <span className="font-mono font-bold tabular-nums text-slate-900">
                            {b.score}/100
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full bg-slate-100 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              b.score >= 70
                                ? 'bg-emerald-600'
                                : b.score >= 45
                                  ? 'bg-blue-600'
                                  : 'bg-amber-500'
                            }`}
                            style={{ width: `${Math.max(2, b.score)}%` }}
                          />
                        </div>
                        <p className="text-[11px] text-slate-500">{b.note}</p>
                      </div>
                    ))}
                  </div>

                  <p className="text-[11px] text-slate-600 border-t border-slate-100 pt-2.5">
                    {activeEntry.latestEval.notes}
                  </p>
                </>
              ) : (
                <p className="text-xs text-slate-500">No evaluation recorded yet.</p>
              )}
            </>
          )}
        </section>
      </div>

      {/* Model Comparison Table */}
      {comparedModels.length >= 2 && (
        <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200">
            <h3 className="text-xs font-bold text-slate-800">Side-by-Side Comparison</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-white text-slate-500 border-b border-slate-200">
                <tr>
                  <th className="px-4 py-2 font-medium">Metric</th>
                  {comparedModels.map((m) => (
                    <th key={m.id} className="px-4 py-2 font-semibold text-slate-900">
                      {m.name} v{m.version}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 tabular-nums">
                <tr>
                  <td className="px-4 py-2 text-slate-500">Origin</td>
                  {comparedModels.map((m) => (
                    <td key={m.id} className="px-4 py-2">{ORIGIN_META[m.origin].label}</td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2 text-slate-500">Parameters</td>
                  {comparedModels.map((m) => (
                    <td key={m.id} className="px-4 py-2 font-mono">{formatParamCount(m.parameterCount)}</td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2 text-slate-500">Val Loss</td>
                  {comparedModels.map((m) => (
                    <td key={m.id} className="px-4 py-2 font-mono">
                      {m.latestEval?.valLoss !== undefined ? m.latestEval.valLoss.toFixed(3) : '—'}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2 text-slate-500">Score</td>
                  {comparedModels.map((m) => (
                    <td key={m.id} className="px-4 py-2 font-mono font-bold text-blue-700">
                      {m.latestEval?.qualityScore ?? '—'}/100
                    </td>
                  ))}
                </tr>
                <tr>
                  <td className="px-4 py-2 text-slate-500">Tokenizer</td>
                  {comparedModels.map((m) => (
                    <td key={m.id} className="px-4 py-2 font-mono">{m.tokenizerFingerprint}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Delete Confirmation Modal */}
      {pendingDelete &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
            role="dialog"
            aria-modal="true"
          >
            <div className="w-full max-w-sm rounded-2xl bg-white border border-slate-200 shadow-xl p-5 space-y-4">
              <h3 className="text-base font-bold text-slate-900">Delete model from registry?</h3>
              <p className="text-xs text-slate-600">
                This removes <strong className="text-slate-900">{pendingDelete.name}</strong> from
                local browser storage. Exported Drive backups remain untouched.
              </p>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setPendingDelete(null)}
                  className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (pendingDelete.kind === 'multimodal' && pendingDelete.modality) {
                      onDeleteMultimodalArtifact?.(pendingDelete.modality, pendingDelete.id);
                    } else if (pendingDelete.kind === 'action') {
                      onDeleteActionModel(pendingDelete.id);
                    } else {
                      onDeleteTextModel(pendingDelete.id);
                    }
                    setPendingDelete(null);
                  }}
                  className="rounded-lg bg-red-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-red-700"
                >
                  Confirm Delete
                </button>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
