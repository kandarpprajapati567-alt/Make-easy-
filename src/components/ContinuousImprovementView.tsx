import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Database,
  History,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { SavedModel, SourceId, VerifiedFact } from '../types';
import type { ModelRegistryEntry } from '../lib/evalLab';
import type { ModelBackupRecord } from '../lib/mirrorBackup';
import {
  buildFrozenTestCorpus,
  buildGpuImprovementPayload,
  createCheckpointSnapshot,
  DEFAULT_PROMOTION_POLICY,
  identifyCapabilityGaps,
  IMPROVEMENT_METHOD_META,
  prepareImprovementDataset,
  runBrowserImprovementCycle,
  selectImprovementMethod,
  summarizeImprovementHistory,
  type DualEvalMetrics,
  type ImprovementCycleRecord,
  type ImprovementMethod,
  type PreparedImprovementDataset,
  type PreservedModelSnapshot,
  type PromotionPolicy,
} from '../lib/continuousImprovementEngine';
import { checkGpuWorkerHealth, formatParamCount, submitGpuTrainingJob } from '../lib/gpuWorkerBridge';

interface ContinuousImprovementViewProps {
  models: SavedModel[];
  modelRegistry: ModelRegistryEntry[];
  facts: VerifiedFact[];
  improvementHistory: ImprovementCycleRecord[];
  modelSnapshots: PreservedModelSnapshot[];
  driveConnectedCount: number;
  sharedWorkerUrl: string;
  sharedWorkerToken: string;
  onChangeFactsMerge: (newFacts: VerifiedFact[]) => void;
  onPromoteCandidate: (
    candidate: SavedModel,
    snapshot: PreservedModelSnapshot,
    cycle: ImprovementCycleRecord
  ) => void;
  onRecordCycle: (
    cycle: ImprovementCycleRecord,
    snapshot?: PreservedModelSnapshot
  ) => void;
  onRollbackSnapshot: (snapshot: PreservedModelSnapshot, cycleId?: string) => void;
  onBackupModelBeforeUpgrade: (model: SavedModel) => Promise<ModelBackupRecord>;
  onOpenStorage?: () => void;
}

const VERDICT_STYLES: Record<string, { label: string; cls: string }> = {
  promote: { label: 'Promoted', cls: 'bg-emerald-50 text-emerald-800 border-emerald-200' },
  'reject-forgetting': { label: 'Blocked: Forgetting', cls: 'bg-rose-50 text-rose-800 border-rose-200' },
  'reject-regression': { label: 'Blocked: Regression', cls: 'bg-rose-50 text-rose-800 border-rose-200' },
  'reject-repetition': { label: 'Blocked: Repetition', cls: 'bg-amber-50 text-amber-900 border-amber-200' },
  'reject-insufficient-gain': { label: 'Blocked: Low Gain', cls: 'bg-slate-100 text-slate-700 border-slate-300' },
  'reject-unmeasured': { label: 'Blocked: Unmeasured', cls: 'bg-amber-50 text-amber-900 border-amber-200' },
};

const STATUS_LABELS: Record<ImprovementCycleRecord['status'], { label: string; cls: string }> = {
  promoted: { label: 'Promoted', cls: 'text-emerald-700 bg-emerald-50 border-emerald-200' },
  rejected: { label: 'Rejected', cls: 'text-rose-700 bg-rose-50 border-rose-200' },
  'queued-gpu': { label: 'Queued GPU', cls: 'text-blue-700 bg-blue-50 border-blue-200' },
  'rolled-back': { label: 'Rolled Back', cls: 'text-amber-800 bg-amber-50 border-amber-200' },
  failed: { label: 'Failed', cls: 'text-rose-700 bg-rose-50 border-rose-200' },
};

function fmtDelta(val: number | null, suffix = '', invertGood = false): { text: string; cls: string } {
  if (val === null || !Number.isFinite(val)) return { text: '—', cls: 'text-slate-400' };
  const sign = val > 0 ? '+' : '';
  const good = invertGood ? val < 0 : val > 0;
  const bad = invertGood ? val > 0 : val < 0;
  return {
    text: `${sign}${val.toFixed(suffix === '%' ? 1 : 3)}${suffix}`,
    cls: good ? 'text-emerald-700 font-semibold' : bad ? 'text-rose-700 font-semibold' : 'text-slate-600',
  };
}

function DualMetricsCell({ m }: { m: DualEvalMetrics | null }) {
  if (!m || m.sampleCount === 0) return <span className="text-slate-400">Unmeasured</span>;
  return (
    <div className="space-y-0.5 tabular-nums text-xs">
      <div>Loss <span className="font-semibold text-slate-900">{m.valLoss.toFixed(3)}</span> · PPL {m.valPerplexity.toFixed(1)}</div>
      <div className="text-slate-600">
        Top-1 <span className="font-semibold text-slate-800">{m.top1Accuracy.toFixed(1)}%</span> · Rep {(m.repetitionRatio * 100).toFixed(0)}% · n={m.sampleCount}
      </div>
    </div>
  );
}

export function ContinuousImprovementView({
  models,
  modelRegistry,
  facts,
  improvementHistory,
  modelSnapshots,
  driveConnectedCount,
  sharedWorkerUrl,
  sharedWorkerToken,
  onChangeFactsMerge,
  onPromoteCandidate,
  onRecordCycle,
  onRollbackSnapshot,
  onBackupModelBeforeUpgrade,
  onOpenStorage,
}: ContinuousImprovementViewProps) {
  const [selectedModelId, setSelectedModelId] = useState<string>(models[0]?.id ?? '');
  const activeModel = useMemo(
    () => models.find((m) => m.id === selectedModelId) ?? models[0] ?? null,
    [models, selectedModelId]
  );

  const activeRegistry = useMemo(
    () => (activeModel ? modelRegistry.find((r) => r.id === activeModel.id) : undefined),
    [modelRegistry, activeModel]
  );

  const gapAnalysis = useMemo(() => {
    if (!activeModel) return null;
    return identifyCapabilityGaps({
      model: activeModel,
      registryEntry: activeRegistry,
      facts,
    });
  }, [activeModel, activeRegistry, facts]);

  const [preferredMethod, setPreferredMethod] = useState<ImprovementMethod | ''>('');
  const [selectedGpuId, setSelectedGpuId] = useState<string>('t4-16');
  const [collectionQuery, setCollectionQuery] = useState<string>('');
  const [customPasteText, setCustomPasteText] = useState<string>('');
  const [showPasteBox, setShowPasteBox] = useState<boolean>(false);

  const [policy, setPolicy] = useState<PromotionPolicy>(DEFAULT_PROMOTION_POLICY);
  const [epochs, setEpochs] = useState<number>(4);
  const [learningRate, setLearningRate] = useState<number>(0.01);
  const [useReplayBuffer, setUseReplayBuffer] = useState<boolean>(true);
  const [backupToDrive, setBackupToDrive] = useState<boolean>(false);

  const [preparedDataset, setPreparedDataset] = useState<PreparedImprovementDataset | null>(null);
  const [collecting, setCollecting] = useState<boolean>(false);
  const [running, setRunning] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [latestCycle, setLatestCycle] = useState<ImprovementCycleRecord | null>(null);
  const [payloadPreview, setPayloadPreview] = useState<string | null>(null);

  const recommendation = useMemo(() => {
    if (!activeModel) return null;
    return selectImprovementMethod({
      model: activeModel,
      gaps: gapAnalysis?.gaps ?? [],
      gpuId: selectedGpuId,
      preferredMethod: preferredMethod || undefined,
    });
  }, [activeModel, gapAnalysis, selectedGpuId, preferredMethod]);

  const effectiveMethod: ImprovementMethod = recommendation?.method ?? 'browser-continue-train';
  const summary = useMemo(() => summarizeImprovementHistory(improvementHistory), [improvementHistory]);
  const frozenOldTest = useMemo(() => buildFrozenTestCorpus(facts, 12), [facts]);

  const effectiveQuery =
    collectionQuery.trim() ||
    gapAnalysis?.gaps[0]?.collectionQueries[0] ||
    activeModel?.topic ||
    'machine learning';

  const handleCollectAndVerify = async () => {
    if (!activeModel) return;
    setCollecting(true);
    setErrorMessage(null);
    setStatusMessage(`Collecting & verifying data for "${effectiveQuery}"...`);
    try {
      const res = await fetch('/api/collect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: effectiveQuery,
          sources: ['wikipedia', 'openalex', 'arxiv', 'websearch'] as SourceId[],
        }),
      });
      const data = (await res.json()) as { facts?: VerifiedFact[]; error?: string };
      if (!res.ok) throw new Error(data.error || `Collection failed (HTTP ${res.status})`);
      const incoming = Array.isArray(data.facts) ? data.facts : [];
      const prepared = prepareImprovementDataset({
        existingFacts: facts,
        incomingFacts: incoming,
        topic: effectiveQuery,
      });
      setPreparedDataset(prepared);
      if (prepared.acceptedFacts.length > 0) {
        onChangeFactsMerge(prepared.acceptedFacts);
      }
      setStatusMessage(
        `Verified ${prepared.datasetRef.acceptedCount}/${prepared.datasetRef.rawCount} new facts (${prepared.datasetRef.duplicateCount} duplicates removed, ${prepared.datasetRef.trainCount} train / ${prepared.datasetRef.newTestCount} new-test).`
      );
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Data collection failed.');
      setStatusMessage(null);
    } finally {
      setCollecting(false);
    }
  };

  const handleVerifyPastedFacts = () => {
    if (!activeModel) return;
    const lines = customPasteText
      .split(/\n+/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0);
    if (lines.length === 0) {
      setErrorMessage('Paste at least 3 factual sentences (one per line) to verify and split.');
      return;
    }
    setErrorMessage(null);
    const incoming: VerifiedFact[] = lines.map((line, i) => ({
      id: `imp_manual_${Date.now()}_${i}`,
      topic: effectiveQuery,
      statement: line,
      status: 'partial',
      confidence: 72,
      corroborationCount: 1,
      distinctSources: 1,
      citations: [],
      approved: true,
      addedAt: new Date().toISOString(),
      aiNote: 'User-submitted candidate improvement text.',
    }));
    const prepared = prepareImprovementDataset({
      existingFacts: facts,
      incomingFacts: incoming,
      topic: effectiveQuery,
    });
    setPreparedDataset(prepared);
    if (prepared.acceptedFacts.length > 0) {
      onChangeFactsMerge(prepared.acceptedFacts);
    }
    setStatusMessage(
      `Prepared ${prepared.datasetRef.acceptedCount}/${prepared.datasetRef.rawCount} pasted facts (${prepared.datasetRef.duplicateCount} duplicates, ${prepared.datasetRef.piiRedactedCount} PII redacted).`
    );
  };

  const handleRunCycle = async () => {
    if (!activeModel) return;
    if (!preparedDataset || preparedDataset.trainFacts.length === 0) {
      setErrorMessage('Collect & verify new training data first so the cycle has deduplicated train and new-test sets.');
      return;
    }

    setRunning(true);
    setErrorMessage(null);
    setPayloadPreview(null);
    const startedAt = new Date().toISOString();
    const cycleId = `cyc_${Date.now().toString(36)}`;

    try {
      // Optional explicit pre-upgrade Drive mirror backup
      let driveBackupId: string | undefined;
      let driveBackupStatus: string | undefined;
      if (backupToDrive && driveConnectedCount > 0) {
        setStatusMessage('Creating explicit pre-upgrade Google Drive mirror backup...');
        const backup = await onBackupModelBeforeUpgrade(activeModel);
        driveBackupId = backup.id;
        driveBackupStatus = backup.status;
      }

      // Preserve working model checkpoint snapshot BEFORE any candidate run
      const snapshot = createCheckpointSnapshot(
        activeModel,
        `Pre-improvement backup before ${effectiveMethod} (${preparedDataset.datasetRef.topic})`,
        driveBackupId
      );

      // Branch A: Colab GPU Worker method (LoRA / QLoRA / SFT / Continued Pretraining)
      if (IMPROVEMENT_METHOD_META[effectiveMethod].requiresGpuWorker) {
        const payload = buildGpuImprovementPayload({
          baseModel: activeModel,
          method: effectiveMethod,
          trainFacts: preparedDataset.trainFacts,
          datasetRef: preparedDataset.datasetRef,
          learningRate,
          epochs,
        });
        setPayloadPreview(JSON.stringify(payload, null, 2));

        let workerOnline = false;
        try {
          const health = await checkGpuWorkerHealth(sharedWorkerUrl, sharedWorkerToken);
          workerOnline = health.online;
        } catch {
          workerOnline = false;
        }

        if (!workerOnline) {
          setErrorMessage(
            `${IMPROVEMENT_METHOD_META[effectiveMethod].label} requires a live Colab GPU worker. Connect your worker URL/token in Create & Colab GPU, or switch to Browser Continue-Train. Payload JSON is shown below.`
          );
          setStatusMessage(null);
          return;
        }

        const { jobId } = await submitGpuTrainingJob(sharedWorkerUrl, payload, sharedWorkerToken);
        const record: ImprovementCycleRecord = {
          cycleId,
          modelId: activeModel.id,
          modelName: activeModel.name,
          baselineVersion: activeModel.version ?? 1,
          candidateVersion: (activeModel.version ?? 1) + 1,
          snapshotId: snapshot.snapshotId,
          method: effectiveMethod,
          executionTarget: 'colab-gpu-worker',
          status: 'queued-gpu',
          startedAt,
          completedAt: new Date().toISOString(),
          detectedGapIds: (gapAnalysis?.gaps ?? []).map((g) => g.id),
          detectedGapTitles: (gapAnalysis?.gaps ?? []).map((g) => g.title),
          datasetRef: preparedDataset.datasetRef,
          oldTestBaseline: null,
          oldTestCandidate: null,
          newTestBaseline: null,
          newTestCandidate: null,
          promotion: null,
          policy,
          workerJobId: jobId,
          driveBackupStatus,
          notes: `Dispatched ${IMPROVEMENT_METHOD_META[effectiveMethod].label} job ${jobId} to Colab GPU worker. Model will NOT be promoted until dual-set eval passes.`,
        };
        onRecordCycle(record, snapshot);
        setLatestCycle(record);
        setStatusMessage(`Dispatched job ${jobId}. Snapshot preserved; promotion locked until dual-set evaluation completes.`);
        return;
      }

      // Branch B: Real in-browser continued training + dual OLD & NEW held-out test eval
      setStatusMessage('Training candidate in-browser and evaluating on frozen OLD + fresh NEW test sets...');
      await new Promise((r) => window.setTimeout(r, 20));

      const replayFacts = useReplayBuffer
        ? facts.filter((f) => f.approved && f.status !== 'conflict').slice(0, 6)
        : [];

      const outcome = runBrowserImprovementCycle({
        baseModel: activeModel,
        trainFacts: preparedDataset.trainFacts,
        oldTestFacts: frozenOldTest,
        newTestFacts: preparedDataset.newTestFacts,
        replayFacts,
        epochs,
        learningRate,
        policy,
        seed: (Date.now() & 0xffff) || 2025,
      });

      const cycle: ImprovementCycleRecord = {
        cycleId,
        modelId: activeModel.id,
        modelName: activeModel.name,
        baselineVersion: activeModel.version ?? 1,
        candidateVersion: outcome.candidateModel.version ?? (activeModel.version ?? 1) + 1,
        candidateModelId: outcome.promotion.passed ? outcome.candidateModel.id : undefined,
        snapshotId: snapshot.snapshotId,
        method: effectiveMethod,
        executionTarget: 'browser-local',
        status: outcome.promotion.passed ? 'promoted' : 'rejected',
        startedAt,
        completedAt: new Date().toISOString(),
        detectedGapIds: (gapAnalysis?.gaps ?? []).map((g) => g.id),
        detectedGapTitles: (gapAnalysis?.gaps ?? []).map((g) => g.title),
        datasetRef: preparedDataset.datasetRef,
        oldTestBaseline: outcome.oldTestBaseline,
        oldTestCandidate: outcome.oldTestCandidate,
        newTestBaseline: outcome.newTestBaseline,
        newTestCandidate: outcome.newTestCandidate,
        promotion: outcome.promotion,
        policy,
        driveBackupStatus,
        notes: `${outcome.stepsExecuted} steps executed (final train loss ${outcome.finalTrainLoss.toFixed(4)}). ${outcome.promotion.summary}`,
      };

      setLatestCycle(cycle);
      if (outcome.promotion.passed) {
        onPromoteCandidate(outcome.candidateModel, snapshot, cycle);
        setSelectedModelId(outcome.candidateModel.id);
        setStatusMessage(`Promoted ${outcome.candidateModel.name} v${outcome.candidateModel.version}: ${outcome.promotion.summary}`);
      } else {
        onRecordCycle(cycle, snapshot);
        setStatusMessage(`Kept baseline v${activeModel.version ?? 1}. ${outcome.promotion.summary}`);
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Improvement cycle failed.');
      setStatusMessage(null);
    } finally {
      setRunning(false);
    }
  };

  if (models.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-8 text-center">
        <Sparkles className="mx-auto h-8 w-8 text-slate-400" aria-hidden="true" />
        <h2 className="mt-3 text-base font-semibold text-slate-900">No text models available yet</h2>
        <p className="mt-1 text-sm text-slate-500">
          Train or load a baseline model first so the Continuous Improvement Engine can detect gaps and gate upgrades against it.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-5 min-w-0">
      {/* Header + Summary Metrics */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div className="min-w-0">
            <h2 className="text-lg font-bold text-slate-900">Continuous Model Improvement Engine</h2>
            <p className="text-xs sm:text-sm text-slate-500">
              Evaluation-gated iterative upgrades: detect real gaps, verify &amp; deduplicate new data, test on old and new held-out sets, and promote only when measurable gains pass forgetting checks.
            </p>
          </div>
          <div className="shrink-0">
            <label htmlFor="imp-model-select" className="block text-[11px] font-semibold uppercase tracking-wide text-slate-500 mb-1">
              Target Model
            </label>
            <select
              id="imp-model-select"
              value={activeModel?.id ?? ''}
              onChange={(e) => {
                setSelectedModelId(e.target.value);
                setLatestCycle(null);
                setErrorMessage(null);
              }}
              className="w-full sm:w-64 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} (v{m.version ?? 1} · {formatParamCount(m.parameterCount)})
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 sm:grid-cols-5 gap-2.5 text-center">
          {[
            { label: 'Cycles Run', val: summary.total, tone: 'text-slate-900' },
            { label: 'Promoted', val: summary.promoted, tone: 'text-emerald-700' },
            { label: 'Forgetting Blocked', val: summary.forgettingBlocked, tone: 'text-rose-700' },
            { label: 'Regression Blocked', val: summary.regressionBlocked, tone: 'text-rose-700' },
            { label: 'Saved Snapshots', val: modelSnapshots.length, tone: 'text-blue-700' },
          ].map((s, idx) => (
            <div
              key={s.label}
              className={`rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2 ${
                idx === 4 ? 'col-span-2 sm:col-span-1' : ''
              }`}
            >
              <div className={`text-lg font-bold tabular-nums ${s.tone}`}>{s.val}</div>
              <div className="text-[11px] text-slate-500 truncate">{s.label}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Step 1: Gap Detection */}
      {activeModel && gapAnalysis && (
        <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">1. Capability Gap Analysis</h3>
              <p className="text-xs text-slate-500">{gapAnalysis.reason}</p>
            </div>
            <div className="flex items-center gap-3 text-xs tabular-nums shrink-0">
              <span className="text-slate-600">
                Health:{' '}
                <strong className="text-slate-900">
                  {gapAnalysis.healthScore !== null ? `${gapAnalysis.healthScore}/100` : 'Unmeasured'}
                </strong>
              </span>
              <span className="text-slate-600">
                Frozen Old Test: <strong className="text-slate-900">{frozenOldTest.length} facts</strong>
              </span>
            </div>
          </div>

          {!gapAnalysis.shouldRetrain ? (
            <div className="flex items-start gap-2.5 rounded-lg border border-emerald-200 bg-emerald-50/70 p-3 text-xs text-emerald-900">
              <CheckCircle2 className="h-4 w-4 shrink-0 mt-0.5 text-emerald-600" aria-hidden="true" />
              <div>
                <strong>No blind retraining recommended.</strong> Current metrics show no measurable gap. Collect new domain evaluation targets only when capability expansion is actually needed.
              </div>
            </div>
          ) : (
            <div className="grid gap-2.5 sm:grid-cols-2">
              {gapAnalysis.gaps.map((g) => (
                <div
                  key={g.id}
                  className="rounded-lg border border-slate-200 bg-slate-50/50 p-3 space-y-1.5 min-w-0"
                >
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-900">{g.title}</span>
                    <span
                      className={`shrink-0 rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                        g.severity === 'high'
                          ? 'bg-rose-50 text-rose-800 border-rose-200'
                          : 'bg-amber-50 text-amber-800 border-amber-200'
                      }`}
                    >
                      {g.severity}
                    </span>
                  </div>
                  <p className="text-xs text-slate-600">{g.evidence}</p>
                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                    {g.collectionQueries.slice(0, 2).map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => setCollectionQuery(q)}
                        className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] text-slate-700 hover:bg-slate-100 truncate max-w-full"
                      >
                        Use query: {q}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* Step 2: Collect, Verify & Deduplicate New Data */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-3">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900">2. Collect, Verify &amp; Deduplicate New Data</h3>
            <p className="text-xs text-slate-500">
              Strips boilerplate, redacts PII, rejects conflicts &amp; exact/near duplicates against existing facts, and builds a leak-free train vs new-test split.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowPasteBox((v) => !v)}
            className="self-start sm:self-auto text-xs font-medium text-blue-700 hover:underline whitespace-nowrap"
          >
            {showPasteBox ? 'Hide manual input' : 'Or paste verified sentences'}
          </button>
        </div>

        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            value={collectionQuery}
            onChange={(e) => setCollectionQuery(e.target.value)}
            placeholder={effectiveQuery}
            aria-label="Targeted collection query"
            className="min-w-0 flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={handleCollectAndVerify}
            disabled={collecting || running}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
          >
            <RefreshCw className={`h-4 w-4 ${collecting ? 'animate-spin' : ''}`} aria-hidden="true" />
            {collecting ? 'Collecting...' : 'Collect & Verify Data'}
          </button>
        </div>

        {showPasteBox && (
          <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3">
            <textarea
              rows={4}
              value={customPasteText}
              onChange={(e) => setCustomPasteText(e.target.value)}
              placeholder="Paste one factual sentence per line (at least 3 lines recommended so train + new-test sets are both non-empty)..."
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 focus:border-blue-500 focus:outline-none"
            />
            <button
              type="button"
              onClick={handleVerifyPastedFacts}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-100"
            >
              Verify, Deduplicate &amp; Split Lines
            </button>
          </div>
        )}

        {preparedDataset && (
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 space-y-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-semibold text-slate-900">
                <Database className="h-3.5 w-3.5 text-blue-600" aria-hidden="true" />
                <span>Dataset Ref: {preparedDataset.datasetRef.fingerprint}</span>
              </div>
              <span className="text-slate-500 tabular-nums">
                Avg Quality {preparedDataset.datasetRef.avgQualityScore}/100 · {preparedDataset.datasetRef.sourceUrls.length} source URLs
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 tabular-nums">
              <div>Raw: <strong>{preparedDataset.datasetRef.rawCount}</strong></div>
              <div className="text-emerald-700">Accepted: <strong>{preparedDataset.datasetRef.acceptedCount}</strong></div>
              <div className="text-amber-800">Duplicates: <strong>{preparedDataset.datasetRef.duplicateCount}</strong></div>
              <div>Train Split: <strong>{preparedDataset.datasetRef.trainCount}</strong></div>
              <div>New Test Split: <strong>{preparedDataset.datasetRef.newTestCount}</strong></div>
            </div>
            {Object.keys(preparedDataset.datasetRef.rejectedReasons).length > 0 && (
              <div className="text-[11px] text-slate-600">
                Rejected breakdown:{' '}
                {Object.entries(preparedDataset.datasetRef.rejectedReasons)
                  .map(([k, v]) => `${k}: ${v}`)
                  .join(' · ')}
              </div>
            )}
          </div>
        )}
      </section>

      {/* Step 3: Method, Checkpoint Backup & Promotion Gates */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-4">
        <h3 className="text-sm font-bold text-slate-900">3. Training Method &amp; Promotion Criteria</h3>

        <div className="grid gap-3 sm:grid-cols-3">
          <div>
            <label htmlFor="imp-method" className="block text-[11px] font-semibold text-slate-600 mb-1">
              Improvement Method
            </label>
            <select
              id="imp-method"
              value={preferredMethod || effectiveMethod}
              onChange={(e) => {
                const m = e.target.value as ImprovementMethod;
                setPreferredMethod(m);
                setLearningRate(IMPROVEMENT_METHOD_META[m].defaultLr);
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              {(Object.keys(IMPROVEMENT_METHOD_META) as ImprovementMethod[]).map((m) => (
                <option key={m} value={m}>
                  {IMPROVEMENT_METHOD_META[m].label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="imp-epochs" className="block text-[11px] font-semibold text-slate-600 mb-1">
              Epochs
            </label>
            <input
              id="imp-epochs"
              type="number"
              min={1}
              max={20}
              value={epochs}
              onChange={(e) => setEpochs(Math.max(1, Math.min(20, Number(e.target.value) || 1)))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
            />
          </div>
          <div>
            <label htmlFor="imp-lr" className="block text-[11px] font-semibold text-slate-600 mb-1">
              Learning Rate
            </label>
            <input
              id="imp-lr"
              type="number"
              step="0.0001"
              min="0.00001"
              max="0.1"
              value={learningRate}
              onChange={(e) => setLearningRate(Math.max(0.00001, Math.min(0.1, Number(e.target.value) || 0.001)))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
            />
          </div>
        </div>

        {recommendation && (
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs text-slate-700 space-y-1">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-slate-900">
                {IMPROVEMENT_METHOD_META[effectiveMethod].label} · Precision: {recommendation.precisionHint}
              </span>
              <select
                value={selectedGpuId}
                onChange={(e) => setSelectedGpuId(e.target.value)}
                aria-label="Target GPU profile"
                className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px]"
              >
                <option value="cpu">CPU Only</option>
                <option value="t4-16">Colab T4 (15 GB)</option>
                <option value="l4-24">Colab L4 (22.5 GB)</option>
                <option value="a100-40">A100 40 GB</option>
              </select>
            </div>
            <p>{recommendation.rationale}</p>
            <p className="text-slate-500">{recommendation.estimatedVramNote}</p>
          </div>
        )}

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
          <label className="space-y-1">
            <span className="text-[11px] font-medium text-slate-600">Min New Acc Gain (%)</span>
            <input
              type="number"
              step="0.5"
              value={policy.minNewAccGainPct}
              onChange={(e) => setPolicy((p) => ({ ...p, minNewAccGainPct: Number(e.target.value) || 0 }))}
              className="w-full rounded border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] font-medium text-slate-600">Min New Loss Drop</span>
            <input
              type="number"
              step="0.02"
              value={policy.minNewLossImprovement}
              onChange={(e) => setPolicy((p) => ({ ...p, minNewLossImprovement: Number(e.target.value) || 0 }))}
              className="w-full rounded border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] font-medium text-slate-600">Max Old Acc Drop (%)</span>
            <input
              type="number"
              step="0.5"
              value={policy.maxOldAccDropPct}
              onChange={(e) => setPolicy((p) => ({ ...p, maxOldAccDropPct: Math.max(0, Number(e.target.value) || 0) }))}
              className="w-full rounded border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[11px] font-medium text-slate-600">Max Old Loss Jump (%)</span>
            <input
              type="number"
              step="1"
              value={policy.maxOldLossIncreasePct}
              onChange={(e) => setPolicy((p) => ({ ...p, maxOldLossIncreasePct: Math.max(0, Number(e.target.value) || 0) }))}
              className="w-full rounded border border-slate-300 px-2.5 py-1.5 tabular-nums"
            />
          </label>
        </div>

        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pt-1">
          <div className="flex flex-wrap items-center gap-4 text-xs text-slate-700">
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={useReplayBuffer}
                onChange={(e) => setUseReplayBuffer(e.target.checked)}
              />
              Anti-forgetting replay buffer
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={backupToDrive}
                disabled={driveConnectedCount === 0}
                onChange={(e) => setBackupToDrive(e.target.checked)}
              />
              <span>
                Drive mirror backup ({driveConnectedCount > 0 ? `${driveConnectedCount} connected` : 'connect Drive'})
              </span>
            </label>
            {driveConnectedCount === 0 && onOpenStorage && (
              <button type="button" onClick={onOpenStorage} className="text-blue-700 hover:underline">
                Open Storage
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={handleRunCycle}
            disabled={running || collecting}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
          >
            <Play className="h-4 w-4" aria-hidden="true" />
            {running
              ? 'Running Dual-Eval...'
              : IMPROVEMENT_METHOD_META[effectiveMethod].requiresGpuWorker
                ? `Dispatch ${IMPROVEMENT_METHOD_META[effectiveMethod].label}`
                : 'Run Dual-Eval Improvement Cycle'}
          </button>
        </div>

        {statusMessage && (
          <div className="flex items-start gap-2 rounded-lg border border-blue-200 bg-blue-50 px-3 py-2 text-xs text-blue-900">
            <ShieldCheck className="h-4 w-4 shrink-0 mt-0.5 text-blue-600" aria-hidden="true" />
            <span>{statusMessage}</span>
          </div>
        )}
        {errorMessage && (
          <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
            <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-rose-600" aria-hidden="true" />
            <span>{errorMessage}</span>
          </div>
        )}

        {payloadPreview && (
          <details className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
            <summary className="cursor-pointer font-semibold text-slate-800">
              View Colab GPU Worker Dispatch Payload JSON
            </summary>
            <pre className="mt-2 max-h-56 overflow-auto rounded bg-slate-900 p-3 text-[11px] text-slate-100">
              {payloadPreview}
            </pre>
          </details>
        )}
      </section>

      {/* Step 4: Latest Dual-Set Evaluation Comparison */}
      {latestCycle && latestCycle.promotion && (
        <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-slate-900">
              Latest Dual-Set Evaluation ({latestCycle.modelName} v{latestCycle.baselineVersion}{' '}
              <ArrowRight className="inline h-3.5 w-3.5" aria-hidden="true" /> v{latestCycle.candidateVersion})
            </h3>
            <span
              className={`rounded border px-2 py-0.5 text-xs font-semibold ${
                VERDICT_STYLES[latestCycle.promotion.verdict]?.cls ?? 'bg-slate-100 text-slate-700 border-slate-200'
              }`}
            >
              {VERDICT_STYLES[latestCycle.promotion.verdict]?.label ?? latestCycle.promotion.verdict}
            </span>
          </div>
          <p className="text-xs text-slate-700">{latestCycle.promotion.summary}</p>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[540px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wide text-slate-500">
                  <th className="py-2 pr-3">Held-Out Test Set</th>
                  <th className="py-2 px-3">Baseline (Before)</th>
                  <th className="py-2 px-3">Candidate (After)</th>
                  <th className="py-2 pl-3">Loss Δ / Acc Δ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                <tr>
                  <td className="py-2.5 pr-3 font-semibold text-slate-900">
                    Frozen OLD Test Set
                    <div className="text-[11px] font-normal text-slate-500">Catastrophic forgetting check</div>
                  </td>
                  <td className="py-2.5 px-3"><DualMetricsCell m={latestCycle.oldTestBaseline} /></td>
                  <td className="py-2.5 px-3"><DualMetricsCell m={latestCycle.oldTestCandidate} /></td>
                  <td className="py-2.5 pl-3 tabular-nums space-y-0.5">
                    <div>
                      Loss{' '}
                      <span className={fmtDelta(latestCycle.promotion.oldSetDeltas.lossDelta, '', true).cls}>
                        {fmtDelta(latestCycle.promotion.oldSetDeltas.lossDelta, '', true).text}
                      </span>
                    </div>
                    <div>
                      Acc{' '}
                      <span className={fmtDelta(latestCycle.promotion.oldSetDeltas.accDeltaPct, '%').cls}>
                        {fmtDelta(latestCycle.promotion.oldSetDeltas.accDeltaPct, '%').text}
                      </span>
                    </div>
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-3 font-semibold text-slate-900">
                    Fresh NEW Test Set
                    <div className="text-[11px] font-normal text-slate-500">Capability gain check</div>
                  </td>
                  <td className="py-2.5 px-3"><DualMetricsCell m={latestCycle.newTestBaseline} /></td>
                  <td className="py-2.5 px-3"><DualMetricsCell m={latestCycle.newTestCandidate} /></td>
                  <td className="py-2.5 pl-3 tabular-nums space-y-0.5">
                    <div>
                      Loss{' '}
                      <span className={fmtDelta(latestCycle.promotion.newSetDeltas.lossDelta, '', true).cls}>
                        {fmtDelta(latestCycle.promotion.newSetDeltas.lossDelta, '', true).text}
                      </span>
                    </div>
                    <div>
                      Acc{' '}
                      <span className={fmtDelta(latestCycle.promotion.newSetDeltas.accDeltaPct, '%').cls}>
                        {fmtDelta(latestCycle.promotion.newSetDeltas.accDeltaPct, '%').text}
                      </span>
                    </div>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
          {latestCycle.promotion.forgettingDetected && (
            <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
              <ShieldAlert className="h-4 w-4 shrink-0 mt-0.5 text-rose-600" aria-hidden="true" />
              <span>{latestCycle.promotion.reasons.join(' ')}</span>
            </div>
          )}
        </section>
      )}

      {/* Step 5: Improvement History & Checkpoint Rollback */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-slate-500" aria-hidden="true" />
            <h3 className="text-sm font-bold text-slate-900">Improvement History &amp; Preserved Checkpoints</h3>
          </div>
          <span className="text-xs text-slate-500 tabular-nums">
            {improvementHistory.length} recorded
          </span>
        </div>

        {improvementHistory.length === 0 ? (
          <p className="text-xs text-slate-500 py-4 text-center">
            No improvement cycles recorded yet. Every run logs dataset references, old/new test metrics, forgetting checks, and a rollback snapshot.
          </p>
        ) : (
          <div className="space-y-2.5">
            {improvementHistory.map((item) => {
              const st = STATUS_LABELS[item.status] ?? STATUS_LABELS.rejected;
              const snap = item.snapshotId
                ? modelSnapshots.find((s) => s.snapshotId === item.snapshotId)
                : undefined;
              return (
                <div
                  key={item.cycleId}
                  className="rounded-lg border border-slate-200 p-3 space-y-2 text-xs"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1.5">
                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                      <span className="font-semibold text-slate-900 truncate">
                        {item.modelName} v{item.baselineVersion} → v{item.candidateVersion}
                      </span>
                      <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${st.cls}`}>
                        {st.label}
                      </span>
                      <span className="text-[11px] text-slate-500">
                        {IMPROVEMENT_METHOD_META[item.method]?.label ?? item.method}
                      </span>
                    </div>
                    <span className="text-[11px] text-slate-400 tabular-nums shrink-0">
                      {new Date(item.completedAt).toLocaleString()}
                    </span>
                  </div>

                  <p className="text-slate-600">{item.notes}</p>

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-500">
                    <div className="flex flex-wrap items-center gap-3 tabular-nums">
                      {item.datasetRef && (
                        <span>
                          Dataset: <strong className="text-slate-700">{item.datasetRef.fingerprint}</strong> (
                          {item.datasetRef.trainCount}t / {item.datasetRef.newTestCount}e)
                        </span>
                      )}
                      {item.promotion?.oldSetDeltas.lossDelta !== null && item.promotion && (
                        <span>
                          Old ΔL:{' '}
                          <span className={fmtDelta(item.promotion.oldSetDeltas.lossDelta, '', true).cls}>
                            {fmtDelta(item.promotion.oldSetDeltas.lossDelta, '', true).text}
                          </span>
                        </span>
                      )}
                      {item.promotion?.newSetDeltas.lossDelta !== null && item.promotion && (
                        <span>
                          New ΔL:{' '}
                          <span className={fmtDelta(item.promotion.newSetDeltas.lossDelta, '', true).cls}>
                            {fmtDelta(item.promotion.newSetDeltas.lossDelta, '', true).text}
                          </span>
                        </span>
                      )}
                    </div>
                    {snap && item.status !== 'rolled-back' && (
                      <button
                        type="button"
                        onClick={() => onRollbackSnapshot(snap, item.cycleId)}
                        className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
                      >
                        <RotateCcw className="h-3 w-3" aria-hidden="true" />
                        Rollback to v{snap.version}
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
