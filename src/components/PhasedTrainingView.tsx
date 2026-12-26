import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  Film,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Loader2,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Trash2,
  XCircle,
} from 'lucide-react';
import {
  MODALITY_STRATEGIES,
  canStartPhase,
  createPhasedTrainingPlan,
  estimatePhasedResources,
  exportPhasedPlanManifest,
  formatGbOrMb,
  formatHoursOrMins,
  getStrategiesForModality,
  preparePhaseDispatchPayload,
  recordPhaseCompleted,
  recordPhaseFailed,
  recordPhasePaused,
  recordPhaseProgress,
  recordPhaseStarted,
  type PhaseDatasetRef,
  type PhasedModality,
  type PhasedTrainingPlan,
} from '../lib/phasedTrainingEngine';
import { GPU_HARDWARE_PROFILES } from '../lib/modelScaling';
import {
  buildGoalDatasetJsonl,
  checkGpuWorkerHealth,
  controlGpuJob,
  formatParamCount,
  pollGpuJobStatus,
  resumeGpuTrainingFromCheckpoint,
  submitGpuTrainingJob,
  submitMultimodalGpuJob,
} from '../lib/gpuWorkerBridge';
import type { DatasetShardManifest } from '../lib/autoShard';
import type { CollectedMediaPack } from '../lib/parallelAgentWorkflow';
import type { GpuWorkerStatus, VerifiedFact } from '../types';
import { downloadTextFile, slugify } from '../lib/exporters';
import { LossChart } from './LossChart';

interface PhasedTrainingViewProps {
  facts: VerifiedFact[];
  datasetManifests: DatasetShardManifest[];
  collectedMediaPack: CollectedMediaPack | null;
  phasedPlans: PhasedTrainingPlan[];
  onChangePhasedPlans: (updater: (prev: PhasedTrainingPlan[]) => PhasedTrainingPlan[]) => void;
  sharedWorkerUrl: string;
  sharedWorkerToken: string;
  onChangeSharedWorkerUrl: (url: string) => void;
  onChangeSharedWorkerToken: (token: string) => void;
}

const MODALITY_META: ReadonlyArray<{
  id: PhasedModality;
  label: string;
  icon: typeof Cpu;
}> = [
  { id: 'text', label: 'Text LLM', icon: Cpu },
  { id: 'image', label: 'Image', icon: ImageIcon },
  { id: 'audio', label: 'Audio', icon: AudioWaveform },
  { id: 'video', label: 'Video', icon: Film },
  { id: 'multimodal', label: 'Multimodal', icon: Layers },
];

export function PhasedTrainingView({
  facts,
  datasetManifests,
  collectedMediaPack,
  phasedPlans,
  onChangePhasedPlans,
  sharedWorkerUrl,
  sharedWorkerToken,
  onChangeSharedWorkerUrl,
  onChangeSharedWorkerToken,
}: PhasedTrainingViewProps) {
  // Builder form state
  const [planName, setPlanName] = useState('SolarCore Phased Run');
  const [modality, setModality] = useState<PhasedModality>('text');
  const [strategyId, setStrategyId] = useState<string>('text-scratch-moderngpt');
  const [gpuProfileId, setGpuProfileId] = useState<string>('t4-16');
  const [phaseCount, setPhaseCount] = useState<number>(4);
  const [totalEpochs, setTotalEpochs] = useState<number>(12);
  const [stepsPerEpoch, setStepsPerEpoch] = useState<number>(25);
  const [batchSize, setBatchSize] = useState<number>(8);
  const [baseLearningRate, setBaseLearningRate] = useState<number>(5e-4);
  const [lrDecayPerPhase, setLrDecayPerPhase] = useState<number>(0.9);
  const [keepAllCheckpoints, setKeepAllCheckpoints] = useState<boolean>(true);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('corpus-facts');
  const [formError, setFormError] = useState<string | null>(null);

  // Worker status & active polling
  const [workerStatus, setWorkerStatus] = useState<GpuWorkerStatus | null>(null);
  const [workerChecking, setWorkerChecking] = useState(false);
  const [workerError, setWorkerError] = useState<string | null>(null);
  const [activeNotice, setActiveNotice] = useState<string | null>(null);
  const [activeError, setActiveError] = useState<string | null>(null);

  const [dispatchingKeys, setDispatchingKeys] = useState<Record<string, boolean>>({});

  const pollTimersRef = useRef<Record<string, number>>({});
  const dispatchingRef = useRef<Set<string>>(new Set());
  const plansRef = useRef<PhasedTrainingPlan[]>(phasedPlans);
  plansRef.current = phasedPlans;

  useEffect(() => {
    const timers = pollTimersRef.current;
    return () => {
      Object.values(timers).forEach((t) => window.clearInterval(t));
    };
  }, []);

  const approvedFacts = useMemo(
    () => facts.filter((f) => f.approved && f.status !== 'conflict'),
    [facts]
  );

  const datasetOptions = useMemo<PhaseDatasetRef[]>(() => {
    const opts: PhaseDatasetRef[] = [
      {
        id: 'corpus-facts',
        label: `Approved Corpus Facts (${approvedFacts.length} rows)`,
        kind: 'corpus-facts',
        itemCount: approvedFacts.length,
        wordOrTokenEstimate: approvedFacts.reduce(
          (sum, f) => sum + f.statement.split(/\s+/).length * 1.4,
          0
        ),
        hash: `corpus_${approvedFacts.length}`,
      },
    ];
    if (collectedMediaPack) {
      const totalMedia =
        collectedMediaPack.images.length +
        collectedMediaPack.audio.length +
        collectedMediaPack.video.length;
      opts.push({
        id: 'collected-media-pack',
        label: `Web Media Pack: ${collectedMediaPack.topic} (${totalMedia} items)`,
        kind: 'media-pack',
        itemCount: totalMedia,
        wordOrTokenEstimate: Math.max(1000, totalMedia * 256),
        hash: `media_${collectedMediaPack.topic.replace(/\s+/g, '_').toLowerCase()}`,
      });
    }
    for (const m of datasetManifests) {
      const shardHash = m.shards
        .map((s) => s.sha256 || s.shardId)
        .filter(Boolean)
        .join(':')
        .slice(0, 64);
      opts.push({
        id: `manifest_${m.datasetId}`,
        label: `Drive Sharded: ${m.originalName} (${m.totalShards} shards)`,
        kind: 'drive-shard',
        itemCount: m.totalShards,
        wordOrTokenEstimate: Math.round(m.originalSizeBytes / 4),
        hash: shardHash || m.datasetId,
      });
    }
    return opts;
  }, [approvedFacts, collectedMediaPack, datasetManifests]);

  const selectedDatasetRef =
    datasetOptions.find((d) => d.id === selectedDatasetId) ?? datasetOptions[0];

  const availableStrategies = useMemo(() => getStrategiesForModality(modality), [modality]);
  const currentStrategy =
    availableStrategies.find((s) => s.id === strategyId) ?? availableStrategies[0];

  const handleSelectModality = (next: PhasedModality) => {
    setModality(next);
    const first = getStrategiesForModality(next)[0];
    if (first) {
      setStrategyId(first.id);
      setTotalEpochs(first.defaultEpochs);
      setBatchSize(first.defaultBatchSize);
      setBaseLearningRate(first.defaultLearningRate);
      setPhaseCount(first.defaultPhaseCount);
      setLrDecayPerPhase(first.defaultLrDecayPerPhase);
    }
  };

  const handleSelectStrategy = (nextId: string) => {
    setStrategyId(nextId);
    const found = MODALITY_STRATEGIES.find((s) => s.id === nextId);
    if (found) {
      setTotalEpochs(found.defaultEpochs);
      setBatchSize(found.defaultBatchSize);
      setBaseLearningRate(found.defaultLearningRate);
      setPhaseCount(found.defaultPhaseCount);
      setLrDecayPerPhase(found.defaultLrDecayPerPhase);
    }
  };

  const liveEstimate = useMemo(
    () =>
      estimatePhasedResources({
        modality,
        strategyId: currentStrategy.id,
        gpuProfileId,
        phaseCount,
        totalEpochs,
        stepsPerEpoch,
        batchSize,
        baseLearningRate,
        datasetTokensOrSamples:
          selectedDatasetRef?.wordOrTokenEstimate ?? selectedDatasetRef?.itemCount ?? 0,
      }),
    [
      modality,
      currentStrategy.id,
      gpuProfileId,
      phaseCount,
      totalEpochs,
      stepsPerEpoch,
      batchSize,
      baseLearningRate,
      selectedDatasetRef,
    ]
  );

  const handleCheckWorker = async () => {
    setWorkerChecking(true);
    setWorkerError(null);
    try {
      const status = await checkGpuWorkerHealth(sharedWorkerUrl, sharedWorkerToken);
      setWorkerStatus(status);
    } catch (err) {
      setWorkerStatus(null);
      setWorkerError(err instanceof Error ? err.message : 'Worker health check failed.');
    } finally {
      setWorkerChecking(false);
    }
  };

  const handleCreatePlan = (e: React.FormEvent) => {
    e.preventDefault();
    setFormError(null);
    try {
      const plan = createPhasedTrainingPlan({
        name: planName,
        phaseCount,
        datasetRef: selectedDatasetRef,
        keepAllCheckpoints,
        autoRunSequential: false,
        config: {
          modality,
          strategyId: currentStrategy.id,
          gpuProfileId,
          totalEpochs: Math.max(phaseCount, totalEpochs),
          stepsPerEpoch,
          batchSize,
          baseLearningRate,
          lrDecayPerPhase,
        },
      });
      onChangePhasedPlans((prev) => [plan, ...prev]);
      setActiveNotice(
        `Created "${plan.name}" (${plan.phaseCount} phases, ${plan.totalTargetEpochs} epochs). Saved in browser storage across sessions.`
      );
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Could not create phased plan.');
    }
  };

  const stopTimer = (planId: string) => {
    const t = pollTimersRef.current[planId];
    if (t !== undefined) {
      window.clearInterval(t);
      delete pollTimersRef.current[planId];
    }
  };

  const dispatchPhase = async (planId: string, phaseNumber: number) => {
    const key = `${planId}:${phaseNumber}`;
    if (dispatchingRef.current.has(key)) return;

    const currentPlan = plansRef.current.find((p) => p.id === planId);
    if (!currentPlan) return;

    setActiveError(null);
    setActiveNotice(null);

    const gate = canStartPhase(currentPlan, phaseNumber);
    if (!gate.allowed) {
      setActiveError(gate.reason || `Cannot start Phase ${phaseNumber}.`);
      return;
    }

    if (!workerStatus?.online) {
      setActiveError(
        `GPU worker is offline. Enter your Colab v4.1 worker URL + Bearer token and click "Check Worker" before starting Phase ${phaseNumber}.`
      );
      return;
    }

    const datasetJsonl = buildGoalDatasetJsonl(approvedFacts, {
      aiName: currentPlan.name,
      aiType: 'domain-expert',
      language: 'English',
      systemPrompt: `Phased training plan ${currentPlan.name} (${currentPlan.modality}).`,
    });

    let descriptor;
    try {
      descriptor = preparePhaseDispatchPayload(currentPlan, phaseNumber, datasetJsonl);
    } catch (err) {
      setActiveError(err instanceof Error ? err.message : 'Could not build phase payload.');
      return;
    }

    dispatchingRef.current.add(key);
    setDispatchingKeys((prev) => ({ ...prev, [key]: true }));
    const startedAtMs = Date.now();
    try {
      let jobId = '';
      if (descriptor.endpoint === '/jobs/resume') {
        const res = await resumeGpuTrainingFromCheckpoint(
          sharedWorkerUrl,
          descriptor.payload.checkpointFilename,
          descriptor.payload.datasetJsonl,
          {
            extraEpochs: descriptor.payload.extraEpochs,
            maxSteps: descriptor.payload.maxSteps,
            learningRate: descriptor.payload.learningRate,
            jobName: descriptor.payload.jobName,
          },
          sharedWorkerToken
        );
        jobId = res.jobId;
      } else if (descriptor.endpoint === '/train') {
        const res = await submitGpuTrainingJob(
          sharedWorkerUrl,
          descriptor.payload as unknown as Parameters<typeof submitGpuTrainingJob>[1],
          sharedWorkerToken
        );
        jobId = res.jobId;
      } else {
        const res = await submitMultimodalGpuJob(
          sharedWorkerUrl,
          sharedWorkerToken,
          descriptor.payload
        );
        jobId = res.jobId;
      }

      onChangePhasedPlans((prev) =>
        prev.map((p) => {
          if (p.id !== planId) return p;
          const phaseNow = p.phases.find((ph) => ph.phaseNumber === phaseNumber);
          if (phaseNow?.status === 'running') return p;
          try {
            return recordPhaseStarted(p, phaseNumber, jobId, descriptor.resumeFrom);
          } catch {
            return p;
          }
        })
      );
      setActiveNotice(
        `Dispatched ${currentPlan.name} Phase ${phaseNumber}/${currentPlan.phaseCount} (job ${jobId})` +
          (descriptor.resumeFrom ? ` resuming from ${descriptor.resumeFrom}.` : '.')
      );

      stopTimer(planId);
      const tick = async () => {
        try {
          const st = await pollGpuJobStatus(sharedWorkerUrl, jobId, sharedWorkerToken);
          const elapsedSec = Math.round((Date.now() - startedAtMs) / 1000);
          const ckptName =
            st.checkpointFilename ||
            (st.checkpointPath ? st.checkpointPath.split(/[\\/]/).pop() : undefined);

          if (st.status === 'completed') {
            stopTimer(planId);
            const stepsDone = st.step ?? 0;
            const lossVal = st.trainLoss;
            if (!ckptName || stepsDone <= 0 || typeof lossVal !== 'number') {
              onChangePhasedPlans((prev) =>
                prev.map((p) =>
                  p.id === planId
                    ? recordPhaseFailed(
                        p,
                        phaseNumber,
                        'Worker reported completed without verified checkpoint or training steps — refusing to mark phase complete.'
                      )
                    : p
                )
              );
              return;
            }
            const ckptRef = {
              filename: ckptName,
              path: st.checkpointPath,
              sha256: st.checkpointSha256 ?? null,
              savedAt: new Date().toISOString(),
              modality: currentPlan.modality,
              epochCompleted: st.epoch ?? 0,
              globalStepCompleted: stepsDone,
              paramCount: st.paramCount,
              tokenizerFingerprint: st.tokenizerFingerprint,
              resumedFrom: st.resumedFrom,
            };

            onChangePhasedPlans((prev) =>
              prev.map((p) => {
                if (p.id !== planId) return p;
                try {
                  return recordPhaseCompleted(p, phaseNumber, {
                    actualEpochsCompleted: st.epoch ?? currentPlan.phases[phaseNumber - 1]?.targetEpochs ?? 1,
                    actualStepsCompleted: stepsDone,
                    finalTrainLoss: lossVal,
                    finalValLoss: st.valLoss,
                    bestValLoss: st.bestValLoss,
                    valPerplexity: st.valPerplexity,
                    valTop1Accuracy: st.valTop1Accuracy,
                    elapsedSec,
                    checkpointRef: ckptRef,
                    lossHistory: st.lossHistory,
                  });
                } catch (completionErr) {
                  return recordPhaseFailed(
                    p,
                    phaseNumber,
                    completionErr instanceof Error ? completionErr.message : 'Phase completion validation failed.'
                  );
                }
              })
            );

            // Auto-advance sequentially ONLY if enabled and worker truly completed Phase N with checkpoint
            const latestPlan = plansRef.current.find((p) => p.id === planId);
            if (latestPlan?.autoRunSequential && phaseNumber < latestPlan.phaseCount) {
              window.setTimeout(() => void dispatchPhase(planId, phaseNumber + 1), 1200);
            }
            return;
          }

          if (st.status === 'paused') {
            stopTimer(planId);
            onChangePhasedPlans((prev) =>
              prev.map((p) =>
                p.id === planId
                  ? recordPhasePaused(p, phaseNumber, st.message || 'Paused at checkpoint boundary.')
                  : p
              )
            );
            return;
          }

          if (st.status === 'failed' || st.status === 'cancelled') {
            stopTimer(planId);
            onChangePhasedPlans((prev) =>
              prev.map((p) =>
                p.id === planId
                  ? recordPhaseFailed(
                      p,
                      phaseNumber,
                      st.error || st.message || `Worker job ${st.status}.`,
                      st.status === 'cancelled'
                    )
                  : p
              )
            );
            return;
          }

          onChangePhasedPlans((prev) =>
            prev.map((p) =>
              p.id === planId
                ? recordPhaseProgress(p, phaseNumber, {
                    completedEpochs: st.epoch,
                    completedSteps: st.step,
                    trainLoss: st.trainLoss,
                    valLoss: st.valLoss,
                    bestValLoss: st.bestValLoss,
                    valPerplexity: st.valPerplexity,
                    valTop1Accuracy: st.valTop1Accuracy,
                    elapsedSec,
                    lossHistory: st.lossHistory,
                    checkpointRef: ckptName
                      ? {
                          filename: ckptName,
                          path: st.checkpointPath,
                          sha256: st.checkpointSha256 ?? null,
                          savedAt: new Date().toISOString(),
                          modality: currentPlan.modality,
                          epochCompleted: st.epoch ?? 0,
                          globalStepCompleted: st.step ?? 0,
                          paramCount: st.paramCount,
                          tokenizerFingerprint: st.tokenizerFingerprint,
                          resumedFrom: st.resumedFrom,
                        }
                      : undefined,
                  })
                : p
            )
          );
        } catch (err) {
          stopTimer(planId);
          onChangePhasedPlans((prev) =>
            prev.map((p) =>
              p.id === planId
                ? recordPhaseFailed(
                    p,
                    phaseNumber,
                    `Connection lost while polling: ${err instanceof Error ? err.message : 'Worker unreachable'}. Reconnect to resume.`,
                    true
                  )
                : p
            )
          );
        }
      };

      void tick();
      pollTimersRef.current[planId] = window.setInterval(() => void tick(), 2500);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'GPU worker unreachable.';
      setActiveError(
        `Could not start Phase ${phaseNumber}: ${msg}. Phase remains unstarted — no placeholder completion recorded.`
      );
      onChangePhasedPlans((prev) =>
        prev.map((p) =>
          p.id === planId ? recordPhaseFailed(p, phaseNumber, msg, true) : p
        )
      );
    } finally {
      dispatchingRef.current.delete(key);
      setDispatchingKeys((prev) => {
        if (!prev[key]) return prev;
        const next = { ...prev };
        delete next[key];
        return next;
      });
    }
  };

  const handlePausePhase = async (plan: PhasedTrainingPlan, phaseNumber: number) => {
    const phase = plan.phases.find((p) => p.phaseNumber === phaseNumber);
    if (!phase?.workerJobId) return;
    try {
      await controlGpuJob(sharedWorkerUrl, phase.workerJobId, 'pause', sharedWorkerToken);
      stopTimer(plan.id);
      onChangePhasedPlans((prev) =>
        prev.map((p) =>
          p.id === plan.id
            ? recordPhasePaused(p, phaseNumber, 'Paused by user. Resume anytime from saved checkpoint.')
            : p
        )
      );
    } catch (err) {
      setActiveError(err instanceof Error ? err.message : 'Pause request failed.');
    }
  };

  const handleCancelPhase = async (plan: PhasedTrainingPlan, phaseNumber: number) => {
    const phase = plan.phases.find((p) => p.phaseNumber === phaseNumber);
    if (!phase?.workerJobId) return;
    try {
      await controlGpuJob(sharedWorkerUrl, phase.workerJobId, 'cancel', sharedWorkerToken);
      stopTimer(plan.id);
      onChangePhasedPlans((prev) =>
        prev.map((p) =>
          p.id === plan.id
            ? recordPhaseFailed(p, phaseNumber, 'Cancelled by user. Last checkpoint retained.', true)
            : p
        )
      );
    } catch (err) {
      setActiveError(err instanceof Error ? err.message : 'Cancel request failed.');
    }
  };

  return (
    <div className="space-y-6">
      {/* Header & Shared Colab Worker Connection */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-xl sm:text-2xl font-bold text-slate-900">
              Phased Training Engine
            </h1>
            <p className="text-xs text-slate-600 max-w-2xl leading-relaxed">
              Split long Text, Image, Audio, Video, or Multimodal training runs into resumable,
              checkpoint-chained phases persisted across multiple days. Every phase requires real
              worker training and a verified checkpoint before advancing.
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-[11px] text-slate-700 shrink-0">
            <p className="font-semibold text-slate-900">
              {workerStatus?.online
                ? `Connected: ${workerStatus.gpuName}`
                : 'GPU Worker: Offline'}
            </p>
            <p className="text-slate-500 mt-0.5 tabular-nums">
              {workerStatus?.online
                ? `${workerStatus.device} · ${workerStatus.vramFreeGb ?? workerStatus.vramGb ?? '?'} GB VRAM`
                : 'Connect Colab v4.1 worker to execute real phases'}
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 pt-2 border-t border-slate-100">
          <input
            type="url"
            aria-label="Colab worker URL"
            value={sharedWorkerUrl}
            onChange={(e) => onChangeSharedWorkerUrl(e.target.value)}
            placeholder="https://...trycloudflare.com"
            className="md:col-span-5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
          />
          <input
            type="password"
            aria-label="Colab worker Bearer token"
            value={sharedWorkerToken}
            onChange={(e) => onChangeSharedWorkerToken(e.target.value)}
            placeholder="Worker Access Token (mf_..., RAM only)"
            className="md:col-span-5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
          />
          <button
            type="button"
            disabled={workerChecking}
            onClick={handleCheckWorker}
            className="md:col-span-2 inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
          >
            {workerChecking ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            Check Worker
          </button>
        </div>

        {workerError && (
          <p role="alert" className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
            {workerError}
          </p>
        )}
      </section>

      {/* Builder + Live Honest Compute & VRAM Estimator */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <form
          onSubmit={handleCreatePlan}
          className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4"
        >
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1">
            <h2 className="text-base font-bold text-slate-900">Create New Phased Plan</h2>
            <span className="text-[11px] font-mono text-slate-500">
              {currentStrategy.engineType}
            </span>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {MODALITY_META.map((m) => {
              const Icon = m.icon;
              const active = modality === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => handleSelectModality(m.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
                    active
                      ? 'border-blue-600 bg-blue-50 text-blue-800'
                      : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                  {m.label}
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="phase-plan-name" className="block text-xs font-semibold text-slate-700 mb-1">
                Plan Name
              </label>
              <input
                id="phase-plan-name"
                type="text"
                value={planName}
                onChange={(e) => setPlanName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
            </div>
            <div>
              <label htmlFor="phase-strategy" className="block text-xs font-semibold text-slate-700 mb-1">
                Training Strategy
              </label>
              <select
                id="phase-strategy"
                value={currentStrategy.id}
                onChange={(e) => handleSelectStrategy(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
              >
                {availableStrategies.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="phase-gpu" className="block text-xs font-semibold text-slate-700 mb-1">
                Target GPU Hardware
              </label>
              <select
                id="phase-gpu"
                value={gpuProfileId}
                onChange={(e) => setGpuProfileId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
              >
                {GPU_HARDWARE_PROFILES.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="phase-dataset" className="block text-xs font-semibold text-slate-700 mb-1">
                Dataset Reference
              </label>
              <select
                id="phase-dataset"
                value={selectedDatasetRef?.id || 'corpus-facts'}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
              >
                {datasetOptions.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div>
              <label htmlFor="phase-count" className="block text-xs font-semibold text-slate-700 mb-1">
                Phases
              </label>
              <input
                id="phase-count"
                type="number"
                min={1}
                max={24}
                value={phaseCount}
                onChange={(e) => setPhaseCount(Math.max(1, Math.min(24, Number(e.target.value) || 1)))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="phase-epochs" className="block text-xs font-semibold text-slate-700 mb-1">
                Total Epochs
              </label>
              <input
                id="phase-epochs"
                type="number"
                min={phaseCount}
                max={200}
                value={Math.max(phaseCount, totalEpochs)}
                onChange={(e) => setTotalEpochs(Math.max(phaseCount, Math.min(200, Number(e.target.value) || phaseCount)))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="phase-steps-epoch" className="block text-xs font-semibold text-slate-700 mb-1">
                Steps / Epoch
              </label>
              <input
                id="phase-steps-epoch"
                type="number"
                min={1}
                max={5000}
                value={stepsPerEpoch}
                onChange={(e) => setStepsPerEpoch(Math.max(1, Math.min(5000, Number(e.target.value) || 1)))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="phase-batch" className="block text-xs font-semibold text-slate-700 mb-1">
                Batch Size
              </label>
              <input
                id="phase-batch"
                type="number"
                min={1}
                max={128}
                value={batchSize}
                onChange={(e) => setBatchSize(Math.max(1, Math.min(128, Number(e.target.value) || 1)))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono tabular-nums"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={keepAllCheckpoints}
                onChange={(e) => setKeepAllCheckpoints(e.target.checked)}
                className="rounded border-slate-300"
              />
              Keep all phase checkpoints (for rollback across days)
            </label>
            <button
              type="submit"
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              Create Phased Plan
            </button>
          </div>

          <p className="text-[11px] text-slate-500 leading-relaxed">
            {currentStrategy.description} {currentStrategy.recommendedNotes}
          </p>

          {formError && (
            <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
              {formError}
            </p>
          )}
        </form>

        {/* Honest Resource & Compute Conservation Card */}
        <aside className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-bold text-slate-900">
              Pre-Flight Compute &amp; Storage
            </h2>
            <span className="text-xs font-mono tabular-nums text-slate-600">
              {formatParamCount(liveEstimate.parameterCount)} params
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs tabular-nums">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-slate-500">Peak VRAM Estimate</p>
              <p className="text-lg font-bold font-mono text-slate-900 mt-0.5">
                {liveEstimate.peakVramGb.toFixed(2)} GB
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                {liveEstimate.compatible ? 'Fits target GPU' : 'Exceeds VRAM'}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-slate-500">Storage Needed</p>
              <p className="text-lg font-bold font-mono text-slate-900 mt-0.5">
                {formatGbOrMb(
                  keepAllCheckpoints ? liveEstimate.keepAllStorageGb : liveEstimate.rollingStorageGb
                )}
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5">
                {formatGbOrMb(liveEstimate.singleCheckpointGb)} / ckpt
              </p>
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 p-3 text-xs space-y-1.5 tabular-nums">
            <div className="flex justify-between">
              <span className="text-slate-600">Weights / Grads / Optimizer</span>
              <span className="font-mono text-slate-900">
                {liveEstimate.weightMemoryGb.toFixed(2)} / {liveEstimate.gradientMemoryGb.toFixed(2)} / {liveEstimate.optimizerMemoryGb.toFixed(2)} GB
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-600">Activations + CUDA overhead</span>
              <span className="font-mono text-slate-900">
                {(liveEstimate.activationMemoryGb + liveEstimate.cudaOverheadGb).toFixed(2)} GB
              </span>
            </div>
            <div className="flex justify-between border-t border-slate-100 pt-1.5">
              <span className="text-slate-600">Unphased compute time</span>
              <span className="font-mono text-slate-900">
                {formatHoursOrMins(liveEstimate.unphasedTotalHours)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-600">Phased total (+I/O overhead)</span>
              <span className="font-mono font-semibold text-slate-900">
                {formatHoursOrMins(liveEstimate.totalHoursWithOverhead)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-600">Average per phase ({phaseCount}×)</span>
              <span className="font-mono text-slate-700">
                {formatHoursOrMins(liveEstimate.perPhaseAvgHours)}
              </span>
            </div>
          </div>

          <p className="text-[11px] text-slate-700 bg-slate-50 border border-slate-200 rounded-lg p-3 leading-relaxed">
            <strong>Compute honesty:</strong> {liveEstimate.computeConservationNote}
          </p>

          {liveEstimate.blockers.map((b) => (
            <p key={b} className="flex items-start gap-1.5 text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-2.5">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{b}</span>
            </p>
          ))}
          {liveEstimate.warnings.map((w) => (
            <p key={w} className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2.5">
              {w}
            </p>
          ))}
        </aside>
      </div>

      {activeNotice && (
        <p className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-4 py-2.5">
          {activeNotice}
        </p>
      )}
      {activeError && (
        <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-4 py-2.5">
          {activeError}
        </p>
      )}

      {/* Saved Multi-Day Phased Plans */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-slate-900">
            Saved Phased Training Plans ({phasedPlans.length})
          </h2>
          <span className="text-xs text-slate-500">
            Persisted in IndexedDB across reloads &amp; multiple days
          </span>
        </div>

        {phasedPlans.length === 0 ? (
          <div className="bg-white border border-dashed border-slate-300 rounded-xl p-8 text-center space-y-1.5">
            <HardDrive className="h-6 w-6 text-slate-400 mx-auto" aria-hidden="true" />
            <p className="text-sm font-semibold text-slate-700">No phased plans yet</p>
            <p className="text-xs text-slate-500">
              Create a plan above to break Text, Image, Audio, Video, or Multimodal training into resumable checkpointed phases.
            </p>
          </div>
        ) : (
          phasedPlans.map((plan) => {
            const pct = plan.totalTargetEpochs > 0
              ? Math.min(100, Math.round((plan.cumulativeCompletedEpochs / plan.totalTargetEpochs) * 100))
              : 0;
            const activePhase = plan.phases.find(
              (p) => p.metrics.lossHistory && p.metrics.lossHistory.length > 0 && p.status === 'running'
            );

            return (
              <article
                key={plan.id}
                className="bg-white border border-slate-200 rounded-xl p-5 space-y-4"
              >
                <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3 border-b border-slate-100 pb-3">
                  <div className="space-y-1 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <h3 className="text-sm font-bold text-slate-900 truncate">{plan.name}</h3>
                      <span className="text-[11px] font-mono text-slate-600 uppercase">
                        {plan.modality}
                      </span>
                      <span className="text-[11px] font-semibold text-slate-700 capitalize">
                        · {plan.status}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 tabular-nums">
                      {plan.cumulativeCompletedEpochs}/{plan.totalTargetEpochs} epochs ·{' '}
                      {plan.cumulativeCompletedSteps}/{plan.totalTargetSteps} steps ·{' '}
                      Dataset: <strong className="text-slate-800">{plan.datasetRef.label}</strong>
                    </p>
                    {plan.latestCheckpoint && (
                      <p className="text-[11px] font-mono text-slate-500 break-all">
                        Latest ckpt: {plan.latestCheckpoint.filename}
                        {plan.latestCheckpoint.sha256
                          ? ` (${plan.latestCheckpoint.sha256.slice(0, 10)})`
                          : ''}
                      </p>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-700 cursor-pointer whitespace-nowrap mr-1">
                      <input
                        type="checkbox"
                        checked={plan.autoRunSequential}
                        onChange={(e) =>
                          onChangePhasedPlans((prev) =>
                            prev.map((p) =>
                              p.id === plan.id
                                ? { ...p, autoRunSequential: e.target.checked }
                                : p
                            )
                          )
                        }
                        className="rounded border-slate-300"
                      />
                      Auto-chain phases
                    </label>
                    <button
                      type="button"
                      onClick={() =>
                        downloadTextFile(
                          exportPhasedPlanManifest(plan),
                          `mf-phased-${slugify(plan.name)}.json`,
                          'application/json'
                        )
                      }
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                    >
                      <Download className="h-3 w-3" /> Export JSON
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        stopTimer(plan.id);
                        onChangePhasedPlans((prev) => prev.filter((p) => p.id !== plan.id));
                      }}
                      aria-label={`Delete plan ${plan.name}`}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-200 p-1.5 text-slate-500 hover:text-red-600 hover:bg-red-50"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Overall progress bar */}
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] font-mono text-slate-600 tabular-nums">
                    <span>Overall Progress</span>
                    <span>{pct}%</span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                    <div
                      className="h-full bg-blue-600 transition-all"
                      style={{ width: `${Math.max(0, pct)}%` }}
                    />
                  </div>
                </div>

                {activePhase?.metrics.lossHistory && (
                  <LossChart
                    points={activePhase.metrics.lossHistory.map((pt, i) => ({
                      step: pt.step ?? i + 1,
                      epoch: pt.epoch ?? 1,
                      loss: pt.trainLoss,
                      perplexity: Math.exp(Math.min(8, pt.trainLoss)),
                    }))}
                    height={110}
                  />
                )}

                {/* Phase Timeline */}
                <div className="divide-y divide-slate-200 border border-slate-200 rounded-lg overflow-hidden">
                  {plan.phases.map((phase) => {
                    const gate = canStartPhase(plan, phase.phaseNumber);
                    const isRunning = phase.status === 'running';
                    const isCompleted = phase.status === 'completed';
                    return (
                      <div
                        key={phase.phaseNumber}
                        className="p-3.5 flex flex-col md:flex-row md:items-center justify-between gap-3 text-xs bg-white"
                      >
                        <div className="space-y-1 min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            {isCompleted && (
                              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
                            )}
                            {isRunning && (
                              <Loader2 className="h-3.5 w-3.5 text-blue-600 animate-spin shrink-0" />
                            )}
                            {(phase.status === 'failed' || phase.status === 'interrupted') && (
                              <XCircle className="h-3.5 w-3.5 text-red-600 shrink-0" />
                            )}
                            {phase.status === 'paused' && (
                              <Pause className="h-3.5 w-3.5 text-amber-600 shrink-0" />
                            )}
                            <span className="font-bold text-slate-900">{phase.label}</span>
                            <span className="text-[11px] font-mono text-slate-500 capitalize">
                              {phase.status}
                            </span>
                            <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                              · {phase.completedEpochs}/{phase.targetEpochs} ep · LR {phase.learningRate}
                            </span>
                          </div>
                          <p className="text-[11px] text-slate-600 truncate">
                            <Database className="inline h-3 w-3 mr-1 text-slate-400" aria-hidden="true" />
                            {phase.datasetRef.label}
                            {phase.metrics.finalTrainLoss !== undefined
                              ? ` · loss ${phase.metrics.finalTrainLoss.toFixed(4)}`
                              : ''}
                            {phase.checkpointRef ? ` · ckpt ${phase.checkpointRef.filename}` : ''}
                          </p>
                          {phase.resumedFromCheckpoint && (
                            <p className="text-[11px] font-mono text-slate-500 truncate">
                              Resumed from: {phase.resumedFromCheckpoint}
                            </p>
                          )}
                          {phase.error && (
                            <p className="text-[11px] text-red-700">{phase.error}</p>
                          )}
                        </div>
                        <div className="flex items-center gap-2 shrink-0">
                          {isRunning ? (
                            <>
                              <button
                                type="button"
                                onClick={() => void handlePausePhase(plan, phase.phaseNumber)}
                                className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1.5 text-[11px] font-semibold text-amber-800 hover:bg-amber-100 whitespace-nowrap"
                              >
                                <Pause className="h-3 w-3" /> Pause
                              </button>
                              <button
                                type="button"
                                onClick={() => void handleCancelPhase(plan, phase.phaseNumber)}
                                className="inline-flex items-center gap-1 rounded-lg border border-red-200 px-2.5 py-1.5 text-[11px] font-semibold text-red-700 hover:bg-red-50 whitespace-nowrap"
                              >
                                Cancel
                              </button>
                            </>
                          ) : isCompleted ? (
                            <span className="text-[11px] font-semibold text-emerald-700 whitespace-nowrap">
                              Verified
                            </span>
                          ) : (
                            <button
                              type="button"
                              disabled={!gate.allowed || Boolean(dispatchingKeys[`${plan.id}:${phase.phaseNumber}`])}
                              title={gate.allowed ? undefined : gate.reason}
                              onClick={() => void dispatchPhase(plan.id, phase.phaseNumber)}
                              className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-slate-800 disabled:opacity-40 whitespace-nowrap"
                            >
                              {dispatchingKeys[`${plan.id}:${phase.phaseNumber}`] ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : (
                                <Play className="h-3 w-3" />
                              )}
                              {dispatchingKeys[`${plan.id}:${phase.phaseNumber}`]
                                ? 'Starting...'
                                : phase.status === 'paused' || phase.status === 'interrupted'
                                  ? 'Resume Phase'
                                  : 'Start Phase'}
                            </button>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </article>
            );
          })
        )}
      </section>
    </div>
  );
}
