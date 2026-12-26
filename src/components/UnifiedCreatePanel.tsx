import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Clock,
  Cpu,
  Download,
  Film,
  Globe,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Loader2,
  MessageSquareText,
  Mic,
  PauseCircle,
  Play,
  RotateCcw,
  Send,
  Sparkles,
  Zap,
} from 'lucide-react';
import type { LossPoint, SavedModel, SourceId, StorageAccount, VerifiedFact } from '../types';
import {
  buildDeterministicParallelPlan,
  evaluateMediaPackReadiness,
  normalizeMediaLabel,
  type CollectedMediaItem,
  type CollectedMediaPack,
  type MediaModality,
} from '../lib/parallelAgentWorkflow';
import {
  prepareImprovementDataset,
  identifyCapabilityGaps,
  type ImprovementCycleRecord,
} from '../lib/continuousImprovementEngine';
import {
  buildTrainingSamples,
  NeuralLanguageModel,
  splitTrainValSamples,
  WordTokenizer,
} from '../lib/neuralEngine';
import { measureRepetitionRatio } from '../lib/evalLab';
import {
  preparePhaseDispatchPayload,
  recordPhaseStarted,
  type PhasedModality,
  type PhasedTrainingPlan,
} from '../lib/phasedTrainingEngine';
import {
  controlGpuJob,
  formatParamCount,
  generateMediaOnWorker,
  pollGpuJobStatus,
  submitGpuTrainingJob,
  submitMultimodalGpuJob,
  type GeneratedMediaResponse,
  type GpuTrainPayload,
} from '../lib/gpuWorkerBridge';
import {
  buildUnifiedPhasedPlan,
  computeUnifiedOverallProgress,
  createInitialUnifiedRun,
  deriveAiNameFromDescription,
  evaluateUnifiedFeasibility,
  humanizeErrorMessage,
  selectDefaultArchitectureForModality,
  summarizeGapAnalysis,
  UNIFIED_MODALITIES,
  updateUnifiedStage,
  type UnifiedCreationRun,
} from '../lib/unifiedCreationEngine';
import {
  createUncheckedGpuHealth,
  deriveGpuWorkerBadge,
  deriveUnifiedRunBadgeStatus,
  EXECUTION_STATUS_META,
  MODALITY_TASK_OPTIONS,
  type GpuHealthState,
} from '../lib/workspaceStatus';
import {
  BEGINNER_TEMPLATES,
  buildHonestTrainingVerdict,
  explainGpuTrainingError,
  type BeginnerTemplate,
} from '../lib/autoStudioHelpers';
import {
  EMPTY_LIVE_TELEMETRY,
  LiveTrainingWorkbench,
  type LiveTrainingTelemetry,
} from './LiveTrainingWorkbench';
import { estimateBytes } from '../lib/verifier';

interface UnifiedCreatePanelProps {
  accounts: StorageAccount[];
  facts: VerifiedFact[];
  unifiedRuns: UnifiedCreationRun[];
  phasedPlans: PhasedTrainingPlan[];
  sharedWorkerUrl: string;
  sharedWorkerToken: string;
  gpuHealth?: GpuHealthState;
  onOpenGpuSettings?: () => void;
  onSaveUnifiedRun: (run: UnifiedCreationRun) => void;
  onAddPhasedPlan: (plan: PhasedTrainingPlan) => void;
  onMergeFacts: (incoming: VerifiedFact[], label: string) => void;
  onUpdateMediaPack: (pack: CollectedMediaPack) => void;
  onSaveTextModel: (model: SavedModel) => void;
  onRecordImprovementNotice?: (cycle: ImprovementCycleRecord) => void;
  onOpenPhasedEngine: () => void;
  onOpenImprovement: () => void;
  onOpenLibrary?: () => void;
  onOpenRunModel: (modelId: string) => void;
  onOpenAdvancedMode: () => void;
}

const MODALITY_ICONS: Record<PhasedModality, typeof MessageSquareText> = {
  text: MessageSquareText,
  image: ImageIcon,
  audio: Mic,
  video: Film,
  multimodal: Layers,
};

interface PreparedCollectionState {
  done: boolean;
  topicUsed: string;
  collectedFacts: VerifiedFact[];
  acceptedFacts: VerifiedFact[];
  collectedImages: CollectedMediaItem[];
  collectedAudio: CollectedMediaItem[];
  collectedVideo: CollectedMediaItem[];
  mediaPack: CollectedMediaPack | null;
  warnings: string[];
  validationSummary: string;
  datasetFingerprint?: string;
  duplicateCount: number;
  acceptedCount: number;
  rejectedCount: number;
  partialMetadataCount: number;
  mediaReadinessMessage?: string;
}

function nowStamp(): string {
  return new Date().toLocaleTimeString([], { hour12: false });
}

export function UnifiedCreatePanel({
  accounts,
  facts,
  unifiedRuns,
  phasedPlans,
  sharedWorkerUrl,
  sharedWorkerToken,
  gpuHealth,
  onOpenGpuSettings,
  onSaveUnifiedRun,
  onAddPhasedPlan,
  onMergeFacts,
  onUpdateMediaPack,
  onSaveTextModel,
  onOpenPhasedEngine,
  onOpenImprovement,
  onOpenLibrary,
  onOpenRunModel,
  onOpenAdvancedMode,
}: UnifiedCreatePanelProps) {
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [customAiName, setCustomAiName] = useState('');
  const [description, setDescription] = useState('');
  const [modality, setModality] = useState<PhasedModality>('text');
  const [selectedTask, setSelectedTask] = useState<string>(MODALITY_TASK_OPTIONS.text[0].id);
  const [gpuProfileId, setGpuProfileId] = useState<string>('t4-16');

  const [collecting, setCollecting] = useState(false);
  const [collectionState, setCollectionState] = useState<PreparedCollectionState | null>(null);
  const [customNotes, setCustomNotes] = useState('');

  const [training, setTraining] = useState(false);
  const [baseModelChoice, setBaseModelChoice] = useState<
    'Qwen/Qwen2.5-0.5B-Instruct' | 'Qwen/Qwen2.5-1.5B-Instruct' | 'scratch-mini'
  >('Qwen/Qwen2.5-0.5B-Instruct');
  const [activeRun, setActiveRun] = useState<UnifiedCreationRun | null>(null);
  const [telemetry, setTelemetry] = useState<LiveTrainingTelemetry>(EMPTY_LIVE_TELEMETRY);
  const [formError, setFormError] = useState<string | null>(null);

  // Live post-training text inference tester
  const trainedBrowserEngineRef = useRef<NeuralLanguageModel | null>(null);
  const [lastTrainedOnGpu, setLastTrainedOnGpu] = useState(false);
  const [testPrompt, setTestPrompt] = useState('');
  const [testTemperature, setTestTemperature] = useState(0.55);
  const [testReply, setTestReply] = useState<string | null>(null);
  const [testBusy, setTestBusy] = useState(false);
  const [testError, setTestError] = useState<string | null>(null);

  // Live media generation tester (real Colab GPU only)
  const [genPrompt, setGenPrompt] = useState('');
  const [genLoading, setGenLoading] = useState(false);
  const [genResult, setGenResult] = useState<GeneratedMediaResponse | null>(null);
  const [genError, setGenError] = useState<string | null>(null);

  // Control refs for Pause / Stop & polling
  const browserPausedRef = useRef(false);
  const browserStoppedRef = useRef(false);
  const activeGpuJobRef = useRef<string | null>(null);
  const pollTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearTimeout(pollTimerRef.current);
      }
      browserStoppedRef.current = true;
    };
  }, []);

  const effectiveGpuHealth = gpuHealth ?? createUncheckedGpuHealth(sharedWorkerUrl);
  const gpuBadge = deriveGpuWorkerBadge(effectiveGpuHealth);
  const isCpuOnlyColab = gpuBadge.isConnected && effectiveGpuHealth.info?.device !== 'cuda';
  const taskOptions = MODALITY_TASK_OPTIONS[modality];
  const activeTaskObj = taskOptions.find((t) => t.id === selectedTask) ?? taskOptions[0];
  const isGenerativeMediaTask =
    (modality === 'image' && (activeTaskObj.id === 'text-to-image' || activeTaskObj.id === 'style-lora')) ||
    (modality === 'audio' && (activeTaskObj.id === 'text-to-audio' || activeTaskObj.id === 'voice-tts')) ||
    (modality === 'video' && (activeTaskObj.id === 'text-to-video' || activeTaskObj.id === 'image-to-video'));
  const resolvedAiName =
    customAiName.trim() || deriveAiNameFromDescription(description || activeTaskObj.label, modality);

  const previewArch = useMemo(
    () =>
      selectDefaultArchitectureForModality({
        modality,
        task: activeTaskObj.id,
        description: description || `${modality} ${activeTaskObj.label}`,
        gpuProfileId,
      }),
    [modality, activeTaskObj.id, description, activeTaskObj.label, gpuProfileId]
  );

  const previewFeasibility = useMemo(
    () =>
      evaluateUnifiedFeasibility({
        architecture: previewArch,
        gpuProfileId,
        datasetItemCount: Math.max(
          120,
          (collectionState?.acceptedFacts.length ?? facts.length) * 18 +
            ((collectionState?.collectedImages.length ?? 0) +
              (collectionState?.collectedAudio.length ?? 0) +
              (collectionState?.collectedVideo.length ?? 0)) *
              10
        ),
      }),
    [previewArch, gpuProfileId, facts.length, collectionState]
  );

  const savedResumableRun = useMemo(
    () =>
      unifiedRuns.find(
        (r) =>
          r.phasedPlanId &&
          phasedPlans.some(
            (p) => p.id === r.phasedPlanId && p.phases.some((ph) => ph.status !== 'completed')
          )
      ) ?? null,
    [unifiedRuns, phasedPlans]
  );

  const commitRun = (next: UnifiedCreationRun) => {
    setActiveRun(next);
    onSaveUnifiedRun(next);
  };

  const appendLog = (msg: string) => {
    setTelemetry((prev) => ({
      ...prev,
      logs: [...prev.logs.slice(-39), `[${nowStamp()}] ${msg}`],
    }));
  };

  const applyTemplate = (tpl: BeginnerTemplate) => {
    setModality(tpl.modality);
    const validTask =
      MODALITY_TASK_OPTIONS[tpl.modality].find((t) => t.id === tpl.taskId) ??
      MODALITY_TASK_OPTIONS[tpl.modality][0];
    setSelectedTask(validTask.id);
    setCustomAiName(tpl.aiName);
    setDescription(tpl.description);
    setGenPrompt(tpl.starterPrompt);
    setTestPrompt(tpl.starterPrompt);
    setCollectionState(null);
    setFormError(null);
  };

  const handleGoToStep2 = () => {
    if (description.trim().length < 3) {
      setFormError('Describe what your AI should do — or tap any Starter Template above.');
      return;
    }
    setFormError(null);
    setStep(2);
  };

  // Core data collection helper (reused by Step 2 button AND 1-Click Auto-Build)
  const executeCollection = async (cleanDesc: string): Promise<{
    run: UnifiedCreationRun;
    prepared: PreparedCollectionState;
  }> => {
    setCollecting(true);
    let run = createInitialUnifiedRun({
      description: cleanDesc,
      modality,
      task: activeTaskObj.label,
      gpuProfileId,
      aiName: resolvedAiName,
    });
    run = updateUnifiedStage(run, 'planning', {
      status: 'running',
      progress: 40,
      summary: 'Planning search topics and open data sources...',
    });
    commitRun(run);
    appendLog(`Planning ${modality} collection for "${cleanDesc}"`);

    const targetMods: MediaModality[] =
      modality === 'multimodal' ? ['image', 'audio', 'text'] : [modality];
    let planResult = buildDeterministicParallelPlan(cleanDesc, targetMods);
    try {
      const res = await fetch('/api/agents/plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic: cleanDesc, modalities: targetMods }),
      });
      if (res.ok) {
        const data = (await res.json()) as { plan?: typeof planResult };
        if (data.plan?.queries) planResult = data.plan;
      }
    } catch {
      // Deterministic local planner works free without external keys
    }

    run = updateUnifiedStage(run, 'planning', {
      status: 'completed',
      progress: 100,
      summary: `Search topic ready: "${planResult.queries.text || cleanDesc}".`,
    });
    run = updateUnifiedStage(run, 'collecting', {
      status: 'running',
      progress: 30,
      summary: `Fetching real open ${modality} data from internet sources...`,
    });
    commitRun(run);
    appendLog(`[Planner Agent] Search query ready: "${planResult.queries.text || cleanDesc}"`);
    appendLog(`[Collector Agent] Querying open sources (Wikipedia, OpenAlex, arXiv, web)...`);

    let collectedFacts: VerifiedFact[] = [];
    const collectedImages: CollectedMediaItem[] = [];
    const collectedAudio: CollectedMediaItem[] = [];
    const collectedVideo: CollectedMediaItem[] = [];
    const warnings: string[] = [];

    const wantsText = modality === 'text' || modality === 'multimodal';
    const wantsImage = modality === 'image' || modality === 'multimodal';
    const wantsAudio = modality === 'audio' || modality === 'multimodal';
    const wantsVideo = modality === 'video';
    const tasks: Array<Promise<void>> = [];

    if (wantsText) {
      tasks.push(
        (async () => {
          try {
            const rawQuery = planResult.queries.text || cleanDesc;
            const stopWords = new Set(['a', 'an', 'the', 'and', 'or', 'for', 'with', 'in', 'on', 'to', 'of', 'friendly', 'simple', 'language', 'explaining', 'about', 'model', 'ai', 'tutor', 'that', 'is', 'my', 'your']);
            const shortTokens = rawQuery
              .toLowerCase()
              .replace(/[^a-z0-9\u0900-\u097f\s]/g, ' ')
              .split(/\s+/)
              .filter((w) => w.length > 2 && !stopWords.has(w));
            const effectiveTopic = shortTokens.length >= 2 && rawQuery.split(/\s+/).length > 5
              ? shortTokens.slice(0, 3).join(' ')
              : rawQuery;
            const ctrl = new AbortController();
            const timer = window.setTimeout(() => ctrl.abort(), 14000);
            const res = await fetch('/api/collect', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              signal: ctrl.signal,
              body: JSON.stringify({
                topic: effectiveTopic,
                sources: ['wikipedia', 'openalex', 'arxiv', 'websearch'] as SourceId[],
              }),
            }).finally(() => window.clearTimeout(timer));
            const data = (await res.json()) as { facts?: VerifiedFact[]; error?: string };
            if (!res.ok) {
              warnings.push(humanizeErrorMessage(data.error || `HTTP ${res.status}`, 'Text sources'));
              return;
            }
            if (Array.isArray(data.facts)) {
              collectedFacts = data.facts;
              appendLog(`[Collector Agent] Text sources returned ${data.facts.length} real fact(s)`);
            }
          } catch (err) {
            warnings.push(humanizeErrorMessage(err, 'Text sources'));
          }
        })()
      );
    }

    const fetchMediaMod = (m: 'image' | 'audio' | 'video', q: string) =>
      (async () => {
        try {
          const res = await fetch('/api/media/collect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              modality: m,
              query: q,
              fallbackQuery: cleanDesc.split(/\s+/).slice(0, 2).join(' '),
              limit: 8,
            }),
          });
          const data = (await res.json()) as {
            items?: CollectedMediaItem[];
            warnings?: string[];
            error?: string;
          };
          if (!res.ok) {
            warnings.push(humanizeErrorMessage(data.error || `HTTP ${res.status}`, `${m} source`));
            return;
          }
          const items = (data.items ?? []).map((it) => ({
            ...it,
            label: it.label || normalizeMediaLabel(cleanDesc),
          }));
          if (m === 'image') collectedImages.push(...items);
          if (m === 'audio') collectedAudio.push(...items);
          if (m === 'video') collectedVideo.push(...items);
          appendLog(`${m.toUpperCase()} sources returned ${items.length} item(s)`);
          if (Array.isArray(data.warnings) && data.warnings.length > 0) {
            warnings.push(`${m}: ${data.warnings.length} item(s) had partial metadata.`);
          }
        } catch (err) {
          warnings.push(humanizeErrorMessage(err, `${m} source`));
        }
      })();

    if (wantsImage) tasks.push(fetchMediaMod('image', planResult.queries.image));
    if (wantsAudio) tasks.push(fetchMediaMod('audio', planResult.queries.audio));
    if (wantsVideo) tasks.push(fetchMediaMod('video', planResult.queries.video));

    await Promise.allSettled(tasks);

    const userLines = customNotes
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length >= 12);
    const userFacts: VerifiedFact[] = userLines.map((line, i) => ({
      id: `user_${Date.now()}_${i}`,
      topic: cleanDesc,
      statement: line,
      status: 'single',
      confidence: 75,
      corroborationCount: 1,
      distinctSources: 1,
      citations: [],
      approved: true,
      addedAt: new Date().toISOString(),
      aiNote: 'Added directly by user during setup.',
    }));

    const allIncomingFacts = [...userFacts, ...collectedFacts];

    let mediaPack: CollectedMediaPack | null = null;
    let mediaReadiness: ReturnType<typeof evaluateMediaPackReadiness> | null = null;
    if (wantsImage || wantsAudio || wantsVideo) {
      mediaPack = {
        topic: cleanDesc,
        collectedAt: new Date().toISOString(),
        images: collectedImages,
        audio: collectedAudio,
        video: collectedVideo,
        textFactCount: allIncomingFacts.length,
        hfDatasets: [],
        warnings,
        downloadedImageCount: 0,
        datasetReadinessStatus:
          collectedImages.length + collectedAudio.length + collectedVideo.length > 0
            ? 'metadata-prepared'
            : 'search-results-only',
        notes: [
          'Collected during the Create AI workflow. Search metadata is never counted as downloaded bytes.',
        ],
      };
      onUpdateMediaPack(mediaPack);
      mediaReadiness = evaluateMediaPackReadiness(mediaPack);
    }

    const preparedText = wantsText
      ? prepareImprovementDataset({
          existingFacts: facts,
          incomingFacts: allIncomingFacts,
          topic: cleanDesc,
        })
      : null;

    if (preparedText && preparedText.acceptedFacts.length > 0) {
      onMergeFacts(preparedText.acceptedFacts, cleanDesc);
    }

    const totalFound =
      allIncomingFacts.length +
      collectedImages.length +
      collectedAudio.length +
      collectedVideo.length;

    const summaryParts: string[] = [];
    if (preparedText) {
      summaryParts.push(
        `${preparedText.datasetRef.acceptedCount} clean text facts (${preparedText.datasetRef.duplicateCount} duplicates removed)`
      );
    }
    if (mediaReadiness) {
      summaryParts.push(mediaReadiness.message);
    }

    run = {
      ...updateUnifiedStage(run, 'collecting', {
        status: totalFound > 0 ? 'completed' : 'needs-action',
        progress: 100,
        summary:
          totalFound > 0
            ? `Collected ${collectedFacts.length} web facts, ${userFacts.length} notes, ${collectedImages.length} images, ${collectedAudio.length} audio, ${collectedVideo.length} video records.`
            : 'No new items returned — add custom notes or continue with saved data.',
        error: warnings.length > 0 ? warnings.join(' ') : undefined,
      }),
      friendlyErrors: warnings,
    };
    run = {
      ...updateUnifiedStage(run, 'validating', {
        status: 'completed',
        progress: 100,
        summary: summaryParts.join(' · ') || 'Dataset checked and ready.',
      }),
      mediaSummary: mediaReadiness?.message,
      datasetFingerprint: preparedText?.datasetRef.fingerprint,
      datasetAcceptedCount: preparedText?.datasetRef.acceptedCount,
      datasetRejectedCount: preparedText?.datasetRef.rejectedCount,
      datasetDuplicateCount: preparedText?.datasetRef.duplicateCount,
    };
    commitRun(run);
    appendLog(`[Verifier Agent] Checked & deduplicated: ${summaryParts.join(' · ') || 'Ready to train'}`);

    const prepared: PreparedCollectionState = {
      done: true,
      topicUsed: cleanDesc,
      collectedFacts: allIncomingFacts,
      acceptedFacts: preparedText?.acceptedFacts ?? [],
      collectedImages,
      collectedAudio,
      collectedVideo,
      mediaPack,
      warnings,
      validationSummary: summaryParts.join(' · ') || 'Checked and ready.',
      datasetFingerprint: preparedText?.datasetRef.fingerprint,
      duplicateCount: preparedText?.datasetRef.duplicateCount ?? 0,
      acceptedCount: preparedText?.datasetRef.acceptedCount ?? 0,
      rejectedCount: preparedText?.datasetRef.rejectedCount ?? 0,
      partialMetadataCount: mediaReadiness?.partialMetadataCount ?? 0,
      mediaReadinessMessage: mediaReadiness?.message,
    };
    setCollectionState(prepared);
    setCollecting(false);
    return { run, prepared };
  };

  const handleCollectData = async () => {
    const cleanDesc = description.trim() || `${activeTaskObj.label} ${modality}`;
    setFormError(null);
    try {
      await executeCollection(cleanDesc);
    } catch (err) {
      setCollecting(false);
      setFormError(humanizeErrorMessage(err, 'Data collection'));
    }
  };

  // Real-time polling of a running Colab GPU job (streams actual loss curve, samples & logs!)
  const startPollingGpuJob = (
    jobId: string,
    runBase: UnifiedCreationRun,
    usableTextCount: number,
    cleanDesc: string
  ) => {
    activeGpuJobRef.current = jobId;
    const pollOnce = async () => {
      if (activeGpuJobRef.current !== jobId) return;
      try {
        const snap = await pollGpuJobStatus(sharedWorkerUrl, jobId, sharedWorkerToken);
        const pts: LossPoint[] = (snap.lossHistory ?? []).map((p, idx) => ({
          step: p.step,
          epoch: typeof p.epoch === 'number' ? p.epoch : Math.max(1, Math.floor((idx + 1) / 2)),
          loss: p.trainLoss,
          valLoss: p.valLoss,
          perplexity: Number(Math.exp(Math.min(10, p.trainLoss)).toFixed(2)),
        }));
        const startLoss = pts.length > 0 ? pts[0].loss : null;
        const lastLoss =
          typeof snap.trainLoss === 'number'
            ? snap.trainLoss
            : pts.length > 0
              ? pts[pts.length - 1].loss
              : null;

        setTelemetry((prev) => {
          const isMidDone = snap.progress >= 45 && snap.progress < 95 && snap.liveSample;
          return {
            ...prev,
            active: snap.status === 'running' || snap.status === 'paused',
            source: 'colab-gpu',
            status:
              snap.status === 'completed'
                ? 'completed'
                : snap.status === 'failed'
                  ? 'failed'
                  : snap.status === 'cancelled'
                    ? 'cancelled'
                    : snap.status === 'paused'
                      ? 'paused'
                      : 'running',
            step: snap.step ?? prev.step,
            totalSteps: snap.totalSteps ?? prev.totalSteps,
            epoch: snap.epoch ?? prev.epoch,
            totalEpochs: snap.totalEpochs ?? prev.totalEpochs,
            trainLoss: lastLoss,
            valLoss: typeof snap.valLoss === 'number' ? snap.valLoss : prev.valLoss,
            startLoss: prev.startLoss ?? startLoss,
            top1Accuracy:
              typeof snap.valTop1Accuracy === 'number' ? snap.valTop1Accuracy : prev.top1Accuracy,
            stepsPerSec: typeof snap.stepsPerSec === 'number' ? snap.stepsPerSec : prev.stepsPerSec,
            etaSec: typeof snap.etaSec === 'number' ? snap.etaSec : prev.etaSec,
            sampleBefore: prev.sampleBefore ?? snap.liveSample ?? null,
            sampleMid: isMidDone ? snap.liveSample ?? prev.sampleMid : prev.sampleMid,
            sampleAfter: snap.status === 'completed' ? snap.liveSample ?? prev.sampleAfter : prev.sampleAfter,
            checkpointHash: snap.checkpointSha256 ?? prev.checkpointHash,
            lossPoints: pts.length > 0 ? pts : prev.lossPoints,
            logs: snap.liveLogs && snap.liveLogs.length > 0 ? snap.liveLogs : prev.logs,
            currentBatchText: snap.message || prev.currentBatchText,
            error: snap.status === 'failed' ? snap.error || snap.message : null,
            verdict:
              snap.status === 'completed'
                ? buildHonestTrainingVerdict({
                    startLoss: prev.startLoss ?? startLoss,
                    finalLoss: lastLoss,
                    valLoss: typeof snap.valLoss === 'number' ? snap.valLoss : null,
                    repetitionRatio: snap.liveSample ? measureRepetitionRatio(snap.liveSample) : 0.2,
                    datasetCount: Math.max(1, usableTextCount),
                    trainedOnGpu: true,
                    modality,
                  })
                : prev.verdict,
          };
        });

        if (snap.status === 'completed') {
          activeGpuJobRef.current = null;
          setTraining(false);
          setLastTrainedOnGpu(true);
          if (snap.liveSample) setTestReply(snap.liveSample);
          let doneRun = updateUnifiedStage(runBase, 'training', {
            status: 'completed',
            progress: 100,
            summary: `Colab GPU training completed (${snap.step ?? 0} steps · checkpoint verified).`,
          });
          doneRun = updateUnifiedStage(doneRun, 'evaluating', {
            status: 'completed',
            progress: 100,
            summary:
              typeof snap.valLoss === 'number'
                ? `Val loss ${snap.valLoss.toFixed(3)}${typeof snap.valTop1Accuracy === 'number' ? ` · Top-1 ${snap.valTop1Accuracy.toFixed(1)}%` : ''}`
                : `Checkpoint ${snap.checkpointSha256?.slice(0, 10) || 'saved'} verified.`,
          });
          doneRun = {
            ...updateUnifiedStage(doneRun, 'improving', {
              status: 'completed',
              progress: 100,
              summary: 'Ready to test live prompts below or improve with more data.',
            }),
            status: 'completed',
          };
          commitRun(doneRun);
          return;
        }

        if (snap.status === 'failed' || snap.status === 'cancelled') {
          activeGpuJobRef.current = null;
          setTraining(false);
          const msg = explainGpuTrainingError(snap.error || snap.message || 'GPU job stopped.');
          setFormError(msg);
          commitRun({
            ...updateUnifiedStage(runBase, 'training', {
              status: 'failed',
              summary: msg,
              error: msg,
            }),
            status: 'failed',
          });
          return;
        }

        const updated = updateUnifiedStage(runBase, 'training', {
          status: 'running',
          progress: Math.max(10, Math.min(99, snap.progress || 15)),
          summary: snap.message || `Step ${snap.step ?? 0}/${snap.totalSteps ?? '?'} on Colab GPU`,
        });
        commitRun(updated);
        pollTimerRef.current = window.setTimeout(() => void pollOnce(), 1800);
      } catch (err) {
        const msg = explainGpuTrainingError(err);
        setTelemetry((prev) => ({
          ...prev,
          active: false,
          status: 'failed',
          error: msg,
          logs: [...prev.logs.slice(-39), `[${nowStamp()}] ${msg}`],
        }));
        activeGpuJobRef.current = null;
        setTraining(false);
        setFormError(msg);
        commitRun({
          ...updateUnifiedStage(runBase, 'training', {
            status: 'failed',
            summary: msg,
            error: msg,
          }),
          status: 'failed',
        });
      }
    };
    void pollOnce();
    void cleanDesc;
  };

  // Real training (Colab GPU with live polling, OR live async chunked browser MLP with LossChart)
  const executeTraining = async (
    cleanDesc: string,
    overrideCollection?: PreparedCollectionState | null,
    overrideRun?: UnifiedCreationRun | null
  ) => {
    const col = overrideCollection ?? collectionState;
    setFormError(null);
    setTestReply(null);
    setTestError(null);
    setTraining(true);
    browserPausedRef.current = false;
    browserStoppedRef.current = false;

    let run =
      overrideRun ??
      (activeRun && activeRun.modality === modality && activeRun.description === cleanDesc
        ? { ...activeRun, status: 'running' as const }
        : createInitialUnifiedRun({
            description: cleanDesc,
            modality,
            task: activeTaskObj.label,
            gpuProfileId,
            aiName: resolvedAiName,
          }));

    setTelemetry({
      ...EMPTY_LIVE_TELEMETRY,
      active: true,
      source: gpuBadge.isConnected ? 'colab-gpu' : 'browser',
      status: 'running',
      logs: [`[${nowStamp()}] Starting ${resolvedAiName} (${modality})...`],
    });

    try {
      const customLines = customNotes
        .split('\n')
        .map((l) => l.trim())
        .filter((l) => l.length >= 12);
      const customFacts: VerifiedFact[] = customLines.map((line, i) => ({
        id: `user_t_${Date.now()}_${i}`,
        topic: cleanDesc,
        statement: line,
        status: 'single',
        confidence: 75,
        corroborationCount: 1,
        distinctSources: 1,
        citations: [],
        approved: true,
        addedAt: new Date().toISOString(),
        aiNote: 'Added directly by user before training.',
      }));

      const seen = new Set<string>();
      const usableTextFacts = [
        ...(col?.acceptedFacts ?? []),
        ...customFacts,
        ...facts.filter((f) => f.approved && f.status !== 'conflict'),
      ].filter((f) => {
        const key = f.statement.trim().toLowerCase();
        if (!key || seen.has(key)) return false;
        seen.add(key);
        return true;
      });

      const collectedMediaCount =
        (col?.collectedImages.length ?? 0) +
        (col?.collectedAudio.length ?? 0) +
        (col?.collectedVideo.length ?? 0);

      if (!col?.done) {
        run = updateUnifiedStage(run, 'planning', {
          status: 'completed',
          progress: 100,
          summary: `Direct setup for ${modality} (${activeTaskObj.label}).`,
        });
        run = updateUnifiedStage(run, 'collecting', {
          status: 'completed',
          progress: 100,
          summary: `Using ${usableTextFacts.length} saved text item(s).`,
        });
        run = updateUnifiedStage(run, 'validating', {
          status: 'completed',
          progress: 100,
          summary:
            modality === 'text'
              ? `${usableTextFacts.length} deduplicated text items ready.`
              : `${collectedMediaCount} media records staged.`,
        });
      }

      const arch = selectDefaultArchitectureForModality({
        modality,
        task: activeTaskObj.id,
        description: cleanDesc,
        gpuProfileId,
      });
      const datasetItemCount = Math.max(100, usableTextFacts.length * 18 + collectedMediaCount * 10);
      const feasibility = evaluateUnifiedFeasibility({
        architecture: arch,
        gpuProfileId,
        datasetItemCount,
      });

      run = {
        ...updateUnifiedStage(run, 'architecture', {
          status: 'completed',
          progress: 100,
          summary: `${arch.strategyLabel} (${formatParamCount(arch.estimatedParams)} params)`,
          detail: arch.rationale,
        }),
        architecture: arch,
        feasibility,
      };
      run = updateUnifiedStage(run, 'feasibility', {
        status: feasibility.compatible ? 'completed' : 'needs-action',
        progress: 100,
        summary: `VRAM ~${feasibility.vramRequiredGb.toFixed(1)} GB · Est. ${feasibility.estimatedTimeText}`,
      });
      commitRun(run);

      let phasedPlan = buildUnifiedPhasedPlan({
        aiName: resolvedAiName,
        architecture: arch,
        gpuProfileId,
        datasetLabel: `${cleanDesc} (${col?.datasetFingerprint || modality})`,
        datasetHash: col?.datasetFingerprint,
        itemCount:
          modality === 'text' ? Math.max(1, usableTextFacts.length) : Math.max(1, collectedMediaCount),
        facts: modality === 'text' ? usableTextFacts : undefined,
        mediaPack: modality !== 'text' ? col?.mediaPack ?? null : null,
      });

      // Path A: Connected Colab GPU — real PyTorch training + live polling!
      if (gpuBadge.isConnected) {
        appendLog(`Dispatching ${modality} job to Colab GPU (${sharedWorkerUrl})...`);
        const p1 = phasedPlan.phases[0];
        let jobId = '';
        if (modality === 'text') {
          const datasetJsonl = usableTextFacts
            .slice(0, 120)
            .map((f) => JSON.stringify({ topic: f.topic, statement: f.statement, confidence: f.confidence }))
            .join('\n');
          const dispatch = preparePhaseDispatchPayload(phasedPlan, 1, datasetJsonl);
          const isScratch = baseModelChoice === 'scratch-mini';
          const trainPayload = {
            ...(dispatch.payload as Record<string, unknown>),
            mode: isScratch ? 'scratch-transformer' : 'lora-finetune',
            baseModel: isScratch ? 'Qwen/Qwen2.5-0.5B-Instruct' : baseModelChoice,
            aiName: resolvedAiName,
          };
          appendLog(
            isScratch
              ? '[Trainer Agent] Dispatching starter MiniGPT scratch run to Colab...'
              : `[Trainer Agent] Dispatching real ${baseModelChoice} LoRA fine-tuning to Colab T4 GPU...`
          );
          const dispatched = await submitGpuTrainingJob(
            sharedWorkerUrl,
            trainPayload as unknown as GpuTrainPayload,
            sharedWorkerToken
          );
          jobId = dispatched.jobId;
        } else {
          const dispatched = await submitMultimodalGpuJob(sharedWorkerUrl, sharedWorkerToken, {
            modality,
            task: activeTaskObj.id,
            jobName: `${resolvedAiName}_phase1`,
            epochs: p1.targetEpochs,
            learningRate: p1.learningRate,
            batchSize: phasedPlan.config.batchSize,
            phaseNumber: 1,
            datasetHash: col?.datasetFingerprint,
          });
          jobId = dispatched.jobId;
        }

        phasedPlan = recordPhaseStarted(phasedPlan, 1, jobId, null);
        onAddPhasedPlan(phasedPlan);
        run = {
          ...run,
          phasedPlanId: phasedPlan.id,
          workerJobId: jobId,
          status: 'running',
        };
        commitRun(run);
        appendLog(`Job ${jobId} started on Colab GPU — streaming live metrics...`);
        startPollingGpuJob(jobId, run, usableTextFacts.length, cleanDesc);
        return;
      }

      // Path B: No GPU connected — save resumable phased plan
      onAddPhasedPlan(phasedPlan);
      run = { ...run, phasedPlanId: phasedPlan.id };

      if (modality !== 'text') {
        setTraining(false);
        setTelemetry((prev) => ({
          ...prev,
          active: false,
          status: 'paused',
          error: `Connect Colab GPU (Quick Cell v7) to train real ${modality} weights & generate ${modality}.`,
        }));
        run = {
          ...updateUnifiedStage(run, 'training', {
            status: 'needs-action',
            progress: 15,
            summary: `Saved ${arch.phaseCount}-phase ${modality} plan & dataset to My Models Library.`,
          }),
          status: 'paused-needs-gpu',
        };
        commitRun(run);
        return;
      }

      // Path C: Real live async in-browser neural training for Text AI
      const corpusText = usableTextFacts
        .map((f) => f.statement.trim())
        .filter((s) => s.length >= 16)
        .join('\n');

      if (corpusText.split(/\s+/).filter(Boolean).length < 16) {
        throw new Error('Not enough training text yet. Tap Auto-Build or Collect Data first.');
      }

      const tok = WordTokenizer.fit(corpusText, 2048);
      const engine = new NeuralLanguageModel(
        tok,
        { architecture: 'mlp', contextLen: 4, embedDim: 32, hiddenDim: 64 },
        (Date.now() & 0xffff) || 42
      );
      trainedBrowserEngineRef.current = engine;
      setLastTrainedOnGpu(false);

      const allSamples = buildTrainingSamples(corpusText, tok, engine.contextLen);
      const { train: trainSamples, val: valSamples } = splitTrainValSamples(allSamples, 0.2, 42);
      const batchSize = Math.max(4, Math.min(20, Math.ceil(trainSamples.length / 4)));
      const totalEpochs = 8;
      const stepsPerEpoch = Math.max(2, Math.ceil(trainSamples.length / batchSize));
      const totalSteps = Math.min(120, Math.max(24, stepsPerEpoch * totalEpochs));
      const seedWord =
        cleanDesc
          .toLowerCase()
          .split(/\s+/)
          .find((w) => w.length >= 4 && tok.vocab.includes(w)) ||
        tok.vocab.find((w) => w.length >= 4 && !w.startsWith('<')) ||
        'the';
      if (!testPrompt) setTestPrompt(seedWord);

      const sampleBefore = engine.generateText(seedWord, 18, 0.65);
      const lossPoints: LossPoint[] = [];
      let startLoss: number | null = null;
      let lastLoss = 0;
      let sampleMid: string | null = null;
      const t0 = performance.now();

      setTelemetry((prev) => ({
        ...prev,
        active: true,
        source: 'browser',
        status: 'running',
        step: 0,
        totalSteps,
        epoch: 1,
        totalEpochs,
        sampleBefore,
        logs: [
          ...prev.logs.slice(-39),
          `[${nowStamp()}] Tokenizer built: ${tok.vocab.length} words from ${usableTextFacts.length} facts`,
          `[${nowStamp()}] Model initialized: ${engine.getParameterCount().toLocaleString()} weights (seed: "${seedWord}")`,
          `[${nowStamp()}] Step 0 (untrained) output: "${sampleBefore.slice(0, 64)}"`,
        ],
      }));

      for (let s = 1; s <= totalSteps; s++) {
        if (browserStoppedRef.current) {
          setTelemetry((prev) => ({
            ...prev,
            active: false,
            status: 'cancelled',
            logs: [...prev.logs.slice(-39), `[${nowStamp()}] Training stopped by user.`],
          }));
          setTraining(false);
          return;
        }
        while (browserPausedRef.current) {
          setTelemetry((prev) => ({ ...prev, status: 'paused' }));
          await new Promise((r) => window.setTimeout(r, 150));
          if (browserStoppedRef.current) {
            setTelemetry((prev) => ({ ...prev, active: false, status: 'cancelled' }));
            setTraining(false);
            return;
          }
        }

        const start = ((s - 1) * batchSize) % trainSamples.length;
        const batch = trainSamples.slice(start, start + batchSize);
        const lr = 0.035 * (0.35 + 0.65 * (1 - s / totalSteps));
        lastLoss = engine.trainBatch(batch.length > 0 ? batch : trainSamples, lr);
        if (startLoss === null) startLoss = lastLoss;

        const epoch = Math.min(totalEpochs, Math.ceil((s / totalSteps) * totalEpochs));
        const shouldRecord = s === 1 || s % 4 === 0 || s === totalSteps;
        const isMid = !sampleMid && s >= Math.floor(totalSteps / 2);

        if (shouldRecord || isMid) {
          const evalNow = engine.evaluate(valSamples, trainSamples.length);
          lossPoints.push({
            step: s,
            epoch,
            loss: Number(lastLoss.toFixed(4)),
            valLoss: evalNow.valLoss,
            perplexity: Number(Math.exp(Math.min(10, lastLoss)).toFixed(2)),
          });
          if (isMid) {
            sampleMid = engine.generateText(seedWord, 20, 0.55);
          }
          const elapsedSec = Math.max(0.05, (performance.now() - t0) / 1000);
          const sps = s / elapsedSec;
          const etaSec = (totalSteps - s) / sps;
          const currentRow = usableTextFacts[s % usableTextFacts.length]?.statement || '';

          setTelemetry((prev) => ({
            ...prev,
            status: 'running',
            step: s,
            epoch,
            trainLoss: lastLoss,
            valLoss: evalNow.valLoss,
            startLoss,
            top1Accuracy: evalNow.top1Accuracy,
            stepsPerSec: sps,
            etaSec,
            sampleMid,
            currentBatchText: currentRow.slice(0, 140),
            lossPoints: [...lossPoints],
            logs:
              s === 1 || s % 12 === 0 || s === totalSteps
                ? [
                    ...prev.logs.slice(-39),
                    `[${nowStamp()}] Step ${s}/${totalSteps} (ep ${epoch}) · train ${lastLoss.toFixed(3)} · val ${evalNow.valLoss.toFixed(3)} · acc ${evalNow.top1Accuracy.toFixed(1)}%`,
                  ]
                : prev.logs,
          }));
          // Yield to browser paint so the LossChart visibly drops in real time!
          await new Promise((r) => window.setTimeout(r, 25));
        }
      }

      const evalMetrics = engine.evaluate(valSamples, trainSamples.length);
      const sampleAfter = engine.generateText(seedWord, 24, 0.45);
      const repRatio = measureRepetitionRatio(sampleAfter);
      const weights = engine.serializeWeights(4);
      const tokJson = tok.toJSON();

      const savedModel: SavedModel = {
        id: `model_uni_${Date.now().toString(36)}`,
        name: resolvedAiName,
        topic: cleanDesc,
        architecture: 'mlp',
        parameterCount: engine.getParameterCount(),
        vocabSize: engine.vocabSize,
        contextLen: engine.contextLen,
        embedDim: engine.embedDim,
        hiddenDim: engine.hiddenDim,
        finalLoss: Number(lastLoss.toFixed(4)),
        finalPerplexity: Number(Math.exp(Math.min(10, lastLoss)).toFixed(2)),
        trainingSteps: totalSteps,
        epochsCompleted: totalEpochs,
        datasetFactCount: usableTextFacts.length,
        datasetWordCount: corpusText.split(/\s+/).filter(Boolean).length,
        sizeBytes: estimateBytes(weights) + estimateBytes(tokJson),
        assignedAccountId: accounts[0]?.id || '',
        createdAt: new Date().toISOString(),
        lossHistory: lossPoints,
        sampleOutputs: [sampleAfter],
        tokenizer: tokJson,
        weights,
        citations: [],
        version: 1,
        valLoss: evalMetrics.valLoss,
        valPerplexity: evalMetrics.valPerplexity,
        top1Accuracy: evalMetrics.top1Accuracy,
        top5Accuracy: evalMetrics.top5Accuracy,
        trainSampleCount: evalMetrics.trainSampleCount,
        valSampleCount: evalMetrics.valSampleCount,
        weakTokens: evalMetrics.weakTokens,
      };
      onSaveTextModel(savedModel);
      setTestReply(sampleAfter);

      const verdict = buildHonestTrainingVerdict({
        startLoss,
        finalLoss: lastLoss,
        valLoss: evalMetrics.valLoss,
        repetitionRatio: repRatio,
        datasetCount: usableTextFacts.length,
        trainedOnGpu: false,
        modality: 'text',
      });

      setTelemetry((prev) => ({
        ...prev,
        active: false,
        status: 'completed',
        step: totalSteps,
        sampleAfter,
        verdict,
        logs: [
          ...prev.logs.slice(-39),
          `[${nowStamp()}] Saved "${resolvedAiName}" to My Models Library · Val loss ${evalMetrics.valLoss.toFixed(3)} · Top-1 ${evalMetrics.top1Accuracy.toFixed(1)}%`,
        ],
      }));

      const gapResult = identifyCapabilityGaps({
        model: savedModel,
        facts: usableTextFacts,
        topicQuery: cleanDesc,
      });
      run = {
        ...updateUnifiedStage(run, 'training', {
          status: 'completed',
          progress: 100,
          summary: `Trained ${totalSteps} live steps (loss ${startLoss?.toFixed(2) ?? '—'} → ${lastLoss.toFixed(2)}).`,
        }),
        trainedModelId: savedModel.id,
      };
      run = updateUnifiedStage(run, 'evaluating', {
        status: 'completed',
        progress: 100,
        summary: `Val loss ${evalMetrics.valLoss.toFixed(3)} · Top-1 ${evalMetrics.top1Accuracy.toFixed(1)}%`,
      });
      run = {
        ...updateUnifiedStage(run, 'improving', {
          status: 'completed',
          progress: 100,
          summary: gapResult.shouldRetrain
            ? `Found ${gapResult.gaps.length} gap(s) you can improve inside My Models.`
            : 'Baseline ready in Library.',
        }),
        gapAnalysisSummary: summarizeGapAnalysis(gapResult),
        status: 'completed',
      };
      commitRun(run);
    } catch (err) {
      const friendly = explainGpuTrainingError(err);
      setTelemetry((prev) => ({
        ...prev,
        active: false,
        status: 'failed',
        error: friendly,
        logs: [...prev.logs.slice(-39), `[${nowStamp()}] Error: ${friendly}`],
      }));
      run = {
        ...updateUnifiedStage(run, 'training', {
          status: 'failed',
          summary: friendly,
          error: friendly,
        }),
        status: 'failed',
        friendlyErrors: [...run.friendlyErrors, friendly],
      };
      commitRun(run);
      setFormError(friendly);
    } finally {
      if (!activeGpuJobRef.current) setTraining(false);
    }
  };

  // 1-CLICK AUTO-BUILD: Describe -> Auto Collect -> Clean -> Auto Train -> Live Monitor -> Save!
  const handleAutoBuild = async () => {
    const cleanDesc = description.trim();
    if (cleanDesc.length < 3) {
      setFormError('Write a few words (or tap a Starter Template above) before starting Auto-Build.');
      return;
    }
    setFormError(null);
    setStep(3);
    setTelemetry({
      ...EMPTY_LIVE_TELEMETRY,
      active: true,
      source: gpuBadge.isConnected ? 'colab-gpu' : 'browser',
      status: 'running',
      logs: [`[${nowStamp()}] Auto-Build started for "${resolvedAiName}" (${modality})...`],
    });
    try {
      const { run, prepared } = await executeCollection(cleanDesc);
      await executeTraining(cleanDesc, prepared, run);
    } catch (err) {
      const msg = explainGpuTrainingError(err);
      setFormError(msg);
      setCollecting(false);
      setTraining(false);
      setTelemetry((prev) => ({ ...prev, active: false, status: 'failed', error: msg }));
    }
  };

  const handlePauseLive = async () => {
    if (activeGpuJobRef.current) {
      await controlGpuJob(sharedWorkerUrl, activeGpuJobRef.current, 'pause', sharedWorkerToken).catch(() => {});
      return;
    }
    browserPausedRef.current = true;
    setTelemetry((prev) => ({ ...prev, status: 'paused' }));
  };

  const handleResumeLive = async () => {
    if (activeGpuJobRef.current) {
      await controlGpuJob(sharedWorkerUrl, activeGpuJobRef.current, 'resume', sharedWorkerToken).catch(() => {});
      return;
    }
    browserPausedRef.current = false;
    setTelemetry((prev) => ({ ...prev, status: 'running' }));
  };

  const handleStopLive = async () => {
    if (activeGpuJobRef.current) {
      await controlGpuJob(sharedWorkerUrl, activeGpuJobRef.current, 'cancel', sharedWorkerToken).catch(() => {});
      return;
    }
    browserStoppedRef.current = true;
  };

  const handleRunLiveTextPrompt = async () => {
    const clean = testPrompt.trim();
    if (!clean) return;
    setTestBusy(true);
    setTestError(null);
    try {
      if (lastTrainedOnGpu && gpuBadge.isConnected) {
        const res = await fetch(`${sharedWorkerUrl.trim().replace(/\/+$/, '')}/generate`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${sharedWorkerToken.trim()}`,
          },
          body: JSON.stringify({ prompt: clean, maxNewTokens: 48, temperature: testTemperature }),
        });
        const data = (await res.json().catch(() => ({}))) as { output?: string; detail?: string };
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        setTestReply(data.output || '');
      } else if (trainedBrowserEngineRef.current) {
        const out = trainedBrowserEngineRef.current.generateText(clean, 24, testTemperature);
        setTestReply(out);
      } else {
        throw new Error('Train the model first to test live responses.');
      }
    } catch (err) {
      setTestError(explainGpuTrainingError(err));
    } finally {
      setTestBusy(false);
    }
  };

  const overallProgress = activeRun ? computeUnifiedOverallProgress(activeRun.stages) : 0;

  return (
    <div className="space-y-5 min-w-0">
      {/* Resume Saved Multi-Day Run Banner */}
      {savedResumableRun && !training && !collecting && step === 1 && (
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 text-sm">
          <div className="flex items-start gap-2.5 min-w-0">
            <PauseCircle className="h-4 w-4 text-blue-600 shrink-0 mt-0.5" aria-hidden="true" />
            <div className="min-w-0">
              <p className="font-semibold text-slate-900 truncate">
                Saved plan: {savedResumableRun.aiName}
              </p>
              <p className="text-xs text-slate-500">
                Resume your saved {savedResumableRun.modality} dataset and checkpoints anytime.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onOpenPhasedEngine}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Resume
          </button>
        </div>
      )}

      {/* Main Step-by-Step + 1-Click Auto-Build Card */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
          <div>
            <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">
              Create Your AI
            </h1>
            <p className="mt-1 text-xs sm:text-sm text-slate-600">
              Pick a template or describe your AI, then tap <strong>Auto-Build</strong> to watch real data collection and live training step-by-step.
            </p>
          </div>
          <button
            type="button"
            onClick={onOpenAdvancedMode}
            className="self-start rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            Advanced Mode
          </button>
        </div>

        {/* Clean 4-Step Progress Bar */}
        <ol className="grid grid-cols-4 gap-1.5 sm:gap-2" aria-label="Create AI steps">
          {(
            [
              { n: 1 as const, label: 'Choose AI', shortLabel: 'Choose' },
              { n: 2 as const, label: 'Collect Data', shortLabel: 'Data' },
              { n: 3 as const, label: 'Live Train', shortLabel: 'Train' },
              { n: 4 as const, label: 'Library', shortLabel: 'Library' },
            ] as const
          ).map((item) => {
            const isCurrent = step === item.n && !(item.n === 3 && collecting) || (item.n === 2 && collecting);
            const isDone =
              (item.n < step && !(item.n === 2 && collecting)) ||
              (item.n === 3 && telemetry.status === 'completed');
            return (
              <li key={item.n}>
                <button
                  type="button"
                  onClick={() => {
                    if (item.n === 4) {
                      if (onOpenLibrary) onOpenLibrary();
                      return;
                    }
                    if (item.n <= step || (item.n >= 2 && description.trim().length >= 3)) {
                      setStep(item.n);
                    }
                  }}
                  className={`w-full rounded-lg border px-1.5 sm:px-2 py-2 text-center transition-colors ${
                    isCurrent
                      ? 'border-blue-600 bg-blue-50 text-blue-900'
                      : isDone
                        ? 'border-emerald-200 bg-emerald-50/70 text-emerald-800'
                        : 'border-slate-200 bg-slate-50 text-slate-500'
                  }`}
                >
                  <span className="block text-[10px] font-mono font-bold">
                    {isDone && !isCurrent ? '✓' : `0${item.n}`}
                  </span>
                  <span className="block text-[11px] font-semibold sm:hidden">{item.shortLabel}</span>
                  <span className="hidden sm:block text-[11px] font-semibold truncate">{item.label}</span>
                </button>
              </li>
            );
          })}
        </ol>

        {/* STEP 1: CHOOSE AI + 1-TAP TEMPLATES + AUTO-BUILD */}
        {step === 1 && (
          <div className="space-y-5 pt-1">
            {/* 1-Tap Beginner Templates */}
            <div className="space-y-2">
              <p className="text-xs font-semibold text-slate-500">
                Quick-start templates (1 tap to fill)
              </p>
              <div className="flex flex-wrap gap-2">
                {BEGINNER_TEMPLATES.map((tpl) => (
                  <button
                    key={tpl.id}
                    type="button"
                    onClick={() => applyTemplate(tpl)}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-800 hover:border-blue-300 hover:bg-blue-50 hover:text-blue-900 transition-colors whitespace-nowrap"
                  >
                    {tpl.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2.5">
              <p className="text-sm font-semibold text-slate-900">Choose what type of AI to build</p>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                {UNIFIED_MODALITIES.map((m, idx) => {
                  const Icon = MODALITY_ICONS[m.id];
                  const selected = modality === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => {
                        setModality(m.id);
                        setSelectedTask(MODALITY_TASK_OPTIONS[m.id][0].id);
                        setCollectionState(null);
                      }}
                      aria-pressed={selected}
                      className={`text-left rounded-lg border p-3 transition-colors space-y-1 ${
                        idx === 4 ? 'col-span-2 sm:col-span-1' : ''
                      } ${
                        selected
                          ? 'border-blue-600 bg-blue-50/70 ring-1 ring-blue-600'
                          : 'border-slate-200 bg-white hover:border-slate-300'
                      }`}
                    >
                      <div className="flex items-center gap-1.5">
                        <Icon
                          className={`h-4 w-4 shrink-0 ${selected ? 'text-blue-600' : 'text-slate-600'}`}
                          aria-hidden="true"
                        />
                        <span className="text-xs font-bold text-slate-900">{m.label}</span>
                      </div>
                      <p className="text-[11px] leading-snug text-slate-600">{m.shortDesc}</p>
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span className="text-xs font-medium text-slate-600">Task:</span>
                {taskOptions.map((t) => {
                  const chosen = activeTaskObj.id === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      aria-pressed={chosen}
                      onClick={() => setSelectedTask(t.id)}
                      className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                        chosen
                          ? 'border-slate-900 bg-slate-900 text-white'
                          : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      {t.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4">
              <div className="space-y-1.5">
                <label htmlFor="unified-ai-desc" className="block text-sm font-semibold text-slate-900">
                  What should your AI learn?
                </label>
                <textarea
                  id="unified-ai-desc"
                  rows={3}
                  value={description}
                  onChange={(e) => {
                    setDescription(e.target.value);
                    if (formError) setFormError(null);
                  }}
                  placeholder={
                    modality === 'image'
                      ? 'Example: A dreamy watercolor mountain sunset image generator'
                      : modality === 'audio'
                        ? 'Example: Relaxing lo-fi flute and rain music generator'
                        : modality === 'video'
                          ? 'Example: Smooth ocean sunset drone video clip generator'
                          : modality === 'multimodal'
                            ? 'Example: Story writer paired with matching visual art scenes'
                            : 'Example: A friendly solar energy tutor explaining panels and clean electricity'
                  }
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>

              <div className="space-y-1.5">
                <label htmlFor="unified-ai-name" className="block text-xs font-semibold text-slate-700">
                  AI Name (optional)
                </label>
                <input
                  id="unified-ai-name"
                  type="text"
                  value={customAiName}
                  onChange={(e) => setCustomAiName(e.target.value)}
                  placeholder={`Auto name: ${deriveAiNameFromDescription(description || activeTaskObj.label, modality)}`}
                  className="w-full rounded-lg border border-slate-300 px-3.5 py-2 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>
            </div>

            {formError && (
              <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-rose-600" aria-hidden="true" />
                <span>{formError}</span>
              </div>
            )}

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-1">
              <button
                type="button"
                onClick={handleGoToStep2}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                Review Data First
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => void handleAutoBuild()}
                disabled={collecting || training}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-6 py-3 text-sm font-bold text-white hover:bg-blue-700 disabled:opacity-60"
              >
                <Zap className="h-4 w-4" aria-hidden="true" />
                Auto-Build My AI (Collect + Train)
              </button>
            </div>
          </div>
        )}

        {/* STEP 2: REVIEW & LIVE COLLECTED DATA FEED */}
        {step === 2 && (
          <div className="space-y-5 pt-1">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 text-xs">
              <div>
                <p className="font-bold text-slate-900">
                  {resolvedAiName} · <span className="font-normal text-slate-500 capitalize">{modality} / {activeTaskObj.label}</span>
                </p>
                <p className="text-slate-600 mt-0.5">{description}</p>
              </div>
              <button type="button" onClick={() => setStep(1)} className="text-blue-700 font-semibold hover:underline">
                Change AI
              </button>
            </div>

            <div className="space-y-2.5">
              <p className="text-sm font-semibold text-slate-900">
                Collect real training data from open internet sources
              </p>
              <button
                type="button"
                onClick={() => void handleCollectData()}
                disabled={collecting}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-slate-800 disabled:opacity-60"
              >
                {collecting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    Searching &amp; validating...
                  </>
                ) : (
                  <>
                    <Globe className="h-4 w-4" aria-hidden="true" />
                    {collectionState?.done ? 'Collect More Data' : 'Collect Data from Internet'}
                  </>
                )}
              </button>
            </div>

            {collectionState && (
              <div className="space-y-3 border-t border-slate-100 pt-4 text-xs">
                <div className="flex items-center gap-2 font-bold text-emerald-800">
                  <CheckCircle2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                  {collectionState.acceptedCount} clean text facts · {collectionState.collectedImages.length} images · {collectionState.collectedAudio.length} audio · {collectionState.collectedVideo.length} video
                </div>

                {/* Actual collected facts preview */}
                {collectionState.acceptedFacts.length > 0 && (
                  <div className="space-y-1.5">
                    <p className="text-[11px] font-semibold text-slate-500">
                      Sample facts collected (actual training rows)
                    </p>
                    <ul className="divide-y divide-slate-100 rounded-lg border border-slate-200 bg-slate-50/50">
                      {collectionState.acceptedFacts.slice(0, 5).map((f) => (
                        <li key={f.id} className="px-3 py-2 text-slate-800">
                          {f.statement}
                          <span className="block text-[10px] text-slate-500 mt-0.5">
                            {f.citations[0]?.source || 'Verified source'} · Confidence {f.confidence}%
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {collectionState.collectedImages.length > 0 && (
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-2">
                    {collectionState.collectedImages.slice(0, 6).map((img) => (
                      <img
                        key={img.id}
                        src={img.thumbnailUrl || img.url}
                        alt={img.title}
                        referrerPolicy="no-referrer"
                        className="h-16 w-full rounded-md border border-slate-200 object-cover bg-slate-100"
                      />
                    ))}
                  </div>
                )}

                {collectionState.warnings.length > 0 && (
                  <p className="text-amber-900 bg-amber-50 border border-amber-200 rounded-md px-2.5 py-1.5">
                    Note: {collectionState.warnings[0]}
                  </p>
                )}
              </div>
            )}

            <details className="rounded-lg border border-slate-200 bg-white">
              <summary className="cursor-pointer px-3.5 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50">
                Optional: Paste your own training sentences
              </summary>
              <div className="p-3.5 border-t border-slate-100">
                <textarea
                  rows={3}
                  value={customNotes}
                  onChange={(e) => setCustomNotes(e.target.value)}
                  placeholder="One sentence per line (English, Hindi or Hinglish)..."
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
                />
              </div>
            </details>

            {formError && (
              <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-900">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-rose-600" aria-hidden="true" />
                <span>{formError}</span>
              </div>
            )}

            <div className="flex items-center justify-between gap-3 pt-1">
              <button
                type="button"
                onClick={() => setStep(1)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                Back
              </button>
              <button
                type="button"
                onClick={() => setStep(3)}
                className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-6 py-3 text-sm font-bold text-white hover:bg-blue-700"
              >
                Next: Train AI
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
            </div>
          </div>
        )}

        {/* STEP 3: LIVE TRAINING WORKBENCH & INTERACTIVE TESTER */}
        {step === 3 && (
          <div className="space-y-5 pt-1">
            {/* Compute Target & Feasibility Header */}
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-4 space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="font-bold text-sm text-slate-900">{resolvedAiName}</p>
                  <p className="text-slate-600 capitalize">
                    {modality} · {activeTaskObj.label} · {previewArch.strategyLabel}
                  </p>
                </div>
                {onOpenGpuSettings && (
                  <button
                    type="button"
                    onClick={onOpenGpuSettings}
                    className={`rounded-md border px-2.5 py-1.5 text-xs font-semibold whitespace-nowrap ${
                      gpuBadge.isConnected && !isCpuOnlyColab
                        ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                        : isCpuOnlyColab
                          ? 'border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100'
                          : 'border-blue-200 bg-blue-50 text-blue-800 hover:bg-blue-100'
                    }`}
                  >
                    {gpuBadge.isConnected && !isCpuOnlyColab
                      ? `GPU Ready: ${gpuBadge.detail}`
                      : isCpuOnlyColab
                        ? 'Colab on CPU · Switch to T4 GPU →'
                        : 'Connect Colab GPU v7 →'}
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 tabular-nums">
                <span className="flex items-center gap-1.5 text-slate-700 whitespace-nowrap">
                  <Cpu className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                  VRAM: <strong>~{previewFeasibility.vramRequiredGb.toFixed(1)} GB</strong>
                </span>
                <span className="flex items-center gap-1.5 text-slate-700 whitespace-nowrap">
                  <Clock className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                  Est.: <strong>{previewFeasibility.estimatedTimeText}</strong>
                </span>
                <span className="flex items-center gap-1.5 text-slate-700 whitespace-nowrap">
                  <HardDrive className="h-3.5 w-3.5 text-slate-500 shrink-0" aria-hidden="true" />
                  Disk: <strong>{previewFeasibility.estimatedStorageText}</strong>
                </span>
                <select
                  aria-label="Compute target"
                  value={gpuProfileId}
                  onChange={(e) => setGpuProfileId(e.target.value)}
                  className="ml-auto rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800"
                >
                  <option value="cpu">Browser / CPU</option>
                  <option value="t4-16">Colab Free T4 GPU</option>
                  <option value="l4-24">Colab L4 GPU</option>
                  <option value="a100-40">Colab A100</option>
                </select>
              </div>

              {modality === 'text' && (
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-t border-slate-200 pt-2.5">
                  <label htmlFor="base-model-choice" className="text-[11px] font-semibold text-slate-700">
                    Colab Base AI Model (for real fluent answers):
                  </label>
                  <select
                    id="base-model-choice"
                    value={baseModelChoice}
                    onChange={(e) =>
                      setBaseModelChoice(
                        e.target.value as 'Qwen/Qwen2.5-0.5B-Instruct' | 'Qwen/Qwen2.5-1.5B-Instruct' | 'scratch-mini'
                      )
                    }
                    className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-900"
                  >
                    <option value="Qwen/Qwen2.5-0.5B-Instruct">Qwen2.5-0.5B-Instruct (LoRA · 500M · Fast ~2 min)</option>
                    <option value="Qwen/Qwen2.5-1.5B-Instruct">Qwen2.5-1.5B-Instruct (LoRA · 1.5B · English + Hindi ~4 min)</option>
                    <option value="scratch-mini">Starter MiniGPT (Scratch demo only)</option>
                  </select>
                </div>
              )}
            </div>

            {formError && (
              <div className="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-900">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-rose-600" aria-hidden="true" />
                <span>{formError}</span>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-3">
              <button
                type="button"
                onClick={() => setStep(2)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
              >
                <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                View Data
              </button>
              <button
                type="button"
                onClick={() => void executeTraining(description.trim() || `${activeTaskObj.label} ${modality}`)}
                disabled={training || collecting}
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-6 py-3 text-sm font-bold text-white hover:bg-blue-700 disabled:opacity-60"
              >
                {training || collecting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                    {collecting ? 'Collecting Data...' : 'Training Live...'}
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4" aria-hidden="true" />
                    {gpuBadge.isConnected
                      ? 'Train on Colab GPU'
                      : modality === 'text'
                        ? 'Train My AI Live'
                        : 'Save Plan & Resume on GPU'}
                  </>
                )}
              </button>
            </div>
          </div>
        )}
      </section>

      {/* REAL LIVE TRAINING WORKBENCH (Actual loss curve, batch text, Before vs After, logs!) */}
      <LiveTrainingWorkbench
        telemetry={telemetry}
        isCollecting={collecting}
        onPause={() => void handlePauseLive()}
        onResume={() => void handleResumeLive()}
        onStop={() => void handleStopLive()}
      />

      {/* Interactive Live Prompt Tester (Text AI — test ANY prompt right after training!) */}
      {modality === 'text' && (telemetry.status === 'completed' || trainedBrowserEngineRef.current) && (
        <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Test Your Trained AI Live</h2>
              <p className="text-slate-500">
                Type a starting word or phrase from your topic to run real inference ({lastTrainedOnGpu ? 'Colab GPU MiniGPT' : 'Browser Starter MLP'}).
              </p>
            </div>
            <label className="flex items-center gap-2 text-slate-600 tabular-nums">
              Creativity {testTemperature.toFixed(2)}
              <input
                type="range"
                min={0.2}
                max={1.2}
                step={0.05}
                value={testTemperature}
                onChange={(e) => setTestTemperature(Number(e.target.value))}
                className="w-24"
              />
            </label>
          </div>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              aria-label="Test prompt for your AI"
              value={testPrompt}
              onChange={(e) => setTestPrompt(e.target.value)}
              placeholder="e.g. solar energy"
              className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
            />
            <button
              type="button"
              disabled={testBusy || !testPrompt.trim()}
              onClick={() => void handleRunLiveTextPrompt()}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
            >
              {testBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <Send className="h-3.5 w-3.5" aria-hidden="true" />}
              Run Prompt
            </button>
          </div>
          {testError && (
            <p className="text-rose-800 bg-rose-50 border border-rose-200 rounded-md px-3 py-2">{testError}</p>
          )}
          {testReply && (
            <p className="rounded-lg bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 leading-relaxed">
              “{testReply}”
            </p>
          )}
          <div className="flex flex-wrap gap-2 pt-1">
            {onOpenLibrary && (
              <button
                type="button"
                onClick={onOpenLibrary}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
              >
                Open My Models Library
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            )}
            {activeRun?.trainedModelId && (
              <button
                type="button"
                onClick={() => onOpenRunModel(activeRun.trainedModelId!)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Export Model
              </button>
            )}
            <button
              type="button"
              onClick={onOpenImprovement}
              className="rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
            >
              Improve with More Data
            </button>
          </div>
        </section>
      )}

      {/* Live Image / Audio / Video Generation Tester (Real Colab GPU only) */}
      {step === 3 && isGenerativeMediaTask && (modality === 'image' || modality === 'audio' || modality === 'video') && (
        <section className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5 space-y-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900 capitalize">
                Generate Real {modality} on Colab GPU
              </h2>
              <p className="text-slate-500">
                Calls <code>/generate/{modality}</code> on your running Colab T4 GPU — zero mock outputs.
              </p>
            </div>
            {!gpuBadge.isConnected && onOpenGpuSettings && (
              <button
                type="button"
                onClick={onOpenGpuSettings}
                className="rounded-md border border-blue-200 bg-blue-50 px-2.5 py-1.5 text-xs font-semibold text-blue-800 hover:bg-blue-100 whitespace-nowrap"
              >
                Connect Colab GPU v7 →
              </button>
            )}
          </div>
          {isCpuOnlyColab && (
            <div className="rounded-lg border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950 space-y-1">
              <p className="font-bold">Your Colab tab is running on CPU — not T4 GPU</p>
              <p>
                Image, Audio, and Video generation (plus real Qwen2.5 LoRA) need a T4 GPU. In Colab: tap{' '}
                <strong>Runtime → Change runtime type → T4 GPU</strong>, save, re-run <strong>Quick Cell v7</strong>, and tap the green <strong>Connect</strong> button.
              </p>
            </div>
          )}
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              type="text"
              aria-label={`Prompt to generate ${modality}`}
              value={genPrompt}
              onChange={(e) => {
                setGenPrompt(e.target.value);
                setGenError(null);
              }}
              placeholder={
                modality === 'image'
                  ? 'e.g. A sunset mountain lake in watercolor style'
                  : modality === 'audio'
                    ? 'e.g. Calm bamboo flute with gentle rain'
                    : 'e.g. Golden sunlight over ocean waves'
              }
              className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 focus:border-blue-600 focus:outline-none"
            />
            <button
              type="button"
              disabled={genLoading || !gpuBadge.isConnected || isCpuOnlyColab || genPrompt.trim().length < 2}
              onClick={async () => {
                setGenLoading(true);
                setGenError(null);
                setGenResult(null);
                try {
                  const out = await generateMediaOnWorker(sharedWorkerUrl, sharedWorkerToken, modality, {
                    prompt: genPrompt.trim(),
                    ...(modality === 'video' ? { numFrames: 8, steps: 12 } : {}),
                    ...(modality === 'audio' ? { durationSec: 4 } : {}),
                    ...(modality === 'image' ? { steps: 18, width: 512, height: 512 } : {}),
                  });
                  setGenResult(out);
                } catch (err) {
                  setGenError(explainGpuTrainingError(err));
                } finally {
                  setGenLoading(false);
                }
              }}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
            >
              {genLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />}
              {isCpuOnlyColab ? 'Switch Colab to T4 GPU First' : `Generate ${modality.charAt(0).toUpperCase() + modality.slice(1)}`}
            </button>
          </div>
          {genError && (
            <p className="text-rose-800 bg-rose-50 border border-rose-200 rounded-md px-3 py-2">{genError}</p>
          )}
          {genResult && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50/50 p-3 space-y-2">
              <p className="font-semibold text-emerald-900">Generated by {genResult.modelId}</p>
              {genResult.mimeType.startsWith('image/') ? (
                <img
                  src={`data:${genResult.mimeType};base64,${genResult.dataBase64}`}
                  alt={genPrompt}
                  className="max-h-72 rounded-lg border border-slate-200 bg-white object-contain"
                />
              ) : (
                <audio controls className="w-full" src={`data:${genResult.mimeType};base64,${genResult.dataBase64}`} />
              )}
            </div>
          )}
        </section>
      )}

      {/* Compact Pipeline Summary (Collapsed by default so actual live work takes center stage!) */}
      {activeRun && (
        <details className="rounded-xl border border-slate-200 bg-white">
          <summary className="flex cursor-pointer items-center justify-between gap-2 px-4 py-3 text-xs font-semibold text-slate-700 hover:bg-slate-50">
            <span>
              Pipeline Details: {activeRun.aiName} ({overallProgress}%)
            </span>
            <span className={EXECUTION_STATUS_META[deriveUnifiedRunBadgeStatus(activeRun.status)].badgeClass + ' rounded border px-2 py-0.5 text-[10px]'}>
              {activeRun.status === 'paused-needs-gpu'
                ? 'Needs GPU'
                : EXECUTION_STATUS_META[deriveUnifiedRunBadgeStatus(activeRun.status)].label}
            </span>
          </summary>
          <ol className="grid grid-cols-1 sm:grid-cols-2 gap-2 border-t border-slate-100 p-4 text-xs">
            {activeRun.stages.map((st, idx) => (
              <li key={st.id} className="rounded-md bg-slate-50 px-3 py-2">
                <span className="font-semibold text-slate-900">
                  {idx + 1}. {st.label} — {st.status}
                </span>
                <p className="text-[11px] text-slate-600 mt-0.5">{st.summary}</p>
              </li>
            ))}
          </ol>
        </details>
      )}
    </div>
  );
}
