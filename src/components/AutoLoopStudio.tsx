import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Cpu,
  Download,
  Globe,
  Loader2,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
  Terminal,
  Zap,
} from 'lucide-react';
import type {
  ArchitectureType,
  AutoLoopLogEntry,
  GpuWorkerStatus,
  LossPoint,
  RoundMetric,
  SavedModel,
  StorageAccount,
  VerifiedFact,
} from '../types';
import {
  AI_GOAL_PRESETS,
  AI_LANGUAGES,
  buildGoalDatasetJsonl,
  checkGpuWorkerHealth,
  computeMiniGptParams,
  controlGpuJob,
  formatParamCount,
  generateColabNotebook,
  generateGpuWorkerScript,
  generateLauncherScript,
  generateWithGpuWorker,
  GPU_MODEL_PRESETS,
  listGpuWorkerCheckpoints,
  loadGpuWorkerModel,
  pollGpuJobStatus,
  resumeGpuTrainingFromCheckpoint,
  runGpuWorkerEval,
  submitGpuTrainingJob,
  type AiGoalId,
  type AiLanguage,
  type GpuModelPreset,
  type GpuWorkerCheckpointInfo,
} from '../lib/gpuWorkerBridge';
import {
  createExperimentRecord,
  DEFAULT_GENERATION_CONFIG,
  DEFAULT_MINIGPT_TRAIN_CONFIG,
  updateExperimentFromPoll,
  validateMiniGptConfig,
  type ExperimentRun,
  type GenerationConfig,
  type MiniGptTrainConfig,
} from '../lib/experimentTracker';
import { downloadTextFile } from '../lib/exporters';
import { buildTrainingCorpus } from '../lib/verifier';
import type { ModelBackupRecord } from '../lib/mirrorBackup';
import { LossChart } from './LossChart';
import {
  AdvancedMiniGptPanel,
  CheckpointResumePanel,
  ExperimentTrackerPanel,
  SamplingControlsPanel,
} from './GpuEngineV3Panels';

const SAMPLE_TOPICS = ['Solar Energy', 'Electric Vehicles', 'Python Basics', 'Space Missions'];

export interface AutoLoopRunConfig {
  topic: string;
  rounds: number;
  architecture: ArchitectureType;
  baseModelId: string | null; // null = train fresh from zero
  epochsPerRound: number;
}

interface AutoLoopStudioProps {
  accounts: StorageAccount[];
  facts: VerifiedFact[];
  savedTextModels: SavedModel[];
  initialBaseModelId?: string | null;
  running: boolean;
  progress: number;
  stageMessage: string;
  logs: AutoLoopLogEntry[];
  roundHistory: RoundMetric[];
  lossHistory: LossPoint[];
  latestModel: SavedModel | null;
  onStartAutoLoop: (cfg: AutoLoopRunConfig) => void;
  onStopAutoLoop: () => void;
  onGoToRun: (id: string) => void;
  onOpenAdvancedTextTrainer: () => void;
  onQuickCollectForGpu?: (
    topic: string,
    language: string
  ) => Promise<{ added: number; totalApproved: number; totalWords: number }>;
  driveConnectedCount?: number;
  onBackupModelBeforeUpgrade?: (model: SavedModel) => Promise<ModelBackupRecord>;
  sharedWorkerUrl?: string;
  sharedWorkerToken?: string;
  onChangeSharedWorkerUrl?: (url: string) => void;
  onChangeSharedWorkerToken?: (token: string) => void;
}

export function AutoLoopStudio({
  accounts,
  facts,
  savedTextModels,
  initialBaseModelId = null,
  running,
  progress,
  stageMessage,
  logs,
  roundHistory,
  lossHistory,
  latestModel,
  onStartAutoLoop,
  onStopAutoLoop,
  onGoToRun,
  onOpenAdvancedTextTrainer,
  onQuickCollectForGpu,
  driveConnectedCount = 0,
  onBackupModelBeforeUpgrade,
  sharedWorkerUrl,
  sharedWorkerToken,
  onChangeSharedWorkerUrl,
  onChangeSharedWorkerToken,
}: AutoLoopStudioProps) {
  const [subMode, setSubMode] = useState<'auto-loop' | 'gpu-worker'>('auto-loop');
  const [topic, setTopic] = useState('Solar Energy');
  const [rounds, setRounds] = useState(3);
  const [architecture, setArchitecture] = useState<ArchitectureType>('transformer');
  const [baseModelId, setBaseModelId] = useState<string>(initialBaseModelId || '');
  const [epochsPerRound, setEpochsPerRound] = useState(6);
  // Explicit model-upgrade-only backup state (unchecked by default; never triggers for new models)
  const [backupBeforeUpgrade, setBackupBeforeUpgrade] = useState(false);
  const [backingUpUpgrade, setBackingUpUpgrade] = useState(false);
  const [upgradeBackupFailure, setUpgradeBackupFailure] = useState<{
    record: ModelBackupRecord;
    pendingCfg: AutoLoopRunConfig;
  } | null>(null);
  const [lastVerifiedBackup, setLastVerifiedBackup] = useState<ModelBackupRecord | null>(null);

  // Persistent GPU / Google Colab connection (survives refreshes & tab switches)
  const STORAGE_WORKER_KEY = 'mf_gpu_worker_url_v1';
  const STORAGE_JOB_KEY = 'mf_gpu_last_job_v1';
  const STORAGE_PRESET_KEY = 'mf_gpu_preset_v1';

  const [localWorkerUrl, setLocalWorkerUrl] = useState(() => {
    try {
      return localStorage.getItem(STORAGE_WORKER_KEY) || 'http://localhost:8787';
    } catch {
      return 'http://localhost:8787';
    }
  });
  // Worker Bearer token stays strictly in JS memory (never localStorage)
  const [localWorkerToken, setLocalWorkerToken] = useState('');
  const workerUrl = sharedWorkerUrl ?? localWorkerUrl;
  const setWorkerUrl = onChangeSharedWorkerUrl ?? setLocalWorkerUrl;
  const workerToken = sharedWorkerToken ?? localWorkerToken;
  const setWorkerToken = onChangeSharedWorkerToken ?? setLocalWorkerToken;
  const [useModernGpt, setUseModernGpt] = useState(true);
  const [useQlora, setUseQlora] = useState(true);
  const [miniGptCfg, setMiniGptCfg] = useState<MiniGptTrainConfig>(DEFAULT_MINIGPT_TRAIN_CONFIG);
  const [samplingCfg, setSamplingCfg] = useState<GenerationConfig>(DEFAULT_GENERATION_CONFIG);
  const [workerCheckpoints, setWorkerCheckpoints] = useState<GpuWorkerCheckpointInfo[]>([]);
  const [loadingCheckpoints, setLoadingCheckpoints] = useState(false);
  const [experiments, setExperiments] = useState<ExperimentRun[]>(() => {
    try {
      const raw = localStorage.getItem('mf_experiments_v1');
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch {
      // ignore storage errors
    }
    return [];
  });
  const activeExpIdRef = useRef<string | null>(null);
  const [workerEvalResult, setWorkerEvalResult] = useState<{
    ok: boolean;
    valLoss?: number;
    perplexity?: number;
    repetitionRatio?: number;
    englishSample?: string;
    hindiSample?: string;
    notes?: string;
  } | null>(null);
  const [workerStatus, setWorkerStatus] = useState<GpuWorkerStatus | null>(null);
  const [workerChecking, setWorkerChecking] = useState(false);
  const [workerError, setWorkerError] = useState<string | null>(null);
  const [lastHeartbeat, setLastHeartbeat] = useState<string | null>(null);
  const [autoKeepAlive, setAutoKeepAlive] = useState(true);
  const [reconnecting, setReconnecting] = useState(false);
  const [gpuMode, setGpuMode] = useState<'scratch-transformer' | 'lora-finetune'>('scratch-transformer');
  const [gpuPresetId, setGpuPresetId] = useState<GpuModelPreset['id']>(() => {
    try {
      const saved = localStorage.getItem(STORAGE_PRESET_KEY);
      if (saved === 'minigpt-1.8m' || saved === 'minigpt-5m' || saved === 'minigpt-14m') {
        return saved;
      }
    } catch {
      // ignore storage errors
    }
    return 'minigpt-1.8m';
  });
  const [hfBaseModel, setHfBaseModel] = useState('Qwen/Qwen2.5-0.5B-Instruct');
  const [gpuEpochs, setGpuEpochs] = useState(8);

  // What kind of AI to build (Name, Role/Goal, Language, Topic, Instructions)
  const [gpuAiType, setGpuAiType] = useState<AiGoalId>('qa-assistant');
  const [gpuAiName, setGpuAiName] = useState(AI_GOAL_PRESETS[0].defaultAiName);
  const [gpuLanguage, setGpuLanguage] = useState<AiLanguage>(AI_GOAL_PRESETS[0].defaultLanguage);
  const [gpuSystemPrompt, setGpuSystemPrompt] = useState(AI_GOAL_PRESETS[0].defaultSystemPrompt);
  const [gpuCollecting, setGpuCollecting] = useState(false);
  const [gpuCollectNote, setGpuCollectNote] = useState<string | null>(null);

  const [gpuJobId, setGpuJobId] = useState<string | null>(() => {
    try {
      return localStorage.getItem(STORAGE_JOB_KEY);
    } catch {
      return null;
    }
  });
  const [gpuJobState, setGpuJobState] = useState<{
    status: string;
    progress: number;
    message: string;
    paramCount?: number;
    trainLoss?: number;
    valLoss?: number;
    step?: number;
    totalSteps?: number;
    stepsPerSec?: number;
    etaSec?: number;
    liveSample?: string;
    liveLogs?: string[];
    lossHistory?: Array<{ step: number; trainLoss: number; valLoss?: number }>;
  } | null>(null);
  const [clientGpuLogs, setClientGpuLogs] = useState<string[]>([]);
  const lastLoggedMsgRef = useRef<string>('');
  const [gpuPrompt, setGpuPrompt] = useState(AI_GOAL_PRESETS[0].defaultPrompt);
  const [gpuOutput, setGpuOutput] = useState('');
  const [gpuGenerating, setGpuGenerating] = useState(false);

  const pollTimer = useRef<number | null>(null);
  const heartbeatTimer = useRef<number | null>(null);

  const appendClientGpuLog = (msg: string) => {
    const ts = new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
    setClientGpuLogs((prev) => [...prev.slice(-39), `${ts} ${msg}`]);
  };

  const selectAiGoal = (presetId: AiGoalId) => {
    const found = AI_GOAL_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    setGpuAiType(presetId);
    setGpuAiName(found.defaultAiName);
    setGpuLanguage(found.defaultLanguage);
    setGpuSystemPrompt(found.defaultSystemPrompt);
    setGpuPrompt(found.defaultPrompt);
    setHfBaseModel(found.defaultHfBase);
  };

  const activePreset =
    GPU_MODEL_PRESETS.find((p) => p.id === gpuPresetId) || GPU_MODEL_PRESETS[0];

  const estimatedParams = computeMiniGptParams({
    vocabSize: miniGptCfg.vocabSize,
    contextLen: miniGptCfg.contextLen,
    embedDim: miniGptCfg.embedDim,
    hiddenDim: miniGptCfg.hiddenDim,
    nLayers: miniGptCfg.nLayers,
  });

  useEffect(() => {
    if (initialBaseModelId) {
      setBaseModelId(initialBaseModelId);
      setUpgradeBackupFailure(null);
    }
  }, [initialBaseModelId]);

  const selectedUpgradeModel = baseModelId
    ? savedTextModels.find((m) => m.id === baseModelId) ?? null
    : null;

  const runUpgradeWithOptionalBackup = async (cfg: AutoLoopRunConfig, skipBackup = false) => {
    setUpgradeBackupFailure(null);
    setLastVerifiedBackup(null);

    if (!cfg.baseModelId || !backupBeforeUpgrade || skipBackup || !onBackupModelBeforeUpgrade) {
      onStartAutoLoop(cfg);
      return;
    }

    const target = savedTextModels.find((m) => m.id === cfg.baseModelId);
    if (!target) {
      onStartAutoLoop(cfg);
      return;
    }

    setBackingUpUpgrade(true);
    try {
      const record = await onBackupModelBeforeUpgrade(target);
      if (record.status === 'completed') {
        setLastVerifiedBackup(record);
        onStartAutoLoop(cfg);
      } else {
        // Block automatic upgrade until user explicitly decides to retry or proceed without backup
        setUpgradeBackupFailure({ record, pendingCfg: cfg });
      }
    } finally {
      setBackingUpUpgrade(false);
    }
  };

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_WORKER_KEY, workerUrl);
    } catch {
      // ignore storage errors
    }
  }, [workerUrl]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_PRESET_KEY, gpuPresetId);
    } catch {
      // ignore storage errors
    }
  }, [gpuPresetId]);

  useEffect(() => {
    try {
      localStorage.setItem('mf_experiments_v1', JSON.stringify(experiments.slice(0, 40)));
    } catch {
      // ignore storage errors
    }
  }, [experiments]);

  useEffect(() => {
    if (gpuJobId) localStorage.setItem(STORAGE_JOB_KEY, gpuJobId);
    else localStorage.removeItem(STORAGE_JOB_KEY);
  }, [gpuJobId]);

  useEffect(() => {
    return () => {
      if (pollTimer.current !== null) window.clearTimeout(pollTimer.current);
      if (heartbeatTimer.current !== null) window.clearInterval(heartbeatTimer.current);
    };
  }, []);

  const totalGb = accounts.reduce((sum, a) => sum + a.capacityGb, 0);
  const approvedFacts = facts.filter((f) => f.approved && f.status !== 'conflict').length;
  const approvedCorpus = buildTrainingCorpus(facts, 50, true);

  const pollJob = (targetUrl: string, jobId: string) => {
    if (pollTimer.current !== null) window.clearTimeout(pollTimer.current);
    pollTimer.current = window.setTimeout(async () => {
      try {
        const st = await pollGpuJobStatus(targetUrl, jobId, workerToken);
        setGpuJobState(st);
        if (activeExpIdRef.current) {
          const eid = activeExpIdRef.current;
          setExperiments((prev) =>
            prev.map((ex) => (ex.id === eid ? updateExperimentFromPoll(ex, st) : ex))
          );
        }
        if (st.message && st.message !== lastLoggedMsgRef.current) {
          lastLoggedMsgRef.current = st.message;
          appendClientGpuLog(`[gpu·${st.status}] ${Math.round(st.progress)}% — ${st.message}`);
        }
        setLastHeartbeat(new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }));
        if (st.status === 'running' || st.status === 'queued' || st.status === 'initializing' || st.status === 'recovering') {
          pollJob(targetUrl, jobId);
        } else {
          pollTimer.current = null;
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Lost connection to GPU worker.';
        setWorkerError(msg);
        appendClientGpuLog(`[warn] ${msg}`);
        pollTimer.current = null;
      }
    }, 1500);
  };

  const connectWorker = async (targetUrl: string, silent = false) => {
    if (!silent) {
      setWorkerChecking(true);
      setWorkerError(null);
    }
    try {
      const status = await checkGpuWorkerHealth(targetUrl, workerToken);
      setWorkerStatus(status);
      setReconnecting(false);
      setWorkerError(null);
      setLastHeartbeat(
        new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })
      );
      const resumeId = status.activeJobId || gpuJobId || status.lastJobId || null;
      if (resumeId && status.busy && pollTimer.current === null) {
        setGpuJobId(resumeId);
        pollJob(targetUrl, resumeId);
      }
    } catch (err) {
      setWorkerStatus(null);
      if (silent) {
        setReconnecting(true);
      } else {
        setWorkerError(
          err instanceof Error
            ? err.message
            : 'Could not reach GPU worker. Launch Colab (.ipynb) or Worker (.py) and retry.'
        );
      }
    } finally {
      if (!silent) setWorkerChecking(false);
    }
  };

  const handleCheckWorker = () => connectWorker(workerUrl, false);

  // Auto-connect on load when a saved HTTPS Colab tunnel URL is present
  useEffect(() => {
    const trimmed = workerUrl.trim();
    if (trimmed.startsWith('https://')) {
      setSubMode('gpu-worker');
      void connectWorker(trimmed, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Keep-alive heartbeat every 20s while connected or auto-reconnecting
  useEffect(() => {
    if (heartbeatTimer.current !== null) {
      window.clearInterval(heartbeatTimer.current);
      heartbeatTimer.current = null;
    }
    if (!autoKeepAlive) return;
    if (!workerStatus?.online && !reconnecting) return;

    heartbeatTimer.current = window.setInterval(() => {
      void connectWorker(workerUrl, true);
    }, 20000);

    return () => {
      if (heartbeatTimer.current !== null) {
        window.clearInterval(heartbeatTimer.current);
        heartbeatTimer.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoKeepAlive, workerStatus?.online, reconnecting, workerUrl]);

  const handleQuickCollectData = async () => {
    if (!onQuickCollectForGpu || topic.trim().length < 2) return;
    setGpuCollecting(true);
    setGpuCollectNote(null);
    setWorkerError(null);
    try {
      const res = await onQuickCollectForGpu(topic.trim(), gpuLanguage);
      setGpuCollectNote(
        `Collected +${res.added} new facts! Ready: ${res.totalApproved} facts (${res.totalWords.toLocaleString()} words).`
      );
      appendClientGpuLog(
        `[data] Auto-collected +${res.added} facts for "${topic.trim()}" (${res.totalWords.toLocaleString()} words total)`
      );
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : 'Could not collect internet data.');
    } finally {
      setGpuCollecting(false);
    }
  };

  const handleStartGpuTrain = async () => {
    setWorkerError(null);
    if (approvedCorpus.factCount === 0) {
      setWorkerError('Click "Auto-Collect Data" above or upload a dataset in the Data tab first.');
      return;
    }
    const approvedFactsList = facts.filter((f) => f.approved && f.status !== 'conflict');
    const cfgCheck = validateMiniGptConfig(miniGptCfg);
    if (gpuMode === 'scratch-transformer' && !cfgCheck.valid) {
      setWorkerError(`Invalid MiniGPT config: ${cfgCheck.errors.join(' ')}`);
      return;
    }

    const jsonl = buildGoalDatasetJsonl(approvedFactsList, {
      aiName: gpuAiName.trim() || 'My Custom AI',
      aiType: gpuAiType,
      language: gpuLanguage,
      systemPrompt: gpuSystemPrompt.trim(),
    });

    const expRecord = createExperimentRecord({
      modelName: gpuAiName.trim() || 'My Custom AI',
      engineId: gpuMode === 'lora-finetune' ? 'text-lora-qlora' : 'text-minigpt-scratch',
      config: { ...miniGptCfg, epochs: gpuEpochs },
      datasetTexts: approvedFactsList.map((f) => f.statement),
      datasetWords: approvedCorpus.wordCount,
      existing: experiments,
      aiType: gpuAiType,
      language: gpuLanguage,
      paramCount: gpuMode === 'scratch-transformer' ? estimatedParams : undefined,
    });

    const activeGoalObj = AI_GOAL_PRESETS.find((p) => p.id === gpuAiType);
    setClientGpuLogs([]);
    lastLoggedMsgRef.current = '';
    appendClientGpuLog(
      `[start] Launching "${expRecord.modelName}" v${expRecord.modelVersion} (${expRecord.configHash} · ${approvedFactsList.length} docs · ${gpuLanguage})...`
    );

    try {
      const { jobId } = await submitGpuTrainingJob(
        workerUrl,
        {
          jobName: `mf-${gpuPresetId}-${(gpuAiName || topic).toLowerCase().replace(/[^a-z0-9]+/g, '-')}`,
          mode: gpuMode,
          engineId: expRecord.engineId,
          baseModel: hfBaseModel.trim() || 'Qwen/Qwen2.5-0.5B-Instruct',
          architecture: 'transformer',
          epochs: gpuEpochs,
          maxSteps: miniGptCfg.maxSteps,
          learningRate: gpuMode === 'lora-finetune' ? 0.0002 : miniGptCfg.learningRate,
          minLrRatio: miniGptCfg.minLrRatio,
          scheduler: miniGptCfg.scheduler,
          weightDecay: miniGptCfg.weightDecay,
          maxGradNorm: miniGptCfg.maxGradNorm,
          batchSize: miniGptCfg.batchSize,
          contextLen: miniGptCfg.contextLen,
          vocabSize: miniGptCfg.vocabSize,
          embedDim: miniGptCfg.embedDim,
          hiddenDim: miniGptCfg.hiddenDim,
          nLayers: miniGptCfg.nLayers,
          nHeads: miniGptCfg.nHeads,
          nKvHeads: useModernGpt ? miniGptCfg.nKvHeads : miniGptCfg.nHeads,
          dropout: miniGptCfg.dropout,
          useRope: useModernGpt && miniGptCfg.useRope,
          useRmsNorm: useModernGpt && miniGptCfg.useRmsNorm,
          useSwiGlu: useModernGpt && miniGptCfg.useSwiGlu,
          tieEmbeddings: miniGptCfg.tieEmbeddings,
          gradientCheckpointing: miniGptCfg.gradientCheckpointing,
          gradAccumSteps: miniGptCfg.gradAccumSteps,
          warmupSteps: miniGptCfg.warmupSteps,
          seed: miniGptCfg.seed,
          valRatio: miniGptCfg.valRatio,
          testRatio: miniGptCfg.testRatio,
          evalEverySteps: miniGptCfg.evalEverySteps,
          ckptEverySteps: miniGptCfg.ckptEverySteps,
          useQlora,
          useBpe: true,
          useByteBpe: miniGptCfg.useByteBpe,
          experimentId: expRecord.id,
          modelVersion: expRecord.modelVersion,
          configHash: expRecord.configHash,
          datasetHash: expRecord.datasetHash,
          datasetJsonl: jsonl,
          aiName: expRecord.modelName,
          aiType: gpuAiType,
          aiGoal: activeGoalObj?.label || gpuAiType,
          language: gpuLanguage,
          systemPrompt: gpuSystemPrompt.trim(),
        },
        workerToken
      );
      activeExpIdRef.current = expRecord.id;
      setExperiments((prev) => [{ ...expRecord, jobId, status: 'running' }, ...prev.slice(0, 39)]);
      setGpuJobId(jobId);
      setGpuJobState({
        status: 'running',
        progress: 2,
        message: `Starting ${expRecord.modelName} v${expRecord.modelVersion} (${formatParamCount(estimatedParams)}) on GPU...`,
      });
      pollJob(workerUrl, jobId);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed starting GPU training.';
      setWorkerError(msg);
      appendClientGpuLog(`[error] ${msg}`);
    }
  };

  const handleRefreshCheckpoints = async () => {
    setLoadingCheckpoints(true);
    setWorkerError(null);
    try {
      const list = await listGpuWorkerCheckpoints(workerUrl, workerToken);
      setWorkerCheckpoints(list);
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : 'Could not fetch worker checkpoints.');
    } finally {
      setLoadingCheckpoints(false);
    }
  };

  const handleResumeCheckpoint = async (filename: string) => {
    setWorkerError(null);
    const approvedFactsList = facts.filter((f) => f.approved && f.status !== 'conflict');
    if (approvedFactsList.length < 3) {
      setWorkerError('Need at least 3 approved examples to resume training with held-out validation.');
      return;
    }
    const jsonl = buildGoalDatasetJsonl(approvedFactsList, {
      aiName: gpuAiName.trim() || 'Resumed AI',
      aiType: gpuAiType,
      language: gpuLanguage,
      systemPrompt: gpuSystemPrompt.trim(),
    });
    try {
      const { jobId } = await resumeGpuTrainingFromCheckpoint(
        workerUrl,
        filename,
        jsonl,
        { extraEpochs: Math.max(1, Math.min(20, gpuEpochs)) },
        workerToken
      );
      setGpuJobId(jobId);
      setGpuJobState({ status: 'running', progress: 2, message: `Resuming from ${filename}...` });
      appendClientGpuLog(`[resume] Resumed training job ${jobId} from ${filename}`);
      pollJob(workerUrl, jobId);
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : 'Resume failed.');
    }
  };

  const handleLoadCheckpointModel = async (filename: string) => {
    setWorkerError(null);
    try {
      const res = await loadGpuWorkerModel(workerUrl, filename, workerToken);
      appendClientGpuLog(`[load] Hot-loaded ${filename} (${formatParamCount(res.paramCount)} · ${res.format})`);
      setGpuJobState((prev) =>
        prev
          ? { ...prev, status: 'completed', message: `Loaded ${filename} (${formatParamCount(res.paramCount)}) for testing` }
          : { status: 'completed', progress: 100, message: `Loaded ${filename} (${formatParamCount(res.paramCount)}) for testing` }
      );
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : 'Failed loading model checkpoint.');
    }
  };

  const handleJobControl = async (action: 'pause' | 'resume' | 'cancel') => {
    if (!gpuJobId) return;
    setWorkerError(null);
    try {
      const res = await controlGpuJob(workerUrl, gpuJobId, action, workerToken);
      appendClientGpuLog(`[control] ${action.toUpperCase()} → ${res.status}`);
      pollJob(workerUrl, gpuJobId);
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : `Failed to ${action} job.`);
    }
  };

  const handleRunWorkerEval = async () => {
    setWorkerError(null);
    try {
      const res = await runGpuWorkerEval(workerUrl, workerToken);
      setWorkerEvalResult(res);
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : 'Worker evaluation failed.');
    }
  };

  const handleGpuGenerate = async () => {
    if (!gpuPrompt.trim()) return;
    setGpuGenerating(true);
    setWorkerError(null);
    try {
      const txt = await generateWithGpuWorker(workerUrl, gpuPrompt.trim(), samplingCfg.maxTokens, {
        token: workerToken,
        temperature: samplingCfg.temperature,
        topK: samplingCfg.topK,
        topP: samplingCfg.topP,
        repetitionPenalty: samplingCfg.repetitionPenalty,
        seed: samplingCfg.seed,
        stopOnEos: samplingCfg.stopOnEos,
        systemPrompt: gpuSystemPrompt.trim(),
      });
      setGpuOutput(txt);
    } catch (err) {
      setWorkerError(err instanceof Error ? err.message : 'Generation failed.');
    } finally {
      setGpuGenerating(false);
    }
  };

  const gpuLossPoints: LossPoint[] = (gpuJobState?.lossHistory ?? []).map((p, idx) => ({
    step: p.step ?? idx + 1,
    epoch: idx + 1,
    loss: p.trainLoss,
    perplexity: Number(Math.exp(Math.min(10, p.trainLoss)).toFixed(2)),
    valLoss: p.valLoss,
  }));

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
      {/* Sub-mode switcher: Live In-App Autonomous Loop vs One-Command GPU Runner */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-200 pb-4">
        <div>
          <h2 className="text-lg font-bold text-slate-900">
            {subMode === 'auto-loop'
              ? 'Live Self-Improving AI Trainer (Watch It Learn)'
              : 'Persistent Google Colab & GPU Runner (1M+ Parameters)'}
          </h2>
          <p className="text-xs text-slate-600 mt-0.5">
            {subMode === 'auto-loop'
              ? 'AI collects real internet data, cross-verifies it, splits Train/Val, trains, finds its weak spots, and improves round by round right in front of you.'
              : 'Stays connected with saved URL, 20s heartbeat keep-alive & Drive checkpoints — train real 1.8M, 4.9M, or 14.4M MiniGPT models from scratch on Colab T4 GPU.'}
          </p>
        </div>

        <div className="inline-flex rounded-lg bg-slate-100 p-1 shrink-0 self-start">
          <button
            type="button"
            onClick={() => setSubMode('auto-loop')}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
              subMode === 'auto-loop'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Zap className="h-3.5 w-3.5" aria-hidden="true" />
            Live Auto-Loop
          </button>
          <button
            type="button"
            onClick={() => setSubMode('gpu-worker')}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-colors whitespace-nowrap ${
              subMode === 'gpu-worker'
                ? 'bg-white text-slate-900 shadow-sm'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            GPU Runner (1M+)
          </button>
        </div>
      </div>

      {/* === LIVE AUTONOMOUS COLLECT -> VERIFY -> TRAIN -> TEST -> IMPROVE LOOP === */}
      {subMode === 'auto-loop' && (
        <div className="space-y-5">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (topic.trim().length < 2 || running || backingUpUpgrade) return;
              void runUpgradeWithOptionalBackup({
                topic: topic.trim(),
                rounds,
                architecture,
                baseModelId: baseModelId || null,
                epochsPerRound,
              });
            }}
            className="space-y-4"
          >
            <div className="flex flex-col sm:flex-row gap-2.5">
              <label htmlFor="auto-topic" className="sr-only">
                Topic to research and train on
              </label>
              <input
                id="auto-topic"
                type="text"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                disabled={running || backingUpUpgrade}
                placeholder="Topic in English or Hindi (e.g. Solar Energy)..."
                className="flex-1 rounded-lg border border-slate-300 px-4 py-2.5 text-sm text-slate-900 focus:border-blue-600"
              />
              {!running ? (
                <button
                  type="submit"
                  disabled={topic.trim().length < 2 || backingUpUpgrade}
                  className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap shrink-0"
                >
                  {backingUpUpgrade ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                      Backing Up &amp; Verifying...
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4" aria-hidden="true" />
                      {selectedUpgradeModel
                        ? `Upgrade to v${(selectedUpgradeModel.version ?? 1) + 1}`
                        : 'Start Live Auto-Train'}
                    </>
                  )}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={onStopAutoLoop}
                  className="inline-flex items-center justify-center gap-2 rounded-lg bg-red-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-red-700 whitespace-nowrap shrink-0"
                >
                  <Square className="h-4 w-4" aria-hidden="true" />
                  Stop Loop
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
              <div>
                <label htmlFor="loop-base" className="block font-semibold text-slate-700 mb-1">
                  Start mode
                </label>
                <select
                  id="loop-base"
                  value={baseModelId}
                  disabled={running}
                  onChange={(e) => setBaseModelId(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900"
                >
                  <option value="">Fresh model from zero</option>
                  {savedTextModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      Improve: {m.name} (v{m.version ?? 1})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="loop-arch" className="block font-semibold text-slate-700 mb-1">
                  Architecture
                </label>
                <select
                  id="loop-arch"
                  value={architecture}
                  disabled={running || Boolean(baseModelId)}
                  onChange={(e) => setArchitecture(e.target.value as ArchitectureType)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs text-slate-900 disabled:bg-slate-50"
                >
                  <option value="transformer">Causal Transformer</option>
                  <option value="mlp">Fast Neural MLP</option>
                  <option value="gru">Gated GRU</option>
                </select>
              </div>
              <div>
                <label htmlFor="loop-rounds" className="block font-semibold text-slate-700 mb-1">
                  Improve rounds ({rounds})
                </label>
                <input
                  id="loop-rounds"
                  type="range"
                  min={1}
                  max={5}
                  value={rounds}
                  disabled={running}
                  onChange={(e) => setRounds(Number(e.target.value))}
                  className="w-full accent-blue-600 mt-2"
                />
              </div>
              <div>
                <label htmlFor="loop-epochs" className="block font-semibold text-slate-700 mb-1">
                  Epochs per round ({epochsPerRound})
                </label>
                <input
                  id="loop-epochs"
                  type="range"
                  min={3}
                  max={14}
                  value={epochsPerRound}
                  disabled={running}
                  onChange={(e) => setEpochsPerRound(Number(e.target.value))}
                  className="w-full accent-blue-600 mt-2"
                />
              </div>
            </div>

            {/* Backup control appears ONLY when upgrading an existing model */}
            {selectedUpgradeModel && (
              <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-3.5 space-y-2.5 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="h-4 w-4 text-blue-700 shrink-0" aria-hidden="true" />
                    <span className="font-bold text-slate-900">
                      Upgrading: {selectedUpgradeModel.name}
                    </span>
                    <span className="font-mono text-[11px] text-blue-800">
                      v{selectedUpgradeModel.version ?? 1} → v{(selectedUpgradeModel.version ?? 1) + 1}
                    </span>
                  </div>
                  <span className="text-[11px] text-slate-600">
                    Previous version v{selectedUpgradeModel.version ?? 1} stays preserved
                  </span>
                </div>

                <label className="flex items-start gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={backupBeforeUpgrade}
                    disabled={running || backingUpUpgrade}
                    onChange={(e) => {
                      setBackupBeforeUpgrade(e.target.checked);
                      setUpgradeBackupFailure(null);
                    }}
                    className="mt-0.5 accent-blue-600"
                  />
                  <span>
                    <strong className="text-slate-900">Backup before upgrade</strong> — Save a complete
                    recoverable copy of v{selectedUpgradeModel.version ?? 1} to Drive Account A and a
                    SHA-256 verified duplicate to Account B before training starts.
                    {driveConnectedCount < 2 && (
                      <span className="block text-[11px] text-amber-700 mt-0.5">
                        {driveConnectedCount === 0
                          ? 'No Google Drive accounts connected yet — connect Account A & B in Cloud Storage first.'
                          : 'Only 1 Google Drive account connected — connect the second account for a verified duplicate.'}
                      </span>
                    )}
                  </span>
                </label>

                {lastVerifiedBackup && (
                  <p role="status" className="text-[11px] text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-1.5">
                    Verified backup saved: {lastVerifiedBackup.modelName} v{lastVerifiedBackup.modelVersion}{' '}
                    ({lastVerifiedBackup.primaryAccountSlot} + {lastVerifiedBackup.backupAccountSlot}) ·{' '}
                    SHA-256 {lastVerifiedBackup.sha256.slice(0, 12)}…
                  </p>
                )}

                {upgradeBackupFailure && (
                  <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-3 space-y-2 text-red-900">
                    <p className="font-semibold flex items-center gap-1.5">
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                      Upgrade paused — backup could not be verified
                    </p>
                    <p className="text-[11px]">{upgradeBackupFailure.record.error}</p>
                    <div className="flex flex-wrap gap-2 pt-0.5">
                      <button
                        type="button"
                        onClick={() => void runUpgradeWithOptionalBackup(upgradeBackupFailure.pendingCfg, false)}
                        className="rounded-lg bg-blue-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-blue-700"
                      >
                        Retry Backup
                      </button>
                      <button
                        type="button"
                        onClick={() => void runUpgradeWithOptionalBackup(upgradeBackupFailure.pendingCfg, true)}
                        className="rounded-lg border border-red-300 bg-white px-3 py-1.5 text-[11px] font-semibold text-red-800 hover:bg-red-100"
                      >
                        Proceed Without Backup
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
              <span>Quick topics:</span>
              {SAMPLE_TOPICS.map((t) => (
                <button
                  key={t}
                  type="button"
                  disabled={running}
                  onClick={() => setTopic(t)}
                  className="text-slate-700 underline decoration-slate-300 underline-offset-2 hover:text-blue-700"
                >
                  {t}
                </button>
              ))}
            </div>
          </form>

          {/* Progress Bar */}
          {(running || progress > 0) && (
            <div role="status" className="space-y-1.5">
              <div className="flex items-center justify-between text-xs gap-2">
                <span className="font-semibold text-slate-800 inline-flex items-center gap-1.5">
                  {running && <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />}
                  {stageMessage || 'Ready'}
                </span>
                <span className="font-mono tabular-nums text-slate-500">{Math.round(progress)}%</span>
              </div>
              <div className="h-2 rounded-full bg-slate-100 overflow-hidden">
                <div
                  className="h-full rounded-full bg-blue-600 transition-all duration-300"
                  style={{ width: `${Math.max(2, progress)}%` }}
                />
              </div>
            </div>
          )}

          {/* Live Dual Loss Curve + Real Held-Out Metrics */}
          {(lossHistory.length > 0 || latestModel) && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 pt-2 border-t border-slate-200">
              <div className="lg:col-span-7 space-y-2">
                <LossChart points={lossHistory} height={190} />
              </div>
              <div className="lg:col-span-5 flex flex-col justify-between gap-3">
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                    <p className="text-[11px] text-slate-500">Val Loss (Unseen)</p>
                    <p className="text-lg font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                      {latestModel?.valLoss !== undefined ? latestModel.valLoss.toFixed(3) : '—'}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                    <p className="text-[11px] text-slate-500">Top-1 Val Acc</p>
                    <p className="text-lg font-bold font-mono tabular-nums text-blue-700 mt-0.5">
                      {latestModel?.top1Accuracy !== undefined
                        ? `${latestModel.top1Accuracy.toFixed(1)}%`
                        : '—'}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                    <p className="text-[11px] text-slate-500">Top-5 Val Acc</p>
                    <p className="text-lg font-bold font-mono tabular-nums text-emerald-700 mt-0.5">
                      {latestModel?.top5Accuracy !== undefined
                        ? `${latestModel.top5Accuracy.toFixed(1)}%`
                        : '—'}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                    <p className="text-[11px] text-slate-500">Parameters</p>
                    <p className="text-lg font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                      {latestModel ? latestModel.parameterCount.toLocaleString() : '—'}
                    </p>
                  </div>
                </div>

                {latestModel && !running && (
                  <button
                    type="button"
                    onClick={() => onGoToRun(latestModel.id)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
                  >
                    Test &amp; Export {latestModel.name} (v{latestModel.version ?? 1})
                    <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Round-by-Round Improvement Proof Table */}
          {roundHistory.length > 0 && (
            <div className="border border-slate-200 rounded-xl overflow-hidden">
              <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200">
                <h3 className="text-xs font-bold text-slate-800">
                  Round-by-Round Improvement Log (Held-Out Validation)
                </h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-white text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="px-3 py-2 font-medium">Round</th>
                      <th className="px-3 py-2 font-medium">Search Focus</th>
                      <th className="px-3 py-2 font-medium text-right">Facts</th>
                      <th className="px-3 py-2 font-medium text-right">Val Loss</th>
                      <th className="px-3 py-2 font-medium text-right">Top-1 / Top-5</th>
                      <th className="px-3 py-2 font-medium">Weak Words Found</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {roundHistory.map((r) => (
                      <tr key={r.round} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-bold text-slate-900 whitespace-nowrap">
                          R{r.round}
                        </td>
                        <td className="px-3 py-2 text-slate-700 max-w-[180px] truncate">
                          {r.focusQuery}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                          +{r.newFactsAdded} ({r.totalFacts})
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums whitespace-nowrap">
                          <span className="font-semibold text-slate-900">{r.valLoss.toFixed(3)}</span>
                          {r.deltaValLoss !== null && (
                            <span
                              className={`ml-1.5 text-[11px] ${
                                r.deltaValLoss <= 0 ? 'text-emerald-700' : 'text-amber-700'
                              }`}
                            >
                              {r.deltaValLoss <= 0 ? '' : '+'}
                              {r.deltaValLoss.toFixed(2)}
                            </span>
                          )}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700 whitespace-nowrap">
                          {r.top1Accuracy.toFixed(1)}% / {r.top5Accuracy.toFixed(1)}%
                        </td>
                        <td className="px-3 py-2 text-slate-500 max-w-[200px] truncate">
                          {r.weakTokens.slice(0, 4).join(', ') || '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Live Activity Feed ("vo mere samane...") */}
          {logs.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-slate-950 text-slate-100 p-3.5 space-y-1.5 max-h-56 overflow-y-auto font-mono text-[11px]">
              {logs.map((entry) => (
                <div key={entry.id} className="flex items-start gap-2 leading-relaxed">
                  <span className="text-slate-500 shrink-0 tabular-nums">{entry.time}</span>
                  <span
                    className={`shrink-0 font-semibold ${
                      entry.tone === 'success'
                        ? 'text-emerald-400'
                        : entry.tone === 'warn'
                          ? 'text-amber-400'
                          : entry.tone === 'error'
                            ? 'text-red-400'
                            : 'text-blue-400'
                    }`}
                  >
                    [R{entry.round}·{entry.stage}]
                  </span>
                  <span className="text-slate-200 break-words">{entry.message}</span>
                </div>
              ))}
            </div>
          )}

          <div className="pt-3 border-t border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
            <span className="tabular-nums">
              {approvedFacts} approved facts ready ({approvedCorpus.wordCount.toLocaleString()} words) ·{' '}
              {totalGb.toLocaleString()} GB capacity plan
            </span>
            <button
              type="button"
              onClick={onOpenAdvancedTextTrainer}
              className="font-semibold text-blue-700 hover:underline"
            >
              Advanced Text Trainer (Custom dims &amp; manual steps)
            </button>
          </div>
        </div>
      )}

      {/* === ONE-COMMAND GPU WORKER BRIDGE (NO COLAB NOTEBOOKS!) === */}
      {subMode === 'gpu-worker' && (
        <div className="space-y-5">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <p className="text-xs font-bold text-slate-900">
                  Step 1 — Download &amp; launch the GPU Worker
                </p>
                <p className="text-[11px] text-slate-600 mt-0.5">
                  On <strong>Google Colab</strong>, upload <strong>Colab (.ipynb)</strong> and click
                  Run All. On a local GPU PC or server, run <strong>Worker (.py)</strong> (do not
                  upload <code>.py</code> directly to Colab).
                </p>
              </div>
              <div className="flex flex-wrap gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      'ModelFoundry_GPU_Worker.ipynb',
                      generateColabNotebook(),
                      'application/x-ipynb+json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  Colab (.ipynb)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      'modelfoundry_worker.py',
                      generateGpuWorkerScript(),
                      'text/x-python'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  Worker (.py)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      'start_gpu_worker.bat',
                      generateLauncherScript('bat'),
                      'text/plain'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                >
                  <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
                  Windows (.bat)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      'start_gpu_worker.sh',
                      generateLauncherScript('sh'),
                      'text/x-shellscript'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                >
                  <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
                  Linux/Mac (.sh)
                </button>
              </div>
            </div>
          </div>

          <div className="space-y-3">
            <label htmlFor="gpu-worker-url" className="block text-xs font-bold text-slate-900">
              Step 2 — Connect to your running GPU Worker
            </label>
            <div className="flex flex-col sm:flex-row gap-2.5">
              <input
                id="gpu-worker-url"
                type="url"
                value={workerUrl}
                onChange={(e) => setWorkerUrl(e.target.value)}
                placeholder="http://localhost:8787 or https://your-gpu-tunnel.example"
                className="flex-1 rounded-lg border border-slate-300 px-3.5 py-2 text-sm font-mono text-slate-900"
              />
              <button
                type="button"
                onClick={handleCheckWorker}
                disabled={workerChecking}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${workerChecking ? 'animate-spin' : ''}`} />
                Connect Worker
              </button>
            </div>

            <div className="space-y-1">
              <label htmlFor="gpu-worker-token" className="block text-[11px] font-semibold text-slate-700">
                Bearer Access Token (in-memory only — copy <code>mf_...</code> printed by your Colab worker)
              </label>
              <input
                id="gpu-worker-token"
                type="password"
                value={workerToken}
                onChange={(e) => setWorkerToken(e.target.value)}
                placeholder="mf_... (never share or commit this token)"
                className="w-full rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-mono text-slate-900"
              />
            </div>

            {workerStatus && (
              <div className="text-xs font-medium text-emerald-900 bg-emerald-50 border border-emerald-200 rounded-lg px-3.5 py-2.5 space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span>
                    Connected! <strong>{workerStatus.gpuName}</strong> ({workerStatus.device}
                    {workerStatus.vramGb ? ` · ${workerStatus.vramGb} GB VRAM` : ''}
                    {typeof workerStatus.uptimeSec === 'number'
                      ? ` · up ${Math.floor(workerStatus.uptimeSec / 60)}m`
                      : ''}
                    )
                    {lastHeartbeat ? ` · Heartbeat ${lastHeartbeat}` : ''}
                  </span>
                  <label className="inline-flex items-center gap-1.5 text-[11px] font-semibold cursor-pointer">
                    <input
                      type="checkbox"
                      checked={autoKeepAlive}
                      onChange={(e) => setAutoKeepAlive(e.target.checked)}
                      className="accent-emerald-600"
                    />
                    Auto Keep-Alive (20s)
                  </label>
                </div>
                <div className="flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-emerald-800 font-mono tabular-nums">
                  {typeof workerStatus.vramFreeGb === 'number' && <span>VRAM free: {workerStatus.vramFreeGb} GB</span>}
                  {typeof workerStatus.ramTotalGb === 'number' && (
                    <span>RAM: {workerStatus.ramFreeGb ?? '?'}/{workerStatus.ramTotalGb} GB free</span>
                  )}
                  {typeof workerStatus.diskTotalGb === 'number' && (
                    <span>Disk: {workerStatus.diskFreeGb ?? '?'}/{workerStatus.diskTotalGb} GB free</span>
                  )}
                  {workerStatus.torchVersion && <span>PyTorch {workerStatus.torchVersion}</span>}
                  <span>BF16: {workerStatus.supportsBf16 ? 'Yes' : 'No (fp16)'}</span>
                </div>
              </div>
            )}
            {reconnecting && !workerStatus && (
              <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3.5 py-2">
                Connection paused — auto-retrying your saved Colab URL every 20s...
              </p>
            )}
            {workerError && (
              <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3.5 py-2">
                {workerError}
              </p>
            )}
          </div>

          {/* STEP 3: What Kind of AI Are You Building? */}
          <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-4">
            <div>
              <p className="text-xs font-bold text-slate-900">
                Step 3 — Design your AI (what kind of AI do you want to build?)
              </p>
              <p className="text-[11px] text-slate-600 mt-0.5">
                Pick the role, name, language &amp; topic — ModelFoundry formats your training data
                and instructions specifically for that AI.
              </p>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
              {AI_GOAL_PRESETS.map((preset) => {
                const selected = gpuAiType === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => selectAiGoal(preset.id)}
                    aria-pressed={selected}
                    className={`text-left rounded-lg border px-3 py-2.5 transition-colors ${
                      selected
                        ? 'border-blue-600 bg-blue-50/60 ring-1 ring-blue-600'
                        : 'border-slate-200 bg-slate-50/50 hover:border-slate-300'
                    }`}
                  >
                    <p className="text-xs font-bold text-slate-900 truncate">{preset.label}</p>
                    <p className="text-[10px] text-slate-500 mt-0.5 leading-snug">
                      {preset.shortDesc}
                    </p>
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <div>
                <label htmlFor="gpu-ai-name" className="block font-semibold text-slate-700 mb-1">
                  AI Name
                </label>
                <input
                  id="gpu-ai-name"
                  type="text"
                  value={gpuAiName}
                  onChange={(e) => setGpuAiName(e.target.value)}
                  placeholder="e.g. Mera Hindi Dost, SolarGuru..."
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
                />
              </div>
              <div>
                <label htmlFor="gpu-ai-lang" className="block font-semibold text-slate-700 mb-1">
                  Language
                </label>
                <select
                  id="gpu-ai-lang"
                  value={gpuLanguage}
                  onChange={(e) => setGpuLanguage(e.target.value as AiLanguage)}
                  className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
                >
                  {AI_LANGUAGES.map((lang) => (
                    <option key={lang} value={lang}>
                      {lang}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="space-y-1.5 text-xs">
              <label htmlFor="gpu-ai-instructions" className="block font-semibold text-slate-700">
                Behavior / Role instructions
              </label>
              <input
                id="gpu-ai-instructions"
                type="text"
                value={gpuSystemPrompt}
                onChange={(e) => setGpuSystemPrompt(e.target.value)}
                placeholder="How should your AI behave and answer?"
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
              />
            </div>

            {/* Topic + Inline One-Tap Auto-Collect Internet Data */}
            <div className="space-y-2 text-xs pt-1 border-t border-slate-100">
              <label htmlFor="gpu-topic" className="block font-semibold text-slate-700">
                Training topic (collect internet data right here)
              </label>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  id="gpu-topic"
                  type="text"
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  placeholder="Topic (e.g. Solar Energy, Python, Cricket, Hindi Stories)..."
                  className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
                />
                {onQuickCollectForGpu && (
                  <button
                    type="button"
                    onClick={handleQuickCollectData}
                    disabled={gpuCollecting || topic.trim().length < 2}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap shrink-0"
                  >
                    {gpuCollecting ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        Collecting...
                      </>
                    ) : (
                      <>
                        <Globe className="h-3.5 w-3.5" aria-hidden="true" />
                        Auto-Collect Data
                      </>
                    )}
                  </button>
                )}
              </div>
              {gpuCollectNote && (
                <p className="text-[11px] font-medium text-emerald-700">{gpuCollectNote}</p>
              )}
              {approvedCorpus.wordCount < 350 && gpuMode === 'scratch-transformer' && (
                <div className="flex items-start gap-2 rounded-lg bg-amber-50 border border-amber-200 px-3 py-2 text-[11px] text-amber-900">
                  <AlertTriangle className="h-3.5 w-3.5 mt-0.5 shrink-0 text-amber-600" aria-hidden="true" />
                  <span>
                    <strong>Tiny dataset warning ({approvedCorpus.wordCount} words):</strong> A{' '}
                    {formatParamCount(estimatedParams)} model needs much more text to get smart.
                    Click <strong>Auto-Collect Data</strong> above or upload a <code>.txt/.csv/.jsonl</code>{' '}
                    file in the <strong>Data</strong> tab first!
                  </span>
                </div>
              )}
            </div>
          </div>

          {/* STEP 4: Engine & Real 1M+ Parameter Scale Presets */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs pt-1">
            <div>
              <label htmlFor="gpu-mode" className="block font-semibold text-slate-700 mb-1">
                Training engine
              </label>
              <select
                id="gpu-mode"
                value={gpuMode}
                onChange={(e) =>
                  setGpuMode(e.target.value as 'scratch-transformer' | 'lora-finetune')
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
              >
                <option value="scratch-transformer">MiniGPT From Zero (1M+)</option>
                <option value="lora-finetune">LoRA Fine-Tune (0.5B–7B)</option>
              </select>
            </div>
            <div>
              <label htmlFor="gpu-preset" className="block font-semibold text-slate-700 mb-1">
                Model size (min 1M params)
              </label>
              <select
                id="gpu-preset"
                value={gpuPresetId}
                disabled={gpuMode !== 'scratch-transformer'}
                onChange={(e) => {
                  const id = e.target.value as GpuModelPreset['id'];
                  setGpuPresetId(id);
                  const found = GPU_MODEL_PRESETS.find((p) => p.id === id);
                  if (found) {
                    setGpuEpochs(found.recommendedEpochs);
                    setMiniGptCfg((prev) => ({
                      ...prev,
                      nLayers: found.nLayers,
                      nHeads: found.nHeads,
                      nKvHeads: Math.max(1, Math.floor(found.nHeads / 2)),
                      embedDim: found.embedDim,
                      hiddenDim: found.hiddenDim,
                      contextLen: found.contextLen,
                      batchSize: found.batchSize,
                      learningRate: found.learningRate,
                      epochs: found.recommendedEpochs,
                    }));
                  }
                }}
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs disabled:bg-slate-50"
              >
                {GPU_MODEL_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="gpu-base" className="block font-semibold text-slate-700 mb-1">
                Base model (for LoRA)
              </label>
              <input
                id="gpu-base"
                type="text"
                value={hfBaseModel}
                disabled={gpuMode !== 'lora-finetune'}
                onChange={(e) => setHfBaseModel(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs font-mono disabled:bg-slate-50"
              />
            </div>
            <div>
              <label htmlFor="gpu-epochs" className="block font-semibold text-slate-700 mb-1">
                Epochs ({gpuEpochs})
              </label>
              <input
                id="gpu-epochs"
                type="range"
                min={2}
                max={30}
                value={gpuEpochs}
                onChange={(e) => {
                  const ep = Number(e.target.value);
                  setGpuEpochs(ep);
                  setMiniGptCfg((prev) => ({ ...prev, epochs: ep }));
                }}
                className="w-full accent-blue-600 mt-2"
              />
            </div>
          </div>

          {gpuMode === 'scratch-transformer' && (
            <AdvancedMiniGptPanel
              config={miniGptCfg}
              onChange={setMiniGptCfg}
              disabled={gpuJobState?.status === 'running'}
            />
          )}

          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg bg-slate-50 border border-slate-200 px-3.5 py-2.5">
            <span className="text-xs text-slate-600 tabular-nums">
              Building <strong className="text-slate-900">{gpuAiName || 'My AI'}</strong> (
              {AI_GOAL_PRESETS.find((p) => p.id === gpuAiType)?.label} · {gpuLanguage}) ·{' '}
              {gpuMode === 'scratch-transformer' ? (
                <>
                  <strong className="text-slate-900">
                    {formatParamCount(estimatedParams)} params
                  </strong>{' '}
                  ({miniGptCfg.nLayers}L · {miniGptCfg.nHeads}H · ctx {miniGptCfg.contextLen})
                </>
              ) : (
                <>LoRA on <strong className="text-slate-900">{hfBaseModel}</strong></>
              )}{' '}
              · <strong>{approvedCorpus.factCount} facts</strong> (
              {approvedCorpus.wordCount.toLocaleString()} words)
            </span>
            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useModernGpt}
                  onChange={(e) => setUseModernGpt(e.target.checked)}
                  className="accent-blue-600"
                />
                ModernGPT (RoPE/RMSNorm/GQA/SwiGLU + BPE)
              </label>
              {gpuMode === 'lora-finetune' && (
                <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-700 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useQlora}
                    onChange={(e) => setUseQlora(e.target.checked)}
                    className="accent-blue-600"
                  />
                  4-bit QLoRA
                </label>
              )}
              <button
                type="button"
                onClick={handleStartGpuTrain}
                disabled={!workerStatus?.online || gpuJobState?.status === 'running'}
                className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                Train {gpuMode === 'scratch-transformer' ? formatParamCount(estimatedParams) : 'LoRA'} AI on GPU
              </button>
              {gpuJobId && gpuJobState?.status === 'running' && (
                <>
                  <button
                    type="button"
                    onClick={() => handleJobControl('pause')}
                    className="rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-semibold text-amber-900"
                  >
                    Pause
                  </button>
                  <button
                    type="button"
                    onClick={() => handleJobControl('cancel')}
                    className="rounded-lg border border-red-300 bg-red-50 px-3 py-2 text-xs font-semibold text-red-800"
                  >
                    Cancel
                  </button>
                </>
              )}
              {gpuJobId && gpuJobState?.status === 'paused' && (
                <button
                  type="button"
                  onClick={() => handleJobControl('resume')}
                  className="rounded-lg bg-emerald-600 px-3 py-2 text-xs font-semibold text-white"
                >
                  Resume
                </button>
              )}
              {workerStatus?.online && (
                <button
                  type="button"
                  onClick={handleRunWorkerEval}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  Run Worker Eval
                </button>
              )}
            </div>
          </div>

          {workerEvalResult && (
            <div className="rounded-lg border border-blue-200 bg-blue-50/60 p-3 text-xs space-y-1">
              <p className="font-bold text-blue-900">
                Worker Eval Result — Val Loss: {workerEvalResult.valLoss ?? '—'} · PPL: {workerEvalResult.perplexity ?? '—'} · Repetition: {workerEvalResult.repetitionRatio ?? '—'}
              </p>
              {workerEvalResult.notes && <p className="text-[11px] text-slate-700">{workerEvalResult.notes}</p>}
            </div>
          )}

          <p className="text-[11px] text-slate-500">
            Note: Your Colab URL is saved in this browser with 20s heartbeat keep-alive &amp;
            auto-reconnect. Free Google Colab enforces its own max runtime limits (~12h max / ~90m
            idle tab), so the notebook auto-saves <code>.pt</code> checkpoints to Google Drive (
            <code>MyDrive/ModelFoundry_Runs</code>).
          </p>

          {/* LIVE PROOF PANEL: Shows real training metrics, chart, sample output & log */}
          {gpuJobState && (() => {
            const firstLoss = gpuLossPoints[0]?.loss;
            const latestLoss =
              gpuJobState.trainLoss ??
              (gpuLossPoints.length > 0 ? gpuLossPoints[gpuLossPoints.length - 1].loss : undefined);
            const latestVal =
              gpuJobState.valLoss ??
              (gpuLossPoints.length > 0 ? gpuLossPoints[gpuLossPoints.length - 1].valLoss : undefined);
            const improvementPct =
              firstLoss && latestLoss && firstLoss > 0
                ? Math.round(((firstLoss - latestLoss) / firstLoss) * 100)
                : null;
            const displayLogs =
              gpuJobState.liveLogs && gpuJobState.liveLogs.length > 0
                ? gpuJobState.liveLogs
                : clientGpuLogs;

            return (
              <div className="border-t border-slate-200 pt-4 space-y-4">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-slate-900 inline-flex items-center gap-1.5">
                    {gpuJobState.status === 'running' && (
                      <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                    )}
                    {gpuJobState.message}
                  </span>
                  <span className="font-mono tabular-nums text-slate-600 shrink-0">
                    {Math.round(gpuJobState.progress)}%
                    {typeof gpuJobState.etaSec === 'number' && gpuJobState.status === 'running'
                      ? ` · ETA ${gpuJobState.etaSec}s`
                      : ''}
                  </span>
                </div>
                <div className="h-2.5 rounded-full bg-slate-100 overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      gpuJobState.status === 'completed' ? 'bg-emerald-600' : 'bg-blue-600'
                    }`}
                    style={{ width: `${Math.max(2, gpuJobState.progress)}%` }}
                  />
                </div>

                {/* 4 Live Proof Metric Cards */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <p className="text-[11px] text-slate-500">Parameters</p>
                    <p className="text-base font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                      {gpuJobState.paramCount
                        ? formatParamCount(gpuJobState.paramCount)
                        : formatParamCount(estimatedParams)}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <p className="text-[11px] text-slate-500">Step / Speed</p>
                    <p className="text-base font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                      {gpuJobState.step && gpuJobState.totalSteps
                        ? `${gpuJobState.step}/${gpuJobState.totalSteps}`
                        : `${Math.round(gpuJobState.progress)}%`}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <p className="text-[11px] text-slate-500">Train Loss</p>
                    <p className="text-base font-bold font-mono tabular-nums text-blue-700 mt-0.5">
                      {latestLoss !== undefined ? latestLoss.toFixed(3) : 'Warming...'}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                    <p className="text-[11px] text-slate-500">Val Loss (Unseen)</p>
                    <p className="text-base font-bold font-mono tabular-nums text-amber-700 mt-0.5">
                      {latestVal !== undefined ? latestVal.toFixed(3) : '—'}
                    </p>
                  </div>
                </div>

                {/* Live Learning Verdict */}
                {improvementPct !== null && improvementPct > 0 && (
                  <div className="flex items-center gap-2 rounded-lg bg-emerald-50 border border-emerald-200 px-3 py-2 text-xs text-emerald-900">
                    <Sparkles className="h-3.5 w-3.5 shrink-0 text-emerald-600" aria-hidden="true" />
                    <span>
                      <strong>Proof your AI is learning:</strong> Train loss dropped from{' '}
                      <span className="font-mono">{firstLoss!.toFixed(3)}</span> to{' '}
                      <span className="font-mono">{latestLoss!.toFixed(3)}</span> (
                      <strong>{improvementPct}% reduction</strong>) — real PyTorch weight updates on{' '}
                      {workerStatus?.gpuName || 'GPU'}.
                    </span>
                  </div>
                )}

                {gpuLossPoints.length > 0 && <LossChart points={gpuLossPoints} height={175} />}

                {/* Live AI Brain Preview */}
                {gpuJobState.liveSample && (
                  <div className="rounded-xl border border-blue-200 bg-blue-50/50 p-3 space-y-1">
                    <p className="text-[11px] font-bold text-blue-900">
                      Live AI Brain Preview (generated directly from GPU weights while training)
                    </p>
                    <p className="text-xs font-mono text-slate-800 whitespace-pre-wrap break-words">
                      {gpuJobState.liveSample}
                    </p>
                  </div>
                )}

                {/* Dark Live Training Console */}
                {displayLogs.length > 0 && (
                  <div className="rounded-xl border border-slate-200 bg-slate-950 text-slate-100 p-3 space-y-1 max-h-48 overflow-y-auto font-mono text-[11px]">
                    {displayLogs.map((line, i) => (
                      <div key={`${i}-${line.slice(0, 12)}`} className="leading-relaxed break-words">
                        <span className="text-emerald-400">▸</span> {line}
                      </div>
                    ))}
                  </div>
                )}

                {gpuJobState.status === 'completed' && (
                  <div className="space-y-2.5 pt-1">
                    <SamplingControlsPanel sampling={samplingCfg} onChange={setSamplingCfg} />
                    <div className="flex flex-col sm:flex-row gap-2">
                      <input
                        type="text"
                        value={gpuPrompt}
                        onChange={(e) => setGpuPrompt(e.target.value)}
                        placeholder={`Prompt ${gpuAiName}...`}
                        className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs"
                      />
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={handleGpuGenerate}
                          disabled={gpuGenerating}
                          className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                        >
                          {gpuGenerating ? 'Running...' : 'Test My AI'}
                        </button>
                        {gpuJobId && (
                          <a
                            href={`${workerUrl.replace(/\/+$/, '')}/jobs/${encodeURIComponent(gpuJobId)}/download`}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                          >
                            <Download className="h-3.5 w-3.5" /> Weights (.pt)
                          </a>
                        )}
                      </div>
                    </div>
                    {gpuOutput && (
                      <p className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-xs text-slate-800 whitespace-pre-wrap">
                        {gpuOutput}
                      </p>
                    )}
                  </div>
                )}
              </div>
            );
          })()}

          {workerStatus?.online && (
            <CheckpointResumePanel
              checkpoints={workerCheckpoints}
              loading={loadingCheckpoints}
              onRefresh={handleRefreshCheckpoints}
              onResume={handleResumeCheckpoint}
              onLoadForInference={handleLoadCheckpointModel}
              disabled={gpuJobState?.status === 'running'}
            />
          )}

          <ExperimentTrackerPanel experiments={experiments} />
        </div>
      )}
    </section>
  );
}
