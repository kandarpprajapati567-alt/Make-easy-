import { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  Cpu,
  Database,
  Plus,
} from 'lucide-react';
import type {
  AllocationStrategy,
  AutoLoopLogEntry,
  DatasetShard,
  LossPoint,
  NavSection,
  RawSourceDocument,
  RoundMetric,
  SavedModel,
  SourceId,
  SourceStatus,
  StorageAccount,
  VerifiedFact,
} from './types';
import {
  buildStarterModel,
  INITIAL_STORAGE_ACCOUNTS,
  SEED_FACTS,
  SEED_SHARDS,
} from './lib/seedData';
import {
  buildStarterActionModel,
  executeCommandChain,
  parseActionModelImport,
  retrainActionModelWithFeedback,
  type ActionLogEntry,
  type SavedActionModel,
  type WorkspaceNote,
  type WorkspaceTask,
} from './lib/actionEngine';
import { exportActionModelJson } from './lib/actionExporters';
import {
  EMPTY_MULTIMODAL_ARTIFACTS,
  loadWorkspaceState,
  pickTargetAccount,
  saveWorkspaceState,
  type PersistedMultimodalArtifacts,
  type PersistedMultimodalItem,
} from './lib/storageDb';
import {
  cleanupAfterModelDelete,
  type CollectedMediaPack,
} from './lib/parallelAgentWorkflow';
import {
  buildTrainingSamples,
  NeuralLanguageModel,
  splitTrainValSamples,
  WordTokenizer,
} from './lib/neuralEngine';
import { buildTrainingCorpus, estimateBytes } from './lib/verifier';
import { downloadTextFile, exportJsonWeights, slugify } from './lib/exporters';
import { parseUploadedDataset } from './lib/datasetParser';
import {
  clearCachedDriveToken,
  initGoogleAuth,
  signInWithGoogleDriveSlot,
  signOutGoogleDriveSlot,
  type DriveAccountSlot,
} from './lib/firebaseAuth';
import {
  classifyAssetCategory,
  deleteDriveFile,
  downloadDriveBinaryFile,
  downloadDriveFile,
  DriveAuthError,
  ensureModelFoundryFolder,
  findDuplicateBySha256,
  formatGbFromBytes,
  getDriveQuota,
  listDriveFiles,
  selectBestDriveAccount,
  uploadBinaryResumableToDrive,
  uploadFileToDrive,
  type CloudFileIndexEntry,
  type DriveFileItem,
  type DriveQuotaInfo,
} from './lib/googleDrive';
import {
  reconstructDatasetFromManifest,
  uploadDatasetSharded,
  upsertDatasetManifest,
  type DatasetShardManifest,
} from './lib/autoShard';
import {
  backupModelBeforeUpgrade,
  mergeCloudIndexEntries,
  type ModelBackupRecord,
} from './lib/mirrorBackup';
import {
  listLocalFolderFiles,
  pickLocalFolder,
  writeFileToLocalFolder,
  type FileSystemDirectoryHandleLike,
  type LocalFolderEntry,
} from './lib/localFolderSync';
import { ARCHITECTURE_PRESETS, type ModelArchitectureConfig } from './lib/modelScaling';
import { ingestDocumentToChunks, type ConversationTurn, type MemoryChunk } from './lib/ragMemory';
import type { EvaluationReport, ModelRegistryEntry } from './lib/evalLab';
import { computeSha256Hex, createAuditEntry, type AuditLogEntry } from './lib/security';
import type { AgentPlan } from './lib/agentPlatform';
import { CreateAIView } from './components/CreateAIView';
import type { AutoLoopRunConfig } from './components/AutoLoopStudio';
import { RunExportView } from './components/RunExportView';
import { CollectView } from './components/CollectView';
import { TrainView } from './components/TrainView';
import { StorageView, type DualDriveAccountViewState } from './components/StorageView';
import { ModelStudioView } from './components/ModelStudioView';
import { RegistryEvalView } from './components/RegistryEvalView';
import { AgentRagView } from './components/AgentRagView';
import { SecurityDiagnosticsView } from './components/SecurityDiagnosticsView';
import { GuidedPipelineView } from './components/GuidedPipelineView';
import { PhasedTrainingView } from './components/PhasedTrainingView';
import { ContinuousImprovementView } from './components/ContinuousImprovementView';
import { recoverInterruptedPlans, type PhasedTrainingPlan } from './lib/phasedTrainingEngine';
import {
  restoreModelFromSnapshot,
  type ImprovementCycleRecord,
  type PreservedModelSnapshot,
} from './lib/continuousImprovementEngine';
import type { UnifiedCreationRun } from './lib/unifiedCreationEngine';
import { checkGpuWorkerHealth } from './lib/gpuWorkerBridge';
import { parseMagicGpuConnectFromLocation } from './lib/gpuPairing';
import {
  createUncheckedGpuHealth,
  deriveGpuWorkerBadge,
  type GpuHealthState,
} from './lib/workspaceStatus';
import { MyModelsStatusPanel } from './components/MyModelsStatusPanel';
import { ResourcesSettingsPanel } from './components/ResourcesSettingsPanel';
import { PWAInstallButton } from './components/PWAInstallButton';
import { OfflineIndicator } from './components/OfflineIndicator';

const TABS: Array<{ id: NavSection; label: string }> = [
  { id: 'create', label: 'Create AI' },
  { id: 'models', label: 'My Models' },
  { id: 'data', label: 'Data & Agents' },
  { id: 'resources', label: 'Resources & Settings' },
];

interface DriveSlotRuntime {
  token: string | null;
  folderId: string | null;
  email: string;
  displayName: string;
  quota: DriveQuotaInfo | null;
  files: DriveFileItem[];
  connecting: boolean;
  busy: boolean;
  error: string | null;
  notice: string | null;
}

const emptyDriveSlot = (): DriveSlotRuntime => ({
  token: null,
  folderId: null,
  email: '',
  displayName: '',
  quota: null,
  files: [],
  connecting: false,
  busy: false,
  error: null,
  notice: null,
});

const DEFAULT_ARCH_CONFIG: ModelArchitectureConfig = {
  name: ARCHITECTURE_PRESETS[0].label,
  family: 'modern-decoder',
  contextLen: 256,
  vocabSize: 4096,
  nLayers: 6,
  nHeads: 8,
  nKvHeads: 4,
  embedDim: 256,
  hiddenDim: 768,
  tieEmbeddings: true,
  useRope: true,
  useRmsNorm: true,
  useSwiGlu: true,
  gradientCheckpointing: true,
  precision: 'fp16',
  microBatchSize: 8,
  gradAccumSteps: 2,
  learningRate: 6e-4,
  warmupSteps: 40,
  weightDecay: 0.01,
  maxSteps: 400,
  evalInterval: 50,
  checkpointInterval: 100,
  scheduler: 'cosine',
  trainingMethod: 'scratch',
};

export default function App() {
  const [active, setActive] = useState<NavSection>('create');
  const [createSubView, setCreateSubView] = useState<
    'simple' | 'builder' | 'studio' | 'phased' | 'manual' | 'improvement' | 'guide'
  >('simple');
  const [modelsSubView, setModelsSubView] = useState<'status' | 'run' | 'registry' | 'improvement'>('status');
  const [dataSubView, setDataSubView] = useState<'collect' | 'agents'>('collect');
  const [resourcesSubView, setResourcesSubView] = useState<'gpu' | 'storage' | 'security'>('gpu');
  const [hydrated, setHydrated] = useState(false);

  const [accounts, setAccounts] = useState<StorageAccount[]>(INITIAL_STORAGE_ACCOUNTS);
  const [strategy, setStrategy] = useState<AllocationStrategy>('auto-shard');
  const [shards, setShards] = useState<DatasetShard[]>(SEED_SHARDS);
  const [facts, setFacts] = useState<VerifiedFact[]>(SEED_FACTS);

  const [actionModels, setActionModels] = useState<SavedActionModel[]>(() => [
    buildStarterActionModel(),
  ]);
  const [models, setModels] = useState<SavedModel[]>(() => [buildStarterModel()]);

  const [selectedKind, setSelectedKind] = useState<'action' | 'text'>('action');
  const [selectedId, setSelectedId] = useState<string | null>('action_model_starter');

  const [tasks, setTasks] = useState<WorkspaceTask[]>([]);
  const [notes, setNotes] = useState<WorkspaceNote[]>([]);
  const [actionLogs, setActionLogs] = useState<ActionLogEntry[]>([]);

  // Upgraded persistent platform state
  const [archConfig, setArchConfig] = useState<ModelArchitectureConfig>(DEFAULT_ARCH_CONFIG);
  const [selectedGpuId, setSelectedGpuId] = useState<string>('t4-16');
  const [cloudFileIndex, setCloudFileIndex] = useState<CloudFileIndexEntry[]>([]);
  const [datasetManifests, setDatasetManifests] = useState<DatasetShardManifest[]>([]);
  const [modelBackups, setModelBackups] = useState<ModelBackupRecord[]>([]);
  const [ragChunks, setRagChunks] = useState<MemoryChunk[]>([]);
  const [conversationMemory, setConversationMemory] = useState<ConversationTurn[]>([]);
  const [modelRegistry, setModelRegistry] = useState<ModelRegistryEntry[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [agentPlans, setAgentPlans] = useState<AgentPlan[]>([]);
  const [multimodalArtifacts, setMultimodalArtifacts] = useState<PersistedMultimodalArtifacts>(EMPTY_MULTIMODAL_ARTIFACTS);
  const [bpeTokenizerArtifact, setBpeTokenizerArtifact] = useState<string | null>(null);
  const [phasedPlans, setPhasedPlans] = useState<PhasedTrainingPlan[]>([]);
  const [improvementHistory, setImprovementHistory] = useState<ImprovementCycleRecord[]>([]);
  const [modelSnapshots, setModelSnapshots] = useState<PreservedModelSnapshot[]>([]);
  const [unifiedCreationRuns, setUnifiedCreationRuns] = useState<UnifiedCreationRun[]>([]);
  const [collectedMediaPack, setCollectedMediaPack] = useState<CollectedMediaPack | null>(null);

  // Shared Colab GPU connection lifted across Text GPU, Multimodal Lab & Parallel Agents
  const [sharedWorkerUrl, setSharedWorkerUrl] = useState<string>(() => {
    try {
      return localStorage.getItem('mf_gpu_worker_url_v1') || 'http://localhost:8787';
    } catch {
      return 'http://localhost:8787';
    }
  });
  const [sharedWorkerToken, setSharedWorkerToken] = useState<string>(''); // RAM only
  const [gpuHealth, setGpuHealth] = useState<GpuHealthState>(() =>
    createUncheckedGpuHealth(sharedWorkerUrl)
  );
  useEffect(() => {
    try {
      localStorage.setItem('mf_gpu_worker_url_v1', sharedWorkerUrl);
    } catch {
      // ignore storage errors
    }
    // Changing URL invalidates previous verification so we never fake "Connected"
    setGpuHealth((prev) =>
      prev.workerUrl === sharedWorkerUrl ? prev : createUncheckedGpuHealth(sharedWorkerUrl)
    );
  }, [sharedWorkerUrl]);

  const handleTestGpuWorker = async (override?: {
    url?: string;
    token?: string;
  }): Promise<GpuHealthState> => {
    const cleanUrl = (override?.url ?? sharedWorkerUrl).trim();
    const tokenToUse = override?.token ?? sharedWorkerToken;
    const checking: GpuHealthState = {
      status: 'checking',
      workerUrl: cleanUrl,
      lastCheckedAt: new Date().toISOString(),
      lastSuccessfulHealthCheckAt: null,
      info: null,
      error: null,
    };
    setGpuHealth(checking);
    try {
      const info = await checkGpuWorkerHealth(cleanUrl, tokenToUse);
      const checkedAt = new Date().toISOString();
      if (info.online) {
        const next: GpuHealthState = {
          status: 'connected',
          workerUrl: cleanUrl,
          lastCheckedAt: checkedAt,
          lastSuccessfulHealthCheckAt: checkedAt,
          info,
          error: null,
        };
        setGpuHealth(next);
        return next;
      }
      const offline: GpuHealthState = {
        status: 'offline',
        workerUrl: cleanUrl,
        lastCheckedAt: checkedAt,
        lastSuccessfulHealthCheckAt: null,
        info,
        error: info.lastError || 'Worker reported offline.',
      };
      setGpuHealth(offline);
      return offline;
    } catch (err) {
      const offline: GpuHealthState = {
        status: 'offline',
        workerUrl: cleanUrl,
        lastCheckedAt: new Date().toISOString(),
        lastSuccessfulHealthCheckAt: null,
        info: null,
        error: err instanceof Error ? err.message : 'Unable to reach GPU worker.',
      };
      setGpuHealth(offline);
      return offline;
    }
  };

  // 1-Tap Magic Link auto-connect (?gpu=https://...#gpu_token=mf_...)
  // Fragment token is loaded strictly into RAM and stripped from the URL bar immediately.
  const magicConnectHandledRef = useRef(false);
  useEffect(() => {
    if (magicConnectHandledRef.current || typeof window === 'undefined') return;
    const parsed = parseMagicGpuConnectFromLocation(window.location.search, window.location.hash);
    if (!parsed) return;
    magicConnectHandledRef.current = true;
    try {
      const cleanUrl = new URL(window.location.href);
      cleanUrl.searchParams.delete('gpu');
      cleanUrl.hash = '';
      window.history.replaceState({}, '', cleanUrl.pathname + cleanUrl.search);
    } catch {
      // ignore history errors
    }
    setSharedWorkerUrl(parsed.url);
    setSharedWorkerToken(parsed.token);
    void handleTestGpuWorker({ url: parsed.url, token: parsed.token }).then((result) => {
      if (result.status === 'connected') {
        showToast(`Colab GPU connected: ${result.info?.gpuName || 'GPU ready'}`);
      } else {
        showToast(result.error || 'Could not reach the Colab GPU link yet.');
      }
    });
  }, []);

  const [uploadPreference, setUploadPreference] = useState<'auto-most-free' | 'prefer-A' | 'prefer-B'>('auto-most-free');
  const [uploadProgress, setUploadProgress] = useState<{ fileName: string; uploaded: number; total: number } | null>(null);
  const [shardProgress, setShardProgress] = useState<{ message: string; completed: number; total: number } | null>(null);
  const shardSourceFilesRef = useRef<Map<string, File>>(new Map());

  const tasksRef = useRef<WorkspaceTask[]>(tasks);
  const notesRef = useRef<WorkspaceNote[]>(notes);
  useEffect(() => { tasksRef.current = tasks; }, [tasks]);
  useEffect(() => { notesRef.current = notes; }, [notes]);

  const [lastDocuments, setLastDocuments] = useState<RawSourceDocument[]>([]);
  const [lastStatuses, setLastStatuses] = useState<SourceStatus[]>([]);
  const [collecting, setCollecting] = useState(false);
  const [verifyingAi, setVerifyingAi] = useState(false);
  const [collectError, setCollectError] = useState<string | null>(null);

  const [createInitialMode, setCreateInitialMode] = useState<'action' | 'text' | 'multimodal'>('text');
  const [improveModelId, setImproveModelId] = useState<string | null>(null);

  // Live Autonomous Loop state
  const [autoLoopRunning, setAutoLoopRunning] = useState(false);
  const [autoLoopProgress, setAutoLoopProgress] = useState(0);
  const [autoLoopMessage, setAutoLoopMessage] = useState('');
  const [autoLoopLogs, setAutoLoopLogs] = useState<AutoLoopLogEntry[]>([]);
  const [autoLoopRounds, setAutoLoopRounds] = useState<RoundMetric[]>([]);
  const [autoLoopLossHistory, setAutoLoopLossHistory] = useState<LossPoint[]>([]);
  const [autoLoopLatestModel, setAutoLoopLatestModel] = useState<SavedModel | null>(null);
  const stopLoopRef = useRef(false);

  // Independent Dual Google Drive Accounts (tokens in memory ONLY)
  const [driveSlots, setDriveSlots] = useState<Record<DriveAccountSlot, DriveSlotRuntime>>({
    A: emptyDriveSlot(),
    B: emptyDriveSlot(),
  });

  // Real Local Hard Disk / External Drive Folder Sync state
  const [localFolderHandle, setLocalFolderHandle] =
    useState<FileSystemDirectoryHandleLike | null>(null);
  const [localFolderFiles, setLocalFolderFiles] = useState<LocalFolderEntry[]>([]);
  const [localFolderBusy, setLocalFolderBusy] = useState(false);

  const [toast, setToast] = useState<string | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3800);
  };

  const appendAudit = (
    category: AuditLogEntry['category'],
    message: string,
    severity: AuditLogEntry['severity'] = 'info'
  ) => {
    setAuditLogs((prev) => [createAuditEntry(category, severity, message), ...prev].slice(0, 100));
  };

  const patchSlot = (slot: DriveAccountSlot, partial: Partial<DriveSlotRuntime>) => {
    setDriveSlots((prev) => ({ ...prev, [slot]: { ...prev[slot], ...partial } }));
  };

  useEffect(() => {
    let mounted = true;
    const unsubscribe = initGoogleAuth(
      (_user, _token) => {
        // Explicit per-slot connect populates Account A and Account B independently.
      },
      () => {
        if (!mounted) return;
        setDriveSlots({ A: emptyDriveSlot(), B: emptyDriveSlot() });
      }
    );
    return () => {
      mounted = false;
      unsubscribe();
    };
  }, []);

  const refreshDriveSlot = async (slot: DriveAccountSlot, tokenOverride?: string) => {
    const activeToken = tokenOverride ?? driveSlots[slot].token;
    if (!activeToken) return;
    patchSlot(slot, { busy: true, error: null });
    try {
      const existingFolder = driveSlots[slot].folderId;
      const [quota, folderId] = await Promise.all([
        getDriveQuota(activeToken),
        existingFolder ? Promise.resolve(existingFolder) : ensureModelFoundryFolder(activeToken),
      ]);
      const files = await listDriveFiles(activeToken, folderId, slot);
      patchSlot(slot, {
        quota,
        folderId,
        files,
        email: quota.userEmail || driveSlots[slot].email,
        displayName: quota.userName || driveSlots[slot].displayName,
      });
    } catch (err) {
      if (err instanceof DriveAuthError) {
        clearCachedDriveToken(slot);
        patchSlot(slot, { ...emptyDriveSlot(), error: `Account ${slot} session expired. Sign in again.` });
        appendAudit('auth', `Google Account ${slot} token expired`, 'warn');
      } else {
        patchSlot(slot, {
          error: err instanceof Error ? err.message : `Could not load Account ${slot} Drive.`,
        });
      }
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  const handleConnectDriveSlot = async (slot: DriveAccountSlot) => {
    patchSlot(slot, { connecting: true, error: null, notice: null });
    try {
      const session = await signInWithGoogleDriveSlot(slot);
      patchSlot(slot, {
        token: session.accessToken,
        email: session.email,
        displayName: session.displayName,
      });
      await refreshDriveSlot(slot, session.accessToken);
      patchSlot(slot, { notice: `Connected Google Account ${slot} (${session.email}).` });
      appendAudit('auth', `Account ${slot} authenticated (${session.email})`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Sign-in cancelled or blocked.';
      patchSlot(slot, { error: msg });
      appendAudit('auth', `Account ${slot}: ${msg}`, 'warn');
    } finally {
      patchSlot(slot, { connecting: false });
    }
  };

  const handleDisconnectDriveSlot = async (slot: DriveAccountSlot) => {
    await signOutGoogleDriveSlot(slot).catch(() => {});
    patchSlot(slot, emptyDriveSlot());
    appendAudit('auth', `Account ${slot} signed out`);
  };

  const ensureSlotFolder = async (slot: DriveAccountSlot): Promise<{ token: string; folderId: string }> => {
    const rt = driveSlots[slot];
    if (!rt.token) throw new Error(`Connect Google Account ${slot} first.`);
    const folderId = rt.folderId || (await ensureModelFoundryFolder(rt.token));
    if (!rt.folderId) patchSlot(slot, { folderId });
    return { token: rt.token, folderId };
  };

  const getConnectedDriveSlots = (): DriveAccountSlot[] =>
    (['A', 'B'] as DriveAccountSlot[]).filter((s) => Boolean(driveSlots[s].token));

  const getAccountEmailMap = (): Partial<Record<DriveAccountSlot, string>> => ({
    A: driveSlots.A.email || 'Account A',
    B: driveSlots.B.email || 'Account B',
  });

  const recordSingleIndexEntry = (
    slot: DriveAccountSlot,
    file: DriveFileItem,
    sha256: string,
    version = 1,
    associationId?: string
  ) => {
    const now = new Date().toISOString();
    const entry: CloudFileIndexEntry = {
      id: `idx_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      driveFileId: file.id,
      accountSlot: slot,
      accountEmail: driveSlots[slot].email || `Account ${slot}`,
      fileName: file.name,
      category: classifyAssetCategory(file.name),
      mimeType: file.mimeType,
      sizeBytes: file.sizeBytes,
      sha256,
      associationId,
      version,
      uploadStatus: 'completed',
      createdAt: now,
      lastVerifiedAt: now,
      webViewLink: file.webViewLink,
    };
    setCloudFileIndex((prev) => mergeCloudIndexEntries(prev, [entry]));
  };

  /**
   * Model-upgrade-ONLY explicit mirror backup.
   * Never invoked by normal uploads, datasets, regular saves, action models, Sync All, or new models.
   */
  const handleBackupModelBeforeUpgrade = async (model: SavedModel): Promise<ModelBackupRecord> => {
    const connectedSlots = getConnectedDriveSlots();
    const preferred =
      connectedSlots.includes('A') ? 'A' : connectedSlots[0];
    const { record, indexEntries } = await backupModelBeforeUpgrade({
      model,
      primarySlot: preferred,
      connectedSlots,
      accountEmails: getAccountEmailMap(),
      uploadFn: async (slot, fname, data, mimeType) => {
        const { token, folderId } = await ensureSlotFolder(slot);
        const uploaded = await uploadBinaryResumableToDrive({
          token,
          folderId,
          filename: fname,
          data,
          mimeType,
        });
        return { file: uploaded.file, sha256: uploaded.sha256 };
      },
    });
    setModelBackups((prev) => [record, ...prev].slice(0, 100));
    if (indexEntries.length > 0) {
      setCloudFileIndex((prev) => mergeCloudIndexEntries(prev, indexEntries));
    }
    for (const s of connectedSlots) {
      await refreshDriveSlot(s);
    }
    if (record.status === 'completed') {
      appendAudit('storage', `Upgrade backup verified for ${model.name} v${record.modelVersion} (${record.primaryAccountSlot} + ${record.backupAccountSlot})`);
      showToast(`Backup verified for v${record.modelVersion}`);
    } else {
      appendAudit('storage', `Upgrade backup ${record.status} for ${model.name} v${record.modelVersion}: ${record.error || ''}`, 'warn');
    }
    return record;
  };

  /**
   * Real distributed Auto-Shard dataset upload: slices File via Blob.slice (bounded memory),
   * checks live Drive API free quota per account, uploads shards across A & B, and saves a manifest.
   */
  const handleShardedDatasetUpload = async (
    file: File,
    shardSizeBytes: number,
    retryManifest?: DatasetShardManifest
  ) => {
    const connectedAccounts = getConnectedDriveSlots().map((slot) => ({
      slot,
      email: driveSlots[slot].email || `Account ${slot}`,
      quota: driveSlots[slot].quota,
    }));

    if (connectedAccounts.length === 0) {
      showToast('Connect Account A or B first in Cloud Storage.');
      return;
    }

    // Refresh live Drive quotas before allocating shards
    const freshQuotas = new Map<DriveAccountSlot, DriveQuotaInfo | null>();
    for (const acc of connectedAccounts) {
      try {
        const tok = driveSlots[acc.slot].token;
        if (tok) {
          const q = await getDriveQuota(tok);
          freshQuotas.set(acc.slot, q);
          patchSlot(acc.slot, { quota: q });
        }
      } catch {
        freshQuotas.set(acc.slot, acc.quota);
      }
    }

    const activeAccounts = connectedAccounts.map((a) => ({
      ...a,
      quota: freshQuotas.get(a.slot) ?? a.quota,
    }));

    setShardProgress({
      message: `Planning distributed shard allocation for "${file.name}"...`,
      completed: 0,
      total: retryManifest?.totalShards ?? Math.max(1, Math.ceil(file.size / shardSizeBytes)),
    });

    try {
      const res = await uploadDatasetSharded({
        file,
        originalName: file.name,
        mimeType: file.type || 'application/octet-stream',
        shardSizeBytes,
        connectedAccounts: activeAccounts,
        existingManifest: retryManifest,
        onManifestUpdate: (m) => {
          setDatasetManifests((prev) => upsertDatasetManifest(prev, m));
          shardSourceFilesRef.current.set(m.datasetId, file);
        },
        onProgress: (info) =>
          setShardProgress({
            message: info.statusMessage,
            completed: info.completedShards,
            total: info.totalShards,
          }),
        uploadShardFn: async (slot, fname, shardBlob, mimeType) => {
          const { token, folderId } = await ensureSlotFolder(slot);
          const uploaded = await uploadBinaryResumableToDrive({
            token,
            folderId,
            filename: fname,
            data: shardBlob,
            mimeType,
          });
          recordSingleIndexEntry(slot, uploaded.file, uploaded.sha256, 1, retryManifest?.datasetId);
          return { file: uploaded.file, sha256: uploaded.sha256 };
        },
      });

      for (const acc of activeAccounts) {
        await refreshDriveSlot(acc.slot);
      }

      if (res.blockedReason) {
        showToast('Insufficient Drive space for sharded dataset');
        appendAudit('storage', `Auto-Shard stopped: ${res.blockedReason}`, 'warn');
      } else if (res.manifest.status === 'completed') {
        shardSourceFilesRef.current.delete(res.manifest.datasetId);
        showToast(`Sharded upload complete (${res.manifest.totalShards} shards)`);
        appendAudit(
          'storage',
          `Auto-Shard complete: ${file.name} (${res.manifest.totalShards} shards, ${res.skippedCount} reused)`
        );
      } else {
        showToast(`Partial upload: ${res.failedCount} shard(s) failed`);
        appendAudit('storage', `Auto-Shard partial for ${file.name}: ${res.failedCount} failed`, 'warn');
      }
    } finally {
      setShardProgress(null);
    }
  };

  const handleRetryDatasetManifest = async (
    manifest: DatasetShardManifest,
    replacementFile?: File
  ) => {
    const file = replacementFile ?? shardSourceFilesRef.current.get(manifest.datasetId);
    if (!file) {
      showToast('Re-select the exact source dataset file to retry failed shards.');
      return;
    }
    if (file.size !== manifest.originalSizeBytes) {
      showToast(`File size mismatch: expected ${manifest.originalSizeBytes} bytes, got ${file.size} bytes.`);
      return;
    }
    await handleShardedDatasetUpload(file, manifest.shardSizeBytes, manifest);
  };

  const handleReconstructDataset = async (manifest: DatasetShardManifest) => {
    setShardProgress({
      message: `Reconstructing "${manifest.originalName}"...`,
      completed: 0,
      total: manifest.totalShards,
    });
    try {
      const res = await reconstructDatasetFromManifest({
        manifest,
        onProgress: (completed, total, message) =>
          setShardProgress({ completed, total, message }),
        downloadShardFn: async (slot, driveFileId) => {
          const tok = driveSlots[slot].token;
          if (!tok) throw new Error(`Connect Google Account ${slot} to download shard.`);
          return downloadDriveBinaryFile(tok, driveFileId);
        },
      });
      if (!res.ok) {
        const updated: DatasetShardManifest = {
          ...manifest,
          reconstructionStatus: 'failed',
          reconstructionError: res.error,
          updatedAt: new Date().toISOString(),
        };
        setDatasetManifests((prev) => upsertDatasetManifest(prev, updated));
        showToast('Dataset reconstruction failed verification');
        appendAudit('storage', `Reconstruction failed for ${manifest.originalName}: ${res.error}`, 'warn');
        return;
      }

      const updated: DatasetShardManifest = {
        ...manifest,
        reconstructionStatus: 'verified',
        reconstructionError: undefined,
        lastReconstructedAt: new Date().toISOString(),
        updatedAt: new Date().toISOString(),
      };
      setDatasetManifests((prev) => upsertDatasetManifest(prev, updated));
      const url = URL.createObjectURL(res.blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = manifest.originalName;
      a.click();
      URL.revokeObjectURL(url);
      showToast(`Verified & downloaded "${manifest.originalName}"`);
      appendAudit('storage', `Reconstructed & verified ${manifest.originalName} (${res.verifiedShards} shards)`);
    } finally {
      setShardProgress(null);
    }
  };

  const chooseSingleTargetSlot = (fileSizeBytes: number, manualSlot?: DriveAccountSlot): DriveAccountSlot | null => {
    const connected = getConnectedDriveSlots().map((s) => ({ slot: s, quota: driveSlots[s].quota }));
    if (connected.length === 0) return null;
    if (manualSlot && driveSlots[manualSlot].token) return manualSlot;
    const effectivePref =
      uploadPreference !== 'auto-most-free'
        ? uploadPreference
        : strategy === 'fill-primary'
          ? 'prefer-A'
          : 'auto-most-free';
    return selectBestDriveAccount({
      connectedAccounts: connected,
      fileSizeBytes,
      preference: effectivePref,
    });
  };

  // Normal single-file upload — NEVER creates mirror copies
  const handleUploadBinaryFile = async (file: File, manualSlot?: DriveAccountSlot) => {
    const chosenSlot = chooseSingleTargetSlot(file.size, manualSlot);
    if (!chosenSlot) {
      showToast(
        getConnectedDriveSlots().length === 0
          ? 'Connect Account A or B first in Cloud Storage.'
          : 'Insufficient free verified Drive space for this file.'
      );
      return;
    }

    const buf = await file.arrayBuffer();
    const sha256 = await computeSha256Hex(buf);
    const dup = findDuplicateBySha256(cloudFileIndex, sha256, chosenSlot);
    if (dup) {
      patchSlot(chosenSlot, {
        notice: `Duplicate skipped — "${file.name}" matches existing "${dup.fileName}" (SHA-256 verified).`,
      });
      appendAudit('storage', `Duplicate skipped: ${file.name} matched ${dup.fileName} on Account ${chosenSlot}`);
      showToast(`Already uploaded on Account ${chosenSlot}`);
      return;
    }

    patchSlot(chosenSlot, { busy: true, error: null });
    setUploadProgress({ fileName: file.name, uploaded: 0, total: file.size });
    try {
      const { token, folderId } = await ensureSlotFolder(chosenSlot);
      const res = await uploadBinaryResumableToDrive({
        token,
        folderId,
        filename: file.name,
        data: file,
        mimeType: file.type || 'application/octet-stream',
        onProgress: (uploaded, total) => setUploadProgress({ fileName: file.name, uploaded, total }),
      });
      recordSingleIndexEntry(chosenSlot, res.file, res.sha256);
      await refreshDriveSlot(chosenSlot, token);
      patchSlot(chosenSlot, {
        notice: `Uploaded "${res.file.name}" (${formatGbFromBytes(res.file.sizeBytes)}) to Account ${chosenSlot}.`,
      });
      appendAudit('storage', `${res.file.name} -> Account ${chosenSlot} (${res.sha256.slice(0, 12)})`);
      showToast(`Uploaded to Account ${chosenSlot}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Binary upload failed.';
      patchSlot(chosenSlot, { error: msg });
      appendAudit('storage', `${file.name} on Account ${chosenSlot}: ${msg}`, 'critical');
    } finally {
      patchSlot(chosenSlot, { busy: false });
      setUploadProgress(null);
    }
  };

  // Normal action model save — NEVER creates mirror copies
  const handleSaveActionModelToDrive = async (model: SavedActionModel) => {
    const slot = chooseSingleTargetSlot(model.sizeBytes);
    if (!slot) {
      setResourcesSubView('storage');
      setActive('resources');
      return;
    }
    patchSlot(slot, { busy: true, error: null });
    try {
      const { token, folderId } = await ensureSlotFolder(slot);
      const filename = `${slugify(model.name)}-agent.json`;
      const bytes = new TextEncoder().encode(exportActionModelJson(model));
      const uploaded = await uploadBinaryResumableToDrive({
        token,
        folderId,
        filename,
        data: bytes,
        mimeType: 'application/json',
      });
      recordSingleIndexEntry(slot, uploaded.file, uploaded.sha256, model.version, model.id);
      await refreshDriveSlot(slot, token);
      patchSlot(slot, { notice: `Saved "${filename}" to Account ${slot} / ModelFoundry.` });
      showToast(`Saved "${model.name}" to Account ${slot}`);
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Drive upload failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  // Normal text model save — NEVER creates mirror copies
  const handleSaveTextModelToDrive = async (model: SavedModel) => {
    const slot = chooseSingleTargetSlot(model.sizeBytes);
    if (!slot) {
      setResourcesSubView('storage');
      setActive('resources');
      return;
    }
    patchSlot(slot, { busy: true, error: null });
    try {
      const { token, folderId } = await ensureSlotFolder(slot);
      const filename = `${slugify(model.name)}-v${model.version ?? 1}-weights.json`;
      const bytes = new TextEncoder().encode(exportJsonWeights(model));
      const uploaded = await uploadBinaryResumableToDrive({
        token,
        folderId,
        filename,
        data: bytes,
        mimeType: 'application/json',
      });
      recordSingleIndexEntry(slot, uploaded.file, uploaded.sha256, model.version ?? 1, model.id);
      await refreshDriveSlot(slot, token);
      patchSlot(slot, { notice: `Saved "${filename}" to Account ${slot} / ModelFoundry.` });
      showToast(`Saved "${model.name}" to Account ${slot}`);
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Drive upload failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  // Sync All — uploads to the selected single account only, NEVER mirrors every model
  const handleSyncAllToDrive = async (slot: DriveAccountSlot) => {
    patchSlot(slot, { busy: true, error: null, notice: null });
    try {
      const { token, folderId } = await ensureSlotFolder(slot);
      let count = 0;
      const encoder = new TextEncoder();
      for (const m of actionModels) {
        const bytes = encoder.encode(exportActionModelJson(m));
        const uploaded = await uploadBinaryResumableToDrive({
          token,
          folderId,
          filename: `${slugify(m.name)}-agent.json`,
          data: bytes,
          mimeType: 'application/json',
        });
        recordSingleIndexEntry(slot, uploaded.file, uploaded.sha256, m.version, m.id);
        count++;
      }
      for (const m of models) {
        const bytes = encoder.encode(exportJsonWeights(m));
        const uploaded = await uploadBinaryResumableToDrive({
          token,
          folderId,
          filename: `${slugify(m.name)}-v${m.version ?? 1}-weights.json`,
          data: bytes,
          mimeType: 'application/json',
        });
        recordSingleIndexEntry(slot, uploaded.file, uploaded.sha256, m.version ?? 1, m.id);
        count++;
      }
      await refreshDriveSlot(slot, token);
      patchSlot(slot, { notice: `Synced ${count} model(s) to Account ${slot}.` });
      appendAudit('storage', `Synced ${count} models to Account ${slot}`);
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Sync failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  // Dataset corpus upload — single account only, NEVER creates mirror copies
  const handleUploadFactsToDrive = async (slot: DriveAccountSlot) => {
    patchSlot(slot, { busy: true, error: null });
    try {
      const { token, folderId } = await ensureSlotFolder(slot);
      const jsonl = facts
        .filter((f) => f.approved && f.status !== 'conflict')
        .map((f) => JSON.stringify({ topic: f.topic, statement: f.statement, confidence: f.confidence }))
        .join('\n');
      const filename = `verified-corpus-${new Date().toISOString().slice(0, 10)}.jsonl`;
      const bytes = new TextEncoder().encode(jsonl);
      const uploaded = await uploadBinaryResumableToDrive({
        token,
        folderId,
        filename,
        data: bytes,
        mimeType: 'application/x-ndjson',
      });
      recordSingleIndexEntry(slot, uploaded.file, uploaded.sha256);
      await refreshDriveSlot(slot, token);
      patchSlot(slot, { notice: `Uploaded "${filename}" to Account ${slot}.` });
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Dataset upload failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  const handleDownloadDriveFile = async (slot: DriveAccountSlot, file: DriveFileItem) => {
    const token = driveSlots[slot].token;
    if (!token) return;
    try {
      const { blob, sha256 } = await downloadDriveBinaryFile(token, file.id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = file.name;
      a.click();
      URL.revokeObjectURL(url);
      appendAudit('storage', `Downloaded ${file.name} from Account ${slot} (${sha256.slice(0, 12)})`);
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Download failed.' });
    }
  };

  const handleImportDriveModel = async (slot: DriveAccountSlot, file: DriveFileItem) => {
    const token = driveSlots[slot].token;
    if (!token) return;
    try {
      const content = await downloadDriveFile(token, file.id);
      const imported = parseActionModelImport(content);
      setActionModels((prev) => [imported, ...prev]);
      setSelectedId(imported.id);
      setSelectedKind('action');
      patchSlot(slot, { notice: `Imported "${imported.name}" from Account ${slot}.` });
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Import failed.' });
    }
  };

  const handleImportDriveDataset = async (slot: DriveAccountSlot, file: DriveFileItem) => {
    const token = driveSlots[slot].token;
    if (!token) return;
    try {
      const content = await downloadDriveFile(token, file.id);
      const parsed = parseUploadedDataset(file.name, content, file.name.replace(/\.[^.]+$/, ''));
      if (parsed.facts.length === 0) {
        patchSlot(slot, { error: 'No valid training rows found in Drive file.' });
        return;
      }
      mergeFacts(parsed.facts);
      recordShardForFacts(file.name, parsed.facts);
      patchSlot(slot, { notice: `Loaded ${parsed.facts.length} rows into Data Engine.` });
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Dataset import failed.' });
    }
  };

  const handleDeleteDriveFile = async (slot: DriveAccountSlot, file: DriveFileItem) => {
    const token = driveSlots[slot].token;
    if (!token) return;
    try {
      await deleteDriveFile(token, file.id);
      setCloudFileIndex((prev) =>
        prev
          .filter((e) => !(e.driveFileId === file.id && e.accountSlot === slot))
          .map((e) =>
            e.backupAccountSlot === slot && e.backupDriveFileId === file.id
              ? {
                  ...e,
                  backupDriveFileId: undefined,
                  backupVerifiedAt: undefined,
                  backupStatus: 'pending',
                  backupError: `Backup copy was deleted from Account ${slot}.`,
                }
              : e
          )
      );
      await refreshDriveSlot(slot, token);
      patchSlot(slot, { notice: `Deleted "${file.name}" from Account ${slot}.` });
      appendAudit('storage', `Deleted ${file.name} from Account ${slot}`, 'warn');
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Delete failed.' });
    }
  };

  const handleConnectLocalFolder = async () => {
    setLocalFolderBusy(true);
    try {
      const handle = await pickLocalFolder();
      const files = await listLocalFolderFiles(handle);
      setLocalFolderHandle(handle);
      setLocalFolderFiles(files);
      showToast(`Mounted local folder "${handle.name}"`);
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') showToast(err.message);
    } finally {
      setLocalFolderBusy(false);
    }
  };

  const handleSaveActionModelToFolder = async (model: SavedActionModel) => {
    if (!localFolderHandle) return;
    setLocalFolderBusy(true);
    try {
      const filename = `${slugify(model.name)}-agent.json`;
      await writeFileToLocalFolder(localFolderHandle, filename, exportActionModelJson(model));
      setLocalFolderFiles(await listLocalFolderFiles(localFolderHandle));
      showToast(`Saved "${filename}" to ${localFolderHandle.name}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Could not write to local folder.');
    } finally {
      setLocalFolderBusy(false);
    }
  };

  const handleSyncAllToLocalFolder = async () => {
    if (!localFolderHandle) return;
    setLocalFolderBusy(true);
    try {
      for (const m of actionModels) {
        await writeFileToLocalFolder(localFolderHandle, `${slugify(m.name)}-agent.json`, exportActionModelJson(m));
      }
      for (const m of models) {
        await writeFileToLocalFolder(localFolderHandle, `${slugify(m.name)}-weights.json`, exportJsonWeights(m));
      }
      const jsonl = facts
        .filter((f) => f.approved && f.status !== 'conflict')
        .map((f) => JSON.stringify({ topic: f.topic, statement: f.statement, confidence: f.confidence }))
        .join('\n');
      await writeFileToLocalFolder(localFolderHandle, `verified-corpus-${new Date().toISOString().slice(0, 10)}.jsonl`, jsonl);
      setLocalFolderFiles(await listLocalFolderFiles(localFolderHandle));
      showToast(`Saved all backups to ${localFolderHandle.name}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : 'Failed saving backup to local folder.');
    } finally {
      setLocalFolderBusy(false);
    }
  };

  useEffect(() => {
    let mounted = true;
    loadWorkspaceState().then((saved) => {
      if (!mounted) return;
      if (saved && saved.accounts.length > 0) {
        setAccounts(saved.accounts);
        setStrategy(saved.strategy ?? 'auto-shard');
        setShards(saved.shards ?? []);
        setFacts(saved.facts ?? []);
        setModels(saved.models ?? []);
        if (saved.actionModels && saved.actionModels.length > 0) {
          setActionModels(saved.actionModels);
          setSelectedId(saved.actionModels[0].id);
          setSelectedKind('action');
        }
        if (Array.isArray(saved.tasks)) setTasks(saved.tasks);
        if (Array.isArray(saved.notes)) setNotes(saved.notes);
        if (Array.isArray(saved.actionLogs)) setActionLogs(saved.actionLogs);
        if (Array.isArray(saved.cloudFileIndex)) setCloudFileIndex(saved.cloudFileIndex);
        if (Array.isArray(saved.datasetManifests)) setDatasetManifests(saved.datasetManifests);
        if (Array.isArray(saved.modelBackups)) setModelBackups(saved.modelBackups);
        if (Array.isArray(saved.ragChunks)) setRagChunks(saved.ragChunks);
        if (Array.isArray(saved.conversationMemory)) setConversationMemory(saved.conversationMemory);
        if (Array.isArray(saved.modelRegistry)) setModelRegistry(saved.modelRegistry);
        if (Array.isArray(saved.auditLogs)) setAuditLogs(saved.auditLogs);
        if (Array.isArray(saved.agentPlans)) setAgentPlans(saved.agentPlans);
        if (saved.multimodalArtifacts) setMultimodalArtifacts(saved.multimodalArtifacts);
        if (typeof saved.bpeTokenizerArtifact === 'string') setBpeTokenizerArtifact(saved.bpeTokenizerArtifact);
        if (Array.isArray(saved.phasedPlans)) setPhasedPlans(recoverInterruptedPlans(saved.phasedPlans));
        if (Array.isArray(saved.improvementHistory)) setImprovementHistory(saved.improvementHistory);
        if (Array.isArray(saved.modelSnapshots)) setModelSnapshots(saved.modelSnapshots);
        if (Array.isArray(saved.unifiedCreationRuns)) setUnifiedCreationRuns(saved.unifiedCreationRuns);
      }
      setHydrated(true);
    });
    return () => { mounted = false; };
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    void saveWorkspaceState({
      accounts,
      strategy,
      shards,
      facts,
      models,
      actionModels,
      tasks,
      notes,
      actionLogs,
      cloudFileIndex,
      datasetManifests,
      modelBackups,
      ragChunks,
      conversationMemory,
      modelRegistry,
      auditLogs,
      agentPlans,
      multimodalArtifacts,
      bpeTokenizerArtifact,
      phasedPlans,
      improvementHistory,
      modelSnapshots,
      unifiedCreationRuns,
    });
  }, [
    hydrated, accounts, strategy, shards, facts, models, actionModels, tasks, notes,
    actionLogs, cloudFileIndex, datasetManifests, modelBackups, ragChunks, conversationMemory,
    modelRegistry, auditLogs, agentPlans, multimodalArtifacts, bpeTokenizerArtifact, phasedPlans,
    improvementHistory, modelSnapshots, unifiedCreationRuns,
  ]);

  const recordShardForFacts = (topic: string, newFacts: VerifiedFact[]) => {
    const approved = newFacts.filter((f) => f.approved && f.status !== 'conflict');
    if (approved.length === 0) return;
    const target = pickTargetAccount(accounts, strategy, shards, models);
    if (!target) return;
    const bytes = estimateBytes(approved);
    const shard: DatasetShard = {
      id: `shard_${Date.now()}`,
      name: `${slugify(topic)}-${new Date().toISOString().slice(0, 10)}.jsonl`,
      topic,
      factCount: approved.length,
      sizeBytes: bytes,
      accountId: target.id,
      createdAt: new Date().toISOString(),
    };
    setShards((prev) => [shard, ...prev]);
    setAccounts((prev) =>
      prev.map((a) =>
        a.id === target.id
          ? {
              ...a,
              usedGb: Number((a.usedGb + bytes / (1024 * 1024 * 1024)).toFixed(4)),
              trackedMb: Number((a.trackedMb + bytes / (1024 * 1024)).toFixed(3)),
            }
          : a
      )
    );
  };

  const mergeFacts = (incoming: VerifiedFact[]) => {
    setFacts((prev) => {
      const existing = new Set(prev.map((f) => f.statement.toLowerCase()));
      const fresh = incoming.filter((f) => !existing.has(f.statement.toLowerCase()));
      return [...fresh, ...prev];
    });
  };

  const handleCollect = async (topic: string, sources: SourceId[]) => {
    setCollecting(true);
    setCollectError(null);
    try {
      const res = await fetch('/api/collect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic, sources }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error || `Server error (${res.status})`);
      setLastDocuments(data.documents ?? []);
      setLastStatuses(data.sourceStatuses ?? []);
      const fetchedFacts: VerifiedFact[] = data.facts ?? [];
      if (fetchedFacts.length > 0) {
        mergeFacts(fetchedFacts);
        recordShardForFacts(topic, fetchedFacts);
      } else {
        setCollectError('No verifiable sentences returned. Try a broader topic.');
      }
    } catch (err) {
      setCollectError(err instanceof Error ? err.message : 'Failed to fetch internet APIs.');
    } finally {
      setCollecting(false);
    }
  };

  const handleQuickCollectForGpu = async (rawTopic: string, _language: string) => {
    const res = await fetch('/api/collect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        topic: rawTopic,
        sources: ['wikipedia', 'openalex', 'arxiv', 'websearch'] as SourceId[],
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data?.error || `Collect failed (HTTP ${res.status})`);
    const fetchedFacts: VerifiedFact[] = (data.facts ?? []).map((f: VerifiedFact) => ({
      ...f,
      approved: f.status !== 'conflict',
    }));
    const existingSet = new Set(facts.map((f) => f.statement.trim().toLowerCase()));
    const freshUnique = fetchedFacts.filter((f) => !existingSet.has(f.statement.trim().toLowerCase()));
    const merged = [...freshUnique, ...facts];
    if (freshUnique.length > 0) {
      setFacts(merged);
      recordShardForFacts(rawTopic, freshUnique);
    }
    const approved = merged.filter((f) => f.approved && f.status !== 'conflict');
    const totalWords = approved.reduce((sum, f) => sum + f.statement.trim().split(/\s+/).filter(Boolean).length, 0);
    showToast(`Collected +${freshUnique.length} facts for "${rawTopic}"`);
    return { added: freshUnique.length, totalApproved: approved.length, totalWords };
  };

  const handleDeepCrossVerify = async (topic: string) => {
    if (lastDocuments.length === 0) return;
    setVerifyingAi(true);
    setCollectError(null);
    try {
      const res = await fetch('/api/cross-verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic, documents: lastDocuments }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data?.error || 'Cross-verification failed.');
      const aiFacts: VerifiedFact[] = data.facts ?? [];
      if (aiFacts.length > 0) {
        mergeFacts(aiFacts);
        recordShardForFacts(`${topic}-verified`, aiFacts);
      }
    } catch (err) {
      setCollectError(err instanceof Error ? err.message : 'Cross-verification failed.');
    } finally {
      setVerifyingAi(false);
    }
  };

  const handleExecuteAction = (model: SavedActionModel, command: string) => {
    const entries = executeCommandChain(model, command, {
      facts: facts.map((f) => ({ statement: f.statement, topic: f.topic, confidence: f.confidence })),
      accounts,
      onAddTask: (text) =>
        setTasks((prev) => [{ id: `task_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`, text, done: false, createdAt: new Date().toISOString() }, ...prev]),
      onAddNote: (text) =>
        setNotes((prev) => [{ id: `note_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`, text, createdAt: new Date().toISOString() }, ...prev]),
    });
    setActionLogs((prev) => [...entries.reverse(), ...prev].slice(0, 40));
  };

  const appendLoopLog = (round: number, stage: AutoLoopLogEntry['stage'], message: string, tone: AutoLoopLogEntry['tone'] = 'info') => {
    const time = new Date().toLocaleTimeString([], { hour12: false });
    setAutoLoopLogs((prev) => [
      { id: `log_${Date.now()}_${Math.random().toString(36).slice(2, 5)}`, time, round, stage, message, tone },
      ...prev.slice(0, 79),
    ]);
  };

  const handleStartAutoLoop = async (cfg: AutoLoopRunConfig) => {
    stopLoopRef.current = false;
    setAutoLoopRunning(true);
    setAutoLoopProgress(4);
    setAutoLoopLogs([]);
    setAutoLoopRounds([]);
    setAutoLoopLossHistory([]);
    setAutoLoopLatestModel(null);

    let workingFacts = [...facts];
    const baseModel = cfg.baseModelId ? models.find((m) => m.id === cfg.baseModelId) ?? null : null;
    // Always preserve the previous model version untouched by creating a new model ID for upgrades
    const upgradeRunId = baseModel
      ? `model_upg_${Date.now()}`
      : `model_auto_${Date.now()}`;
    const upgradeTargetVersion = baseModel ? (baseModel.version ?? 1) + 1 : 1;
    let existingModel: SavedModel | null = baseModel;
    let currentWeakTokens: string[] = baseModel?.weakTokens ?? [];
    let prevValLoss: number | null = baseModel && typeof baseModel.valLoss === 'number' ? baseModel.valLoss : null;
    let globalStep = 0;
    const runLossPoints: LossPoint[] = [];

    try {
      for (let round = 1; round <= cfg.rounds; round++) {
        if (stopLoopRef.current) break;
        const focusQuery = round === 1 || currentWeakTokens.length === 0 ? cfg.topic : `${cfg.topic} ${currentWeakTokens.slice(0, 2).join(' ')}`;
        setAutoLoopMessage(`Round ${round}/${cfg.rounds}: Collecting data for "${focusQuery}"...`);
        setAutoLoopProgress(((round - 1) / cfg.rounds) * 100 + 6);
        appendLoopLog(round, 'collect', `Querying APIs for "${focusQuery}"...`, 'info');
        let newFactsAdded = 0;
        try {
          const res = await fetch('/api/collect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ topic: focusQuery, sources: ['wikipedia', 'openalex', 'arxiv', 'hackernews', 'websearch'] }),
          });
          const data = await res.json();
          if (res.ok) {
            const fetchedFacts: VerifiedFact[] = data.facts ?? [];
            setLastDocuments(data.documents ?? []);
            setLastStatuses(data.sourceStatuses ?? []);
            const existingSet = new Set(workingFacts.map((f) => f.statement.toLowerCase()));
            const fresh = fetchedFacts.filter((f) => !existingSet.has(f.statement.toLowerCase()));
            newFactsAdded = fresh.length;
            if (fresh.length > 0) {
              workingFacts = [...fresh, ...workingFacts];
              mergeFacts(fresh);
              recordShardForFacts(focusQuery, fresh);
            }
          }
        } catch {
          appendLoopLog(round, 'collect', 'Network unavailable — continuing with local corpus.', 'warn');
        }
        if (stopLoopRef.current) break;
        let corpus = buildTrainingCorpus(workingFacts, 50, true);
        if (corpus.wordCount < 25) corpus = buildTrainingCorpus(workingFacts, 35, false);
        if (corpus.wordCount < 16) throw new Error('Not enough training text yet. Upload a dataset in Data first.');

        const engine =
          round === 1 && !existingModel
            ? new NeuralLanguageModel(WordTokenizer.fit(corpus.text, 4096), { architecture: cfg.architecture, contextLen: 6, embedDim: 32, hiddenDim: 64 }, (Date.now() & 0xffff) + round)
            : NeuralLanguageModel.continueFromSavedModel(existingModel!, corpus.text, 4096, (Date.now() & 0xffff) + round);

        const allSamples = buildTrainingSamples(corpus.text, engine.tokenizer, engine.contextLen);
        const { train: trainSamples, val: valSamples } = splitTrainValSamples(allSamples, 0.2, 42 + round);
        const batchSize = Math.max(8, Math.min(32, Math.ceil(trainSamples.length / 4)));
        const stepsPerEpoch = Math.max(1, Math.ceil(trainSamples.length / batchSize));
        const roundSteps = Math.max(8, Math.min(60, stepsPerEpoch * cfg.epochsPerRound));
        const lr = round === 1 && !existingModel ? 0.03 : 0.018;
        let lastTrainLoss = 0;
        let lastEval = engine.evaluate(valSamples, trainSamples.length);

        for (let s = 1; s <= roundSteps; s++) {
          if (stopLoopRef.current) break;
          const start = ((s - 1) * batchSize) % trainSamples.length;
          const batch = trainSamples.slice(start, start + batchSize);
          lastTrainLoss = engine.trainBatch(batch.length > 0 ? batch : trainSamples, lr);
          globalStep += 1;
          if (s === 1 || s % Math.max(4, Math.floor(roundSteps / 5)) === 0 || s === roundSteps) {
            lastEval = engine.evaluate(valSamples, trainSamples.length);
            const pt: LossPoint = { step: globalStep, epoch: Math.ceil((s / roundSteps) * cfg.epochsPerRound), loss: Number(lastTrainLoss.toFixed(4)), perplexity: Number(Math.exp(Math.min(10, lastTrainLoss)).toFixed(2)), valLoss: lastEval.valLoss, valPerplexity: lastEval.valPerplexity };
            runLossPoints.push(pt);
            setAutoLoopLossHistory((prev) => [...prev.slice(-179), pt]);
            setAutoLoopProgress(((round - 1) / cfg.rounds) * 100 + 18 + (s / roundSteps) * (76 / cfg.rounds));
            await new Promise((r) => window.setTimeout(r, 20));
          }
        }
        const deltaValLoss = prevValLoss !== null ? Number((lastEval.valLoss - prevValLoss).toFixed(3)) : null;
        prevValLoss = lastEval.valLoss;
        currentWeakTokens = lastEval.weakTokens;
        const seedWord = engine.tokenizer.vocab.find((w) => w.length >= 4 && !w.startsWith('<')) || '';
        const sampleOutput = engine.generateText(seedWord, 22, 0.45);
        const weights = engine.serializeWeights(4);
        const tokJson = engine.tokenizer.toJSON();
        const savedModel: SavedModel = {
          id: upgradeRunId,
          parentModelId: baseModel?.id,
          name: baseModel ? baseModel.name : `${cfg.topic} Self-Improving AI`,
          topic: cfg.topic, architecture: engine.architecture, parameterCount: engine.getParameterCount(),
          vocabSize: engine.vocabSize, contextLen: engine.contextLen, embedDim: engine.embedDim, hiddenDim: engine.hiddenDim,
          finalLoss: Number(lastTrainLoss.toFixed(4)), finalPerplexity: Number(Math.exp(Math.min(10, lastTrainLoss)).toFixed(2)),
          trainingSteps: (existingModel?.trainingSteps ?? 0) + roundSteps, epochsCompleted: (existingModel?.epochsCompleted ?? 0) + cfg.epochsPerRound,
          datasetFactCount: corpus.factCount, datasetWordCount: corpus.wordCount, sizeBytes: estimateBytes(weights) + estimateBytes(tokJson),
          assignedAccountId: baseModel?.assignedAccountId || accounts[0]?.id || '', createdAt: new Date().toISOString(),
          lossHistory: [...(existingModel?.lossHistory ?? []), ...runLossPoints].slice(-180),
          sampleOutputs: [sampleOutput, ...(existingModel?.sampleOutputs ?? [])].slice(0, 4),
          tokenizer: tokJson, weights, citations: corpus.citations, version: upgradeTargetVersion,
          valLoss: lastEval.valLoss, valPerplexity: lastEval.valPerplexity, top1Accuracy: lastEval.top1Accuracy, top5Accuracy: lastEval.top5Accuracy,
          trainSampleCount: lastEval.trainSampleCount, valSampleCount: lastEval.valSampleCount, weakTokens: lastEval.weakTokens,
          roundHistory: [...(existingModel?.roundHistory ?? []), { round, focusQuery, newFactsAdded, totalFacts: corpus.factCount, totalWords: corpus.wordCount, trainLoss: Number(lastTrainLoss.toFixed(4)), valLoss: lastEval.valLoss, valPerplexity: lastEval.valPerplexity, top1Accuracy: lastEval.top1Accuracy, top5Accuracy: lastEval.top5Accuracy, weakTokens: lastEval.weakTokens, deltaValLoss, sampleOutput, timestamp: new Date().toISOString() }],
        };
        existingModel = savedModel;
        setModels((prev) => {
          const idx = prev.findIndex((m) => m.id === savedModel.id);
          if (idx >= 0) { const c = [...prev]; c[idx] = savedModel; return c; }
          return [savedModel, ...prev];
        });
        setAutoLoopLatestModel(savedModel);
        setAutoLoopRounds((prev) => [...prev, savedModel.roundHistory![savedModel.roundHistory!.length - 1]]);
      }
      if (!stopLoopRef.current) {
        setAutoLoopProgress(100);
        setAutoLoopMessage('Completed! Saved to Model Registry.');
      }
    } catch (err) {
      setAutoLoopMessage(err instanceof Error ? err.message : 'Auto-loop error.');
    } finally {
      setAutoLoopRunning(false);
    }
  };

  const toDriveViewState = (slot: DriveAccountSlot): DualDriveAccountViewState => {
    const rt = driveSlots[slot];
    return {
      slot,
      connected: Boolean(rt.token),
      connecting: rt.connecting,
      busy: rt.busy,
      email: rt.email,
      displayName: rt.displayName,
      quota: rt.quota,
      files: rt.files,
      error: rt.error,
      notice: rt.notice,
    };
  };

  const handleSaveEvalReport = (entry: ModelRegistryEntry, report: EvaluationReport) => {
    const updated: ModelRegistryEntry = { ...entry, latestEval: report };
    setModelRegistry((prev) => [updated, ...prev.filter((r) => r.id !== entry.id)]);
    appendAudit('system', `${entry.name} evaluated: ${report.qualityScore}/100`);
    showToast(`Evaluated ${entry.name}: ${report.qualityScore}/100`);
  };

  const handleSaveMultimodalArtifact = (
    modality: keyof PersistedMultimodalArtifacts,
    item: PersistedMultimodalItem
  ) => {
    setMultimodalArtifacts((prev) => ({
      ...prev,
      [modality]: [item, ...(prev[modality] ?? []).filter((x) => x.id !== item.id)].slice(0, 20),
    }));
    appendAudit('system', `Saved ${modality} checkpoint: ${item.name}`);
  };

  const handleDeleteMultimodalArtifact = (
    modality: keyof PersistedMultimodalArtifacts,
    id: string
  ) => {
    setMultimodalArtifacts((prev) => ({
      ...prev,
      [modality]: (prev[modality] ?? []).filter((x) => x.id !== id),
    }));
    setModelRegistry((prev) => prev.filter((r) => r.id !== id));
    appendAudit('system', `Deleted ${modality} artifact: ${id}`);
  };

  const handleDeleteTextModel = (id: string) => {
    const cleaned = cleanupAfterModelDelete(models, id, selectedKind === 'text' ? selectedId : null, modelRegistry);
    setModels(cleaned.nextItems);
    setModelRegistry((prev) => prev.filter((r) => r.id !== id));
    if (selectedKind === 'text' && selectedId === id) {
      setSelectedId(cleaned.nextSelectedId);
    }
    appendAudit('system', `Deleted text model ${id}`);
  };

  const handleDeleteActionModel = (id: string) => {
    const cleaned = cleanupAfterModelDelete(actionModels, id, selectedKind === 'action' ? selectedId : null, modelRegistry);
    setActionModels(cleaned.nextItems);
    setModelRegistry((prev) => prev.filter((r) => r.id !== id));
    if (selectedKind === 'action' && selectedId === id) {
      setSelectedId(cleaned.nextSelectedId);
    }
    appendAudit('system', `Deleted action model ${id}`);
  };

  const handleExportWorkspaceBackup = (): string => {
    return JSON.stringify(
      {
        exportedAt: new Date().toISOString(),
        schemaVersion: 3,
        accounts, strategy, shards, facts, models, actionModels, tasks, notes,
        actionLogs, cloudFileIndex, datasetManifests, modelBackups,
        ragChunks, conversationMemory, modelRegistry, auditLogs, agentPlans,
        multimodalArtifacts, bpeTokenizerArtifact, phasedPlans,
        improvementHistory, modelSnapshots, unifiedCreationRuns,
      },
      null,
      2
    );
  };

  const handleRestoreWorkspaceBackup = (json: string) => {
    const parsed = JSON.parse(json) as Partial<Record<string, unknown>>;
    if (!parsed || typeof parsed !== 'object') throw new Error('Invalid backup JSON format.');
    if (Array.isArray(parsed.accounts)) setAccounts(parsed.accounts as StorageAccount[]);
    if (parsed.strategy === 'fill-primary' || parsed.strategy === 'auto-shard') setStrategy(parsed.strategy);
    if (Array.isArray(parsed.shards)) setShards(parsed.shards as DatasetShard[]);
    if (Array.isArray(parsed.facts)) setFacts(parsed.facts as VerifiedFact[]);
    if (Array.isArray(parsed.models)) setModels(parsed.models as SavedModel[]);
    if (Array.isArray(parsed.actionModels)) setActionModels(parsed.actionModels as SavedActionModel[]);
    if (Array.isArray(parsed.tasks)) setTasks(parsed.tasks as WorkspaceTask[]);
    if (Array.isArray(parsed.notes)) setNotes(parsed.notes as WorkspaceNote[]);
    if (Array.isArray(parsed.actionLogs)) setActionLogs(parsed.actionLogs as ActionLogEntry[]);
    if (Array.isArray(parsed.cloudFileIndex)) setCloudFileIndex(parsed.cloudFileIndex as CloudFileIndexEntry[]);
    if (Array.isArray(parsed.datasetManifests)) setDatasetManifests(parsed.datasetManifests as DatasetShardManifest[]);
    if (Array.isArray(parsed.modelBackups)) setModelBackups(parsed.modelBackups as ModelBackupRecord[]);
    if (Array.isArray(parsed.ragChunks)) setRagChunks(parsed.ragChunks as MemoryChunk[]);
    if (Array.isArray(parsed.conversationMemory)) setConversationMemory(parsed.conversationMemory as ConversationTurn[]);
    if (Array.isArray(parsed.modelRegistry)) setModelRegistry(parsed.modelRegistry as ModelRegistryEntry[]);
    if (Array.isArray(parsed.auditLogs)) setAuditLogs(parsed.auditLogs as AuditLogEntry[]);
    if (Array.isArray(parsed.agentPlans)) setAgentPlans(parsed.agentPlans as AgentPlan[]);
    if (parsed.multimodalArtifacts && typeof parsed.multimodalArtifacts === 'object') {
      setMultimodalArtifacts(parsed.multimodalArtifacts as PersistedMultimodalArtifacts);
    }
    if (typeof parsed.bpeTokenizerArtifact === 'string' || parsed.bpeTokenizerArtifact === null) {
      setBpeTokenizerArtifact(parsed.bpeTokenizerArtifact);
    }
    if (Array.isArray(parsed.phasedPlans)) {
      setPhasedPlans(recoverInterruptedPlans(parsed.phasedPlans as PhasedTrainingPlan[]));
    }
    if (Array.isArray(parsed.improvementHistory)) {
      setImprovementHistory(parsed.improvementHistory as ImprovementCycleRecord[]);
    }
    if (Array.isArray(parsed.modelSnapshots)) {
      setModelSnapshots(parsed.modelSnapshots as PreservedModelSnapshot[]);
    }
    if (Array.isArray(parsed.unifiedCreationRuns)) {
      setUnifiedCreationRuns(parsed.unifiedCreationRuns as UnifiedCreationRun[]);
    }
    appendAudit('system', 'Full workspace metadata restored from JSON backup');
  };

  const handleIndexCleanDocsToRag = (cleanDocs: Array<{ id: string; topic: string; sourceLabel: string; cleanText: string }>) => {
    const existingDocIds = new Set(ragChunks.map((c) => c.docId));
    const added: MemoryChunk[] = [];
    for (const d of cleanDocs) {
      if (existingDocIds.has(d.id)) continue;
      added.push(...ingestDocumentToChunks({ docId: d.id, text: d.cleanText, sourceLabel: d.sourceLabel, topic: d.topic, kind: 'fact', approved: true }));
    }
    if (added.length > 0) {
      setRagChunks((prev) => [...added, ...prev]);
      showToast(`Sent ${added.length} clean chunks to RAG Memory`);
    } else {
      showToast('All clean docs are already indexed in RAG Memory');
    }
  };

  const connectedDriveCount = (driveSlots.A.token ? 1 : 0) + (driveSlots.B.token ? 1 : 0);
  const gpuBadge = deriveGpuWorkerBadge(gpuHealth);

  const renderImprovementView = () => (
    <ContinuousImprovementView
      models={models}
      modelRegistry={modelRegistry}
      facts={facts}
      improvementHistory={improvementHistory}
      modelSnapshots={modelSnapshots}
      driveConnectedCount={connectedDriveCount}
      sharedWorkerUrl={sharedWorkerUrl}
      sharedWorkerToken={sharedWorkerToken}
      onChangeFactsMerge={(incoming) => {
        mergeFacts(incoming);
        recordShardForFacts(incoming[0]?.topic || 'improvement', incoming);
      }}
      onPromoteCandidate={(candidate, snapshot, cycle) => {
        setModelSnapshots((prev) => [snapshot, ...prev.filter((s) => s.snapshotId !== snapshot.snapshotId)].slice(0, 30));
        setModels((prev) => [candidate, ...prev.filter((m) => m.id !== candidate.id)]);
        setImprovementHistory((prev) => [cycle, ...prev].slice(0, 100));
        setSelectedId(candidate.id);
        setSelectedKind('text');
        appendAudit('system', `Promoted ${candidate.name} v${candidate.version} after dual-set eval (${cycle.method})`);
        showToast(`Promoted ${candidate.name} v${candidate.version}`);
      }}
      onRecordCycle={(cycle, snapshot) => {
        if (snapshot) {
          setModelSnapshots((prev) => [snapshot, ...prev.filter((s) => s.snapshotId !== snapshot.snapshotId)].slice(0, 30));
        }
        setImprovementHistory((prev) => [cycle, ...prev].slice(0, 100));
        appendAudit('system', `Improvement cycle ${cycle.status}: ${cycle.modelName} (${cycle.method})`);
      }}
      onRollbackSnapshot={(snapshot, cycleId) => {
        const restored = restoreModelFromSnapshot(snapshot);
        setModels((prev) => [restored, ...prev.filter((m) => m.id !== restored.id)]);
        setSelectedId(restored.id);
        setSelectedKind('text');
        if (cycleId) {
          setImprovementHistory((prev) =>
            prev.map((h) => (h.cycleId === cycleId ? { ...h, status: 'rolled-back' } : h))
          );
        }
        appendAudit('system', `Rolled back ${restored.name} to preserved snapshot v${snapshot.version}`);
        showToast(`Rolled back to ${restored.name} v${snapshot.version}`);
      }}
      onBackupModelBeforeUpgrade={handleBackupModelBeforeUpgrade}
      onOpenStorage={() => {
        setResourcesSubView('storage');
        setActive('resources');
      }}
    />
  );

  return (
    <div className="min-h-screen flex flex-col bg-[#f7f8fa] text-slate-900 overflow-x-hidden">
      {/* Header */}
      <header className="sticky top-0 z-30 h-16 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto h-full px-4 lg:px-6 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => {
              setCreateSubView('simple');
              setActive('create');
            }}
            className="flex items-center gap-2 whitespace-nowrap shrink-0"
          >
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
              <Database className="h-4 w-4" aria-hidden="true" />
            </span>
            <span className="text-lg font-bold tracking-tight text-slate-900" style={{ fontFamily: 'var(--font-display)' }}>
              ModelFoundry
            </span>
          </button>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-6 text-sm font-medium">
            {TABS.map((tab) => {
              const isActive = active === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    if (tab.id === 'create' && active === 'create' && createSubView !== 'simple') {
                      setCreateSubView('simple');
                    }
                    setActive(tab.id);
                  }}
                  aria-current={isActive ? 'page' : undefined}
                  className={`py-1.5 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'border-blue-600 text-slate-900 font-semibold'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                  {tab.id === 'resources' && (gpuBadge.isConnected || connectedDriveCount > 0) && (
                    <span className="ml-1.5 text-[10px] font-mono text-emerald-700">
                      {gpuBadge.isConnected ? 'GPU' : ''}
                      {gpuBadge.isConnected && connectedDriveCount > 0 ? '·' : ''}
                      {connectedDriveCount > 0 ? `${connectedDriveCount}/2` : ''}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                setResourcesSubView('gpu');
                setActive('resources');
              }}
              aria-label={gpuBadge.isConnected ? 'GPU connected' : 'Connect GPU'}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-2 text-xs font-semibold transition-colors whitespace-nowrap shrink-0 ${
                gpuBadge.isConnected
                  ? 'border-emerald-200 bg-emerald-50 text-emerald-800 hover:bg-emerald-100'
                  : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              <Cpu className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="hidden sm:inline">
                {gpuBadge.isConnected ? 'GPU Ready' : 'Connect GPU'}
              </span>
              <span className="sm:hidden">GPU</span>
            </button>
            <PWAInstallButton />
            {!(active === 'create' && createSubView === 'simple') && (
              <button
                type="button"
                onClick={() => {
                  setCreateSubView('simple');
                  setActive('create');
                }}
                className="hidden sm:inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap shrink-0"
              >
                <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Create AI</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Mobile Primary 4-Tab Bar */}
      <nav
        aria-label="Mobile"
        className="md:hidden bg-white border-b border-slate-200 px-2 py-2"
      >
        <div className="grid grid-cols-4 gap-1">
          {TABS.map((tab) => {
            const isActive = active === tab.id;
            const mobileLabel =
              tab.id === 'resources' ? 'Settings' : tab.id === 'data' ? 'Data' : tab.label;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActive(tab.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`px-1.5 py-2 rounded-lg text-[11px] font-semibold text-center whitespace-nowrap truncate ${
                  isActive ? 'bg-blue-50 text-blue-700' : 'text-slate-600 hover:bg-slate-50'
                }`}
              >
                {mobileLabel}
              </button>
            );
          })}
        </div>
      </nav>

      {/* Main Workspace */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 lg:px-6 py-6">
        {/* 1. CREATE AI — Default landing page & unified workflow */}
        {active === 'create' && (
          <div className="space-y-4">
            {createSubView !== 'simple' && (
              <div className="flex flex-wrap items-center justify-between gap-2 pb-1">
                <div className="inline-flex flex-wrap rounded-lg bg-slate-200/70 p-1 text-xs font-semibold gap-0.5">
                  {(
                    [
                      { id: 'builder', label: 'Builder & Colab' },
                      { id: 'studio', label: 'Model Architecture' },
                      { id: 'phased', label: 'Phased Training' },
                      { id: 'manual', label: 'Manual Trainer' },
                      { id: 'improvement', label: 'Improvement' },
                      { id: 'guide', label: 'Guide' },
                    ] as const
                  ).map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setCreateSubView(item.id)}
                      className={`px-3 py-1.5 rounded-md whitespace-nowrap ${
                        createSubView === item.id
                          ? 'bg-white text-slate-900 shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => setCreateSubView('simple')}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                >
                  <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
                  Simple Mode
                </button>
              </div>
            )}

            {(createSubView === 'simple' || createSubView === 'builder') && (
              <CreateAIView
                accounts={accounts}
                facts={facts}
                savedTextModels={models}
                initialMode={createInitialMode}
                initialImproveModelId={improveModelId}
                forceAdvancedBuilder={createSubView === 'builder'}
                autoLoopRunning={autoLoopRunning}
                autoLoopProgress={autoLoopProgress}
                autoLoopMessage={autoLoopMessage}
                autoLoopLogs={autoLoopLogs}
                autoLoopRounds={autoLoopRounds}
                autoLoopLossHistory={autoLoopLossHistory}
                autoLoopLatestModel={autoLoopLatestModel}
                onSaveActionModel={(m) => {
                  setActionModels((prev) => [m, ...prev]);
                  setSelectedId(m.id);
                  setSelectedKind('action');
                }}
                onStartAutoLoop={handleStartAutoLoop}
                onStopAutoLoop={() => { stopLoopRef.current = true; setAutoLoopMessage('Stopping...'); }}
                onGoToRun={(id, kind) => {
                  setSelectedId(id);
                  setSelectedKind(kind);
                  setModelsSubView('run');
                  setActive('models');
                }}
                onOpenAdvancedTextTrainer={() => setCreateSubView('manual')}
                onQuickCollectForGpu={handleQuickCollectForGpu}
                driveConnectedCount={connectedDriveCount}
                onBackupModelBeforeUpgrade={handleBackupModelBeforeUpgrade}
                sharedWorkerUrl={sharedWorkerUrl}
                sharedWorkerToken={sharedWorkerToken}
                gpuHealth={gpuHealth}
                onOpenGpuSettings={() => {
                  setResourcesSubView('gpu');
                  setActive('resources');
                }}
                onChangeSharedWorkerUrl={setSharedWorkerUrl}
                onChangeSharedWorkerToken={setSharedWorkerToken}
                persistedMultimodalArtifacts={multimodalArtifacts}
                onSaveMultimodalArtifact={handleSaveMultimodalArtifact}
                collectedMediaPack={collectedMediaPack}
                unifiedRuns={unifiedCreationRuns}
                phasedPlans={phasedPlans}
                onSaveUnifiedRun={(run) =>
                  setUnifiedCreationRuns((prev) =>
                    [run, ...prev.filter((r) => r.runId !== run.runId)].slice(0, 20)
                  )
                }
                onAddPhasedPlan={(plan) =>
                  setPhasedPlans((prev) => [plan, ...prev.filter((p) => p.id !== plan.id)].slice(0, 30))
                }
                onMergeFacts={(incoming, label) => {
                  mergeFacts(incoming);
                  recordShardForFacts(label, incoming);
                }}
                onUpdateMediaPack={(pack) => setCollectedMediaPack(pack)}
                onSaveTextModel={(m) => {
                  setModels((prev) => [m, ...prev.filter((x) => x.id !== m.id)]);
                  setSelectedId(m.id);
                  setSelectedKind('text');
                }}
                onOpenPhasedEngine={() => setCreateSubView('phased')}
                onOpenImprovement={() => setCreateSubView('improvement')}
                onOpenLibrary={() => {
                  setModelsSubView('status');
                  setActive('models');
                }}
                onOpenAdvancedMode={() => setCreateSubView('builder')}
              />
            )}

            {createSubView === 'studio' && (
              <ModelStudioView
                facts={facts}
                archConfig={archConfig}
                selectedGpuId={selectedGpuId}
                savedBpeTokenizerJson={bpeTokenizerArtifact}
                onSaveBpeTokenizer={setBpeTokenizerArtifact}
                onChangeArchConfig={setArchConfig}
                onChangeGpuId={setSelectedGpuId}
                onOpenTrainer={() => setCreateSubView('builder')}
              />
            )}

            {createSubView === 'phased' && (
              <PhasedTrainingView
                facts={facts}
                datasetManifests={datasetManifests}
                collectedMediaPack={collectedMediaPack}
                phasedPlans={phasedPlans}
                onChangePhasedPlans={setPhasedPlans}
                sharedWorkerUrl={sharedWorkerUrl}
                sharedWorkerToken={sharedWorkerToken}
                onChangeSharedWorkerUrl={setSharedWorkerUrl}
                onChangeSharedWorkerToken={setSharedWorkerToken}
              />
            )}

            {createSubView === 'manual' && (
              <TrainView
                facts={facts}
                accounts={accounts}
                onSaveModel={(m) => { setModels((prev) => [m, ...prev]); setSelectedId(m.id); setSelectedKind('text'); }}
                onGoToCollect={() => {
                  setDataSubView('collect');
                  setActive('data');
                }}
              />
            )}

            {createSubView === 'improvement' && renderImprovementView()}

            {createSubView === 'guide' && (
              <GuidedPipelineView
                facts={facts}
                textModels={models}
                actionModels={actionModels}
                multimodalArtifacts={multimodalArtifacts}
                collectedMediaPack={collectedMediaPack}
                modelBackups={modelBackups}
                driveConnectedCount={connectedDriveCount}
                hasWorkerUrl={gpuBadge.isConnected}
                onBackupModelBeforeUpgrade={handleBackupModelBeforeUpgrade}
                onNavigate={(section, opts) => {
                  if (opts?.createSub) setCreateSubView(opts.createSub);
                  if (opts?.modelsSub) setModelsSubView(opts.modelsSub);
                  if (opts?.dataSub) setDataSubView(opts.dataSub);
                  if (opts?.resourcesSub) setResourcesSubView(opts.resourcesSub);
                  if (opts?.createMode) setCreateInitialMode(opts.createMode);
                  if (opts?.improveId !== undefined) setImproveModelId(opts.improveId);
                  if (opts?.selectedId) setSelectedId(opts.selectedId);
                  if (opts?.selectedKind) setSelectedKind(opts.selectedKind);
                  setActive(section);
                }}
              />
            )}
          </div>
        )}

        {/* 2. MY MODELS — Created models, honest status, checkpoints, eval & export */}
        {active === 'models' && (
          <div className="space-y-4">
            <div className="inline-flex flex-wrap rounded-lg bg-slate-200/70 p-1 text-xs font-semibold gap-0.5">
              {(
                [
                  { id: 'status', label: 'Models & Status' },
                  { id: 'run', label: 'Test & Export' },
                  { id: 'registry', label: 'Evaluation & Registry' },
                  { id: 'improvement', label: 'Improvement' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setModelsSubView(item.id)}
                  className={`px-3.5 py-1.5 rounded-md whitespace-nowrap ${
                    modelsSubView === item.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            {modelsSubView === 'status' && (
              <MyModelsStatusPanel
                textModels={models}
                actionModels={actionModels}
                multimodalArtifacts={multimodalArtifacts}
                phasedPlans={phasedPlans}
                unifiedRuns={unifiedCreationRuns}
                modelSnapshots={modelSnapshots}
                modelBackups={modelBackups}
                onOpenRunModel={(id, kind) => {
                  setSelectedId(id);
                  setSelectedKind(kind);
                  setModelsSubView('run');
                }}
                onOpenPhasedEngine={() => {
                  setCreateSubView('phased');
                  setActive('create');
                }}
                onOpenImprovement={() => setModelsSubView('improvement')}
                onOpenCreateNew={() => {
                  setCreateSubView('simple');
                  setActive('create');
                }}
              />
            )}

            {modelsSubView === 'run' && (
              <RunExportView
                actionModels={actionModels}
                textModels={models}
                selectedKind={selectedKind}
                selectedId={selectedId}
                accounts={accounts}
                logs={actionLogs}
                tasks={tasks}
                notes={notes}
                onSelect={(id, kind) => { setSelectedId(id); setSelectedKind(kind); }}
                onExecuteAction={handleExecuteAction}
                onDeleteActionModel={handleDeleteActionModel}
                onDeleteTextModel={handleDeleteTextModel}
                onToggleTask={(id) => setTasks((prev) => prev.map((t) => (t.id === id ? { ...t, done: !t.done } : t)))}
                onDeleteTask={(id) => setTasks((prev) => prev.filter((t) => t.id !== id))}
                onDeleteNote={(id) => setNotes((prev) => prev.filter((n) => n.id !== id))}
                onFeedbackRetrainAction={(model, targetId, phrase) => {
                  const upgraded = retrainActionModelWithFeedback(model, targetId, phrase);
                  setActionModels((prev) => prev.map((m) => (m.id === model.id ? upgraded : m)));
                  showToast(`Retrained ${upgraded.name} v${upgraded.version}`);
                }}
                onImproveTextModel={(id) => {
                  setImproveModelId(id);
                  setCreateInitialMode('text');
                  setCreateSubView('builder');
                  setActive('create');
                }}
                onGoToCreate={() => {
                  setCreateSubView('simple');
                  setActive('create');
                }}
                driveConnected={connectedDriveCount > 0}
                onSaveActionModelToDrive={handleSaveActionModelToDrive}
                onSaveTextModelToDrive={handleSaveTextModelToDrive}
                localFolderName={localFolderHandle?.name ?? null}
                onSaveActionModelToFolder={handleSaveActionModelToFolder}
                onGoToStorage={() => {
                  setResourcesSubView('storage');
                  setActive('resources');
                }}
              />
            )}

            {modelsSubView === 'registry' && (
              <RegistryEvalView
                textModels={models}
                actionModels={actionModels}
                multimodalArtifacts={multimodalArtifacts}
                registryEntries={modelRegistry}
                onSaveEvalReport={handleSaveEvalReport}
                onDeleteTextModel={handleDeleteTextModel}
                onDeleteActionModel={handleDeleteActionModel}
                onDeleteMultimodalArtifact={handleDeleteMultimodalArtifact}
                onOpenMultimodal={() => {
                  setCreateInitialMode('multimodal');
                  setCreateSubView('builder');
                  setActive('create');
                }}
                onOpenRun={(id, kind) => {
                  setSelectedId(id);
                  setSelectedKind(kind);
                  setModelsSubView('run');
                }}
              />
            )}

            {modelsSubView === 'improvement' && renderImprovementView()}
          </div>
        )}

        {/* 3. DATA & AGENTS — Dataset collection, metadata validation & AI agents */}
        {active === 'data' && (
          <div className="space-y-4">
            <div className="inline-flex flex-wrap rounded-lg bg-slate-200/70 p-1 text-xs font-semibold gap-0.5">
              {(
                [
                  { id: 'collect', label: 'Datasets & Validation' },
                  { id: 'agents', label: 'AI Agents & RAG' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setDataSubView(item.id)}
                  className={`px-3.5 py-1.5 rounded-md whitespace-nowrap ${
                    dataSubView === item.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            {dataSubView === 'collect' && (
              <CollectView
                facts={facts}
                lastDocuments={lastDocuments}
                lastStatuses={lastStatuses}
                onCollect={handleCollect}
                onDeepCrossVerify={handleDeepCrossVerify}
                onToggleApprove={(factId) => setFacts((prev) => prev.map((f) => (f.id === factId ? { ...f, approved: !f.approved } : f)))}
                onDeleteFact={(factId) => setFacts((prev) => prev.filter((f) => f.id !== factId))}
                onAddManualFact={(topic, statement) =>
                  setFacts((prev) => [
                    {
                      id: `manual_${Date.now()}`,
                      topic,
                      statement,
                      status: 'single',
                      confidence: 70,
                      corroborationCount: 1,
                      distinctSources: 1,
                      citations: [],
                      approved: true,
                      addedAt: new Date().toISOString(),
                      aiNote: 'User-entered statement (unverified against external sources).',
                    },
                    ...prev,
                  ])
                }
                onImportBulkFacts={(incoming, label) => { mergeFacts(incoming); recordShardForFacts(label, incoming); showToast(`Imported ${incoming.length} rows`); }}
                onGoToTrain={() => {
                  setCreateSubView('manual');
                  setActive('create');
                }}
                onIndexToRag={handleIndexCleanDocsToRag}
                collecting={collecting}
                verifyingAi={verifyingAi}
                errorMessage={collectError}
              />
            )}

            {dataSubView === 'agents' && (
              <AgentRagView
                facts={facts}
                archConfig={archConfig}
                selectedGpuId={selectedGpuId}
                ragChunks={ragChunks}
                conversationMemory={conversationMemory}
                agentPlans={agentPlans}
                onUpdateRagChunks={setRagChunks}
                onAddConversationTurn={(turn) => setConversationMemory((prev) => [turn, ...prev].slice(0, 60))}
                onSaveAgentPlans={setAgentPlans}
                onAddTask={(text) => setTasks((prev) => [{ id: `task_${Date.now()}`, text, done: false, createdAt: new Date().toISOString() }, ...prev])}
                onAddNote={(text) => setNotes((prev) => [{ id: `note_${Date.now()}`, text, createdAt: new Date().toISOString() }, ...prev])}
                taskTextsSnapshot={() => tasksRef.current.map((t) => t.text)}
                noteTextsSnapshot={() => notesRef.current.map((n) => n.text)}
                sharedWorkerUrl={sharedWorkerUrl}
                sharedWorkerToken={sharedWorkerToken}
                onChangeSharedWorkerUrl={setSharedWorkerUrl}
                onChangeSharedWorkerToken={setSharedWorkerToken}
                savedTextModels={models}
                collectedMediaPack={collectedMediaPack}
                onUpdateMediaPack={setCollectedMediaPack}
                onQuickCollectText={handleQuickCollectForGpu}
                onSaveMultimodalArtifact={handleSaveMultimodalArtifact}
                onOpenMultimodalLab={() => {
                  setCreateInitialMode('multimodal');
                  setCreateSubView('builder');
                  setActive('create');
                }}
              />
            )}
          </div>
        )}

        {/* 4. RESOURCES & SETTINGS — GPU worker health, storage accounts & backup */}
        {active === 'resources' && (
          <div className="space-y-4">
            <div className="inline-flex flex-wrap rounded-lg bg-slate-200/70 p-1 text-xs font-semibold gap-0.5">
              {(
                [
                  { id: 'gpu', label: 'GPU Worker' },
                  { id: 'storage', label: 'Cloud Storage' },
                  { id: 'security', label: 'Security & Backup' },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setResourcesSubView(item.id)}
                  className={`px-3.5 py-1.5 rounded-md whitespace-nowrap ${
                    resourcesSubView === item.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>

            {resourcesSubView === 'gpu' && (
              <ResourcesSettingsPanel
                workerUrl={sharedWorkerUrl}
                workerToken={sharedWorkerToken}
                gpuHealth={gpuHealth}
                onChangeWorkerUrl={setSharedWorkerUrl}
                onChangeWorkerToken={setSharedWorkerToken}
                onTestConnection={handleTestGpuWorker}
                onResetConnection={() => setGpuHealth(createUncheckedGpuHealth(sharedWorkerUrl))}
              />
            )}

            {resourcesSubView === 'storage' && (
              <StorageView
                accounts={accounts}
                strategy={strategy}
                shards={shards}
                models={models}
                actionModels={actionModels}
                driveA={toDriveViewState('A')}
                driveB={toDriveViewState('B')}
                cloudFileIndex={cloudFileIndex}
                datasetManifests={datasetManifests}
                modelBackups={modelBackups}
                shardProgress={shardProgress}
                uploadPreference={uploadPreference}
                uploadProgress={uploadProgress}
                onChangeUploadPreference={setUploadPreference}
                onConnectDriveSlot={handleConnectDriveSlot}
                onDisconnectDriveSlot={handleDisconnectDriveSlot}
                onRefreshDriveSlot={(slot) => refreshDriveSlot(slot)}
                onSyncAllToDrive={handleSyncAllToDrive}
                onUploadFactsToDrive={handleUploadFactsToDrive}
                onUploadBinaryFile={handleUploadBinaryFile}
                onShardedDatasetUpload={(file, size) => handleShardedDatasetUpload(file, size)}
                onRetryDatasetManifest={handleRetryDatasetManifest}
                onReconstructDataset={handleReconstructDataset}
                onDownloadDriveFile={handleDownloadDriveFile}
                onImportDriveModel={handleImportDriveModel}
                onImportDriveDataset={handleImportDriveDataset}
                onDeleteDriveFile={handleDeleteDriveFile}
                localFolderName={localFolderHandle?.name ?? null}
                localFolderFiles={localFolderFiles}
                localFolderBusy={localFolderBusy}
                onConnectLocalFolder={handleConnectLocalFolder}
                onSyncAllToLocalFolder={handleSyncAllToLocalFolder}
                onDisconnectLocalFolder={() => { setLocalFolderHandle(null); setLocalFolderFiles([]); }}
                onChangeStrategy={setStrategy}
                onAddAccount={(payload) => setAccounts((prev) => [...prev, { ...payload, id: `acc_${Date.now()}`, usedGb: 0, trackedMb: 0, createdAt: new Date().toISOString() }])}
                onToggleAccount={(id) => setAccounts((prev) => prev.map((a) => (a.id === id ? { ...a, connected: !a.connected } : a)))}
                onRemoveAccount={(id) => setAccounts((prev) => (prev.length > 1 ? prev.filter((a) => a.id !== id) : prev))}
              />
            )}

            {resourcesSubView === 'security' && (
              <SecurityDiagnosticsView
                facts={facts}
                ragChunks={ragChunks}
                auditLogs={auditLogs}
                onExportWorkspaceBackup={handleExportWorkspaceBackup}
                onRestoreWorkspaceBackup={handleRestoreWorkspaceBackup}
              />
            )}
          </div>
        )}
      </main>

      {toast && (
        <div
          role="status"
          aria-live="polite"
          className="fixed bottom-4 right-4 z-50 rounded-lg bg-slate-900 px-4 py-2.5 text-xs font-medium text-white shadow-lg border border-slate-700"
        >
          {toast}
        </div>
      )}
      <OfflineIndicator />
    </div>
  );
}
