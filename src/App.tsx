import { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Bot,
  ClipboardList,
  Cloud,
  Cpu,
  Database,
  Layers,
  Plus,
  ShieldCheck,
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
  loadWorkspaceState,
  pickTargetAccount,
  saveWorkspaceState,
} from './lib/storageDb';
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
  mergeCloudIndexEntries,
  mirrorExistingPrimaryEntry,
  uploadWithMirrorBackup,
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
import { PWAInstallButton } from './components/PWAInstallButton';
import { OfflineIndicator } from './components/OfflineIndicator';

const TABS: Array<{ id: NavSection; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'studio', label: 'Model Studio' },
  { id: 'data', label: 'Data' },
  { id: 'train', label: 'Train & Run' },
  { id: 'registry', label: 'Registry & Eval' },
  { id: 'agents', label: 'Agents & RAG' },
  { id: 'storage', label: 'Cloud Storage' },
  { id: 'security', label: 'Security' },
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
  const [active, setActive] = useState<NavSection>('overview');
  const [trainSubView, setTrainSubView] = useState<'create' | 'run' | 'advanced'>('create');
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
  const [ragChunks, setRagChunks] = useState<MemoryChunk[]>([]);
  const [conversationMemory, setConversationMemory] = useState<ConversationTurn[]>([]);
  const [modelRegistry, setModelRegistry] = useState<ModelRegistryEntry[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [agentPlans, setAgentPlans] = useState<AgentPlan[]>([]);
  const [uploadPreference, setUploadPreference] = useState<'auto-most-free' | 'prefer-A' | 'prefer-B'>('auto-most-free');
  const [uploadProgress, setUploadProgress] = useState<{ fileName: string; uploaded: number; total: number } | null>(null);

  const tasksRef = useRef<WorkspaceTask[]>(tasks);
  const notesRef = useRef<WorkspaceNote[]>(notes);
  useEffect(() => { tasksRef.current = tasks; }, [tasks]);
  useEffect(() => { notesRef.current = notes; }, [notes]);

  const [lastDocuments, setLastDocuments] = useState<RawSourceDocument[]>([]);
  const [lastStatuses, setLastStatuses] = useState<SourceStatus[]>([]);
  const [collecting, setCollecting] = useState(false);
  const [verifyingAi, setVerifyingAi] = useState(false);
  const [collectError, setCollectError] = useState<string | null>(null);

  const [createInitialMode, setCreateInitialMode] = useState<'action' | 'text'>('text');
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

  const uploadArtifactWithStrategy = async (params: {
    primarySlot: DriveAccountSlot;
    filename: string;
    data: Blob | Uint8Array;
    mimeType: string;
    sha256Hint?: string;
    existingIndex?: CloudFileIndexEntry[];
    onProgress?: (slot: DriveAccountSlot, uploaded: number, total: number) => void;
  }) => {
    const connectedSlots = getConnectedDriveSlots();
    const res = await uploadWithMirrorBackup({
      strategy,
      primarySlot: params.primarySlot,
      connectedSlots,
      accountEmails: getAccountEmailMap(),
      existingIndex: params.existingIndex ?? cloudFileIndex,
      filename: params.filename,
      data: params.data,
      mimeType: params.mimeType,
      sha256Hint: params.sha256Hint,
      uploadFn: async (slot, fname, data, mimeType) => {
        const { token, folderId } = await ensureSlotFolder(slot);
        const uploaded = await uploadBinaryResumableToDrive({
          token,
          folderId,
          filename: fname,
          data,
          mimeType,
          onProgress: params.onProgress
            ? (up, total) => params.onProgress?.(slot, up, total)
            : undefined,
        });
        return { file: uploaded.file, sha256: uploaded.sha256 };
      },
    });
    const toMerge = res.backupEntry ? [res.primaryEntry, res.backupEntry] : [res.primaryEntry];
    setCloudFileIndex((prev) => mergeCloudIndexEntries(prev, toMerge));
    return res;
  };

  const handleRetryMirrorBackup = async (entry: CloudFileIndexEntry) => {
    const primarySlot = entry.primaryAccountSlot ?? entry.accountSlot;
    const connectedSlots = getConnectedDriveSlots();
    const backupSlot = connectedSlots.find((s) => s !== primarySlot);
    if (!backupSlot) {
      patchSlot(primarySlot, {
        notice: `Connect Google Account ${primarySlot === 'A' ? 'B' : 'A'} to create a mirror backup.`,
      });
      showToast(`Connect Account ${primarySlot === 'A' ? 'B' : 'A'} to mirror`);
      return;
    }

    patchSlot(backupSlot, { busy: true, error: null });
    try {
      const res = await mirrorExistingPrimaryEntry({
        primaryEntry: entry,
        connectedSlots,
        accountEmails: getAccountEmailMap(),
        existingIndex: cloudFileIndex,
        downloadFn: async (slot, driveFileId) => {
          const { token } = await ensureSlotFolder(slot);
          return downloadDriveBinaryFile(token, driveFileId);
        },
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
      const toMerge = res.backupEntry ? [res.primaryEntry, res.backupEntry] : [res.primaryEntry];
      setCloudFileIndex((prev) => mergeCloudIndexEntries(prev, toMerge));
      if (res.backupStatus === 'completed') {
        await refreshDriveSlot(backupSlot);
        patchSlot(backupSlot, { notice: res.message });
        appendAudit('storage', `Mirror backup verified: ${entry.fileName} (${primarySlot} -> ${backupSlot})`);
      } else {
        patchSlot(primarySlot, { error: res.message });
        appendAudit('storage', `Mirror retry failed for ${entry.fileName}: ${res.primaryEntry.backupError || ''}`, 'warn');
      }
      showToast(res.backupStatus === 'completed' ? `Mirrored to Account ${backupSlot}` : 'Mirror backup failed');
    } finally {
      patchSlot(backupSlot, { busy: false });
    }
  };

  const handleUploadBinaryFile = async (file: File, manualSlot?: DriveAccountSlot) => {
    const connected = (['A', 'B'] as DriveAccountSlot[])
      .filter((s) => Boolean(driveSlots[s].token))
      .map((s) => ({ slot: s, quota: driveSlots[s].quota }));

    if (connected.length === 0) {
      showToast('Connect Account A or B first in Cloud Storage.');
      return;
    }

    const chosenSlot =
      manualSlot && driveSlots[manualSlot].token
        ? manualSlot
        : selectBestDriveAccount({
            connectedAccounts: connected,
            fileSizeBytes: file.size,
            preference: uploadPreference,
          });

    if (!chosenSlot) {
      showToast('Insufficient free verified Drive space for this file.');
      return;
    }

    const buf = await file.arrayBuffer();
    const sha256 = await computeSha256Hex(buf);
    if (strategy !== 'mirror-backup') {
      const dup = findDuplicateBySha256(cloudFileIndex, sha256, chosenSlot);
      if (dup) {
        patchSlot(chosenSlot, {
          notice: `Duplicate skipped — "${file.name}" matches existing "${dup.fileName}" (SHA-256 verified).`,
        });
        appendAudit('storage', `Duplicate skipped: ${file.name} matched ${dup.fileName} on Account ${chosenSlot}`);
        showToast(`Already uploaded on Account ${chosenSlot}`);
        return;
      }
    }

    patchSlot(chosenSlot, { busy: true, error: null });
    setUploadProgress({ fileName: file.name, uploaded: 0, total: file.size });
    try {
      const res = await uploadArtifactWithStrategy({
        primarySlot: chosenSlot,
        filename: file.name,
        data: file,
        mimeType: file.type || 'application/octet-stream',
        sha256Hint: sha256,
        onProgress: (slot, uploaded, total) =>
          setUploadProgress({
            fileName: slot === chosenSlot ? file.name : `${file.name} (mirror -> ${slot})`,
            uploaded,
            total,
          }),
      });
      await refreshDriveSlot(chosenSlot);
      if (res.backupEntry && !res.backupReused) {
        await refreshDriveSlot(res.backupEntry.accountSlot);
      }
      if (res.backupStatus === 'failed') {
        patchSlot(chosenSlot, { error: res.message });
        appendAudit('storage', res.message, 'warn');
      } else {
        patchSlot(chosenSlot, { notice: res.message });
        appendAudit(
          'storage',
          `${res.primaryEntry.fileName} -> ${chosenSlot} (${res.primaryEntry.sha256.slice(0, 12)}) [${res.backupStatus}]`
        );
      }
      showToast(
        res.backupStatus === 'completed'
          ? `Saved & mirrored (${chosenSlot} + ${res.primaryEntry.backupAccountSlot})`
          : res.backupStatus === 'needs-second-account'
            ? `Saved to ${chosenSlot} (needs 2nd acct)`
            : res.backupStatus === 'failed'
              ? `Saved to ${chosenSlot} (backup failed)`
              : `Uploaded to Account ${chosenSlot}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Binary upload failed.';
      patchSlot(chosenSlot, { error: msg });
      appendAudit('storage', `${file.name} on Account ${chosenSlot}: ${msg}`, 'critical');
    } finally {
      patchSlot(chosenSlot, { busy: false });
      setUploadProgress(null);
    }
  };

  const getPrimaryConnectedSlot = (): DriveAccountSlot | null =>
    driveSlots.A.token ? 'A' : driveSlots.B.token ? 'B' : null;

  const handleSaveActionModelToDrive = async (model: SavedActionModel) => {
    const slot = getPrimaryConnectedSlot();
    if (!slot) {
      setActive('storage');
      return;
    }
    patchSlot(slot, { busy: true, error: null });
    try {
      const filename = `${slugify(model.name)}-agent.json`;
      const bytes = new TextEncoder().encode(exportActionModelJson(model));
      const sha256 = await computeSha256Hex(bytes.buffer as ArrayBuffer);
      const res = await uploadArtifactWithStrategy({
        primarySlot: slot,
        filename,
        data: bytes,
        mimeType: 'application/json',
        sha256Hint: sha256,
      });
      await refreshDriveSlot(slot);
      if (res.backupEntry && !res.backupReused) {
        await refreshDriveSlot(res.backupEntry.accountSlot);
      }
      if (res.backupStatus === 'failed') {
        patchSlot(slot, { error: res.message });
      } else {
        patchSlot(slot, { notice: res.message });
      }
      showToast(
        res.backupStatus === 'completed'
          ? `Saved & mirrored "${model.name}"`
          : `Saved "${model.name}" to Account ${slot}`
      );
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Drive upload failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  const handleSaveTextModelToDrive = async (model: SavedModel) => {
    const slot = getPrimaryConnectedSlot();
    if (!slot) {
      setActive('storage');
      return;
    }
    patchSlot(slot, { busy: true, error: null });
    try {
      const filename = `${slugify(model.name)}-weights.json`;
      const bytes = new TextEncoder().encode(exportJsonWeights(model));
      const sha256 = await computeSha256Hex(bytes.buffer as ArrayBuffer);
      const res = await uploadArtifactWithStrategy({
        primarySlot: slot,
        filename,
        data: bytes,
        mimeType: 'application/json',
        sha256Hint: sha256,
      });
      await refreshDriveSlot(slot);
      if (res.backupEntry && !res.backupReused) {
        await refreshDriveSlot(res.backupEntry.accountSlot);
      }
      if (res.backupStatus === 'failed') {
        patchSlot(slot, { error: res.message });
      } else {
        patchSlot(slot, { notice: res.message });
      }
      showToast(
        res.backupStatus === 'completed'
          ? `Saved & mirrored "${model.name}"`
          : `Saved "${model.name}" to Account ${slot}`
      );
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Drive upload failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  const handleSyncAllToDrive = async (slot: DriveAccountSlot) => {
    patchSlot(slot, { busy: true, error: null, notice: null });
    try {
      let workingIndex = cloudFileIndex;
      let count = 0;
      let mirrored = 0;
      let backupFailures = 0;
      let needsSecond = false;
      const items: Array<{ filename: string; content: string }> = [
        ...actionModels.map((m) => ({
          filename: `${slugify(m.name)}-agent.json`,
          content: exportActionModelJson(m),
        })),
        ...models.map((m) => ({
          filename: `${slugify(m.name)}-weights.json`,
          content: exportJsonWeights(m),
        })),
      ];
      const encoder = new TextEncoder();
      for (const item of items) {
        const bytes = encoder.encode(item.content);
        const sha256 = await computeSha256Hex(bytes.buffer as ArrayBuffer);
        const res = await uploadArtifactWithStrategy({
          primarySlot: slot,
          filename: item.filename,
          data: bytes,
          mimeType: 'application/json',
          sha256Hint: sha256,
          existingIndex: workingIndex,
        });
        const merged = res.backupEntry ? [res.primaryEntry, res.backupEntry] : [res.primaryEntry];
        workingIndex = mergeCloudIndexEntries(workingIndex, merged);
        count++;
        if (res.backupStatus === 'completed') mirrored++;
        if (res.backupStatus === 'failed') backupFailures++;
        if (res.backupStatus === 'needs-second-account') needsSecond = true;
      }
      await refreshDriveSlot(slot);
      if (mirrored > 0) {
        const other: DriveAccountSlot = slot === 'A' ? 'B' : 'A';
        if (driveSlots[other].token) await refreshDriveSlot(other);
      }
      const msg =
        strategy === 'mirror-backup'
          ? needsSecond
            ? `Synced ${count} model(s) to Account ${slot}. Connect Account ${slot === 'A' ? 'B' : 'A'} to mirror backups.`
            : backupFailures > 0
              ? `Synced ${count} model(s) to Account ${slot} (${mirrored} mirrored, ${backupFailures} backup failed).`
              : `Synced & verified mirror for ${mirrored}/${count} model(s) across Account A & B.`
          : `Synced ${count} model(s) to Account ${slot}.`;
      if (backupFailures > 0) patchSlot(slot, { error: msg });
      else patchSlot(slot, { notice: msg });
      appendAudit('storage', msg, backupFailures > 0 ? 'warn' : 'info');
    } catch (err) {
      patchSlot(slot, { error: err instanceof Error ? err.message : 'Sync failed.' });
    } finally {
      patchSlot(slot, { busy: false });
    }
  };

  const handleUploadFactsToDrive = async (slot: DriveAccountSlot) => {
    patchSlot(slot, { busy: true, error: null });
    try {
      const jsonl = facts
        .filter((f) => f.approved && f.status !== 'conflict')
        .map((f) => JSON.stringify({ topic: f.topic, statement: f.statement, confidence: f.confidence }))
        .join('\n');
      const filename = `verified-corpus-${new Date().toISOString().slice(0, 10)}.jsonl`;
      const bytes = new TextEncoder().encode(jsonl);
      const sha256 = await computeSha256Hex(bytes.buffer as ArrayBuffer);
      const res = await uploadArtifactWithStrategy({
        primarySlot: slot,
        filename,
        data: bytes,
        mimeType: 'application/x-ndjson',
        sha256Hint: sha256,
      });
      await refreshDriveSlot(slot);
      if (res.backupEntry && !res.backupReused) {
        await refreshDriveSlot(res.backupEntry.accountSlot);
      }
      if (res.backupStatus === 'failed') {
        patchSlot(slot, { error: res.message });
      } else {
        patchSlot(slot, { notice: res.message });
      }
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
        if (Array.isArray(saved.ragChunks)) setRagChunks(saved.ragChunks);
        if (Array.isArray(saved.conversationMemory)) setConversationMemory(saved.conversationMemory);
        if (Array.isArray(saved.modelRegistry)) setModelRegistry(saved.modelRegistry);
        if (Array.isArray(saved.auditLogs)) setAuditLogs(saved.auditLogs);
        if (Array.isArray(saved.agentPlans)) setAgentPlans(saved.agentPlans);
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
      ragChunks,
      conversationMemory,
      modelRegistry,
      auditLogs,
      agentPlans,
    });
  }, [
    hydrated, accounts, strategy, shards, facts, models, actionModels, tasks, notes,
    actionLogs, cloudFileIndex, ragChunks, conversationMemory, modelRegistry, auditLogs, agentPlans,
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
    let existingModel = cfg.baseModelId ? models.find((m) => m.id === cfg.baseModelId) ?? null : null;
    let currentWeakTokens: string[] = existingModel?.weakTokens ?? [];
    let prevValLoss: number | null = existingModel && typeof existingModel.valLoss === 'number' ? existingModel.valLoss : null;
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
          id: existingModel ? existingModel.id : `model_auto_${Date.now()}`,
          name: existingModel ? existingModel.name : `${cfg.topic} Self-Improving AI`,
          topic: cfg.topic, architecture: engine.architecture, parameterCount: engine.getParameterCount(),
          vocabSize: engine.vocabSize, contextLen: engine.contextLen, embedDim: engine.embedDim, hiddenDim: engine.hiddenDim,
          finalLoss: Number(lastTrainLoss.toFixed(4)), finalPerplexity: Number(Math.exp(Math.min(10, lastTrainLoss)).toFixed(2)),
          trainingSteps: (existingModel?.trainingSteps ?? 0) + roundSteps, epochsCompleted: (existingModel?.epochsCompleted ?? 0) + cfg.epochsPerRound,
          datasetFactCount: corpus.factCount, datasetWordCount: corpus.wordCount, sizeBytes: estimateBytes(weights) + estimateBytes(tokJson),
          assignedAccountId: existingModel?.assignedAccountId || accounts[0]?.id || '', createdAt: new Date().toISOString(),
          lossHistory: [...(existingModel?.lossHistory ?? []), ...runLossPoints].slice(-180),
          sampleOutputs: [sampleOutput, ...(existingModel?.sampleOutputs ?? [])].slice(0, 4),
          tokenizer: tokJson, weights, citations: corpus.citations, version: existingModel ? (existingModel.version ?? 1) + 1 : 1,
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

  const handleExportWorkspaceBackup = (): string => {
    return JSON.stringify(
      {
        exportedAt: new Date().toISOString(),
        schemaVersion: 2,
        accounts, strategy, shards, facts, models, actionModels, tasks, notes,
        cloudFileIndex, ragChunks, conversationMemory, modelRegistry, auditLogs, agentPlans,
      },
      null,
      2
    );
  };

  const handleRestoreWorkspaceBackup = (json: string) => {
    const parsed = JSON.parse(json) as Partial<Record<string, unknown>>;
    if (!parsed || typeof parsed !== 'object') throw new Error('Invalid backup JSON format.');
    if (Array.isArray(parsed.facts)) setFacts(parsed.facts as VerifiedFact[]);
    if (Array.isArray(parsed.cloudFileIndex)) setCloudFileIndex(parsed.cloudFileIndex as CloudFileIndexEntry[]);
    if (Array.isArray(parsed.ragChunks)) setRagChunks(parsed.ragChunks as MemoryChunk[]);
    if (Array.isArray(parsed.modelRegistry)) setModelRegistry(parsed.modelRegistry as ModelRegistryEntry[]);
    if (Array.isArray(parsed.auditLogs)) setAuditLogs(parsed.auditLogs as AuditLogEntry[]);
    appendAudit('system', 'Metadata restored from JSON backup');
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

  return (
    <div className="min-h-screen flex flex-col bg-[#f7f8fa] text-slate-900 overflow-x-hidden">
      {/* Header */}
      <header className="sticky top-0 z-30 h-16 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto h-full px-4 lg:px-6 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => setActive('overview')}
            className="flex items-center gap-2 whitespace-nowrap shrink-0"
          >
            <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
              <Database className="h-4 w-4" aria-hidden="true" />
            </span>
            <span className="text-lg font-bold tracking-tight text-slate-900" style={{ fontFamily: 'var(--font-display)' }}>
              ModelFoundry
            </span>
          </button>

          <nav aria-label="Primary" className="hidden lg:flex items-center gap-4 text-xs font-medium">
            {TABS.map((tab) => {
              const isActive = active === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActive(tab.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`py-1 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'border-blue-600 text-slate-900 font-semibold'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                  {tab.id === 'storage' && connectedDriveCount > 0 && (
                    <span className="ml-1 text-[10px] font-mono text-emerald-700">
                      ({connectedDriveCount}/2)
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <PWAInstallButton />
            <button
              type="button"
              onClick={() => {
                setTrainSubView('create');
                setActive('train');
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              New AI
            </button>
          </div>
        </div>
      </header>

      {/* Scrollable Mobile/Tablet Tab Bar (zero horizontal page overflow) */}
      <nav
        aria-label="Mobile"
        className="lg:hidden bg-white border-b border-slate-200 px-3 py-2 overflow-x-auto"
      >
        <div className="flex items-center gap-1.5 w-max">
          {TABS.map((tab) => {
            const isActive = active === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActive(tab.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap shrink-0 ${
                  isActive ? 'bg-blue-50 text-blue-700 font-semibold' : 'text-slate-600 hover:bg-slate-50'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </nav>

      {/* Main Workspace */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 lg:px-6 py-6">
        {active === 'overview' && (
          <div className="space-y-6">
            <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
                Personal AI Model Factory &amp; Control Center
              </h1>
              <p className="text-sm text-slate-600 max-w-3xl">
                Cloud-first platform built around Google Colab GPU training, independent dual-account
                Google Drive storage (Account A &amp; B), multilingual BPE/data pipelines, scoped
                agents, and transparent evaluation—with zero simulated metrics.
              </p>
            </section>

            {/* Real Live State Cards */}
            <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-1">
                <p className="text-[11px] font-medium text-slate-500">Registered Models</p>
                <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
                  {models.length + actionModels.length}
                </p>
                <p className="text-[11px] text-slate-500">
                  {models.length} text · {actionModels.length} action
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-1">
                <p className="text-[11px] font-medium text-slate-500">Training Corpus</p>
                <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
                  {facts.length}
                </p>
                <p className="text-[11px] text-slate-500">
                  {facts.filter((f) => f.approved && f.status !== 'conflict').length} approved rows
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-1">
                <p className="text-[11px] font-medium text-slate-500">Drive Accounts (API)</p>
                <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
                  {connectedDriveCount} / 2
                </p>
                <p className="text-[11px] text-slate-500">
                  A: {driveSlots.A.token ? 'Online' : 'Offline'} · B: {driveSlots.B.token ? 'Online' : 'Offline'}
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-xl p-4 space-y-1">
                <p className="text-[11px] font-medium text-slate-500">RAG Memory Chunks</p>
                <p className="text-2xl font-bold font-mono tabular-nums text-slate-900">
                  {ragChunks.length}
                </p>
                <p className="text-[11px] text-slate-500">
                  {cloudFileIndex.length} cloud files indexed
                </p>
              </div>
            </section>

            {/* Quick Navigation Cards */}
            <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {[
                { id: 'studio' as NavSection, icon: Layers, title: 'Model Studio', desc: 'Stage 1–4 ModernGPT architecture builder, real VRAM estimator & BPE Tokenizer Lab.' },
                { id: 'data' as NavSection, icon: Database, title: 'Data Engine', desc: 'Collect web facts, clean Unicode/Hindi text, mask PII, remove near-dups & leak-free splits.' },
                { id: 'train' as NavSection, icon: Cpu, title: 'Train & Run', desc: 'Secured Colab GPU runner (Bearer token, pause/resume/eval) & local Action/Text AI builder.' },
                { id: 'registry' as NavSection, icon: ClipboardList, title: 'Registry & Eval', desc: 'Origin labels, SHA-256 checksums, tokenizer fingerprints & transparent scorecards.' },
                { id: 'agents' as NavSection, icon: Bot, title: 'Agents & RAG', desc: 'Scoped DAG planner with human approval gates, QA verification & hybrid BM25 RAG memory.' },
                { id: 'storage' as NavSection, icon: Cloud, title: 'Cloud Storage', desc: 'Independent Account A & B OAuth, real quota detection & 5 MB resumable binary uploads.' },
              ].map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setActive(item.id)}
                    className="text-left bg-white border border-slate-200 rounded-xl p-5 hover:border-blue-500 transition-colors space-y-2"
                  >
                    <div className="flex items-center justify-between">
                      <span className="h-9 w-9 rounded-lg bg-slate-100 text-slate-800 flex items-center justify-center">
                        <Icon className="h-4 w-4" aria-hidden="true" />
                      </span>
                      <ArrowRight className="h-4 w-4 text-slate-400" aria-hidden="true" />
                    </div>
                    <h2 className="text-sm font-bold text-slate-900">{item.title}</h2>
                    <p className="text-xs text-slate-600 leading-relaxed">{item.desc}</p>
                  </button>
                );
              })}
            </section>

            {/* Honest Infrastructure Boundaries */}
            <section className="rounded-xl border border-slate-200 bg-white p-5 text-xs text-slate-600 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-start gap-2.5">
                <ShieldCheck className="h-4 w-4 text-emerald-600 mt-0.5 shrink-0" />
                <p>
                  <strong>Honest capability note:</strong> Scratch 2B–5B LLM pretraining cannot fit on
                  a single free Colab T4 GPU. Use <strong>Model Studio</strong> to validate Stage 1
                  experiments (5M–15M) or switch to 4-bit QLoRA for fine-tuning pretrained models.
                </p>
              </div>
              <button
                type="button"
                onClick={() => setActive('security')}
                className="inline-flex items-center gap-1 font-semibold text-blue-700 hover:underline whitespace-nowrap shrink-0"
              >
                <Activity className="h-3.5 w-3.5" /> View Security &amp; Diagnostics
              </button>
            </section>
          </div>
        )}

        {active === 'studio' && (
          <ModelStudioView
            facts={facts}
            archConfig={archConfig}
            selectedGpuId={selectedGpuId}
            onChangeArchConfig={setArchConfig}
            onChangeGpuId={setSelectedGpuId}
            onOpenTrainer={() => {
              setTrainSubView('create');
              setActive('train');
            }}
          />
        )}

        {active === 'train' && (
          <div className="space-y-4">
            <div className="inline-flex rounded-lg bg-slate-200/70 p-1 text-xs font-semibold">
              <button
                type="button"
                onClick={() => setTrainSubView('create')}
                className={`px-3.5 py-1.5 rounded-md ${trainSubView === 'create' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'}`}
              >
                Create &amp; Colab GPU
              </button>
              <button
                type="button"
                onClick={() => setTrainSubView('run')}
                className={`px-3.5 py-1.5 rounded-md ${trainSubView === 'run' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'}`}
              >
                Test &amp; Export
              </button>
              <button
                type="button"
                onClick={() => setTrainSubView('advanced')}
                className={`px-3.5 py-1.5 rounded-md ${trainSubView === 'advanced' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600'}`}
              >
                Manual Text Trainer
              </button>
            </div>

            {trainSubView === 'create' && (
              <CreateAIView
                accounts={accounts}
                facts={facts}
                savedTextModels={models}
                initialMode={createInitialMode}
                initialImproveModelId={improveModelId}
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
                  setTrainSubView('run');
                }}
                onOpenAdvancedTextTrainer={() => setTrainSubView('advanced')}
                onQuickCollectForGpu={handleQuickCollectForGpu}
              />
            )}

            {trainSubView === 'run' && (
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
                onDeleteActionModel={(id) => setActionModels((prev) => prev.filter((m) => m.id !== id))}
                onDeleteTextModel={(id) => setModels((prev) => prev.filter((m) => m.id !== id))}
                onToggleTask={(id) => setTasks((prev) => prev.map((t) => (t.id === id ? { ...t, done: !t.done } : t)))}
                onDeleteTask={(id) => setTasks((prev) => prev.filter((t) => t.id !== id))}
                onDeleteNote={(id) => setNotes((prev) => prev.filter((n) => n.id !== id))}
                onFeedbackRetrainAction={(model, targetId, phrase) => {
                  const upgraded = retrainActionModelWithFeedback(model, targetId, phrase);
                  setActionModels((prev) => prev.map((m) => (m.id === model.id ? upgraded : m)));
                  showToast(`Retrained ${upgraded.name} v${upgraded.version}`);
                }}
                onImproveTextModel={(id) => { setImproveModelId(id); setCreateInitialMode('text'); setTrainSubView('create'); }}
                onGoToCreate={() => setTrainSubView('create')}
                driveConnected={connectedDriveCount > 0}
                onSaveActionModelToDrive={handleSaveActionModelToDrive}
                onSaveTextModelToDrive={handleSaveTextModelToDrive}
                localFolderName={localFolderHandle?.name ?? null}
                onSaveActionModelToFolder={handleSaveActionModelToFolder}
                onGoToStorage={() => setActive('storage')}
              />
            )}

            {trainSubView === 'advanced' && (
              <div className="space-y-4">
                <button
                  type="button"
                  onClick={() => setTrainSubView('create')}
                  className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-slate-900"
                >
                  <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                  Back to Builder
                </button>
                <TrainView
                  facts={facts}
                  accounts={accounts}
                  onSaveModel={(m) => { setModels((prev) => [m, ...prev]); setSelectedId(m.id); setSelectedKind('text'); }}
                  onGoToCollect={() => setActive('data')}
                />
              </div>
            )}
          </div>
        )}

        {active === 'data' && (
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
            onGoToTrain={() => { setTrainSubView('advanced'); setActive('train'); }}
            onIndexToRag={handleIndexCleanDocsToRag}
            collecting={collecting}
            verifyingAi={verifyingAi}
            errorMessage={collectError}
          />
        )}

        {active === 'registry' && (
          <RegistryEvalView
            textModels={models}
            actionModels={actionModels}
            registryEntries={modelRegistry}
            onSaveEvalReport={handleSaveEvalReport}
            onDeleteTextModel={(id) => setModels((prev) => prev.filter((m) => m.id !== id))}
            onDeleteActionModel={(id) => setActionModels((prev) => prev.filter((m) => m.id !== id))}
            onOpenRun={(id, kind) => {
              setSelectedId(id);
              setSelectedKind(kind);
              setTrainSubView('run');
              setActive('train');
            }}
          />
        )}

        {active === 'agents' && (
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
          />
        )}

        {active === 'storage' && (
          <StorageView
            accounts={accounts}
            strategy={strategy}
            shards={shards}
            models={models}
            actionModels={actionModels}
            driveA={toDriveViewState('A')}
            driveB={toDriveViewState('B')}
            cloudFileIndex={cloudFileIndex}
            uploadPreference={uploadPreference}
            uploadProgress={uploadProgress}
            onChangeUploadPreference={setUploadPreference}
            onConnectDriveSlot={handleConnectDriveSlot}
            onDisconnectDriveSlot={handleDisconnectDriveSlot}
            onRefreshDriveSlot={(slot) => refreshDriveSlot(slot)}
            onSyncAllToDrive={handleSyncAllToDrive}
            onUploadFactsToDrive={handleUploadFactsToDrive}
            onUploadBinaryFile={handleUploadBinaryFile}
            onRetryMirrorBackup={handleRetryMirrorBackup}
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

        {active === 'security' && (
          <SecurityDiagnosticsView
            facts={facts}
            ragChunks={ragChunks}
            auditLogs={auditLogs}
            onExportWorkspaceBackup={handleExportWorkspaceBackup}
            onRestoreWorkspaceBackup={handleRestoreWorkspaceBackup}
          />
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
