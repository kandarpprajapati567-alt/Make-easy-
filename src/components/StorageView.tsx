import { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  AlertTriangle,
  Cloud,
  Download,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Loader2,
  LogOut,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {
  AllocationStrategy,
  DatasetShard,
  SavedModel,
  StorageAccount,
} from '../types';
import type { SavedActionModel } from '../lib/actionEngine';
import type { DriveAccountSlot } from '../lib/firebaseAuth';
import {
  downloadTextFile,
  exportStorageManifest,
  formatBytes,
} from '../lib/exporters';
import {
  formatGbFromBytes,
  type CloudFileIndexEntry,
  type DriveFileItem,
  type DriveQuotaInfo,
  type StorageAssetCategory,
} from '../lib/googleDrive';
import {
  countShardsByAccount,
  DEFAULT_SHARD_SIZE_BYTES,
  SHARD_SIZE_OPTIONS,
  type DatasetShardManifest,
} from '../lib/autoShard';
import type { ModelBackupRecord } from '../lib/mirrorBackup';
import {
  getBrowserStorageEstimate,
  isLocalFolderSyncSupported,
  type LocalFolderEntry,
} from '../lib/localFolderSync';
import { GoogleSignInButton } from './GoogleSignInButton';

export interface DualDriveAccountViewState {
  slot: DriveAccountSlot;
  connected: boolean;
  connecting: boolean;
  busy: boolean;
  email: string;
  displayName: string;
  quota: DriveQuotaInfo | null;
  files: DriveFileItem[];
  error: string | null;
  notice: string | null;
}

interface StorageViewProps {
  accounts: StorageAccount[];
  strategy: AllocationStrategy;
  shards: DatasetShard[];
  models: SavedModel[];
  actionModels: SavedActionModel[];
  // Independent Dual Google Drive Accounts (A & B)
  driveA: DualDriveAccountViewState;
  driveB: DualDriveAccountViewState;
  cloudFileIndex: CloudFileIndexEntry[];
  datasetManifests: DatasetShardManifest[];
  modelBackups: ModelBackupRecord[];
  shardProgress: { message: string; completed: number; total: number } | null;
  uploadPreference: 'auto-most-free' | 'prefer-A' | 'prefer-B';
  uploadProgress: { fileName: string; uploaded: number; total: number } | null;
  onChangeUploadPreference: (pref: 'auto-most-free' | 'prefer-A' | 'prefer-B') => void;
  onConnectDriveSlot: (slot: DriveAccountSlot) => void;
  onDisconnectDriveSlot: (slot: DriveAccountSlot) => void;
  onRefreshDriveSlot: (slot: DriveAccountSlot) => void;
  onSyncAllToDrive: (slot: DriveAccountSlot) => void;
  onUploadFactsToDrive: (slot: DriveAccountSlot) => void;
  onUploadBinaryFile: (file: File, manualSlot?: DriveAccountSlot) => Promise<void>;
  onShardedDatasetUpload: (file: File, shardSizeBytes: number) => Promise<void>;
  onRetryDatasetManifest: (manifest: DatasetShardManifest, replacementFile?: File) => Promise<void>;
  onReconstructDataset: (manifest: DatasetShardManifest) => Promise<void>;
  onDownloadDriveFile: (slot: DriveAccountSlot, file: DriveFileItem) => void;
  onImportDriveModel: (slot: DriveAccountSlot, file: DriveFileItem) => void;
  onImportDriveDataset: (slot: DriveAccountSlot, file: DriveFileItem) => void;
  onDeleteDriveFile: (slot: DriveAccountSlot, file: DriveFileItem) => Promise<void>;
  // Real Local Disk Folder Sync
  localFolderName: string | null;
  localFolderFiles: LocalFolderEntry[];
  localFolderBusy: boolean;
  onConnectLocalFolder: () => void;
  onSyncAllToLocalFolder: () => void;
  onDisconnectLocalFolder: () => void;
  // Capacity planner actions (explicitly planning notes, NOT live Drive quota)
  onChangeStrategy: (strategy: AllocationStrategy) => void;
  onAddAccount: (account: Omit<StorageAccount, 'id' | 'createdAt' | 'usedGb' | 'trackedMb'>) => void;
  onToggleAccount: (id: string) => void;
  onRemoveAccount: (id: string) => void;
}

const CATEGORIES: Array<'all' | StorageAssetCategory> = [
  'all', 'model', 'dataset', 'tokenizer', 'adapter', 'eval', 'config', 'backup', 'knowledge',
];

export function StorageView({
  accounts,
  strategy,
  shards,
  models,
  actionModels,
  driveA,
  driveB,
  cloudFileIndex,
  datasetManifests,
  modelBackups,
  shardProgress,
  uploadPreference,
  uploadProgress,
  onChangeUploadPreference,
  onConnectDriveSlot,
  onDisconnectDriveSlot,
  onRefreshDriveSlot,
  onSyncAllToDrive,
  onUploadFactsToDrive,
  onUploadBinaryFile,
  onShardedDatasetUpload,
  onRetryDatasetManifest,
  onReconstructDataset,
  onDownloadDriveFile,
  onImportDriveModel,
  onImportDriveDataset,
  onDeleteDriveFile,
  localFolderName,
  localFolderFiles,
  localFolderBusy,
  onConnectLocalFolder,
  onSyncAllToLocalFolder,
  onDisconnectLocalFolder,
  onChangeStrategy,
  onAddAccount,
  onToggleAccount,
  onRemoveAccount,
}: StorageViewProps) {
  const [modalOpen, setModalOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState<{
    slot: DriveAccountSlot;
    file: DriveFileItem;
  } | null>(null);
  const [deletingDrive, setDeletingDrive] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState<'all' | StorageAssetCategory>('all');
  const [shardSizeBytes, setShardSizeBytes] = useState<number>(DEFAULT_SHARD_SIZE_BYTES);
  const [browserEst, setBrowserEst] = useState<{ usageBytes: number; quotaBytes: number } | null>(null);

  const [name, setName] = useState('');
  const [provider, setProvider] = useState('External Cloud Space');
  const [capacityGb, setCapacityGb] = useState(400);
  const [role, setRole] = useState<StorageAccount['role']>('Secondary Active');
  const [region, setRegion] = useState('Asia-South (Planned)');
  const [endpointLabel, setEndpointLabel] = useState('');

  useEffect(() => {
    getBrowserStorageEstimate().then(setBrowserEst);
  }, [shards.length, models.length, actionModels.length]);

  const anyDriveConnected = driveA.connected || driveB.connected;
  const verifiedTotalLimit =
    (driveA.connected && driveA.quota?.limitBytes ? driveA.quota.limitBytes : 0) +
    (driveB.connected && driveB.quota?.limitBytes ? driveB.quota.limitBytes : 0);
  const verifiedTotalUsed =
    (driveA.connected && driveA.quota ? driveA.quota.usageBytes : 0) +
    (driveB.connected && driveB.quota ? driveB.quota.usageBytes : 0);
  const verifiedTotalFree =
    (driveA.connected && driveA.quota?.availableBytes !== null && driveA.quota?.availableBytes !== undefined
      ? driveA.quota.availableBytes
      : 0) +
    (driveB.connected && driveB.quota?.availableBytes !== null && driveB.quota?.availableBytes !== undefined
      ? driveB.quota.availableBytes
      : 0);
  const hasNumericFree =
    (driveA.connected && driveA.quota?.availableBytes !== null && driveA.quota?.availableBytes !== undefined) ||
    (driveB.connected && driveB.quota?.availableBytes !== null && driveB.quota?.availableBytes !== undefined);
  const shardCounts = countShardsByAccount(datasetManifests);

  const plannerTotalGb = accounts.reduce((sum, a) => sum + a.capacityGb, 0);
  const folderSupported = isLocalFolderSyncSupported();

  const filteredIndex = cloudFileIndex.filter(
    (entry) => categoryFilter === 'all' || entry.category === categoryFilter
  );

  const handleAdd = (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || capacityGb < 1) return;
    onAddAccount({
      name: name.trim(),
      provider: provider.trim() || 'Storage Plan',
      role,
      capacityGb: Math.max(1, Math.round(capacityGb)),
      region: region.trim() || 'Global',
      endpointLabel: endpointLabel.trim() || `${name.toLowerCase().replace(/\s+/g, '-')}.plan`,
      connected: true,
    });
    setName('');
    setEndpointLabel('');
    setCapacityGb(400);
    setModalOpen(false);
  };

  const handleConfirmDelete = async () => {
    if (!confirmDelete) return;
    setDeletingDrive(true);
    try {
      await onDeleteDriveFile(confirmDelete.slot, confirmDelete.file);
    } finally {
      setDeletingDrive(false);
      setConfirmDelete(null);
    }
  };

  const renderDriveSlotCard = (acct: DualDriveAccountViewState) => {
    const limit = acct.quota?.limitBytes ?? null;
    const avail = acct.quota?.availableBytes ?? null;
    const pct =
      limit && limit > 0 ? Math.min(100, ((acct.quota?.usageBytes ?? 0) / limit) * 100) : 0;

    return (
      <article
        key={acct.slot}
        className="border border-slate-200 rounded-xl p-4 sm:p-5 bg-slate-50/50 space-y-4"
      >
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span
                className={`h-2.5 w-2.5 rounded-full shrink-0 ${
                  acct.connected ? 'bg-emerald-500' : 'bg-slate-300'
                }`}
              />
              <h3 className="text-sm font-bold text-slate-900">
                Google Account {acct.slot}
              </h3>
              <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                {acct.connected ? 'Connected (API Verified)' : 'Not Connected'}
              </span>
            </div>
            <p className="text-xs text-slate-600 mt-1 truncate">
              {acct.connected
                ? `${acct.displayName}${acct.email ? ` (${acct.email})` : ''}`
                : 'Sign in with OAuth to verify real Drive quota and upload artifacts.'}
            </p>
          </div>

          {!acct.connected ? (
            <GoogleSignInButton
              onClick={() => onConnectDriveSlot(acct.slot)}
              loading={acct.connecting}
              label={`Connect Account ${acct.slot}`}
            />
          ) : (
            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => onRefreshDriveSlot(acct.slot)}
                disabled={acct.busy}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
              >
                <RefreshCw className={`h-3 w-3 ${acct.busy ? 'animate-spin' : ''}`} />
                Refresh
              </button>
              <button
                type="button"
                onClick={() => onDisconnectDriveSlot(acct.slot)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
              >
                <LogOut className="h-3 w-3" />
                Sign out
              </button>
            </div>
          )}
        </div>

        {acct.error && (
          <p role="alert" className="text-[11px] text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
            {acct.error}
          </p>
        )}
        {acct.notice && (
          <p role="status" className="text-[11px] text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-3 py-2">
            {acct.notice}
          </p>
        )}

        {acct.connected && (
          <div className="space-y-3">
            <div className="space-y-1.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2 tabular-nums">
                <span className="text-slate-600">API-Verified Quota</span>
                <span className="font-mono font-semibold text-slate-900">
                  {acct.quota
                    ? limit
                      ? `${formatGbFromBytes(acct.quota.usageBytes)} used / ${formatGbFromBytes(limit)} total`
                      : `${formatGbFromBytes(acct.quota.usageBytes)} used (cap not exposed)`
                    : 'Fetching...'}
                </span>
              </div>
              {limit && (
                <div className="h-2 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-blue-600 transition-all"
                    style={{ width: `${Math.max(1.5, pct)}%` }}
                  />
                </div>
              )}
              {avail !== null && (
                <p className="text-[11px] text-emerald-700 font-medium tabular-nums">
                  {formatGbFromBytes(avail)} free space available via Drive API
                </p>
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => onSyncAllToDrive(acct.slot)}
                disabled={acct.busy || (actionModels.length === 0 && models.length === 0)}
                className="inline-flex items-center gap-1 rounded-lg bg-blue-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                <Upload className="h-3 w-3" />
                Sync Models ({actionModels.length + models.length})
              </button>
              <button
                type="button"
                onClick={() => onUploadFactsToDrive(acct.slot)}
                disabled={acct.busy}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                <Upload className="h-3 w-3" />
                Upload Corpus
              </button>
            </div>

            {/* Live Drive Files List for this Account */}
            <div className="border border-slate-200 bg-white rounded-lg overflow-hidden">
              <div className="px-3 py-2 bg-slate-50 border-b border-slate-200 text-[11px] font-semibold text-slate-700">
                Account {acct.slot} / ModelFoundry ({acct.files.length})
              </div>
              {acct.files.length === 0 ? (
                <p className="p-3 text-[11px] text-slate-500 text-center">No files in folder yet.</p>
              ) : (
                <div className="divide-y divide-slate-100 max-h-48 overflow-y-auto">
                  {acct.files.map((file) => {
                    const isActionJson = file.name.endsWith('-agent.json');
                    const isDataset = /\.(jsonl|ndjson|csv|txt|md)$/i.test(file.name);
                    return (
                      <div key={file.id} className="px-3 py-2 flex items-center justify-between gap-2 text-[11px]">
                        <div className="min-w-0 flex items-center gap-1.5">
                          <span className="font-medium text-slate-900 truncate">{file.name}</span>
                          {file.webViewLink && (
                            <a
                              href={file.webViewLink}
                              target="_blank"
                              rel="noopener noreferrer"
                              aria-label={`Open ${file.name} in Drive`}
                              className="text-slate-400 hover:text-blue-600 shrink-0"
                            >
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          )}
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <span className="font-mono text-slate-500 tabular-nums hidden sm:inline">
                            {formatBytes(file.sizeBytes)}
                          </span>
                          {isActionJson && (
                            <button
                              type="button"
                              onClick={() => onImportDriveModel(acct.slot, file)}
                              className="text-blue-700 font-semibold hover:underline"
                            >
                              Import
                            </button>
                          )}
                          {isDataset && (
                            <button
                              type="button"
                              onClick={() => onImportDriveDataset(acct.slot, file)}
                              className="text-emerald-700 font-semibold hover:underline"
                            >
                              Train
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => onDownloadDriveFile(acct.slot, file)}
                            className="text-slate-600 hover:text-slate-900"
                          >
                            Save
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDelete({ slot: acct.slot, file })}
                            aria-label={`Delete ${file.name}`}
                            className="text-slate-400 hover:text-red-600"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}
      </article>
    );
  };

  return (
    <div className="space-y-6">
      {/* 1. INDEPENDENT DUAL GOOGLE DRIVE STORAGE CENTER */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-blue-600 text-white flex items-center justify-center shrink-0">
              <Cloud className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xl font-bold text-slate-900">
                Dual-Account Google Drive Storage
              </h2>
              <p className="text-xs text-slate-600 mt-0.5 max-w-2xl">
                Connect <strong>Account A</strong> and <strong>Account B</strong> independently via
                Google OAuth (<code>drive.file</code>). Tokens stay strictly in RAM. Quota numbers
                come directly from the live Google Drive API—never hardcoded.
              </p>
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2 text-xs tabular-nums shrink-0 space-y-0.5">
            <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
              Combined Available Capacity (Live API)
            </p>
            <p className="font-mono font-bold text-slate-900">
              {hasNumericFree
                ? `${formatGbFromBytes(verifiedTotalFree)} free`
                : anyDriveConnected
                  ? `${formatGbFromBytes(verifiedTotalUsed)} used (cap pending)`
                  : '0 GB verified (not connected)'}
            </p>
            {verifiedTotalLimit > 0 && (
              <p className="text-[10px] font-mono text-slate-500">
                {formatGbFromBytes(verifiedTotalUsed)} used / {formatGbFromBytes(verifiedTotalLimit)} total
              </p>
            )}
          </div>
        </div>

        {/* Live per-account shard & quota summary */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs tabular-nums">
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-2.5">
            <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">Account A Shards</p>
            <p className="font-mono font-bold text-slate-900 mt-0.5">{shardCounts.A} shards</p>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {driveA.connected && driveA.quota?.availableBytes !== null && driveA.quota?.availableBytes !== undefined
                ? `${formatGbFromBytes(driveA.quota.availableBytes)} free`
                : driveA.connected ? 'Quota loading' : 'Offline'}
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-2.5">
            <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">Account B Shards</p>
            <p className="font-mono font-bold text-slate-900 mt-0.5">{shardCounts.B} shards</p>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {driveB.connected && driveB.quota?.availableBytes !== null && driveB.quota?.availableBytes !== undefined
                ? `${formatGbFromBytes(driveB.quota.availableBytes)} free`
                : driveB.connected ? 'Quota loading' : 'Offline'}
            </p>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-2.5">
            <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">Model Upgrade Backups</p>
            <p className="font-mono font-bold text-slate-900 mt-0.5">{modelBackups.length} recorded</p>
            <p className="text-[11px] text-slate-500 mt-0.5">
              Only created on explicit upgrade
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {renderDriveSlotCard(driveA)}
          {renderDriveSlotCard(driveB)}
        </div>

        {/* Binary Resumable Upload & Allocation Preference */}
        <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-bold text-slate-900 flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                Resumable Binary Artifact Upload (SHA-256 Verified &amp; Duplicate-Guarded)
              </h3>
              <p className="text-[11px] text-slate-600 mt-0.5">
                Uploads <code>.pt</code>, <code>.safetensors</code>, <code>.bin</code>,{' '}
                <code>.gguf</code>, <code>.zip</code>, or datasets in 5 MB resumable chunks.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <select
                aria-label="Storage allocation preference"
                value={uploadPreference}
                onChange={(e) =>
                  onChangeUploadPreference(
                    e.target.value as 'auto-most-free' | 'prefer-A' | 'prefer-B'
                  )
                }
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium"
              >
                <option value="auto-most-free">Auto: Most Free Space</option>
                <option value="prefer-A">Manual: Account A</option>
                <option value="prefer-B">Manual: Account B</option>
              </select>

              <label
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold text-white whitespace-nowrap ${
                  anyDriveConnected
                    ? 'bg-slate-900 hover:bg-slate-800 cursor-pointer'
                    : 'bg-slate-400 cursor-not-allowed'
                }`}
              >
                <Upload className="h-3.5 w-3.5" />
                Upload File
                <input
                  type="file"
                  disabled={!anyDriveConnected}
                  accept=".pt,.pth,.safetensors,.bin,.gguf,.zip,.json,.jsonl,.ndjson,.csv,.txt,.md"
                  className="sr-only"
                  onChange={async (e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const manual =
                      uploadPreference === 'prefer-A'
                        ? 'A'
                        : uploadPreference === 'prefer-B'
                          ? 'B'
                          : undefined;
                    await onUploadBinaryFile(file, manual);
                    e.target.value = '';
                  }}
                />
              </label>
            </div>
          </div>

          {uploadProgress && (
            <div className="space-y-1 text-xs">
              <div className="flex justify-between tabular-nums">
                <span className="font-medium text-slate-800 truncate inline-flex items-center gap-1.5">
                  <Loader2 className="h-3 w-3 animate-spin text-blue-600" />
                  Uploading {uploadProgress.fileName}
                </span>
                <span className="font-mono text-slate-600">
                  {Math.round((uploadProgress.uploaded / Math.max(1, uploadProgress.total)) * 100)}%
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-slate-200 overflow-hidden">
                <div
                  className="h-full rounded-full bg-blue-600 transition-all"
                  style={{
                    width: `${Math.min(100, (uploadProgress.uploaded / Math.max(1, uploadProgress.total)) * 100)}%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* REAL Distributed Auto-Shard Dataset Uploader & Manifests */}
        <div className="rounded-xl border border-blue-200 bg-blue-50/40 p-4 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-xs font-bold text-slate-900">
                Distributed Auto-Shard Dataset Upload (No Duplicate Copies)
              </h3>
              <p className="text-[11px] text-slate-600 mt-0.5">
                Slices large datasets with <code>Blob.slice</code> into independent Drive shard files
                using live API free space across Account A and Account B (distinct from Drive&apos;s
                5 MB resumable upload chunks). Source files stay untouched.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <select
                aria-label="Dataset shard size"
                value={shardSizeBytes}
                onChange={(e) => setShardSizeBytes(Number(e.target.value))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium"
              >
                {SHARD_SIZE_OPTIONS.map((opt) => (
                  <option key={opt.bytes} value={opt.bytes}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <label
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold text-white whitespace-nowrap ${
                  anyDriveConnected && !shardProgress
                    ? 'bg-blue-600 hover:bg-blue-700 cursor-pointer'
                    : 'bg-slate-400 cursor-not-allowed'
                }`}
              >
                <Upload className="h-3.5 w-3.5" />
                Shard &amp; Upload Dataset
                <input
                  type="file"
                  disabled={!anyDriveConnected || Boolean(shardProgress)}
                  className="sr-only"
                  onChange={async (e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    await onShardedDatasetUpload(file, shardSizeBytes);
                    e.target.value = '';
                  }}
                />
              </label>
            </div>
          </div>

          {shardProgress && (
            <div role="status" className="space-y-1 text-xs">
              <div className="flex justify-between gap-2 tabular-nums">
                <span className="font-medium text-blue-900 truncate inline-flex items-center gap-1.5">
                  <Loader2 className="h-3 w-3 animate-spin" />
                  {shardProgress.message}
                </span>
                <span className="font-mono text-blue-800 shrink-0">
                  {shardProgress.completed}/{shardProgress.total}
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-blue-100 overflow-hidden">
                <div
                  className="h-full rounded-full bg-blue-600 transition-all"
                  style={{
                    width: `${Math.min(100, (shardProgress.completed / Math.max(1, shardProgress.total)) * 100)}%`,
                  }}
                />
              </div>
            </div>
          )}

          {datasetManifests.length === 0 ? (
            <p className="text-[11px] text-slate-600 border-t border-blue-200/70 pt-3">
              No sharded datasets uploaded yet. Use <strong>Shard &amp; Upload Dataset</strong> above
              to distribute large datasets across Account A and Account B with a verifiable manifest.
            </p>
          ) : (
            <div className="overflow-x-auto border border-slate-200 rounded-lg bg-white">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2 font-medium">Dataset</th>
                    <th className="px-3 py-2 font-medium text-right">Size</th>
                    <th className="px-3 py-2 font-medium">Shards (A / B)</th>
                    <th className="px-3 py-2 font-medium">Upload</th>
                    <th className="px-3 py-2 font-medium">Reconstruction</th>
                    <th className="px-3 py-2 font-medium">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {datasetManifests.map((m) => {
                    const aCount = m.shards.filter((s) => s.accountSlot === 'A' && s.status === 'completed').length;
                    const bCount = m.shards.filter((s) => s.accountSlot === 'B' && s.status === 'completed').length;
                    const doneCount = aCount + bCount;
                    return (
                      <tr key={m.datasetId} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-medium text-slate-900 max-w-[180px] truncate" title={m.warning || m.originalName}>
                          {m.originalName}
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-slate-600 whitespace-nowrap">
                          {formatBytes(m.originalSizeBytes)}
                        </td>
                        <td className="px-3 py-2 font-mono text-slate-700 whitespace-nowrap">
                          {doneCount}/{m.totalShards} (A:{aCount} · B:{bCount})
                        </td>
                        <td className="px-3 py-2 text-[10px] font-semibold uppercase whitespace-nowrap">
                          <span
                            className={
                              m.status === 'completed'
                                ? 'text-emerald-700'
                                : m.status === 'partial'
                                  ? 'text-amber-700'
                                  : 'text-red-700'
                            }
                          >
                            {m.status}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-[10px] whitespace-nowrap" title={m.reconstructionError}>
                          <span
                            className={
                              m.reconstructionStatus === 'verified'
                                ? 'font-semibold text-emerald-700'
                                : m.reconstructionStatus === 'failed'
                                  ? 'font-semibold text-red-700'
                                  : 'text-slate-500'
                            }
                          >
                            {m.reconstructionStatus || 'untested'}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-[11px] whitespace-nowrap space-x-2">
                          {m.status === 'completed' ? (
                            <button
                              type="button"
                              disabled={Boolean(shardProgress)}
                              onClick={() => void onReconstructDataset(m)}
                              className="text-blue-700 font-semibold hover:underline disabled:opacity-50"
                            >
                              Reconstruct
                            </button>
                          ) : (
                            <label className="text-amber-700 font-semibold hover:underline cursor-pointer">
                              Retry
                              <input
                                type="file"
                                className="sr-only"
                                onChange={async (e) => {
                                  const f = e.target.files?.[0];
                                  await onRetryDatasetManifest(m, f);
                                  e.target.value = '';
                                }}
                              />
                            </label>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Model Upgrade Backup History (read-only audit; backups triggered ONLY inside model upgrade workflow) */}
        <div className="border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800">
              Model Upgrade Backup History ({modelBackups.length})
            </h3>
            <span className="text-[11px] text-slate-500">
              Triggered explicitly only when upgrading an existing model (Train &amp; Run)
            </span>
          </div>
          {modelBackups.length === 0 ? (
            <p className="p-4 text-center text-xs text-slate-500">
              No model upgrade backups yet. Select an existing model in Train &amp; Run and enable
              <strong> Backup before upgrade</strong> to create a verified copy across Drive A &amp; B.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-white text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2 font-medium">Model</th>
                    <th className="px-3 py-2 font-medium">Version</th>
                    <th className="px-3 py-2 font-medium">Accounts</th>
                    <th className="px-3 py-2 font-medium text-right">Size</th>
                    <th className="px-3 py-2 font-medium">SHA-256</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {modelBackups.map((b) => (
                    <tr key={b.id} className="hover:bg-slate-50">
                      <td className="px-3 py-2 max-w-[190px] truncate">
                        <span className="font-medium text-slate-900">{b.modelName}</span>
                        <span className="block font-mono text-[10px] text-slate-400 truncate">{b.modelId}</span>
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-700 whitespace-nowrap">
                        v{b.modelVersion} → v{b.targetUpgradeVersion}
                      </td>
                      <td className="px-3 py-2 font-mono text-blue-700 whitespace-nowrap">
                        {b.backupAccountSlot
                          ? `${b.primaryAccountSlot} + ${b.backupAccountSlot}`
                          : b.primaryAccountSlot}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-slate-600 whitespace-nowrap">
                        {formatBytes(b.sizeBytes)}
                      </td>
                      <td className="px-3 py-2 font-mono text-[10px] text-slate-500">
                        {b.sha256 ? `${b.sha256.slice(0, 12)}…` : '—'}
                      </td>
                      <td className="px-3 py-2 text-[10px] font-semibold uppercase whitespace-nowrap" title={b.error}>
                        <span
                          className={
                            b.status === 'completed'
                              ? 'text-emerald-700'
                              : b.status === 'needs-second-account'
                                ? 'text-amber-700'
                                : 'text-red-700'
                          }
                        >
                          {b.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Persistent Cloud File Metadata Index */}
        <div className="border border-slate-200 rounded-xl overflow-hidden">
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <h3 className="text-xs font-bold text-slate-800">
              Persistent Storage Metadata Index ({filteredIndex.length})
            </h3>
            <select
              aria-label="Filter indexed files by category"
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value as 'all' | StorageAssetCategory)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-medium"
            >
              {CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>
                  Category: {cat}
                </option>
              ))}
            </select>
          </div>
          {filteredIndex.length === 0 ? (
            <p className="p-5 text-center text-xs text-slate-500">
              No uploaded binary or cloud assets indexed yet. Connect Account A or B and upload a
              model checkpoint or dataset to populate this SHA-256 index.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-white text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2 font-medium">File</th>
                    <th className="px-3 py-2 font-medium">Acct</th>
                    <th className="px-3 py-2 font-medium">Type</th>
                    <th className="px-3 py-2 font-medium text-right">Size</th>
                    <th className="px-3 py-2 font-medium">SHA-256</th>
                    <th className="px-3 py-2 font-medium">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {filteredIndex.map((entry) => (
                    <tr key={entry.id} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-medium text-slate-900 max-w-[200px] truncate">
                        {entry.fileName}
                      </td>
                      <td className="px-3 py-2 font-mono font-bold text-blue-700">
                        {entry.accountSlot}
                      </td>
                      <td className="px-3 py-2 uppercase text-[10px] text-slate-600">
                        {entry.category}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-slate-600 whitespace-nowrap">
                        {formatBytes(entry.sizeBytes)}
                      </td>
                      <td className="px-3 py-2 font-mono text-[10px] text-slate-500">
                        {entry.sha256 ? `${entry.sha256.slice(0, 12)}…` : '—'}
                      </td>
                      <td className="px-3 py-2 text-[10px] font-semibold uppercase text-emerald-700">
                        {entry.uploadStatus}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      {/* 2. LOCAL DISK FOLDER MOUNT */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <FolderOpen className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-lg font-bold text-slate-900">
                Local / External Drive Folder Mount
              </h2>
              <p className="text-xs text-slate-600 mt-0.5 max-w-2xl">
                Mount any desktop folder, external SSD, or Google Drive Desktop folder to write
                backups directly to disk (supported on desktop Chromium browsers).
              </p>
            </div>
          </div>

          <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 shrink-0">
            {!localFolderName ? (
              <button
                type="button"
                onClick={onConnectLocalFolder}
                disabled={!folderSupported || localFolderBusy}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
              >
                <FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />
                Connect Local Folder
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={onSyncAllToLocalFolder}
                  disabled={localFolderBusy}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
                >
                  <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                  Save Backup to Folder
                </button>
                <button
                  type="button"
                  onClick={onDisconnectLocalFolder}
                  className="rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                >
                  Unmount
                </button>
              </>
            )}
          </div>
        </div>

        {!folderSupported && (
          <p className="text-xs text-slate-500">
            On mobile Android or Safari, use Google Drive Account A / B above or direct downloads.
          </p>
        )}

        {localFolderName && (
          <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 space-y-2">
            <p className="text-xs font-semibold text-slate-900">
              Mounted folder: <span className="font-mono text-blue-700">{localFolderName}</span> (
              {localFolderFiles.length} file{localFolderFiles.length === 1 ? '' : 's'})
            </p>
          </div>
        )}

        {browserEst && (
          <p className="text-xs text-slate-500 tabular-nums pt-1 border-t border-slate-100">
            Live Browser Database (IndexedDB):{' '}
            <strong className="text-slate-700">{formatGbFromBytes(browserEst.usageBytes)}</strong>{' '}
            used of{' '}
            <strong className="text-slate-700">{formatGbFromBytes(browserEst.quotaBytes)}</strong>{' '}
            available on this device.
          </p>
        )}
      </section>

      {/* 3. OPTIONAL PLANNING NOTES (Clearly labeled NOT live API quota) */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900 flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-amber-500" />
              Capacity Planner Notes ({plannerTotalGb.toLocaleString()} GB target — unverified planning estimate)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5">
              These entries are manual planning notes for shard allocation—they do <strong>not</strong> represent live Google Drive API storage.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  'modelfoundry-storage-manifest.json',
                  exportStorageManifest(accounts, shards, models),
                  'application/json'
                )
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" /> Export Manifest
            </button>
            <button
              type="button"
              onClick={() => setModalOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-blue-600 text-blue-700 px-3 py-1.5 text-xs font-semibold hover:bg-blue-50"
            >
              <Plus className="h-3.5 w-3.5" /> Add Plan Note
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {accounts.map((acc) => {
            const accShards = shards.filter((s) => s.accountId === acc.id);
            const accModels = models.filter((m) => m.assignedAccountId === acc.id);
            return (
              <article
                key={acc.id}
                className="border border-slate-200 rounded-lg p-3.5 flex items-center justify-between gap-3 bg-slate-50/40 text-xs"
              >
                <div className="flex items-center gap-2.5 min-w-0">
                  <HardDrive className="h-4 w-4 text-slate-500 shrink-0" />
                  <div className="min-w-0">
                    <p className="font-bold text-slate-900 truncate">{acc.name}</p>
                    <p className="text-[11px] text-slate-500 truncate">
                      {accShards.length} shards · {accModels.length} models · {acc.role}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="font-mono font-semibold text-slate-700">{acc.capacityGb} GB plan</span>
                  <button
                    type="button"
                    onClick={() => onToggleAccount(acc.id)}
                    className="text-blue-700 font-semibold hover:underline"
                  >
                    {acc.connected ? 'Pause' : 'On'}
                  </button>
                  {accounts.length > 1 && (
                    <button
                      type="button"
                      onClick={() => onRemoveAccount(acc.id)}
                      aria-label={`Remove ${acc.name}`}
                      className="text-slate-400 hover:text-red-600"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>

        <div className="space-y-1.5 pt-2 border-t border-slate-100 text-xs">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <label htmlFor="alloc-strategy" className="font-medium text-slate-600">
              Storage allocation strategy
            </label>
            <select
              id="alloc-strategy"
              value={strategy}
              onChange={(e) => onChangeStrategy(e.target.value as AllocationStrategy)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium"
            >
              <option value="auto-shard">Auto-Shard Distributed</option>
              <option value="fill-primary">Fill Primary First</option>
            </select>
          </div>
          <p className="text-[11px] text-slate-500">
            Normal uploads, datasets, saves, and Sync All never create duplicate mirror copies.
            Mirror backup is only available explicitly when upgrading an existing model.
          </p>
        </div>
      </section>

      {/* Delete Drive File Modal */}
      {confirmDelete &&
        createPortal(
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4" role="dialog" aria-modal="true">
            <div className="w-full max-w-sm rounded-2xl bg-white border border-slate-200 shadow-xl p-5 space-y-4">
              <h3 className="text-base font-bold text-slate-900">
                Delete from Google Account {confirmDelete.slot}?
              </h3>
              <p className="text-xs text-slate-600">
                Permanently removes <strong className="break-all">{confirmDelete.file.name}</strong> from your Google Drive folder.
              </p>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  disabled={deletingDrive}
                  onClick={() => setConfirmDelete(null)}
                  className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-700"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={deletingDrive}
                  onClick={handleConfirmDelete}
                  className="rounded-lg bg-red-600 px-3.5 py-2 text-xs font-semibold text-white"
                >
                  {deletingDrive ? 'Deleting...' : 'Confirm Delete'}
                </button>
              </div>
            </div>
          </div>,
          document.body
        )}

      {/* Add Planning Note Modal */}
      {modalOpen &&
        createPortal(
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4" role="dialog" aria-modal="true">
            <div className="w-full max-w-md rounded-2xl bg-white border border-slate-200 shadow-xl p-6 space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-lg font-bold text-slate-900">Add Storage Plan Note</h3>
                <button type="button" onClick={() => setModalOpen(false)} aria-label="Close" className="p-1 text-slate-400 hover:text-slate-900">
                  <X className="h-5 w-5" />
                </button>
              </div>
              <form onSubmit={handleAdd} className="space-y-3">
                <input
                  type="text"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Plan label (e.g. External SSD 1 TB)"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
                <div className="grid grid-cols-2 gap-3">
                  <input
                    type="text"
                    value={provider}
                    onChange={(e) => setProvider(e.target.value)}
                    placeholder="Provider"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                  <input
                    type="number"
                    min={1}
                    max={10000}
                    required
                    value={capacityGb}
                    onChange={(e) => setCapacityGb(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm font-mono"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <select
                    value={role}
                    onChange={(e) => setRole(e.target.value as StorageAccount['role'])}
                    className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
                  >
                    <option value="Primary Active">Primary Active</option>
                    <option value="Secondary Active">Secondary Active</option>
                    <option value="Mirror Backup">Mirror Backup</option>
                    <option value="Archive">Archive</option>
                  </select>
                  <input
                    type="text"
                    value={region}
                    onChange={(e) => setRegion(e.target.value)}
                    placeholder="Region"
                    className="rounded-lg border border-slate-300 px-3 py-2 text-sm"
                  />
                </div>
                <input
                  type="text"
                  value={endpointLabel}
                  onChange={(e) => setEndpointLabel(e.target.value)}
                  placeholder="Optional note"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
                <div className="flex justify-end gap-2 pt-2">
                  <button type="button" onClick={() => setModalOpen(false)} className="rounded-lg border border-slate-200 px-4 py-2 text-xs font-medium">Cancel</button>
                  <button type="submit" className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white">Add Note</button>
                </div>
              </form>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
