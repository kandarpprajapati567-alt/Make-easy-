import type { DriveAccountSlot } from './firebaseAuth';
import type { DriveFileItem, DriveQuotaInfo } from './googleDrive';

export const DEFAULT_SHARD_SIZE_BYTES = 64 * 1024 * 1024; // 64 MB per logical shard (distinct from Drive's 5 MB resumable chunk)
export const SHARD_SIZE_OPTIONS = [
  { label: '16 MB shards', bytes: 16 * 1024 * 1024 },
  { label: '64 MB shards', bytes: 64 * 1024 * 1024 },
  { label: '128 MB shards', bytes: 128 * 1024 * 1024 },
] as const;

export interface ConnectedQuotaAccount {
  slot: DriveAccountSlot;
  email: string;
  quota: DriveQuotaInfo | null;
}

export interface DatasetShardEntry {
  shardId: string;
  sequence: number; // 0-indexed contiguous sequence number
  filename: string;
  byteOffset: number;
  sizeBytes: number;
  accountSlot: DriveAccountSlot;
  driveFileId?: string;
  sha256?: string;
  status: 'pending' | 'uploading' | 'completed' | 'failed';
  error?: string;
  uploadedAt?: string;
}

export interface DatasetShardManifest {
  datasetId: string;
  originalName: string;
  mimeType: string;
  originalSizeBytes: number;
  shardSizeBytes: number;
  totalShards: number;
  shards: DatasetShardEntry[];
  manifestDriveFileId?: string;
  manifestAccountSlot?: DriveAccountSlot;
  status: 'in-progress' | 'completed' | 'partial' | 'failed';
  reconstructionStatus?: 'untested' | 'verified' | 'failed';
  reconstructionError?: string;
  lastReconstructedAt?: string;
  warning?: string;
  createdAt: string;
  updatedAt: string;
}

export interface PlannedShardSlot {
  sequence: number;
  byteOffset: number;
  sizeBytes: number;
  accountSlot: DriveAccountSlot;
}

export type ShardAllocationPlan =
  | {
      ok: true;
      allocations: PlannedShardSlot[];
      totalAvailableBytes: number | null;
      singleAccountWarning?: string;
    }
  | {
      ok: false;
      reason: string;
      missingBytes: number;
      totalAvailableBytes: number;
    };

export type ShardUploadFn = (
  slot: DriveAccountSlot,
  filename: string,
  shardBlob: Blob,
  mimeType: string
) => Promise<{ file: DriveFileItem; sha256: string }>;

export type ShardDownloadFn = (
  slot: DriveAccountSlot,
  driveFileId: string
) => Promise<{ blob: Blob; sha256: string }>;

function sanitizeBaseName(name: string): string {
  return (
    name
      .replace(/[\\/:*?"<>|]/g, '-')
      .replace(/\s+/g, '_')
      .slice(0, 80) || 'dataset'
  );
}

/**
 * Generates deterministic shard filename for a given dataset ID and sequence number.
 */
export function buildShardFilename(
  originalName: string,
  datasetId: string,
  sequence: number,
  totalShards: number
): string {
  const padLen = Math.max(4, String(totalShards).length);
  const seqStr = String(sequence).padStart(padLen, '0');
  return `${sanitizeBaseName(originalName)}.${datasetId}.part-${seqStr}-of-${String(totalShards).padStart(padLen, '0')}.shard`;
}

/**
 * Plans distributed shard placement using LIVE Google Drive API available bytes.
 * Never hardcodes 400 GB / 800 GB assumptions.
 */
export function planShardAllocation(params: {
  fileSizeBytes: number;
  shardSizeBytes: number;
  connectedAccounts: ConnectedQuotaAccount[];
  existingShards?: DatasetShardEntry[];
}): ShardAllocationPlan {
  const { fileSizeBytes, shardSizeBytes, connectedAccounts, existingShards = [] } = params;

  if (connectedAccounts.length === 0) {
    return {
      ok: false,
      reason: 'Connect at least one Google Drive account (Account A or B) before uploading sharded datasets.',
      missingBytes: fileSizeBytes,
      totalAvailableBytes: 0,
    };
  }

  const effectiveShardSize = Math.max(1, Math.floor(shardSizeBytes));
  const totalShards = Math.max(1, Math.ceil(fileSizeBytes / effectiveShardSize));

  // Track remaining real free capacity per connected account (null = API didn't expose numeric cap)
  const remaining = new Map<DriveAccountSlot, number | null>();
  let anyUnknownCap = false;
  let knownTotalFree = 0;

  for (const acc of connectedAccounts) {
    if (!acc.quota || acc.quota.availableBytes === null) {
      remaining.set(acc.slot, null);
      anyUnknownCap = true;
    } else {
      const avail = Math.max(0, acc.quota.availableBytes);
      remaining.set(acc.slot, avail);
      knownTotalFree += avail;
    }
  }

  // Only count pending/failed/new shards against remaining live free space
  const existingBySeq = new Map<number, DatasetShardEntry>();
  for (const s of existingShards) existingBySeq.set(s.sequence, s);

  const allocations: PlannedShardSlot[] = [];
  let bytesNeedingSpace = 0;

  for (let seq = 0; seq < totalShards; seq++) {
    const byteOffset = seq * effectiveShardSize;
    const sizeBytes = Math.max(0, Math.min(effectiveShardSize, fileSizeBytes - byteOffset));
    const existing = existingBySeq.get(seq);

    if (existing && existing.status === 'completed' && existing.driveFileId && existing.sha256) {
      allocations.push({
        sequence: seq,
        byteOffset,
        sizeBytes,
        accountSlot: existing.accountSlot,
      });
      continue;
    }

    bytesNeedingSpace += sizeBytes;

    // Pick account with most remaining REAL available bytes so both accounts fill evenly
    const eligible = connectedAccounts.filter((acc) => {
      const rem = remaining.get(acc.slot);
      return rem === null || rem === undefined || rem >= sizeBytes;
    });

    if (eligible.length === 0) {
      const missingBytes = Math.max(1, bytesNeedingSpace - knownTotalFree);
      return {
        ok: false,
        reason: `Insufficient combined Google Drive storage. Need ${Math.ceil(bytesNeedingSpace / (1024 * 1024))} MB more space, but only ${Math.floor(knownTotalFree / (1024 * 1024))} MB is free across connected accounts.`,
        missingBytes,
        totalAvailableBytes: knownTotalFree,
      };
    }

    // Prefer account with largest remaining free capacity; if unknown cap, alternate evenly
    const chosen = [...eligible].sort((a, b) => {
      const remA = remaining.get(a.slot);
      const remB = remaining.get(b.slot);
      if ((remA === null || remA === undefined) && (remB === null || remB === undefined)) {
        const countA = allocations.filter((x) => x.accountSlot === a.slot).length;
        const countB = allocations.filter((x) => x.accountSlot === b.slot).length;
        return countA - countB;
      }
      if (remA === null || remA === undefined) return 1;
      if (remB === null || remB === undefined) return -1;
      return remB - remA;
    })[0];

    const curRem = remaining.get(chosen.slot);
    if (curRem !== null && curRem !== undefined) {
      remaining.set(chosen.slot, Math.max(0, curRem - sizeBytes));
    }

    allocations.push({
      sequence: seq,
      byteOffset,
      sizeBytes,
      accountSlot: chosen.slot,
    });
  }

  const singleAccountWarning =
    connectedAccounts.length === 1
      ? `Only Google Account ${connectedAccounts[0].slot} is connected. All shards will use Account ${connectedAccounts[0].slot}'s available capacity — connect Account ${connectedAccounts[0].slot === 'A' ? 'B' : 'A'} to distribute across both drives.`
      : undefined;

  return {
    ok: true,
    allocations,
    totalAvailableBytes: anyUnknownCap ? null : knownTotalFree,
    singleAccountWarning,
  };
}

/**
 * Splits a File/Blob into bounded shard slices using Blob.slice (NEVER loads the entire
 * multi-GB dataset into memory), uploads each pending/failed shard to its allocated Drive
 * account, skips completed shards on retry, and produces a complete verifiable manifest.
 */
export async function uploadDatasetSharded(params: {
  file: Blob;
  originalName: string;
  mimeType?: string;
  datasetId?: string;
  shardSizeBytes?: number;
  connectedAccounts: ConnectedQuotaAccount[];
  existingManifest?: DatasetShardManifest;
  uploadShardFn: ShardUploadFn;
  onManifestUpdate?: (manifest: DatasetShardManifest) => void;
  onProgress?: (info: {
    completedShards: number;
    totalShards: number;
    activeSequence: number;
    activeSlot: DriveAccountSlot;
    statusMessage: string;
  }) => void;
}): Promise<{
  manifest: DatasetShardManifest;
  uploadedCount: number;
  skippedCount: number;
  failedCount: number;
  blockedReason?: string;
}> {
  const {
    file,
    originalName,
    mimeType = 'application/octet-stream',
    shardSizeBytes = params.existingManifest?.shardSizeBytes ?? DEFAULT_SHARD_SIZE_BYTES,
    connectedAccounts,
    existingManifest,
    uploadShardFn,
    onManifestUpdate,
    onProgress,
  } = params;

  const datasetId =
    params.datasetId ??
    existingManifest?.datasetId ??
    `ds_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

  const totalSize = file.size;
  const effectiveShardSize = Math.max(1, Math.floor(shardSizeBytes));

  const plan = planShardAllocation({
    fileSizeBytes: totalSize,
    shardSizeBytes: effectiveShardSize,
    connectedAccounts,
    existingShards: existingManifest?.shards,
  });

  if (!plan.ok) {
    const failedManifest: DatasetShardManifest = existingManifest
      ? {
          ...existingManifest,
          status: existingManifest.shards.some((s) => s.status === 'completed') ? 'partial' : 'failed',
          warning: plan.reason,
          updatedAt: new Date().toISOString(),
        }
      : {
          datasetId,
          originalName,
          mimeType,
          originalSizeBytes: totalSize,
          shardSizeBytes: effectiveShardSize,
          totalShards: Math.max(1, Math.ceil(totalSize / effectiveShardSize)),
          shards: [],
          status: 'failed',
          reconstructionStatus: 'untested',
          warning: plan.reason,
          createdAt: new Date().toISOString(),
          updatedAt: new Date().toISOString(),
        };
    onManifestUpdate?.(failedManifest);
    return {
      manifest: failedManifest,
      uploadedCount: 0,
      skippedCount: 0,
      failedCount: failedManifest.totalShards,
      blockedReason: plan.reason,
    };
  }

  const totalShards = plan.allocations.length;
  const existingBySeq = new Map<number, DatasetShardEntry>();
  for (const s of existingManifest?.shards ?? []) {
    existingBySeq.set(s.sequence, s);
  }

  const shards: DatasetShardEntry[] = plan.allocations.map((alloc) => {
    const prev = existingBySeq.get(alloc.sequence);
    if (prev && prev.status === 'completed' && prev.driveFileId && prev.sha256) {
      return { ...prev };
    }
    return {
      shardId: `${datasetId}_s${alloc.sequence}`,
      sequence: alloc.sequence,
      filename: buildShardFilename(originalName, datasetId, alloc.sequence, totalShards),
      byteOffset: alloc.byteOffset,
      sizeBytes: alloc.sizeBytes,
      accountSlot: alloc.accountSlot,
      status: 'pending',
    };
  });

  const now = new Date().toISOString();
  let manifest: DatasetShardManifest = {
    datasetId,
    originalName,
    mimeType,
    originalSizeBytes: totalSize,
    shardSizeBytes: effectiveShardSize,
    totalShards,
    shards,
    status: 'in-progress',
    reconstructionStatus: existingManifest?.reconstructionStatus ?? 'untested',
    warning: plan.singleAccountWarning,
    createdAt: existingManifest?.createdAt ?? now,
    updatedAt: now,
  };
  onManifestUpdate?.({ ...manifest, shards: manifest.shards.map((s) => ({ ...s })) });

  let uploadedCount = 0;
  let skippedCount = 0;
  let failedCount = 0;

  for (let i = 0; i < shards.length; i++) {
    const shard = shards[i];
    if (shard.status === 'completed' && shard.driveFileId && shard.sha256) {
      skippedCount++;
      continue;
    }

    shard.status = 'uploading';
    shard.error = undefined;
    manifest = { ...manifest, shards: shards.map((s) => ({ ...s })), updatedAt: new Date().toISOString() };
    onProgress?.({
      completedShards: uploadedCount + skippedCount,
      totalShards,
      activeSequence: shard.sequence,
      activeSlot: shard.accountSlot,
      statusMessage: `Uploading shard ${shard.sequence + 1}/${totalShards} to Account ${shard.accountSlot}...`,
    });
    onManifestUpdate?.(manifest);

    try {
      // Slice ONLY this bounded shard — source File/Blob is never read wholesale into memory
      const slice = file.slice(shard.byteOffset, shard.byteOffset + shard.sizeBytes, mimeType);
      const uploaded = await uploadShardFn(shard.accountSlot, shard.filename, slice, 'application/octet-stream');
      if (!uploaded.file.id || !uploaded.sha256) {
        throw new Error('Drive did not return a valid file ID and SHA-256 for this shard.');
      }
      shard.driveFileId = uploaded.file.id;
      shard.sha256 = uploaded.sha256;
      shard.sizeBytes = uploaded.file.sizeBytes || shard.sizeBytes;
      shard.status = 'completed';
      shard.uploadedAt = new Date().toISOString();
      shard.error = undefined;
      uploadedCount++;
    } catch (err) {
      shard.status = 'failed';
      shard.error = err instanceof Error ? err.message : 'Shard upload failed.';
      failedCount++;
    }

    manifest = {
      ...manifest,
      shards: shards.map((s) => ({ ...s })),
      updatedAt: new Date().toISOString(),
    };
    onManifestUpdate?.(manifest);
  }

  const completedTotal = shards.filter((s) => s.status === 'completed').length;
  manifest.status =
    completedTotal === totalShards
      ? 'completed'
      : completedTotal > 0
        ? 'partial'
        : 'failed';
  manifest.updatedAt = new Date().toISOString();

  // Save manifest JSON to the first connected Drive account when all shards completed
  if (manifest.status === 'completed') {
    const manifestSlot = connectedAccounts[0].slot;
    try {
      const manifestBytes = new Blob([JSON.stringify(manifest, null, 2)], {
        type: 'application/json',
      });
      const manifestName = `modelfoundry-manifest-${datasetId}.json`;
      const saved = await uploadShardFn(manifestSlot, manifestName, manifestBytes, 'application/json');
      manifest.manifestDriveFileId = saved.file.id;
      manifest.manifestAccountSlot = manifestSlot;
    } catch (err) {
      manifest.warning = [
        manifest.warning,
        `Shards uploaded, but manifest copy to Drive failed: ${err instanceof Error ? err.message : 'Unknown error'}`,
      ]
        .filter(Boolean)
        .join(' ');
    }
  }

  onManifestUpdate?.({ ...manifest, shards: manifest.shards.map((s) => ({ ...s })) });
  return { manifest, uploadedCount, skippedCount, failedCount };
}

/**
 * Reconstructs the original dataset in strict sequence order and verifies every shard's
 * SHA-256 digest, byte size, and total length against the manifest before returning success.
 */
export async function reconstructDatasetFromManifest(params: {
  manifest: DatasetShardManifest;
  downloadShardFn: ShardDownloadFn;
  onProgress?: (completed: number, total: number, message: string) => void;
}): Promise<
  | { ok: true; blob: Blob; verifiedShards: number; totalBytes: number }
  | { ok: false; error: string; failedSequence?: number }
> {
  const { manifest, downloadShardFn, onProgress } = params;
  if (!manifest.shards || manifest.shards.length === 0) {
    return { ok: false, error: 'Manifest contains no shard records.' };
  }

  const ordered = [...manifest.shards].sort((a, b) => a.sequence - b.sequence);
  if (ordered.length !== manifest.totalShards) {
    return {
      ok: false,
      error: `Shard count mismatch: manifest expects ${manifest.totalShards}, found ${ordered.length}.`,
    };
  }

  for (let expected = 0; expected < ordered.length; expected++) {
    if (ordered[expected].sequence !== expected) {
      return {
        ok: false,
        error: `Missing or out-of-order shard at sequence ${expected}.`,
        failedSequence: expected,
      };
    }
    if (ordered[expected].status !== 'completed' || !ordered[expected].driveFileId || !ordered[expected].sha256) {
      return {
        ok: false,
        error: `Shard #${expected + 1} (${ordered[expected].filename}) is not yet uploaded with a verified checksum.`,
        failedSequence: expected,
      };
    }
  }

  const parts: Blob[] = [];
  let totalBytes = 0;

  for (let i = 0; i < ordered.length; i++) {
    const shard = ordered[i];
    onProgress?.(i, ordered.length, `Downloading & verifying shard ${i + 1}/${ordered.length} from Account ${shard.accountSlot}...`);
    try {
      const downloaded = await downloadShardFn(shard.accountSlot, shard.driveFileId!);
      const expectedSha = (shard.sha256 || '').trim().toLowerCase();
      const actualSha = (downloaded.sha256 || '').trim().toLowerCase();

      if (!expectedSha || actualSha !== expectedSha) {
        return {
          ok: false,
          error: `Checksum verification failed for shard #${i + 1} (${shard.filename}). Expected ${expectedSha.slice(0, 12)}, got ${actualSha.slice(0, 12)}.`,
          failedSequence: shard.sequence,
        };
      }
      if (downloaded.blob.size !== shard.sizeBytes) {
        return {
          ok: false,
          error: `Size mismatch on shard #${i + 1} (${downloaded.blob.size} bytes vs expected ${shard.sizeBytes} bytes).`,
          failedSequence: shard.sequence,
        };
      }
      parts.push(downloaded.blob);
      totalBytes += downloaded.blob.size;
    } catch (err) {
      return {
        ok: false,
        error: `Failed downloading shard #${i + 1} from Account ${shard.accountSlot}: ${err instanceof Error ? err.message : 'Download error'}`,
        failedSequence: shard.sequence,
      };
    }
  }

  if (totalBytes !== manifest.originalSizeBytes) {
    return {
      ok: false,
      error: `Reconstructed size mismatch (${totalBytes} bytes vs original ${manifest.originalSizeBytes} bytes).`,
    };
  }

  onProgress?.(ordered.length, ordered.length, 'Dataset reconstructed and verified!');
  return {
    ok: true,
    blob: new Blob(parts, { type: manifest.mimeType || 'application/octet-stream' }),
    verifiedShards: ordered.length,
    totalBytes,
  };
}

/**
 * Counts completed shards stored on Account A and Account B across all manifests.
 */
export function countShardsByAccount(manifests: DatasetShardManifest[]): {
  A: number;
  B: number;
  total: number;
} {
  let A = 0;
  let B = 0;
  for (const m of manifests) {
    for (const s of m.shards) {
      if (s.status !== 'completed') continue;
      if (s.accountSlot === 'A') A++;
      else if (s.accountSlot === 'B') B++;
    }
  }
  return { A, B, total: A + B };
}

/**
 * Upserts a manifest into the persisted manifest array by datasetId.
 */
export function upsertDatasetManifest(
  existing: DatasetShardManifest[],
  manifest: DatasetShardManifest
): DatasetShardManifest[] {
  const idx = existing.findIndex((m) => m.datasetId === manifest.datasetId);
  if (idx >= 0) {
    const copy = [...existing];
    copy[idx] = manifest;
    return copy;
  }
  return [manifest, ...existing].slice(0, 100);
}
