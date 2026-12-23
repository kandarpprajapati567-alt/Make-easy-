import type { SavedModel } from '../types';
import type { DriveAccountSlot } from './firebaseAuth';
import type { CloudFileIndexEntry, DriveFileItem } from './googleDrive';

export type ModelBackupStatus = 'completed' | 'failed' | 'needs-second-account';

export interface ModelBackupRecord {
  id: string;
  modelId: string;
  modelName: string;
  modelVersion: number;
  targetUpgradeVersion: number;
  filename: string;
  primaryAccountSlot: DriveAccountSlot;
  primaryEmail: string;
  primaryDriveFileId?: string;
  backupAccountSlot?: DriveAccountSlot;
  backupEmail?: string;
  backupDriveFileId?: string;
  sizeBytes: number;
  sha256: string;
  status: ModelBackupStatus;
  error?: string;
  createdAt: string;
  verifiedAt?: string;
}

export interface BackupUploadResponse {
  file: DriveFileItem;
  sha256: string;
}

export type BackupSlotUploadFn = (
  slot: DriveAccountSlot,
  filename: string,
  data: Blob | Uint8Array,
  mimeType: string
) => Promise<BackupUploadResponse>;

/**
 * Returns a connected Google Drive slot different from the primary slot, or null if none exists.
 */
export function getBackupTargetSlot(
  primarySlot: DriveAccountSlot,
  connectedSlots: DriveAccountSlot[]
): DriveAccountSlot | null {
  return connectedSlots.find((s) => s !== primarySlot) ?? null;
}

/**
 * Verifies that an uploaded backup copy actually exists on Drive and matches
 * the primary copy's SHA-256 digest and byte size before marking it completed.
 */
export function verifyBackupCopy(params: {
  primaryFileId: string;
  primarySha256: string;
  primarySizeBytes: number;
  backupFile: DriveFileItem;
  backupSha256: string;
}): { ok: true } | { ok: false; reason: string } {
  const { primaryFileId, primarySha256, primarySizeBytes, backupFile, backupSha256 } = params;

  if (!backupFile.id) {
    return { ok: false, reason: 'Backup upload did not return a Drive file ID.' };
  }
  if (backupFile.id === primaryFileId) {
    return {
      ok: false,
      reason: 'Backup copy resolved to the same Drive file ID as the primary copy.',
    };
  }
  const expectedHash = primarySha256.trim().toLowerCase();
  const actualHash = (backupSha256 || backupFile.sha256 || '').trim().toLowerCase();
  if (!expectedHash || !actualHash) {
    return {
      ok: false,
      reason: 'Missing SHA-256 checksum required to verify the backup copy.',
    };
  }
  if (expectedHash !== actualHash) {
    return {
      ok: false,
      reason: 'Backup SHA-256 checksum did not match the primary model backup.',
    };
  }
  if (
    typeof primarySizeBytes === 'number' &&
    typeof backupFile.sizeBytes === 'number' &&
    primarySizeBytes !== backupFile.sizeBytes
  ) {
    return {
      ok: false,
      reason: `Backup size mismatch (${backupFile.sizeBytes} bytes vs primary ${primarySizeBytes} bytes).`,
    };
  }
  return { ok: true };
}

/**
 * Serializes a complete recoverable SavedModel artifact (weights, tokenizer, config,
 * metrics, roundHistory, and version metadata) so the previous version can always be restored.
 */
export function serializeModelBackupArtifact(model: SavedModel): {
  filename: string;
  json: string;
  bytes: Uint8Array;
} {
  const slug =
    model.name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '')
      .slice(0, 60) || 'model';
  const ver = model.version ?? 1;
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const filename = `${slug}-v${ver}-upgrade-backup-${stamp}.json`;
  const payload = {
    schema: 'modelfoundry-model-backup-v1',
    backedUpAt: new Date().toISOString(),
    modelId: model.id,
    modelVersion: ver,
    model,
  };
  const json = JSON.stringify(payload, null, 2);
  const bytes = new TextEncoder().encode(json);
  return { filename, json, bytes };
}

/**
 * Upserts cloud file index entries by (accountSlot, driveFileId) without duplicating rows.
 */
export function mergeCloudIndexEntries(
  existing: CloudFileIndexEntry[],
  updates: CloudFileIndexEntry[],
  maxEntries = 250
): CloudFileIndexEntry[] {
  const next = [...existing];
  for (const item of updates) {
    const idx = next.findIndex(
      (e) => e.accountSlot === item.accountSlot && e.driveFileId === item.driveFileId
    );
    if (idx >= 0) {
      next[idx] = { ...next[idx], ...item, id: next[idx].id, createdAt: next[idx].createdAt };
    } else {
      next.unshift(item);
    }
  }
  return next.slice(0, maxEntries);
}

/**
 * Creates an explicit, versioned, dual-account verified backup of an EXISTING model
 * immediately before upgrading it. Never called for new models, normal saves, datasets,
 * action models, or Sync All. Always writes a fresh timestamped filename so previous
 * backups are never overwritten.
 */
export async function backupModelBeforeUpgrade(params: {
  model: SavedModel;
  primarySlot?: DriveAccountSlot;
  connectedSlots: DriveAccountSlot[];
  accountEmails: Partial<Record<DriveAccountSlot, string>>;
  uploadFn: BackupSlotUploadFn;
}): Promise<{
  record: ModelBackupRecord;
  indexEntries: CloudFileIndexEntry[];
}> {
  const { model, connectedSlots, accountEmails, uploadFn } = params;
  const modelVersion = model.version ?? 1;
  const targetUpgradeVersion = modelVersion + 1;
  const now = new Date().toISOString();
  const backupId = `mbkp_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

  const primarySlot = params.primarySlot && connectedSlots.includes(params.primarySlot)
    ? params.primarySlot
    : connectedSlots[0];

  if (!primarySlot) {
    return {
      record: {
        id: backupId,
        modelId: model.id,
        modelName: model.name,
        modelVersion,
        targetUpgradeVersion,
        filename: '',
        primaryAccountSlot: 'A',
        primaryEmail: '',
        sizeBytes: 0,
        sha256: '',
        status: 'needs-second-account',
        error: 'No Google Drive accounts connected. Connect Account A and Account B in Cloud Storage to back up before upgrading.',
        createdAt: now,
      },
      indexEntries: [],
    };
  }

  const { filename, bytes } = serializeModelBackupArtifact(model);
  const backupSlot = getBackupTargetSlot(primarySlot, connectedSlots);
  const indexEntries: CloudFileIndexEntry[] = [];

  // Step 1: Upload complete recoverable artifact to primary Drive account
  let primaryUpload: BackupUploadResponse;
  try {
    primaryUpload = await uploadFn(primarySlot, filename, bytes, 'application/json');
  } catch (err) {
    return {
      record: {
        id: backupId,
        modelId: model.id,
        modelName: model.name,
        modelVersion,
        targetUpgradeVersion,
        filename,
        primaryAccountSlot: primarySlot,
        primaryEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
        sizeBytes: bytes.byteLength,
        sha256: '',
        status: 'failed',
        error: `Primary backup upload to Account ${primarySlot} failed: ${err instanceof Error ? err.message : 'Upload error'}`,
        createdAt: now,
      },
      indexEntries: [],
    };
  }

  const primarySha = primaryUpload.sha256 || primaryUpload.file.sha256 || '';
  const primarySize = primaryUpload.file.sizeBytes || bytes.byteLength;

  if (!backupSlot) {
    const msg = `Primary backup saved to Account ${primarySlot}, but creating a verified duplicate requires connecting Account ${primarySlot === 'A' ? 'B' : 'A'}.`;
    indexEntries.push({
      id: `idx_${Date.now()}_p`,
      driveFileId: primaryUpload.file.id,
      accountSlot: primarySlot,
      accountEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
      fileName: filename,
      category: 'backup',
      mimeType: 'application/json',
      sizeBytes: primarySize,
      sha256: primarySha,
      associationId: `${model.id}@v${modelVersion}`,
      version: modelVersion,
      uploadStatus: 'completed',
      createdAt: now,
      lastVerifiedAt: now,
      webViewLink: primaryUpload.file.webViewLink,
      copyRole: 'primary',
      originalFileId: primaryUpload.file.id,
      primaryAccountSlot: primarySlot,
      backupStatus: 'needs-second-account',
      backupError: msg,
    });
    return {
      record: {
        id: backupId,
        modelId: model.id,
        modelName: model.name,
        modelVersion,
        targetUpgradeVersion,
        filename,
        primaryAccountSlot: primarySlot,
        primaryEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
        primaryDriveFileId: primaryUpload.file.id,
        sizeBytes: primarySize,
        sha256: primarySha,
        status: 'needs-second-account',
        error: msg,
        createdAt: now,
      },
      indexEntries,
    };
  }

  // Step 2: Upload genuine duplicate copy to the other connected Drive account and verify
  try {
    const backupUpload = await uploadFn(backupSlot, filename, bytes, 'application/json');
    const backupSha = backupUpload.sha256 || backupUpload.file.sha256 || '';
    const check = verifyBackupCopy({
      primaryFileId: primaryUpload.file.id,
      primarySha256: primarySha,
      primarySizeBytes: primarySize,
      backupFile: backupUpload.file,
      backupSha256: backupSha,
    });

    if (!check.ok) {
      indexEntries.push({
        id: `idx_${Date.now()}_p`,
        driveFileId: primaryUpload.file.id,
        accountSlot: primarySlot,
        accountEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
        fileName: filename,
        category: 'backup',
        mimeType: 'application/json',
        sizeBytes: primarySize,
        sha256: primarySha,
        associationId: `${model.id}@v${modelVersion}`,
        version: modelVersion,
        uploadStatus: 'completed',
        createdAt: now,
        lastVerifiedAt: now,
        webViewLink: primaryUpload.file.webViewLink,
        copyRole: 'primary',
        originalFileId: primaryUpload.file.id,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupDriveFileId: backupUpload.file.id || undefined,
        backupStatus: 'failed',
        backupError: check.reason,
      });
      return {
        record: {
          id: backupId,
          modelId: model.id,
          modelName: model.name,
          modelVersion,
          targetUpgradeVersion,
          filename,
          primaryAccountSlot: primarySlot,
          primaryEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
          primaryDriveFileId: primaryUpload.file.id,
          backupAccountSlot: backupSlot,
          backupEmail: accountEmails[backupSlot] || `Account ${backupSlot}`,
          backupDriveFileId: backupUpload.file.id || undefined,
          sizeBytes: primarySize,
          sha256: primarySha,
          status: 'failed',
          error: check.reason,
          createdAt: now,
        },
        indexEntries,
      };
    }

    const verifiedAt = new Date().toISOString();
    indexEntries.push(
      {
        id: `idx_${Date.now()}_p`,
        driveFileId: primaryUpload.file.id,
        accountSlot: primarySlot,
        accountEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
        fileName: filename,
        category: 'backup',
        mimeType: 'application/json',
        sizeBytes: primarySize,
        sha256: primarySha,
        associationId: `${model.id}@v${modelVersion}`,
        version: modelVersion,
        uploadStatus: 'completed',
        createdAt: now,
        lastVerifiedAt: verifiedAt,
        webViewLink: primaryUpload.file.webViewLink,
        copyRole: 'primary',
        originalFileId: primaryUpload.file.id,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupDriveFileId: backupUpload.file.id,
        backupStatus: 'completed',
        backupVerifiedAt: verifiedAt,
      },
      {
        id: `idx_${Date.now()}_b`,
        driveFileId: backupUpload.file.id,
        accountSlot: backupSlot,
        accountEmail: accountEmails[backupSlot] || `Account ${backupSlot}`,
        fileName: filename,
        category: 'backup',
        mimeType: 'application/json',
        sizeBytes: backupUpload.file.sizeBytes || primarySize,
        sha256: backupSha,
        associationId: `${model.id}@v${modelVersion}`,
        version: modelVersion,
        uploadStatus: 'completed',
        createdAt: now,
        lastVerifiedAt: verifiedAt,
        webViewLink: backupUpload.file.webViewLink,
        copyRole: 'backup',
        originalFileId: primaryUpload.file.id,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupStatus: 'completed',
        backupVerifiedAt: verifiedAt,
      }
    );

    return {
      record: {
        id: backupId,
        modelId: model.id,
        modelName: model.name,
        modelVersion,
        targetUpgradeVersion,
        filename,
        primaryAccountSlot: primarySlot,
        primaryEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
        primaryDriveFileId: primaryUpload.file.id,
        backupAccountSlot: backupSlot,
        backupEmail: accountEmails[backupSlot] || `Account ${backupSlot}`,
        backupDriveFileId: backupUpload.file.id,
        sizeBytes: primarySize,
        sha256: primarySha,
        status: 'completed',
        createdAt: now,
        verifiedAt,
      },
      indexEntries,
    };
  } catch (err) {
    const reason = err instanceof Error ? err.message : 'Backup upload failed.';
    indexEntries.push({
      id: `idx_${Date.now()}_p`,
      driveFileId: primaryUpload.file.id,
      accountSlot: primarySlot,
      accountEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
      fileName: filename,
      category: 'backup',
      mimeType: 'application/json',
      sizeBytes: primarySize,
      sha256: primarySha,
      associationId: `${model.id}@v${modelVersion}`,
      version: modelVersion,
      uploadStatus: 'completed',
      createdAt: now,
      lastVerifiedAt: now,
      webViewLink: primaryUpload.file.webViewLink,
      copyRole: 'primary',
      originalFileId: primaryUpload.file.id,
      primaryAccountSlot: primarySlot,
      backupAccountSlot: backupSlot,
      backupStatus: 'failed',
      backupError: reason,
    });
    return {
      record: {
        id: backupId,
        modelId: model.id,
        modelName: model.name,
        modelVersion,
        targetUpgradeVersion,
        filename,
        primaryAccountSlot: primarySlot,
        primaryEmail: accountEmails[primarySlot] || `Account ${primarySlot}`,
        primaryDriveFileId: primaryUpload.file.id,
        backupAccountSlot: backupSlot,
        backupEmail: accountEmails[backupSlot] || `Account ${backupSlot}`,
        sizeBytes: primarySize,
        sha256: primarySha,
        status: 'failed',
        error: `Primary backup saved to Account ${primarySlot}, but backup to Account ${backupSlot} failed: ${reason}`,
        createdAt: now,
      },
      indexEntries,
    };
  }
}
