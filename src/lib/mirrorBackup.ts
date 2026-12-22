import type { AllocationStrategy } from '../types';
import type { DriveAccountSlot } from './firebaseAuth';
import {
  classifyAssetCategory,
  findDuplicateBySha256,
  type CloudFileIndexEntry,
  type DriveFileItem,
} from './googleDrive';

export type MirrorBackupStatus = 'completed' | 'pending' | 'failed' | 'needs-second-account';

export interface MirrorUploadResponse {
  file: DriveFileItem;
  sha256: string;
}

export type SlotUploadFn = (
  slot: DriveAccountSlot,
  filename: string,
  data: Blob | Uint8Array,
  mimeType: string
) => Promise<MirrorUploadResponse>;

export type SlotDownloadFn = (
  slot: DriveAccountSlot,
  driveFileId: string
) => Promise<{ blob: Blob; sha256: string }>;

export interface MirrorUploadResult {
  primaryEntry: CloudFileIndexEntry;
  backupEntry: CloudFileIndexEntry | null;
  primaryReused: boolean;
  backupReused: boolean;
  backupStatus: MirrorBackupStatus | 'not-requested';
  message: string;
}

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
    return { ok: false, reason: 'Backup copy resolved to the same Drive file ID as the primary copy.' };
  }
  const expectedHash = primarySha256.trim().toLowerCase();
  const actualHash = (backupSha256 || backupFile.sha256 || '').trim().toLowerCase();
  if (!expectedHash || !actualHash) {
    return { ok: false, reason: 'Missing SHA-256 checksum required to verify the backup copy.' };
  }
  if (expectedHash !== actualHash) {
    return { ok: false, reason: 'Backup SHA-256 checksum did not match the primary file.' };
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

function makeEntryId(): string {
  return `idx_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

function buildEntry(params: {
  slot: DriveAccountSlot;
  email: string;
  file: DriveFileItem;
  sha256: string;
  version?: number;
  copyRole?: 'primary' | 'backup';
  originalFileId?: string;
  primaryAccountSlot?: DriveAccountSlot;
  backupAccountSlot?: DriveAccountSlot;
  backupDriveFileId?: string;
  backupStatus?: MirrorBackupStatus;
  backupError?: string;
  backupVerifiedAt?: string;
  existingId?: string;
  createdAt?: string;
}): CloudFileIndexEntry {
  const now = new Date().toISOString();
  return {
    id: params.existingId ?? makeEntryId(),
    driveFileId: params.file.id,
    accountSlot: params.slot,
    accountEmail: params.email || `Account ${params.slot}`,
    fileName: params.file.name,
    category: classifyAssetCategory(params.file.name),
    mimeType: params.file.mimeType,
    sizeBytes: params.file.sizeBytes,
    sha256: params.sha256,
    version: params.version ?? 1,
    uploadStatus: 'completed',
    createdAt: params.createdAt ?? now,
    lastVerifiedAt: now,
    webViewLink: params.file.webViewLink,
    copyRole: params.copyRole,
    originalFileId: params.originalFileId,
    primaryAccountSlot: params.primaryAccountSlot,
    backupAccountSlot: params.backupAccountSlot,
    backupDriveFileId: params.backupDriveFileId,
    backupStatus: params.backupStatus,
    backupError: params.backupError,
    backupVerifiedAt: params.backupVerifiedAt,
  };
}

/**
 * Upserts primary/backup index entries by (accountSlot, driveFileId) so repeated
 * operations update mirror metadata in place rather than duplicating rows.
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
 * Uploads an artifact according to the selected storage strategy.
 * - For 'auto-shard' and 'fill-primary': uploads to primarySlot only (unchanged behavior).
 * - For 'mirror-backup': uploads to primarySlot AND creates a verified duplicate copy
 *   on another connected Drive account, with SHA-256 duplicate prevention and
 *   partial-failure safety so the primary copy is never lost if backup fails.
 */
export async function uploadWithMirrorBackup(params: {
  strategy: AllocationStrategy;
  primarySlot: DriveAccountSlot;
  connectedSlots: DriveAccountSlot[];
  accountEmails: Partial<Record<DriveAccountSlot, string>>;
  existingIndex: CloudFileIndexEntry[];
  filename: string;
  data: Blob | Uint8Array;
  mimeType: string;
  sha256Hint?: string;
  version?: number;
  uploadFn: SlotUploadFn;
}): Promise<MirrorUploadResult> {
  const {
    strategy,
    primarySlot,
    connectedSlots,
    accountEmails,
    existingIndex,
    filename,
    data,
    mimeType,
    sha256Hint,
    version = 1,
    uploadFn,
  } = params;

  const isMirror = strategy === 'mirror-backup';

  // Step 1: Resolve primary copy (reuse existing identical SHA-256 copy if already uploaded)
  let primaryEntry: CloudFileIndexEntry;
  let primaryReused = false;
  const existingPrimary = sha256Hint
    ? findDuplicateBySha256(existingIndex, sha256Hint, primarySlot)
    : undefined;

  if (existingPrimary) {
    primaryReused = true;
    primaryEntry = {
      ...existingPrimary,
      copyRole: isMirror ? 'primary' : existingPrimary.copyRole,
      originalFileId: isMirror ? existingPrimary.driveFileId : existingPrimary.originalFileId,
      primaryAccountSlot: isMirror ? primarySlot : existingPrimary.primaryAccountSlot,
    };
  } else {
    const primaryUpload = await uploadFn(primarySlot, filename, data, mimeType);
    const primarySha = primaryUpload.sha256 || primaryUpload.file.sha256 || sha256Hint || '';
    primaryEntry = buildEntry({
      slot: primarySlot,
      email: accountEmails[primarySlot] || `Account ${primarySlot}`,
      file: primaryUpload.file,
      sha256: primarySha,
      version,
      copyRole: isMirror ? 'primary' : undefined,
      originalFileId: isMirror ? primaryUpload.file.id : undefined,
      primaryAccountSlot: isMirror ? primarySlot : undefined,
    });
  }

  // Leave auto-shard and fill-primary completely unchanged (single-target upload)
  if (!isMirror) {
    return {
      primaryEntry,
      backupEntry: null,
      primaryReused,
      backupReused: false,
      backupStatus: 'not-requested',
      message: primaryReused
        ? `Duplicate skipped — "${filename}" already exists on Account ${primarySlot}.`
        : `Uploaded "${primaryEntry.fileName}" to Account ${primarySlot}.`,
    };
  }

  // Step 2: Check for a second independent connected account
  const backupSlot = getBackupTargetSlot(primarySlot, connectedSlots);
  if (!backupSlot) {
    const msg =
      `Primary saved to Account ${primarySlot}. Mirror backup requires a second connected Google Drive account — connect Account ${primarySlot === 'A' ? 'B' : 'A'} to mirror this file.`;
    return {
      primaryEntry: {
        ...primaryEntry,
        copyRole: 'primary',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: undefined,
        backupDriveFileId: undefined,
        backupStatus: 'needs-second-account',
        backupError: 'Connect a second Google Drive account to create a mirror backup.',
        backupVerifiedAt: undefined,
      },
      backupEntry: null,
      primaryReused,
      backupReused: false,
      backupStatus: 'needs-second-account',
      message: msg,
    };
  }

  // Step 3: Duplicate guard on the backup account — avoid uploading duplicate copies on retries
  const existingBackup = primaryEntry.sha256
    ? findDuplicateBySha256(existingIndex, primaryEntry.sha256, backupSlot)
    : undefined;

  if (existingBackup) {
    const verified = verifyBackupCopy({
      primaryFileId: primaryEntry.driveFileId,
      primarySha256: primaryEntry.sha256,
      primarySizeBytes: primaryEntry.sizeBytes,
      backupFile: {
        id: existingBackup.driveFileId,
        name: existingBackup.fileName,
        mimeType: existingBackup.mimeType,
        sizeBytes: existingBackup.sizeBytes,
        modifiedTime: existingBackup.lastVerifiedAt,
        sha256: existingBackup.sha256,
        webViewLink: existingBackup.webViewLink,
      },
      backupSha256: existingBackup.sha256,
    });

    if (verified.ok) {
      const now = new Date().toISOString();
      const linkedPrimary: CloudFileIndexEntry = {
        ...primaryEntry,
        copyRole: 'primary',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupDriveFileId: existingBackup.driveFileId,
        backupStatus: 'completed',
        backupError: undefined,
        backupVerifiedAt: now,
      };
      const linkedBackup: CloudFileIndexEntry = {
        ...existingBackup,
        copyRole: 'backup',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupStatus: 'completed',
        backupError: undefined,
        backupVerifiedAt: now,
        lastVerifiedAt: now,
      };
      return {
        primaryEntry: linkedPrimary,
        backupEntry: linkedBackup,
        primaryReused,
        backupReused: true,
        backupStatus: 'completed',
        message: primaryReused
          ? `Already mirrored: verified copy exists on Account ${primarySlot} and Account ${backupSlot}.`
          : `Primary saved to Account ${primarySlot}. Existing verified backup reused on Account ${backupSlot} (no duplicate created).`,
      };
    }
  }

  // Step 4: Upload genuine duplicate copy to backupSlot and verify integrity
  try {
    const backupUpload = await uploadFn(backupSlot, filename, data, mimeType);
    const backupSha = backupUpload.sha256 || backupUpload.file.sha256 || '';
    const check = verifyBackupCopy({
      primaryFileId: primaryEntry.driveFileId,
      primarySha256: primaryEntry.sha256,
      primarySizeBytes: primaryEntry.sizeBytes,
      backupFile: backupUpload.file,
      backupSha256: backupSha,
    });

    if (!check.ok) {
      return {
        primaryEntry: {
          ...primaryEntry,
          copyRole: 'primary',
          originalFileId: primaryEntry.driveFileId,
          primaryAccountSlot: primarySlot,
          backupAccountSlot: backupSlot,
          backupDriveFileId: backupUpload.file.id || undefined,
          backupStatus: 'failed',
          backupError: check.reason,
          backupVerifiedAt: undefined,
        },
        backupEntry: null,
        primaryReused,
        backupReused: false,
        backupStatus: 'failed',
        message: `Primary saved safely to Account ${primarySlot}. Backup verification on Account ${backupSlot} failed: ${check.reason}`,
      };
    }

    const now = new Date().toISOString();
    const linkedPrimary: CloudFileIndexEntry = {
      ...primaryEntry,
      copyRole: 'primary',
      originalFileId: primaryEntry.driveFileId,
      primaryAccountSlot: primarySlot,
      backupAccountSlot: backupSlot,
      backupDriveFileId: backupUpload.file.id,
      backupStatus: 'completed',
      backupError: undefined,
      backupVerifiedAt: now,
    };
    const linkedBackup = buildEntry({
      slot: backupSlot,
      email: accountEmails[backupSlot] || `Account ${backupSlot}`,
      file: backupUpload.file,
      sha256: backupSha,
      version: primaryEntry.version,
      copyRole: 'backup',
      originalFileId: primaryEntry.driveFileId,
      primaryAccountSlot: primarySlot,
      backupAccountSlot: backupSlot,
      backupStatus: 'completed',
      backupVerifiedAt: now,
    });

    return {
      primaryEntry: linkedPrimary,
      backupEntry: linkedBackup,
      primaryReused,
      backupReused: false,
      backupStatus: 'completed',
      message: primaryReused
        ? `Primary already on Account ${primarySlot}. Mirror backup uploaded & verified on Account ${backupSlot}.`
        : `Primary saved to Account ${primarySlot}. Mirror backup verified on Account ${backupSlot}.`,
    };
  } catch (err) {
    const reason = err instanceof Error ? err.message : 'Backup upload failed.';
    return {
      primaryEntry: {
        ...primaryEntry,
        copyRole: 'primary',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupDriveFileId: undefined,
        backupStatus: 'failed',
        backupError: reason,
        backupVerifiedAt: undefined,
      },
      backupEntry: null,
      primaryReused,
      backupReused: false,
      backupStatus: 'failed',
      message: `Primary saved safely to Account ${primarySlot}. Backup to Account ${backupSlot} failed: ${reason}`,
    };
  }
}

/**
 * Mirrors an existing primary CloudFileIndexEntry (e.g. one marked 'needs-second-account',
 * 'pending', or 'failed') onto the other connected Google Drive account without re-uploading
 * the primary copy or creating duplicate backups.
 */
export async function mirrorExistingPrimaryEntry(params: {
  primaryEntry: CloudFileIndexEntry;
  connectedSlots: DriveAccountSlot[];
  accountEmails: Partial<Record<DriveAccountSlot, string>>;
  existingIndex: CloudFileIndexEntry[];
  downloadFn: SlotDownloadFn;
  uploadFn: SlotUploadFn;
}): Promise<MirrorUploadResult> {
  const { primaryEntry, connectedSlots, accountEmails, existingIndex, downloadFn, uploadFn } =
    params;
  const primarySlot = primaryEntry.primaryAccountSlot ?? primaryEntry.accountSlot;
  const backupSlot = getBackupTargetSlot(primarySlot, connectedSlots);

  if (!backupSlot) {
    return {
      primaryEntry: {
        ...primaryEntry,
        copyRole: 'primary',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupStatus: 'needs-second-account',
        backupError: 'Connect a second Google Drive account to create a mirror backup.',
      },
      backupEntry: null,
      primaryReused: true,
      backupReused: false,
      backupStatus: 'needs-second-account',
      message: `Mirror backup requires a second connected Drive account (connect Account ${primarySlot === 'A' ? 'B' : 'A'}).`,
    };
  }

  // Check duplicate first before even downloading from primary
  const existingBackup = primaryEntry.sha256
    ? findDuplicateBySha256(existingIndex, primaryEntry.sha256, backupSlot)
    : undefined;
  if (existingBackup) {
    const check = verifyBackupCopy({
      primaryFileId: primaryEntry.driveFileId,
      primarySha256: primaryEntry.sha256,
      primarySizeBytes: primaryEntry.sizeBytes,
      backupFile: {
        id: existingBackup.driveFileId,
        name: existingBackup.fileName,
        mimeType: existingBackup.mimeType,
        sizeBytes: existingBackup.sizeBytes,
        modifiedTime: existingBackup.lastVerifiedAt,
        sha256: existingBackup.sha256,
        webViewLink: existingBackup.webViewLink,
      },
      backupSha256: existingBackup.sha256,
    });
    if (check.ok) {
      const now = new Date().toISOString();
      return {
        primaryEntry: {
          ...primaryEntry,
          copyRole: 'primary',
          originalFileId: primaryEntry.driveFileId,
          primaryAccountSlot: primarySlot,
          backupAccountSlot: backupSlot,
          backupDriveFileId: existingBackup.driveFileId,
          backupStatus: 'completed',
          backupError: undefined,
          backupVerifiedAt: now,
        },
        backupEntry: {
          ...existingBackup,
          copyRole: 'backup',
          originalFileId: primaryEntry.driveFileId,
          primaryAccountSlot: primarySlot,
          backupAccountSlot: backupSlot,
          backupStatus: 'completed',
          backupError: undefined,
          backupVerifiedAt: now,
          lastVerifiedAt: now,
        },
        primaryReused: true,
        backupReused: true,
        backupStatus: 'completed',
        message: `Existing verified backup linked on Account ${backupSlot} (no duplicate created).`,
      };
    }
  }

  try {
    const downloaded = await downloadFn(primarySlot, primaryEntry.driveFileId);
    const effectiveSha = primaryEntry.sha256 || downloaded.sha256;
    const backupUpload = await uploadFn(
      backupSlot,
      primaryEntry.fileName,
      downloaded.blob,
      primaryEntry.mimeType
    );
    const backupSha = backupUpload.sha256 || backupUpload.file.sha256 || '';
    const check = verifyBackupCopy({
      primaryFileId: primaryEntry.driveFileId,
      primarySha256: effectiveSha,
      primarySizeBytes: primaryEntry.sizeBytes,
      backupFile: backupUpload.file,
      backupSha256: backupSha,
    });

    if (!check.ok) {
      return {
        primaryEntry: {
          ...primaryEntry,
          copyRole: 'primary',
          originalFileId: primaryEntry.driveFileId,
          primaryAccountSlot: primarySlot,
          backupAccountSlot: backupSlot,
          backupDriveFileId: backupUpload.file.id || undefined,
          backupStatus: 'failed',
          backupError: check.reason,
        },
        backupEntry: null,
        primaryReused: true,
        backupReused: false,
        backupStatus: 'failed',
        message: `Backup verification on Account ${backupSlot} failed: ${check.reason}`,
      };
    }

    const now = new Date().toISOString();
    return {
      primaryEntry: {
        ...primaryEntry,
        sha256: effectiveSha,
        copyRole: 'primary',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupDriveFileId: backupUpload.file.id,
        backupStatus: 'completed',
        backupError: undefined,
        backupVerifiedAt: now,
      },
      backupEntry: buildEntry({
        slot: backupSlot,
        email: accountEmails[backupSlot] || `Account ${backupSlot}`,
        file: backupUpload.file,
        sha256: backupSha,
        version: primaryEntry.version,
        copyRole: 'backup',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupStatus: 'completed',
        backupVerifiedAt: now,
      }),
      primaryReused: true,
      backupReused: false,
      backupStatus: 'completed',
      message: `Mirror backup uploaded & verified on Account ${backupSlot}.`,
    };
  } catch (err) {
    const reason = err instanceof Error ? err.message : 'Mirror retry failed.';
    return {
      primaryEntry: {
        ...primaryEntry,
        copyRole: 'primary',
        originalFileId: primaryEntry.driveFileId,
        primaryAccountSlot: primarySlot,
        backupAccountSlot: backupSlot,
        backupStatus: 'failed',
        backupError: reason,
      },
      backupEntry: null,
      primaryReused: true,
      backupReused: false,
      backupStatus: 'failed',
      message: `Primary copy remains safe on Account ${primarySlot}. Mirror retry failed: ${reason}`,
    };
  }
}
