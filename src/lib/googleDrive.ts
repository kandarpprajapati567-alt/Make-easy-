import { computeSha256Hex } from './security';
import type { DriveAccountSlot } from './firebaseAuth';

export interface DriveQuotaInfo {
  limitBytes: number | null;
  usageBytes: number;
  usageInDriveBytes: number;
  availableBytes: number | null;
  userEmail: string;
  userName: string;
}

export interface DriveFileItem {
  id: string;
  name: string;
  mimeType: string;
  sizeBytes: number;
  modifiedTime: string;
  webViewLink?: string;
  sha256?: string;
  accountSlot?: DriveAccountSlot;
}

export type StorageAssetCategory =
  | 'dataset'
  | 'model'
  | 'tokenizer'
  | 'adapter'
  | 'config'
  | 'eval'
  | 'log'
  | 'backup'
  | 'knowledge';

export interface CloudFileIndexEntry {
  id: string; // local index id
  driveFileId: string;
  accountSlot: DriveAccountSlot;
  accountEmail: string;
  fileName: string;
  category: StorageAssetCategory;
  mimeType: string;
  sizeBytes: number;
  sha256: string;
  associationId?: string; // modelId or datasetVersionId
  version: number;
  uploadStatus: 'completed' | 'interrupted' | 'pending' | 'failed';
  createdAt: string;
  lastVerifiedAt: string;
  webViewLink?: string;
  resumableSessionUrl?: string;
  bytesUploaded?: number;
  // Optional mirror-backup tracking fields (backward compatible with existing indexes)
  copyRole?: 'primary' | 'backup';
  originalFileId?: string;
  primaryAccountSlot?: DriveAccountSlot;
  backupAccountSlot?: DriveAccountSlot;
  backupDriveFileId?: string;
  backupStatus?: 'completed' | 'pending' | 'failed' | 'needs-second-account';
  backupError?: string;
  backupVerifiedAt?: string;
}

const DRIVE_API = 'https://www.googleapis.com/drive/v3';
const DRIVE_UPLOAD_API = 'https://www.googleapis.com/upload/drive/v3';
const FOLDER_NAME = 'ModelFoundry';
const CHUNK_SIZE_BYTES = 5 * 1024 * 1024; // 5 MB (multiple of 256 KB per Drive spec)

export class DriveAuthError extends Error {
  constructor(message = 'Your Google Drive session expired. Please sign in again.') {
    super(message);
    this.name = 'DriveAuthError';
  }
}

export function classifyAssetCategory(fileName: string): StorageAssetCategory {
  const lower = fileName.toLowerCase();
  if (/\.(pt|pth|safetensors|bin|gguf)$/.test(lower)) return 'model';
  if (/lora|adapter/.test(lower)) return 'adapter';
  if (/tokenizer/.test(lower)) return 'tokenizer';
  if (/\.(jsonl|ndjson|csv|parquet)$/.test(lower) || lower.includes('corpus') || lower.includes('dataset')) return 'dataset';
  if (/eval|benchmark|report/.test(lower)) return 'eval';
  if (/config|manifest/.test(lower)) return 'config';
  if (/\.log$/.test(lower)) return 'log';
  if (/backup|index/.test(lower)) return 'backup';
  return 'knowledge';
}

export function inferBinaryMimeType(fileName: string): string {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.json') || lower.endsWith('.jsonl') || lower.endsWith('.ndjson')) return 'application/json';
  if (lower.endsWith('.csv')) return 'text/csv';
  if (lower.endsWith('.txt') || lower.endsWith('.md') || lower.endsWith('.log')) return 'text/plain';
  if (lower.endsWith('.zip')) return 'application/zip';
  return 'application/octet-stream';
}

async function driveFetch(
  url: string,
  token: string,
  init: RequestInit = {}
): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set('Authorization', `Bearer ${token}`);
  const res = await fetch(url, { ...init, headers });
  if (res.status === 401) {
    throw new DriveAuthError();
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(errText || `Google Drive request failed (HTTP ${res.status})`);
  }
  return res;
}

export async function getDriveQuota(token: string): Promise<DriveQuotaInfo> {
  const res = await driveFetch(
    `${DRIVE_API}/about?fields=storageQuota,user(displayName,emailAddress)`,
    token
  );
  const data = (await res.json()) as {
    storageQuota?: {
      limit?: string;
      usage?: string;
      usageInDrive?: string;
    };
    user?: {
      displayName?: string;
      emailAddress?: string;
    };
  };

  const limitBytes = data.storageQuota?.limit ? Number(data.storageQuota.limit) : null;
  const usageBytes = Number(data.storageQuota?.usage || 0);
  const availableBytes =
    limitBytes !== null && Number.isFinite(limitBytes)
      ? Math.max(0, limitBytes - usageBytes)
      : null;

  return {
    limitBytes,
    usageBytes,
    usageInDriveBytes: Number(data.storageQuota?.usageInDrive || 0),
    availableBytes,
    userEmail: data.user?.emailAddress || '',
    userName: data.user?.displayName || 'Google Account',
  };
}

export async function ensureModelFoundryFolder(token: string): Promise<string> {
  const query = encodeURIComponent(
    `name = '${FOLDER_NAME}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false`
  );
  const findRes = await driveFetch(
    `${DRIVE_API}/files?q=${query}&fields=files(id,name)&pageSize=5`,
    token
  );
  const found = (await findRes.json()) as { files?: Array<{ id: string; name: string }> };
  if (found.files && found.files.length > 0) {
    return found.files[0].id;
  }

  const createRes = await driveFetch(`${DRIVE_API}/files`, token, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name: FOLDER_NAME,
      mimeType: 'application/vnd.google-apps.folder',
    }),
  });
  const created = (await createRes.json()) as { id: string };
  return created.id;
}

export async function listDriveFiles(
  token: string,
  folderId: string,
  accountSlot?: DriveAccountSlot
): Promise<DriveFileItem[]> {
  const query = encodeURIComponent(`'${folderId}' in parents and trashed = false`);
  const allFiles: DriveFileItem[] = [];
  let pageToken = '';
  let pages = 0;

  do {
    const tokenParam = pageToken ? `&pageToken=${encodeURIComponent(pageToken)}` : '';
    const res = await driveFetch(
      `${DRIVE_API}/files?q=${query}&orderBy=modifiedTime desc&pageSize=100&fields=nextPageToken,files(id,name,mimeType,size,modifiedTime,webViewLink,sha256Checksum)${tokenParam}`,
      token
    );
    const data = (await res.json()) as {
      nextPageToken?: string;
      files?: Array<{
        id: string;
        name: string;
        mimeType: string;
        size?: string;
        modifiedTime?: string;
        webViewLink?: string;
        sha256Checksum?: string;
      }>;
    };

    for (const f of data.files ?? []) {
      allFiles.push({
        id: f.id,
        name: f.name,
        mimeType: f.mimeType,
        sizeBytes: Number(f.size || 0),
        modifiedTime: f.modifiedTime || '',
        sha256: f.sha256Checksum,
        accountSlot,
        webViewLink:
          f.webViewLink && /^https:\/\//i.test(f.webViewLink) ? f.webViewLink : undefined,
      });
    }

    pageToken = data.nextPageToken || '';
    pages += 1;
  } while (pageToken && pages < 50);

  return allFiles;
}

export async function uploadFileToDrive(
  token: string,
  folderId: string,
  filename: string,
  content: string,
  mimeType = 'application/json'
): Promise<DriveFileItem> {
  const bytes = new TextEncoder().encode(content);
  const result = await uploadBinaryResumableToDrive({
    token,
    folderId,
    filename,
    data: bytes,
    mimeType,
  });
  return result.file;
}

/**
 * Initiates and executes a real Google Drive Resumable Upload for binary files
 * (.pt, .safetensors, .bin, .gguf, .zip, datasets) with SHA-256 verification and
 * chunked resume capability.
 */
export async function uploadBinaryResumableToDrive(params: {
  token: string;
  folderId: string;
  filename: string;
  data: Blob | Uint8Array;
  mimeType?: string;
  existingSessionUrl?: string;
  startOffset?: number;
  onProgress?: (bytesUploaded: number, totalBytes: number, sessionUrl: string) => void;
}): Promise<{ file: DriveFileItem; sha256: string; sessionUrl: string }> {
  const safeName =
    params.filename.replace(/[\\/:*?"<>|]/g, '-').slice(0, 140) || 'modelfoundry-artifact.bin';
  const mimeType = params.mimeType || inferBinaryMimeType(safeName);
  const blob =
    params.data instanceof Blob
      ? params.data
      : new Blob([new Uint8Array(params.data)], { type: mimeType });
  const totalBytes = blob.size;
  const fullBuffer = await blob.arrayBuffer();
  const sha256 = await computeSha256Hex(fullBuffer);

  let sessionUrl = params.existingSessionUrl || '';
  if (!sessionUrl) {
    const initRes = await driveFetch(
      `${DRIVE_UPLOAD_API}/files?uploadType=resumable&fields=id,name,mimeType,size,modifiedTime,webViewLink,sha256Checksum`,
      params.token,
      {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json; charset=UTF-8',
          'X-Upload-Content-Type': mimeType,
          'X-Upload-Content-Length': String(totalBytes),
        },
        body: JSON.stringify({
          name: safeName,
          parents: [params.folderId],
        }),
      }
    );
    sessionUrl = initRes.headers.get('Location') || '';
    if (!sessionUrl) {
      throw new Error('Google Drive did not return a resumable upload session URL.');
    }
  }

  type DriveFileMeta = {
    id: string;
    name: string;
    mimeType: string;
    size?: string;
    modifiedTime?: string;
    webViewLink?: string;
    sha256Checksum?: string;
  };
  let offset = Math.max(0, Math.min(totalBytes, params.startOffset ?? 0));
  const holder: { meta: DriveFileMeta | null } = { meta: null };

  if (totalBytes === 0) {
    const res = await fetch(sessionUrl, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${params.token}`,
        'Content-Range': 'bytes */0',
      },
    });
    if (!res.ok) throw new Error(`Empty file upload failed (HTTP ${res.status})`);
    holder.meta = (await res.json()) as DriveFileMeta;
  }

  while (offset < totalBytes && !holder.meta) {
    const end = Math.min(totalBytes, offset + CHUNK_SIZE_BYTES);
    const chunk = blob.slice(offset, end);
    const chunkRes = await fetch(sessionUrl, {
      method: 'PUT',
      headers: {
        Authorization: `Bearer ${params.token}`,
        'Content-Length': String(end - offset),
        'Content-Range': `bytes ${offset}-${end - 1}/${totalBytes}`,
      },
      body: chunk,
    });

    if (chunkRes.status === 308) {
      const range = chunkRes.headers.get('Range');
      if (range) {
        const match = range.match(/bytes=0-(\d+)/);
        offset = match ? Number(match[1]) + 1 : end;
      } else {
        offset = end;
      }
      params.onProgress?.(offset, totalBytes, sessionUrl);
      continue;
    }

    if (chunkRes.status === 401) {
      throw new DriveAuthError();
    }

    if (chunkRes.ok) {
      holder.meta = (await chunkRes.json()) as DriveFileMeta;
      offset = totalBytes;
      params.onProgress?.(offset, totalBytes, sessionUrl);
      break;
    }

    const txt = await chunkRes.text().catch(() => '');
    const err = new Error(txt || `Resumable chunk upload failed (HTTP ${chunkRes.status})`);
    throw err;
  }

  const finalMeta = holder.meta;
  if (!finalMeta) {
    throw new Error('Resumable upload ended before Google Drive confirmed completion.');
  }

  return {
    sha256: finalMeta.sha256Checksum || sha256,
    sessionUrl,
    file: {
      id: finalMeta.id,
      name: finalMeta.name,
      mimeType: finalMeta.mimeType,
      sizeBytes: Number(finalMeta.size || totalBytes),
      modifiedTime: finalMeta.modifiedTime || new Date().toISOString(),
      sha256: finalMeta.sha256Checksum || sha256,
      webViewLink:
        finalMeta.webViewLink && /^https:\/\//i.test(finalMeta.webViewLink)
          ? finalMeta.webViewLink
          : undefined,
    },
  };
}

export async function downloadDriveFile(token: string, fileId: string): Promise<string> {
  const res = await driveFetch(`${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`, token);
  return await res.text();
}

export async function downloadDriveBinaryFile(
  token: string,
  fileId: string
): Promise<{ blob: Blob; sha256: string }> {
  const res = await driveFetch(`${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`, token);
  const buffer = await res.arrayBuffer();
  const sha256 = await computeSha256Hex(buffer);
  const mime = res.headers.get('content-type') || 'application/octet-stream';
  return { blob: new Blob([buffer], { type: mime }), sha256 };
}

export async function deleteDriveFile(token: string, fileId: string): Promise<void> {
  await driveFetch(`${DRIVE_API}/files/${encodeURIComponent(fileId)}`, token, {
    method: 'DELETE',
  });
}

/**
 * Intelligent dual-account Drive allocator using ONLY real API-verified quota values.
 * Never hardcodes 400 GB or 800 GB.
 */
export function selectBestDriveAccount(params: {
  connectedAccounts: Array<{
    slot: DriveAccountSlot;
    quota: DriveQuotaInfo | null;
  }>;
  fileSizeBytes: number;
  preference: 'auto-most-free' | 'prefer-A' | 'prefer-B';
}): DriveAccountSlot | null {
  const eligible = params.connectedAccounts.filter((acc) => {
    if (!acc.quota) return true; // connected, quota still loading
    if (acc.quota.availableBytes === null) return true; // API didn't expose numeric cap
    return acc.quota.availableBytes >= params.fileSizeBytes;
  });
  if (eligible.length === 0) return null;

  if (params.preference === 'prefer-A') {
    return eligible.find((a) => a.slot === 'A')?.slot ?? eligible[0].slot;
  }
  if (params.preference === 'prefer-B') {
    return eligible.find((a) => a.slot === 'B')?.slot ?? eligible[0].slot;
  }

  // Pick account with most real verified available bytes
  return [...eligible].sort((a, b) => {
    const aFree = a.quota?.availableBytes ?? -1;
    const bFree = b.quota?.availableBytes ?? -1;
    return bFree - aFree;
  })[0].slot;
}

export function findDuplicateBySha256(
  index: CloudFileIndexEntry[],
  sha256: string,
  accountSlot?: DriveAccountSlot
): CloudFileIndexEntry | undefined {
  if (!sha256) return undefined;
  return index.find(
    (entry) =>
      entry.uploadStatus === 'completed' &&
      entry.sha256.toLowerCase() === sha256.toLowerCase() &&
      (accountSlot ? entry.accountSlot === accountSlot : true)
  );
}

export function formatGbFromBytes(bytes: number): string {
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(gb >= 10 ? 1 : 2)} GB`;
  const mb = bytes / (1024 * 1024);
  if (mb >= 1) return `${mb.toFixed(1)} MB`;
  const kb = bytes / 1024;
  return `${kb.toFixed(0)} KB`;
}
