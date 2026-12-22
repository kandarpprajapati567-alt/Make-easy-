import test from 'node:test';
import assert from 'node:assert/strict';
import type { DriveAccountSlot } from './firebaseAuth';
import type { CloudFileIndexEntry } from './googleDrive';
import type { DatasetShard, SavedModel, StorageAccount } from '../types';
import { pickTargetAccount } from './storageDb';
import {
  getBackupTargetSlot,
  mergeCloudIndexEntries,
  mirrorExistingPrimaryEntry,
  uploadWithMirrorBackup,
  verifyBackupCopy,
  type SlotUploadFn,
} from './mirrorBackup';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);

test('1. two connected accounts: primary and backup both receive verified duplicate copies', async () => {
  const calls: Array<{ slot: DriveAccountSlot; filename: string }> = [];
  const uploadFn: SlotUploadFn = async (slot, filename, _data, mimeType) => {
    calls.push({ slot, filename });
    return {
      sha256: SHA_A,
      file: {
        id: `drive_${slot}_101`,
        name: filename,
        mimeType,
        sizeBytes: 2048,
        modifiedTime: '2026-12-22T00:00:00Z',
        sha256: SHA_A,
      },
    };
  };

  const result = await uploadWithMirrorBackup({
    strategy: 'mirror-backup',
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    existingIndex: [],
    filename: 'model.safetensors',
    data: new Uint8Array([1, 2, 3, 4]),
    mimeType: 'application/octet-stream',
    sha256Hint: SHA_A,
    uploadFn,
  });

  assert.deepEqual(calls, [
    { slot: 'A', filename: 'model.safetensors' },
    { slot: 'B', filename: 'model.safetensors' },
  ]);
  assert.equal(result.backupStatus, 'completed');
  assert.equal(result.primaryEntry.uploadStatus, 'completed');
  assert.equal(result.primaryEntry.accountSlot, 'A');
  assert.equal(result.primaryEntry.copyRole, 'primary');
  assert.equal(result.primaryEntry.originalFileId, 'drive_A_101');
  assert.equal(result.primaryEntry.primaryAccountSlot, 'A');
  assert.equal(result.primaryEntry.backupAccountSlot, 'B');
  assert.equal(result.primaryEntry.backupDriveFileId, 'drive_B_101');
  assert.equal(result.primaryEntry.backupStatus, 'completed');
  assert.ok(result.primaryEntry.backupVerifiedAt);

  assert.ok(result.backupEntry);
  assert.equal(result.backupEntry!.accountSlot, 'B');
  assert.equal(result.backupEntry!.driveFileId, 'drive_B_101');
  assert.equal(result.backupEntry!.copyRole, 'backup');
  assert.equal(result.backupEntry!.originalFileId, 'drive_A_101');
  assert.equal(result.backupEntry!.primaryAccountSlot, 'A');
  assert.equal(result.backupEntry!.backupAccountSlot, 'B');
  assert.equal(result.backupEntry!.sizeBytes, 2048);
  assert.equal(result.backupEntry!.sha256, SHA_A);
});

test('2a. backup upload error: primary stays safe and backup is marked failed', async () => {
  const uploadFn: SlotUploadFn = async (slot, filename, _data, mimeType) => {
    if (slot === 'B') throw new Error('Account B quota exceeded');
    return {
      sha256: SHA_A,
      file: {
        id: 'drive_A_201',
        name: filename,
        mimeType,
        sizeBytes: 1024,
        modifiedTime: '2026-12-22T00:00:00Z',
        sha256: SHA_A,
      },
    };
  };

  const result = await uploadWithMirrorBackup({
    strategy: 'mirror-backup',
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    existingIndex: [],
    filename: 'corpus.jsonl',
    data: new Uint8Array([5, 6, 7]),
    mimeType: 'application/x-ndjson',
    sha256Hint: SHA_A,
    uploadFn,
  });

  assert.equal(result.primaryEntry.uploadStatus, 'completed');
  assert.equal(result.primaryEntry.driveFileId, 'drive_A_201');
  assert.equal(result.backupEntry, null);
  assert.equal(result.backupStatus, 'failed');
  assert.equal(result.primaryEntry.backupStatus, 'failed');
  assert.match(result.primaryEntry.backupError || '', /quota exceeded/i);
  assert.match(result.message, /Primary saved safely to Account A/i);
});

test('2b. backup checksum mismatch: verification rejects fake/corrupt backup and keeps primary safe', async () => {
  const uploadFn: SlotUploadFn = async (slot, filename, _data, mimeType) => ({
    sha256: slot === 'A' ? SHA_A : SHA_B,
    file: {
      id: `drive_${slot}_202`,
      name: filename,
      mimeType,
      sizeBytes: 1024,
      modifiedTime: '2026-12-22T00:00:00Z',
      sha256: slot === 'A' ? SHA_A : SHA_B,
    },
  });

  const result = await uploadWithMirrorBackup({
    strategy: 'mirror-backup',
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    existingIndex: [],
    filename: 'checkpoint.pt',
    data: new Uint8Array([9, 9]),
    mimeType: 'application/octet-stream',
    uploadFn,
  });

  assert.equal(result.primaryEntry.uploadStatus, 'completed');
  assert.equal(result.backupEntry, null);
  assert.equal(result.backupStatus, 'failed');
  assert.match(result.primaryEntry.backupError || '', /SHA-256/i);

  const sizeMismatch = verifyBackupCopy({
    primaryFileId: 'p1',
    primarySha256: SHA_A,
    primarySizeBytes: 100,
    backupFile: { id: 'b1', name: 'x', mimeType: 'bin', sizeBytes: 99, modifiedTime: '' },
    backupSha256: SHA_A,
  });
  assert.equal(sizeMismatch.ok, false);
});

test('3. single connected account: explains mirroring needs a second account and never fakes success', async () => {
  const calls: DriveAccountSlot[] = [];
  const uploadFn: SlotUploadFn = async (slot, filename, _data, mimeType) => {
    calls.push(slot);
    return {
      sha256: SHA_A,
      file: {
        id: 'drive_A_301',
        name: filename,
        mimeType,
        sizeBytes: 512,
        modifiedTime: '2026-12-22T00:00:00Z',
        sha256: SHA_A,
      },
    };
  };

  const result = await uploadWithMirrorBackup({
    strategy: 'mirror-backup',
    primarySlot: 'A',
    connectedSlots: ['A'],
    accountEmails: { A: 'a@example.com' },
    existingIndex: [],
    filename: 'weights.json',
    data: new Uint8Array([1, 2]),
    mimeType: 'application/json',
    uploadFn,
  });

  assert.deepEqual(calls, ['A']);
  assert.equal(result.primaryEntry.uploadStatus, 'completed');
  assert.equal(result.backupEntry, null);
  assert.equal(result.backupStatus, 'needs-second-account');
  assert.equal(result.primaryEntry.backupStatus, 'needs-second-account');
  assert.equal(result.primaryEntry.backupDriveFileId, undefined);
  assert.match(result.message, /requires a second connected Google Drive account/i);
  assert.equal(getBackupTargetSlot('A', ['A']), null);
  assert.equal(getBackupTargetSlot('A', ['A', 'B']), 'B');
});

test('4. repeated backup operation: reuses matching SHA-256 copy with zero duplicate uploads', async () => {
  let uploadCalls = 0;
  const uploadFn: SlotUploadFn = async (slot, filename, _data, mimeType) => {
    uploadCalls++;
    return {
      sha256: SHA_A,
      file: {
        id: `drive_${slot}_401`,
        name: filename,
        mimeType,
        sizeBytes: 777,
        modifiedTime: '2026-12-22T00:00:00Z',
        sha256: SHA_A,
      },
    };
  };

  const first = await uploadWithMirrorBackup({
    strategy: 'mirror-backup',
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    existingIndex: [],
    filename: 'dataset.jsonl',
    data: new Uint8Array([42]),
    mimeType: 'application/x-ndjson',
    sha256Hint: SHA_A,
    uploadFn,
  });
  assert.equal(uploadCalls, 2);

  const indexAfterFirst = mergeCloudIndexEntries([], [first.primaryEntry, first.backupEntry!]);
  assert.equal(indexAfterFirst.length, 2);

  // Second identical run should perform ZERO new uploads
  const second = await uploadWithMirrorBackup({
    strategy: 'mirror-backup',
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    existingIndex: indexAfterFirst,
    filename: 'dataset.jsonl',
    data: new Uint8Array([42]),
    mimeType: 'application/x-ndjson',
    sha256Hint: SHA_A,
    uploadFn,
  });
  assert.equal(uploadCalls, 2);
  assert.equal(second.primaryReused, true);
  assert.equal(second.backupReused, true);
  assert.equal(second.backupStatus, 'completed');

  const indexAfterSecond = mergeCloudIndexEntries(indexAfterFirst, [
    second.primaryEntry,
    second.backupEntry!,
  ]);
  assert.equal(indexAfterSecond.length, 2);
});

test('5. retry mirroring an existing primary uploads only to the missing backup account', async () => {
  const pendingPrimary: CloudFileIndexEntry = {
    id: 'idx_p',
    driveFileId: 'drive_A_501',
    accountSlot: 'A',
    accountEmail: 'a@example.com',
    fileName: 'late-mirror.pt',
    category: 'model',
    mimeType: 'application/octet-stream',
    sizeBytes: 333,
    sha256: SHA_A,
    version: 1,
    uploadStatus: 'completed',
    createdAt: '2026-12-22T00:00:00Z',
    lastVerifiedAt: '2026-12-22T00:00:00Z',
    copyRole: 'primary',
    originalFileId: 'drive_A_501',
    primaryAccountSlot: 'A',
    backupStatus: 'needs-second-account',
  };

  let downloads = 0;
  let uploads = 0;
  const res = await mirrorExistingPrimaryEntry({
    primaryEntry: pendingPrimary,
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    existingIndex: [pendingPrimary],
    downloadFn: async (slot, id) => {
      downloads++;
      assert.equal(slot, 'A');
      assert.equal(id, 'drive_A_501');
      return { blob: new Blob([new Uint8Array([1, 2, 3])]), sha256: SHA_A };
    },
    uploadFn: async (slot, filename, _data, mimeType) => {
      uploads++;
      assert.equal(slot, 'B');
      return {
        sha256: SHA_A,
        file: {
          id: 'drive_B_501',
          name: filename,
          mimeType,
          sizeBytes: 333,
          modifiedTime: '2026-12-22T00:01:00Z',
          sha256: SHA_A,
        },
      };
    },
  });

  assert.equal(downloads, 1);
  assert.equal(uploads, 1);
  assert.equal(res.backupStatus, 'completed');
  assert.equal(res.primaryEntry.backupDriveFileId, 'drive_B_501');
  assert.equal(res.backupEntry?.originalFileId, 'drive_A_501');
});

test('6. existing auto-shard and fill-primary strategies remain unchanged', async () => {
  const accounts: StorageAccount[] = [
    {
      id: 'acc_a',
      name: 'Account A',
      provider: 'Drive',
      role: 'Primary Active',
      capacityGb: 100,
      usedGb: 20,
      trackedMb: 200,
      region: 'Global',
      endpointLabel: 'a',
      connected: true,
      createdAt: '2026-12-01',
    },
    {
      id: 'acc_b',
      name: 'Account B',
      provider: 'Drive',
      role: 'Secondary Active',
      capacityGb: 100,
      usedGb: 5,
      trackedMb: 10,
      region: 'Global',
      endpointLabel: 'b',
      connected: true,
      createdAt: '2026-12-01',
    },
  ];
  const shards: DatasetShard[] = [
    {
      id: 's1',
      name: 's1.jsonl',
      topic: 'ai',
      factCount: 10,
      sizeBytes: 5000,
      accountId: 'acc_a',
      createdAt: '2026-12-01',
    },
  ];
  const models: SavedModel[] = [];

  assert.equal(pickTargetAccount(accounts, 'fill-primary', shards, models)?.id, 'acc_a');
  assert.equal(pickTargetAccount(accounts, 'auto-shard', shards, models)?.id, 'acc_b');

  // Single upload only for auto-shard and fill-primary
  for (const strategy of ['auto-shard', 'fill-primary'] as const) {
    const calls: DriveAccountSlot[] = [];
    const res = await uploadWithMirrorBackup({
      strategy,
      primarySlot: 'A',
      connectedSlots: ['A', 'B'],
      accountEmails: { A: 'a@example.com', B: 'b@example.com' },
      existingIndex: [],
      filename: `${strategy}.bin`,
      data: new Uint8Array([1]),
      mimeType: 'application/octet-stream',
      uploadFn: async (slot, filename, _data, mimeType) => {
        calls.push(slot);
        return {
          sha256: SHA_A,
          file: {
            id: `drive_${slot}_${strategy}`,
            name: filename,
            mimeType,
            sizeBytes: 1,
            modifiedTime: '2026-12-22T00:00:00Z',
            sha256: SHA_A,
          },
        };
      },
    });
    assert.deepEqual(calls, ['A']);
    assert.equal(res.backupEntry, null);
    assert.equal(res.backupStatus, 'not-requested');
  }
});
