import test from 'node:test';
import assert from 'node:assert/strict';
import type { DriveAccountSlot } from './firebaseAuth';
import {
  buildShardFilename,
  countShardsByAccount,
  planShardAllocation,
  reconstructDatasetFromManifest,
  uploadDatasetSharded,
  type ConnectedQuotaAccount,
} from './autoShard';

async function sha256Hex(blob: Blob): Promise<string> {
  const buf = await blob.arrayBuffer();
  const digest = await globalThis.crypto.subtle.digest('SHA-256', buf);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

function makeDriveAccounts(freeA: number, freeB?: number): ConnectedQuotaAccount[] {
  const list: ConnectedQuotaAccount[] = [
    {
      slot: 'A',
      email: 'a@example.com',
      quota: {
        limitBytes: freeA + 100,
        usageBytes: 100,
        usageInDriveBytes: 100,
        availableBytes: freeA,
        userEmail: 'a@example.com',
        userName: 'User A',
      },
    },
  ];
  if (freeB !== undefined) {
    list.push({
      slot: 'B',
      email: 'b@example.com',
      quota: {
        limitBytes: freeB + 100,
        usageBytes: 100,
        usageInDriveBytes: 100,
        availableBytes: freeB,
        userEmail: 'b@example.com',
        userName: 'User B',
      },
    });
  }
  return list;
}

test('4-5. Auto-Shard splits dataset via Blob.slice and allocates across Drive A & B using live free quota', async () => {
  // 250 bytes across 100-byte shards => 3 shards (100, 100, 50)
  // Account A has 120 bytes free; Account B has 300 bytes free -> live quota must place more on B
  const payload = new Uint8Array(250);
  for (let i = 0; i < payload.length; i++) payload[i] = i % 256;
  const source = new Blob([payload], { type: 'application/octet-stream' });

  const plan = planShardAllocation({
    fileSizeBytes: source.size,
    shardSizeBytes: 100,
    connectedAccounts: makeDriveAccounts(120, 300),
  });
  assert.equal(plan.ok, true);
  if (!plan.ok) return;
  assert.equal(plan.allocations.length, 3);
  assert.equal(plan.totalAvailableBytes, 420);
  // First 100B goes to B (300 free -> 200), second 100B goes to B (200 -> 100), third 50B goes to A (120 -> 70)
  assert.deepEqual(
    plan.allocations.map((a) => a.accountSlot),
    ['B', 'B', 'A']
  );

  // Insufficient combined capacity safely stops without uploading
  const blocked = planShardAllocation({
    fileSizeBytes: 1000,
    shardSizeBytes: 400,
    connectedAccounts: makeDriveAccounts(300, 300),
  });
  assert.equal(blocked.ok, false);
  if (blocked.ok) return;
  assert.ok(blocked.missingBytes > 0);

  // Single account produces honest warning
  const single = planShardAllocation({
    fileSizeBytes: 250,
    shardSizeBytes: 100,
    connectedAccounts: makeDriveAccounts(500),
  });
  assert.equal(single.ok, true);
  if (single.ok) {
    assert.match(single.singleAccountWarning || '', /Only Google Account A is connected/i);
  }

  // Real upload stores each shard independently + manifest JSON
  const stored = new Map<string, { slot: DriveAccountSlot; blob: Blob; sha256: string; name: string }>();
  let uploadCounter = 0;

  const result = await uploadDatasetSharded({
    file: source,
    originalName: 'hindi_en_corpus.bin',
    mimeType: 'application/octet-stream',
    datasetId: 'ds_live_test',
    shardSizeBytes: 100,
    connectedAccounts: makeDriveAccounts(120, 300),
    uploadShardFn: async (slot, filename, shardBlob, mimeType) => {
      const sha256 = await sha256Hex(shardBlob);
      const id = `drive_${slot}_${++uploadCounter}`;
      stored.set(id, { slot, blob: shardBlob, sha256, name: filename });
      return {
        sha256,
        file: {
          id,
          name: filename,
          mimeType,
          sizeBytes: shardBlob.size,
          modifiedTime: '2026-12-22T00:00:00Z',
          sha256,
        },
      };
    },
  });

  assert.equal(result.manifest.status, 'completed');
  assert.equal(result.uploadedCount, 3);
  assert.equal(result.skippedCount, 0);
  assert.equal(result.failedCount, 0);
  assert.ok(result.manifest.manifestDriveFileId);
  assert.equal(result.manifest.shards.length, 3);
  assert.equal(result.manifest.shards[0].filename, buildShardFilename('hindi_en_corpus.bin', 'ds_live_test', 0, 3));
  assert.deepEqual(countShardsByAccount([result.manifest]), { A: 1, B: 2, total: 3 });

  // 6. Reconstruct original dataset in exact byte order and verify SHA-256 + total size
  const reconstructed = await reconstructDatasetFromManifest({
    manifest: result.manifest,
    downloadShardFn: async (slot, driveFileId) => {
      const entry = stored.get(driveFileId);
      assert.ok(entry, `Shard ${driveFileId} must exist in simulated Drive`);
      assert.equal(entry!.slot, slot);
      return { blob: entry!.blob, sha256: entry!.sha256 };
    },
  });

  assert.equal(reconstructed.ok, true);
  if (!reconstructed.ok) return;
  assert.equal(reconstructed.verifiedShards, 3);
  assert.equal(reconstructed.totalBytes, payload.length);
  const restoredBytes = new Uint8Array(await reconstructed.blob.arrayBuffer());
  assert.deepEqual(restoredBytes, payload);

  // Corrupted shard checksum must fail reconstruction
  const corrupted = await reconstructDatasetFromManifest({
    manifest: result.manifest,
    downloadShardFn: async (_slot, driveFileId) => {
      const entry = stored.get(driveFileId)!;
      const isSecond = entry.name.includes('part-0001');
      return { blob: entry.blob, sha256: isSecond ? 'f'.repeat(64) : entry.sha256 };
    },
  });
  assert.equal(corrupted.ok, false);
  if (!corrupted.ok) {
    assert.match(corrupted.error, /Checksum verification failed/i);
    assert.equal(corrupted.failedSequence, 1);
  }
});

test('7. Retrying failed shard upload skips completed shards with zero duplicate uploads', async () => {
  const payload = new Uint8Array(300);
  for (let i = 0; i < payload.length; i++) payload[i] = (i * 7) % 256;
  const source = new Blob([payload], { type: 'application/octet-stream' });

  const uploadedBySeq = new Map<string, number>();
  let failSeq1Once = true;

  const firstRun = await uploadDatasetSharded({
    file: source,
    originalName: 'retry_corpus.jsonl',
    datasetId: 'ds_retry_1',
    shardSizeBytes: 100,
    connectedAccounts: makeDriveAccounts(1000, 1000),
    uploadShardFn: async (slot, filename, shardBlob, mimeType) => {
      uploadedBySeq.set(filename, (uploadedBySeq.get(filename) ?? 0) + 1);
      if (failSeq1Once && filename.includes('part-0001')) {
        failSeq1Once = false;
        throw new Error('Transient network drop on shard 2');
      }
      const sha256 = await sha256Hex(shardBlob);
      return {
        sha256,
        file: {
          id: `drive_${slot}_${uploadedBySeq.size}_${Math.random().toString(36).slice(2, 5)}`,
          name: filename,
          mimeType,
          sizeBytes: shardBlob.size,
          modifiedTime: '2026-12-22T00:00:00Z',
          sha256,
        },
      };
    },
  });

  assert.equal(firstRun.manifest.status, 'partial');
  assert.equal(firstRun.uploadedCount, 2);
  assert.equal(firstRun.failedCount, 1);
  assert.equal(firstRun.manifest.shards[0].status, 'completed');
  assert.equal(firstRun.manifest.shards[1].status, 'failed');
  assert.equal(firstRun.manifest.shards[2].status, 'completed');

  const shard0IdBefore = firstRun.manifest.shards[0].driveFileId;
  const shard2IdBefore = firstRun.manifest.shards[2].driveFileId;

  const retryRun = await uploadDatasetSharded({
    file: source,
    originalName: 'retry_corpus.jsonl',
    existingManifest: firstRun.manifest,
    connectedAccounts: makeDriveAccounts(1000, 1000),
    uploadShardFn: async (slot, filename, shardBlob, mimeType) => {
      uploadedBySeq.set(filename, (uploadedBySeq.get(filename) ?? 0) + 1);
      const sha256 = await sha256Hex(shardBlob);
      return {
        sha256,
        file: {
          id: `drive_${slot}_retry_ok`,
          name: filename,
          mimeType,
          sizeBytes: shardBlob.size,
          modifiedTime: '2026-12-22T00:01:00Z',
          sha256,
        },
      };
    },
  });

  assert.equal(retryRun.manifest.status, 'completed');
  assert.equal(retryRun.uploadedCount, 1);
  assert.equal(retryRun.skippedCount, 2);
  assert.equal(retryRun.failedCount, 0);
  // Previously completed shards MUST retain original Drive file IDs and never re-upload
  assert.equal(retryRun.manifest.shards[0].driveFileId, shard0IdBefore);
  assert.equal(retryRun.manifest.shards[2].driveFileId, shard2IdBefore);
  assert.equal(uploadedBySeq.get(retryRun.manifest.shards[0].filename), 1);
  assert.equal(uploadedBySeq.get(retryRun.manifest.shards[2].filename), 1);
  assert.equal(uploadedBySeq.get(retryRun.manifest.shards[1].filename), 2); // 1 failed + 1 retry
});
