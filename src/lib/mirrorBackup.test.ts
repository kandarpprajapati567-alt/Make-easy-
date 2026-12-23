import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { DriveAccountSlot } from './firebaseAuth';
import type { AllocationStrategy, DatasetShard, SavedModel, StorageAccount } from '../types';
import { pickTargetAccount } from './storageDb';
import {
  backupModelBeforeUpgrade,
  getBackupTargetSlot,
  mergeCloudIndexEntries,
  serializeModelBackupArtifact,
  verifyBackupCopy,
  type BackupSlotUploadFn,
} from './mirrorBackup';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);

function makeSampleModel(overrides: Partial<SavedModel> = {}): SavedModel {
  return {
    id: 'model_base_1',
    name: 'Solar MiniGPT',
    architecture: 'transformer',
    topic: 'Solar Energy',
    version: 1,
    createdAt: '2026-12-20T00:00:00Z',
    assignedAccountId: 'acc_a',
    sizeBytes: 4096,
    parameterCount: 1200,
    vocabSize: 3,
    contextLen: 16,
    embedDim: 32,
    hiddenDim: 64,
    finalLoss: 0.42,
    finalPerplexity: 1.52,
    trainingSteps: 40,
    epochsCompleted: 5,
    datasetFactCount: 12,
    datasetWordCount: 120,
    sampleOutputs: ['solar energy powers panels'],
    citations: [],
    tokenizer: {
      vocab: ['<pad>', 'solar', 'energy'],
      bosToken: '<bos>',
      eosToken: '<eos>',
      unkToken: '<unk>',
    },
    weights: {
      architecture: 'transformer',
      vocabSize: 3,
      contextLen: 16,
      embedDim: 32,
      hiddenDim: 64,
      arrays: { w1: [0.1, -0.2, 0.3] },
    },
    lossHistory: [{ step: 1, epoch: 1, loss: 1.2, perplexity: 3.32, valLoss: 1.3 }],
    roundHistory: [],
    ...overrides,
  };
}

test('1-3. Global mirror-backup strategy removed; normal uploads/saves/Sync All never mirror', () => {
  const appSource = readFileSync(resolve('src/App.tsx'), 'utf-8');
  const storageViewSource = readFileSync(resolve('src/components/StorageView.tsx'), 'utf-8');
  const storageDbSource = readFileSync(resolve('src/lib/storageDb.ts'), 'utf-8');
  const typesSource = readFileSync(resolve('src/types.ts'), 'utf-8');

  // AllocationStrategy strictly excludes 'mirror-backup'
  assert.match(typesSource, /export type AllocationStrategy\s*=\s*'auto-shard'\s*\|\s*'fill-primary'/);
  assert.doesNotMatch(typesSource, /mirror-backup/);

  // Storage UI does not offer a global mirror-backup option
  assert.doesNotMatch(storageViewSource, /value="mirror-backup"/);
  assert.match(storageViewSource, /value="auto-shard"/);
  assert.match(storageViewSource, /value="fill-primary"/);

  // Legacy persisted 'mirror-backup' strategy is normalized safely to 'auto-shard'
  assert.match(storageDbSource, /rawStrat === 'fill-primary' \? 'fill-primary' : 'auto-shard'/);

  // Normal uploads, model saves, dataset uploads, and Sync All must NOT invoke backupModelBeforeUpgrade
  assert.equal(
    (appSource.match(/backupModelBeforeUpgrade\(/g) || []).length,
    1,
    'backupModelBeforeUpgrade should only be invoked from the dedicated upgrade handler'
  );
  assert.doesNotMatch(appSource, /uploadWithMirrorBackup/);
  assert.doesNotMatch(appSource, /mirrorExistingPrimaryEntry/);

  // Confirm backupModelBeforeUpgrade is called inside handleBackupModelBeforeUpgrade only
  const handlerStart = appSource.indexOf('const handleBackupModelBeforeUpgrade');
  assert.ok(handlerStart >= 0, 'handleBackupModelBeforeUpgrade must exist');
  const callIdx = appSource.indexOf('backupModelBeforeUpgrade(');
  assert.ok(callIdx > handlerStart, 'backupModelBeforeUpgrade must live inside handleBackupModelBeforeUpgrade');
});

test('8. New model creation never shows or triggers backup', () => {
  const autoLoopSource = readFileSync(resolve('src/components/AutoLoopStudio.tsx'), 'utf-8');
  const appSource = readFileSync(resolve('src/App.tsx'), 'utf-8');

  // Backup checkbox & call are gated strictly by existing baseModelId (not fresh models)
  assert.match(autoLoopSource, /const selectedUpgradeModel = baseModelId/);
  assert.match(autoLoopSource, /if \(!cfg\.baseModelId \|\| !backupBeforeUpgrade \|\| skipBackup \|\| !onBackupModelBeforeUpgrade\)/);
  assert.match(autoLoopSource, /\{selectedUpgradeModel && \(/);

  // In App.tsx, handleStartAutoLoop never calls backup automatically
  const loopStart = appSource.indexOf('const handleStartAutoLoop');
  const loopEnd = appSource.indexOf('const handleStopAutoLoop', loopStart);
  const loopBody = appSource.slice(loopStart, loopEnd > loopStart ? loopEnd : loopStart + 4000);
  assert.doesNotMatch(loopBody, /backupModelBeforeUpgrade/);
  assert.doesNotMatch(loopBody, /handleBackupModelBeforeUpgrade/);
});

test('9a. Model upgrade backup uploads full recoverable artifact to both connected Drive accounts and verifies SHA-256 + size', async () => {
  const model = makeSampleModel({ version: 2 });
  const calls: Array<{ slot: DriveAccountSlot; filename: string; bytesLen: number }> = [];

  const uploadFn: BackupSlotUploadFn = async (slot, filename, data, mimeType) => {
    const bytesLen = data instanceof Uint8Array ? data.byteLength : data.size;
    calls.push({ slot, filename, bytesLen });
    return {
      sha256: SHA_A,
      file: {
        id: `drive_${slot}_upg_200`,
        name: filename,
        mimeType,
        sizeBytes: bytesLen,
        modifiedTime: '2026-12-22T00:00:00Z',
        sha256: SHA_A,
      },
    };
  };

  const { record, indexEntries } = await backupModelBeforeUpgrade({
    model,
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    uploadFn,
  });

  assert.equal(calls.length, 2);
  assert.equal(calls[0].slot, 'A');
  assert.equal(calls[1].slot, 'B');
  assert.equal(calls[0].filename, calls[1].filename);
  assert.match(calls[0].filename, /solar-minigpt-v2-upgrade-backup-.*\.json$/);

  assert.equal(record.status, 'completed');
  assert.equal(record.modelId, model.id);
  assert.equal(record.modelVersion, 2);
  assert.equal(record.targetUpgradeVersion, 3);
  assert.equal(record.primaryAccountSlot, 'A');
  assert.equal(record.backupAccountSlot, 'B');
  assert.equal(record.primaryDriveFileId, 'drive_A_upg_200');
  assert.equal(record.backupDriveFileId, 'drive_B_upg_200');
  assert.equal(record.sha256, SHA_A);
  assert.ok(record.verifiedAt);

  assert.equal(indexEntries.length, 2);
  const primaryEntry = indexEntries.find((e) => e.copyRole === 'primary')!;
  const backupEntry = indexEntries.find((e) => e.copyRole === 'backup')!;
  assert.equal(primaryEntry.associationId, `${model.id}@v2`);
  assert.equal(backupEntry.associationId, `${model.id}@v2`);
  assert.equal(backupEntry.originalFileId, primaryEntry.driveFileId);
  assert.equal(primaryEntry.backupStatus, 'completed');

  // Verify artifact JSON preserves complete weights, tokenizer, architecture, and version
  const serialized = serializeModelBackupArtifact(model);
  const parsed = JSON.parse(serialized.json);
  assert.equal(parsed.schema, 'modelfoundry-model-backup-v1');
  assert.equal(parsed.modelId, model.id);
  assert.equal(parsed.modelVersion, 2);
  assert.deepEqual(parsed.model.weights, model.weights);
  assert.deepEqual(parsed.model.tokenizer, model.tokenizer);
  assert.equal(parsed.model.embedDim, model.embedDim);

  // Subsequent backup produces a unique entry without overwriting previous backup history
  const merged = mergeCloudIndexEntries(indexEntries, [
    { ...primaryEntry, driveFileId: 'drive_A_upg_201', fileName: 'solar-minigpt-v2-upgrade-backup-later.json' },
  ]);
  assert.equal(merged.length, 3);
});

test('9b. Single connected account reports needs-second-account honestly without faking dual backup', async () => {
  const model = makeSampleModel();
  const calls: DriveAccountSlot[] = [];

  const { record, indexEntries } = await backupModelBeforeUpgrade({
    model,
    primarySlot: 'A',
    connectedSlots: ['A'],
    accountEmails: { A: 'a@example.com' },
    uploadFn: async (slot, filename, data, mimeType) => {
      calls.push(slot);
      const bytesLen = data instanceof Uint8Array ? data.byteLength : data.size;
      return {
        sha256: SHA_A,
        file: {
          id: 'drive_A_only_1',
          name: filename,
          mimeType,
          sizeBytes: bytesLen,
          modifiedTime: '2026-12-22T00:00:00Z',
          sha256: SHA_A,
        },
      };
    },
  });

  assert.deepEqual(calls, ['A']);
  assert.equal(record.status, 'needs-second-account');
  assert.equal(record.primaryDriveFileId, 'drive_A_only_1');
  assert.equal(record.backupDriveFileId, undefined);
  assert.match(record.error || '', /Account B/i);
  assert.equal(indexEntries.length, 1);
  assert.equal(indexEntries[0].backupStatus, 'needs-second-account');
  assert.equal(getBackupTargetSlot('A', ['A']), null);
  assert.equal(getBackupTargetSlot('A', ['A', 'B']), 'B');
});

test('10. Backup failure or checksum/size mismatch fails cleanly and preserves primary copy while blocking auto-upgrade', async () => {
  const model = makeSampleModel();

  // Case A: Secondary upload throws error
  const uploadErrRes = await backupModelBeforeUpgrade({
    model,
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    uploadFn: async (slot, filename, data, mimeType) => {
      if (slot === 'B') throw new Error('Account B quota exceeded');
      const bytesLen = data instanceof Uint8Array ? data.byteLength : data.size;
      return {
        sha256: SHA_A,
        file: {
          id: 'drive_A_safe_1',
          name: filename,
          mimeType,
          sizeBytes: bytesLen,
          modifiedTime: '2026-12-22T00:00:00Z',
          sha256: SHA_A,
        },
      };
    },
  });

  assert.equal(uploadErrRes.record.status, 'failed');
  assert.equal(uploadErrRes.record.primaryDriveFileId, 'drive_A_safe_1');
  assert.equal(uploadErrRes.record.backupDriveFileId, undefined);
  assert.match(uploadErrRes.record.error || '', /quota exceeded/i);
  assert.equal(uploadErrRes.indexEntries.length, 1);
  assert.equal(uploadErrRes.indexEntries[0].backupStatus, 'failed');

  // Case B: Checksum mismatch
  const hashMismatchRes = await backupModelBeforeUpgrade({
    model,
    primarySlot: 'A',
    connectedSlots: ['A', 'B'],
    accountEmails: { A: 'a@example.com', B: 'b@example.com' },
    uploadFn: async (slot, filename, data, mimeType) => {
      const bytesLen = data instanceof Uint8Array ? data.byteLength : data.size;
      const hash = slot === 'A' ? SHA_A : SHA_B;
      return {
        sha256: hash,
        file: {
          id: `drive_${slot}_badhash`,
          name: filename,
          mimeType,
          sizeBytes: bytesLen,
          modifiedTime: '2026-12-22T00:00:00Z',
          sha256: hash,
        },
      };
    },
  });
  assert.equal(hashMismatchRes.record.status, 'failed');
  assert.match(hashMismatchRes.record.error || '', /SHA-256/i);

  // Case C: Size mismatch & identical file ID rejection
  assert.equal(
    verifyBackupCopy({
      primaryFileId: 'p1',
      primarySha256: SHA_A,
      primarySizeBytes: 100,
      backupFile: { id: 'b1', name: 'x', mimeType: 'application/json', sizeBytes: 99, modifiedTime: '' },
      backupSha256: SHA_A,
    }).ok,
    false
  );
  assert.equal(
    verifyBackupCopy({
      primaryFileId: 'same_id',
      primarySha256: SHA_A,
      primarySizeBytes: 100,
      backupFile: { id: 'same_id', name: 'x', mimeType: 'application/json', sizeBytes: 100, modifiedTime: '' },
      backupSha256: SHA_A,
    }).ok,
    false
  );

  // Confirm UI blocks auto-upgrade until user chooses Retry Backup or Proceed Without Backup
  const autoLoopSource = readFileSync(resolve('src/components/AutoLoopStudio.tsx'), 'utf-8');
  assert.match(autoLoopSource, /if \(record\.status === 'completed'\)/);
  assert.match(autoLoopSource, /setUpgradeBackupFailure\(\{ record, pendingCfg: cfg \}\)/);
  assert.match(autoLoopSource, /Retry Backup/);
  assert.match(autoLoopSource, /Proceed Without Backup/);
});

test('11. Upgrading a model creates a new version record and preserves the previous version', () => {
  const appSource = readFileSync(resolve('src/App.tsx'), 'utf-8');
  const loopStart = appSource.indexOf('const handleStartAutoLoop');
  const loopEnd = appSource.indexOf('const handleStopAutoLoop', loopStart);
  const loopBody = appSource.slice(loopStart, loopEnd > loopStart ? loopEnd : loopStart + 8000);

  // Must create a brand-new model ID with parentModelId and version + 1 instead of overwriting baseModel
  assert.match(loopBody, /model_upg_/);
  assert.match(loopBody, /const upgradeTargetVersion = baseModel \? \(baseModel\.version \?\? 1\) \+ 1 : 1/);
  assert.match(loopBody, /id:\s*upgradeRunId/);
  assert.match(loopBody, /parentModelId:\s*baseModel\?\.id/);
  assert.match(loopBody, /version:\s*upgradeTargetVersion/);
  assert.match(loopBody, /return \[savedModel, \.\.\.prev\]/);
});

test('12. Existing fill-primary and auto-shard pickTargetAccount behaviors continue working', () => {
  const accounts: StorageAccount[] = [
    {
      id: 'acc_a',
      name: 'Account A',
      provider: 'Drive',
      role: 'Primary Active',
      capacityGb: 400,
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
      capacityGb: 400,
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
  const fillStrategy: AllocationStrategy = 'fill-primary';
  const shardStrategy: AllocationStrategy = 'auto-shard';

  assert.equal(pickTargetAccount(accounts, fillStrategy, shards, [])?.id, 'acc_a');
  assert.equal(pickTargetAccount(accounts, shardStrategy, shards, [])?.id, 'acc_b');
});
