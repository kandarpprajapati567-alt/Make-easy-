import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createUncheckedGpuHealth,
  deriveActionModelStatus,
  deriveGpuWorkerBadge,
  deriveModelExecutionStatus,
  MODALITY_TASK_OPTIONS,
} from './workspaceStatus';
import type { SavedModel } from '../types';
import type { SavedActionModel } from './actionEngine';
import type { PhasedTrainingPlan } from './phasedTrainingEngine';
import { createPhasedTrainingPlan } from './phasedTrainingEngine';

function makeBaseTextModel(overrides: Partial<SavedModel> = {}): SavedModel {
  return {
    id: 'm_test_1',
    name: 'Test Solar AI',
    topic: 'Solar Energy',
    architecture: 'mlp',
    parameterCount: 12000,
    vocabSize: 128,
    contextLen: 4,
    embedDim: 16,
    hiddenDim: 32,
    finalLoss: 0,
    finalPerplexity: 0,
    trainingSteps: 0,
    epochsCompleted: 0,
    datasetFactCount: 0,
    datasetWordCount: 0,
    sizeBytes: 1024,
    assignedAccountId: 'acc_1',
    createdAt: '2026-01-01T00:00:00.000Z',
    lossHistory: [],
    sampleOutputs: [],
    tokenizer: { vocab: ['<bos>', '<eos>', '<unk>'], bosToken: '<bos>', eosToken: '<eos>', unkToken: '<unk>' },
    weights: { architecture: 'mlp', vocabSize: 128, contextLen: 4, embedDim: 16, hiddenDim: 32, arrays: {} },
    citations: [],
    ...overrides,
  };
}

test('GPU worker is never marked connected without a successful live health check', () => {
  const unchecked = createUncheckedGpuHealth('http://localhost:8787');
  assert.equal(deriveGpuWorkerBadge(unchecked).isConnected, false);
  assert.equal(deriveGpuWorkerBadge(unchecked).label, 'Not Verified');

  const forgedConnected = {
    ...unchecked,
    status: 'connected' as const,
    lastSuccessfulHealthCheckAt: null,
    info: { online: true, device: 'cuda', gpuName: 'Tesla T4' },
  };
  assert.equal(deriveGpuWorkerBadge(forgedConnected).isConnected, false);

  const verified = {
    ...unchecked,
    status: 'connected' as const,
    lastCheckedAt: '2026-12-23T00:00:00.000Z',
    lastSuccessfulHealthCheckAt: '2026-12-23T00:00:00.000Z',
    info: { online: true, device: 'cuda', gpuName: 'Tesla T4', vramGb: 15 },
  };
  const badge = deriveGpuWorkerBadge(verified);
  assert.equal(badge.isConnected, true);
  assert.equal(badge.label, 'Connected');
  assert.match(badge.detail, /Tesla T4/);

  const offline = {
    ...unchecked,
    status: 'offline' as const,
    error: 'Connection refused',
  };
  assert.equal(deriveGpuWorkerBadge(offline).isConnected, false);
  assert.equal(deriveGpuWorkerBadge(offline).label, 'Offline');
});

test('deriveModelExecutionStatus never marks an untrained or unevaluated model Completed', () => {
  const emptyModel = makeBaseTextModel();
  const status = deriveModelExecutionStatus({
    model: emptyModel,
    phasedPlans: [],
    unifiedRuns: [],
    modelSnapshots: [],
    modelBackups: [],
  });
  assert.equal(status.status, 'pending');
  assert.equal(status.progressPct, 0);
  assert.equal(status.checkpointVerified, false);

  const trainedNoEval = makeBaseTextModel({
    trainingSteps: 40,
    weights: { architecture: 'mlp', vocabSize: 128, contextLen: 4, embedDim: 16, hiddenDim: 32, arrays: { emb: [0.1, 0.2] } },
  });
  const noEvalStatus = deriveModelExecutionStatus({
    model: trainedNoEval,
    phasedPlans: [],
    unifiedRuns: [],
    modelSnapshots: [],
    modelBackups: [],
  });
  assert.equal(noEvalStatus.status, 'pending');
  assert.equal(noEvalStatus.hasEvaluation, false);
  assert.equal(noEvalStatus.checkpointVerified, false);
});

test('deriveModelExecutionStatus reports Running, Paused, Failed, and Completed accurately from phased plans', () => {
  const model = makeBaseTextModel({ trainingSteps: 40, valLoss: 1.42 });
  const basePlan: PhasedTrainingPlan = createPhasedTrainingPlan({
    name: `${model.name} — Phased Plan`,
    config: {
      modality: 'text',
      strategyId: 'text-lora-sft',
      gpuProfileId: 't4-16',
      totalEpochs: 4,
      stepsPerEpoch: 20,
      batchSize: 4,
      baseLearningRate: 0.0002,
      lrDecayPerPhase: 0.9,
      contextLen: 128,
      embedDim: 128,
      hiddenDim: 256,
      nLayers: 4,
      nHeads: 4,
      vocabSize: 1024,
      numClasses: 10,
      imageSize: 64,
      numFrames: 8,
      melBands: 64,
      embedDimMm: 128,
    },
    phaseCount: 2,
    datasetRef: { id: 'ds1', label: 'solar', kind: 'corpus-facts', itemCount: 20, wordOrTokenEstimate: 200 },
    autoRunSequential: false,
    keepAllCheckpoints: true,
  });

  const runningPlan: PhasedTrainingPlan = {
    ...basePlan,
    status: 'running',
    phases: [
      {
        ...basePlan.phases[0],
        status: 'completed',
        checkpointRef: {
          filename: 'phase1.pt',
          savedAt: '2026-01-01T00:00:00.000Z',
          modality: 'text',
          epochCompleted: 2,
          globalStepCompleted: 40,
          sha256: 'abc123',
        },
      },
      { ...basePlan.phases[1], status: 'running' },
    ],
  };
  const runningStatus = deriveModelExecutionStatus({
    model,
    phasedPlans: [runningPlan],
    unifiedRuns: [],
    modelSnapshots: [],
    modelBackups: [],
  });
  assert.equal(runningStatus.status, 'running');
  assert.equal(runningStatus.progressPct, 50);
  assert.equal(runningStatus.checkpointVerified, true);

  const pausedPlan: PhasedTrainingPlan = {
    ...basePlan,
    status: 'paused',
    phases: [
      { ...basePlan.phases[0], status: 'completed' },
      { ...basePlan.phases[1], status: 'paused' },
    ],
  };
  assert.equal(
    deriveModelExecutionStatus({ model, phasedPlans: [pausedPlan], unifiedRuns: [], modelSnapshots: [], modelBackups: [] }).status,
    'paused'
  );

  const failedPlan: PhasedTrainingPlan = {
    ...basePlan,
    status: 'failed',
    phases: [
      { ...basePlan.phases[0], status: 'failed' },
      { ...basePlan.phases[1], status: 'pending' },
    ],
  };
  assert.equal(
    deriveModelExecutionStatus({ model, phasedPlans: [failedPlan], unifiedRuns: [], modelSnapshots: [], modelBackups: [] }).status,
    'failed'
  );
});

test('deriveActionModelStatus and modality task options work across all 5 modalities', () => {
  const actionModel: SavedActionModel = {
    id: 'act_1',
    kind: 'action',
    name: 'Helper',
    description: 'test',
    actions: [],
    weights: { vocab: [], actionIds: [], hiddenDim: 1, w1: [], b1: [], w2: [], b2: [] },
    parameterCount: 100,
    finalLoss: 0.2,
    trainingAccuracy: 90,
    validationAccuracy: 85,
    trainingSteps: 50,
    exampleCount: 10,
    lossHistory: [],
    assignedAccountId: 'acc_1',
    sizeBytes: 100,
    createdAt: '2026-01-01T00:00:00.000Z',
  };
  assert.equal(deriveActionModelStatus(actionModel).status, 'completed');
  assert.equal(deriveActionModelStatus({ ...actionModel, validationAccuracy: undefined }).status, 'pending');

  for (const mod of ['text', 'image', 'audio', 'video', 'multimodal'] as const) {
    assert.ok(MODALITY_TASK_OPTIONS[mod].length >= 2);
  }
  assert.equal(MODALITY_TASK_OPTIONS.image[0].id, 'text-to-image');
  assert.equal(MODALITY_TASK_OPTIONS.audio[0].id, 'text-to-audio');
  assert.equal(MODALITY_TASK_OPTIONS.video[0].id, 'text-to-video');
  assert.equal(MODALITY_TASK_OPTIONS.multimodal[0].id, 'text-image-gen');
});

test('parseColabConnectionSnippet extracts Tunnel URL and Access Token from Colab output', async () => {
  const { parseColabConnectionSnippet } = await import('./workspaceStatus');
  const colabBanner = `
========================================================================
MODELFOUNDRY SECURED COLAB GPU WORKER IS LIVE!
Tunnel URL:   https://calm-river-1234.trycloudflare.com
Access Token: mf_0123456789abcdef0123456789abcdef
Paste BOTH into ModelFoundry -> Training & GPU -> Connect Worker.
========================================================================`;
  const parsed = parseColabConnectionSnippet(colabBanner);
  assert.equal(parsed.url, 'https://calm-river-1234.trycloudflare.com');
  assert.equal(parsed.token, 'mf_0123456789abcdef0123456789abcdef');

  const urlOnly = parseColabConnectionSnippet('https://fast-gpu-99.trycloudflare.com/');
  assert.equal(urlOnly.url, 'https://fast-gpu-99.trycloudflare.com');
  assert.equal(urlOnly.token, null);
});
