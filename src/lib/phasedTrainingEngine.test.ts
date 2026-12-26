import test from 'node:test';
import assert from 'node:assert/strict';
import {
  canStartPhase,
  createPhasedTrainingPlan,
  estimatePhasedResources,
  exportPhasedPlanManifest,
  getStrategiesForModality,
  preparePhaseDispatchPayload,
  recordPhaseCompleted,
  recordPhaseFailed,
  recordPhasePaused,
  recordPhaseStarted,
  recoverInterruptedPlans,
  type PhasedModality,
} from './phasedTrainingEngine';
import { buildMultimodalWorkerPythonAddon } from './multimodalWorkerTemplate';
import { WORKSPACE_BACKUP_KEYS } from './parallelAgentWorkflow';

const MODALITIES: PhasedModality[] = ['text', 'image', 'audio', 'video', 'multimodal'];

test('phasedTrainingEngine: creates valid configurable plans across all 5 modalities', () => {
  for (const modality of MODALITIES) {
    const strategies = getStrategiesForModality(modality);
    assert.ok(strategies.length >= 2, `Expected >=2 strategies for ${modality}`);
    const s = strategies[0];
    const plan = createPhasedTrainingPlan({
      name: `${modality} phased test`,
      phaseCount: 4,
      datasetRef: {
        id: `ds_${modality}`,
        label: `Dataset ${modality}`,
        kind: 'corpus-facts',
        itemCount: 120,
        hash: `hash_${modality}`,
      },
      config: {
        modality,
        strategyId: s.id,
        gpuProfileId: 't4-16',
        totalEpochs: 12,
        stepsPerEpoch: 20,
        batchSize: s.defaultBatchSize,
        baseLearningRate: s.defaultLearningRate,
        lrDecayPerPhase: s.defaultLrDecayPerPhase,
      },
    });
    assert.equal(plan.phaseCount, 4);
    assert.equal(plan.phases.length, 4);
    assert.equal(plan.totalTargetEpochs, 12);
    assert.equal(plan.totalTargetSteps, 240);
    assert.equal(plan.phases.reduce((sum, p) => sum + p.targetEpochs, 0), 12);
    assert.equal(plan.phases.reduce((sum, p) => sum + p.targetSteps, 0), 240);
    assert.ok(plan.phases[3].learningRate <= plan.phases[0].learningRate);
  }
});

test('phasedTrainingEngine: conservation of compute — splitting into phases never reduces total FLOPs or hours', () => {
  for (const modality of MODALITIES) {
    const s = getStrategiesForModality(modality)[0];
    const est1 = estimatePhasedResources({
      modality,
      strategyId: s.id,
      gpuProfileId: 't4-16',
      phaseCount: 1,
      totalEpochs: 16,
      stepsPerEpoch: 50,
      batchSize: s.defaultBatchSize,
      baseLearningRate: s.defaultLearningRate,
    });
    const est4 = estimatePhasedResources({
      modality,
      strategyId: s.id,
      gpuProfileId: 't4-16',
      phaseCount: 4,
      totalEpochs: 16,
      stepsPerEpoch: 50,
      batchSize: s.defaultBatchSize,
      baseLearningRate: s.defaultLearningRate,
    });
    const est8 = estimatePhasedResources({
      modality,
      strategyId: s.id,
      gpuProfileId: 't4-16',
      phaseCount: 8,
      totalEpochs: 16,
      stepsPerEpoch: 50,
      batchSize: s.defaultBatchSize,
      baseLearningRate: s.defaultLearningRate,
    });
    assert.equal(est4.unphasedTotalFlops, est1.unphasedTotalFlops);
    assert.equal(est8.unphasedTotalFlops, est1.unphasedTotalFlops);
    assert.ok(est4.totalHoursWithOverhead >= est4.unphasedTotalHours);
    assert.ok(est8.totalHoursWithOverhead >= est4.totalHoursWithOverhead);
    assert.match(est4.computeConservationNote, /does NOT reduce total compute/i);
  }
});

test('phasedTrainingEngine: enforces sequential checkpoint chaining and rejects placeholder completions', () => {
  let plan = createPhasedTrainingPlan({
    name: 'Strict Text Chain',
    phaseCount: 3,
    datasetRef: { id: 'ds1', label: 'Corpus', kind: 'corpus-facts', itemCount: 50, hash: 'h1' },
    config: {
      modality: 'text',
      strategyId: 'text-scratch-moderngpt',
      gpuProfileId: 't4-16',
      totalEpochs: 9,
      stepsPerEpoch: 10,
      batchSize: 8,
      baseLearningRate: 5e-4,
      lrDecayPerPhase: 0.9,
    },
  });

  // Phase 2 is strictly blocked before Phase 1 completes
  assert.equal(canStartPhase(plan, 2).allowed, false);
  assert.equal(canStartPhase(plan, 1).allowed, true);

  // Phase 1 dispatches /train (fresh)
  const d1 = preparePhaseDispatchPayload(plan, 1, '{"statement":"hi"}');
  assert.equal(d1.endpoint, '/train');
  assert.equal(d1.resumeFrom, null);

  plan = recordPhaseStarted(plan, 1, 'job_p1', null);

  // Zero-step completion MUST throw
  assert.throws(() =>
    recordPhaseCompleted(plan, 1, {
      actualEpochsCompleted: 0,
      actualStepsCompleted: 0,
      finalTrainLoss: 1.5,
      elapsedSec: 12,
      checkpointRef: {
        filename: 'mf_p1.pt',
        savedAt: new Date().toISOString(),
        modality: 'text',
        epochCompleted: 0,
        globalStepCompleted: 0,
      },
    })
  );

  // Missing checkpoint filename MUST throw
  assert.throws(() =>
    recordPhaseCompleted(plan, 1, {
      actualEpochsCompleted: 3,
      actualStepsCompleted: 30,
      finalTrainLoss: 1.5,
      elapsedSec: 12,
      checkpointRef: {
        filename: '',
        savedAt: new Date().toISOString(),
        modality: 'text',
        epochCompleted: 3,
        globalStepCompleted: 30,
      },
    })
  );

  // Modality mismatch MUST throw
  assert.throws(() =>
    recordPhaseCompleted(plan, 1, {
      actualEpochsCompleted: 3,
      actualStepsCompleted: 30,
      finalTrainLoss: 1.5,
      elapsedSec: 12,
      checkpointRef: {
        filename: 'mf_img_p1.pt',
        savedAt: new Date().toISOString(),
        modality: 'image',
        epochCompleted: 3,
        globalStepCompleted: 30,
      },
    })
  );

  // Genuine completion unlocks Phase 2 and chains exact checkpoint into /jobs/resume
  plan = recordPhaseCompleted(plan, 1, {
    actualEpochsCompleted: 3,
    actualStepsCompleted: 30,
    finalTrainLoss: 1.42,
    finalValLoss: 1.51,
    elapsedSec: 45,
    checkpointRef: {
      filename: 'mf_text_p1_job_p1.pt',
      sha256: 'abc123def456',
      savedAt: new Date().toISOString(),
      modality: 'text',
      epochCompleted: 3,
      globalStepCompleted: 30,
    },
  });

  assert.equal(plan.currentPhaseNumber, 2);
  assert.equal(plan.cumulativeCompletedSteps, 30);
  const d2 = preparePhaseDispatchPayload(plan, 2, '{"statement":"hi"}');
  assert.equal(d2.endpoint, '/jobs/resume');
  assert.equal(d2.resumeFrom, 'mf_text_p1_job_p1.pt');
});

test('phasedTrainingEngine: multimodal phase chaining + pause/resume + multi-day recovery roundtrip', () => {
  let plan = createPhasedTrainingPlan({
    name: 'Vision MultiDay',
    phaseCount: 2,
    datasetRef: { id: 'media1', label: 'Solar Images', kind: 'media-pack', itemCount: 24, hash: 'h_img' },
    config: {
      modality: 'image',
      strategyId: 'image-cnn-scratch',
      gpuProfileId: 't4-16',
      totalEpochs: 10,
      stepsPerEpoch: 4,
      batchSize: 8,
      baseLearningRate: 1e-3,
      lrDecayPerPhase: 0.85,
      imageSize: 64,
      numClasses: 4,
    },
  });

  plan = recordPhaseStarted(plan, 1, 'img_001', null);
  plan = recordPhasePaused(plan, 1, 'Day 1 pause');
  assert.equal(plan.status, 'paused');

  // Re-start and complete Phase 1
  plan = recordPhaseStarted(plan, 1, 'img_002', null);
  plan = recordPhaseCompleted(plan, 1, {
    actualEpochsCompleted: 5,
    actualStepsCompleted: 5,
    finalTrainLoss: 0.88,
    elapsedSec: 20,
    checkpointRef: {
      filename: 'mf_image_p1_img_002.pt',
      sha256: 'deadbeef01',
      savedAt: new Date().toISOString(),
      modality: 'image',
      epochCompleted: 5,
      globalStepCompleted: 5,
    },
  });

  // Start Phase 2 and verify exact checkpoint passed
  const d2 = preparePhaseDispatchPayload(plan, 2, '');
  assert.equal(d2.endpoint, '/multimodal/train');
  if (d2.endpoint === '/multimodal/train') {
    assert.equal(d2.payload.resumeCheckpointFilename, 'mf_image_p1_img_002.pt');
    assert.equal(d2.payload.phaseNumber, 2);
    assert.equal(d2.payload.datasetHash, 'h_img');
  }

  // Simulate multi-day browser crash while Phase 2 is running
  plan = recordPhaseStarted(plan, 2, 'img_003', 'mf_image_p1_img_002.pt');
  const serialized = JSON.stringify([plan]);
  const reloaded = recoverInterruptedPlans(JSON.parse(serialized));
  assert.equal(reloaded[0].status, 'interrupted');
  assert.equal(reloaded[0].phases[1].status, 'interrupted');
  assert.equal(reloaded[0].phases[0].status, 'completed');
  assert.equal(reloaded[0].latestCheckpoint?.filename, 'mf_image_p1_img_002.pt');

  // Export JSON contains no secrets
  const manifest = exportPhasedPlanManifest(reloaded[0]);
  assert.ok(manifest.includes('mf_image_p1_img_002.pt'));
  assert.ok(manifest.includes('zero API keys'));

  // Failure helper keeps recovery path intact
  const failed = recordPhaseFailed(reloaded[0], 2, 'OOM');
  assert.equal(failed.phases[1].error, 'OOM');
});

test('multimodal worker addon v4.1 supports resumable v5 checkpoints and phased plans persist in backups', () => {
  const py = buildMultimodalWorkerPythonAddon();
  assert.match(py, /resumeCheckpointFilename/);
  assert.match(py, /optimizer_state/);
  assert.match(py, /phaseNumber/);
  assert.match(py, /Checkpoint modality mismatch/);
  assert.match(py, /modelfoundry-\{req\.modality\}-pt-v5/);
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('phasedPlans'));
});
