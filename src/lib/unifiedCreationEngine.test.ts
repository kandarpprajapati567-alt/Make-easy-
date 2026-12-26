import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildUnifiedPhasedPlan,
  computeUnifiedOverallProgress,
  createInitialUnifiedRun,
  deriveAiNameFromDescription,
  evaluateUnifiedFeasibility,
  humanizeErrorMessage,
  selectDefaultArchitectureForModality,
  UNIFIED_MODALITIES,
  UNIFIED_STAGE_ORDER,
  updateUnifiedStage,
} from './unifiedCreationEngine';
import { WORKSPACE_BACKUP_KEYS } from './parallelAgentWorkflow';

test('supports all 5 beginner modalities and exact 8-stage pipeline order', () => {
  const mods = UNIFIED_MODALITIES.map((m) => m.id);
  assert.deepEqual(mods, ['text', 'image', 'audio', 'video', 'multimodal']);

  const stageIds = UNIFIED_STAGE_ORDER.map((s) => s.id);
  assert.deepEqual(stageIds, [
    'planning',
    'collecting',
    'validating',
    'architecture',
    'feasibility',
    'training',
    'evaluating',
    'improving',
  ]);
});

test('deriveAiNameFromDescription creates clean friendly names across modalities', () => {
  assert.equal(
    deriveAiNameFromDescription('Make a solar energy tutor for students', 'text'),
    'Solar Energy Tutor Text AI'
  );
  assert.equal(deriveAiNameFromDescription('', 'audio'), 'My Audio AI');
});

test('humanizeErrorMessage converts technical failures into simple beginner language', () => {
  assert.match(humanizeErrorMessage(new Error('Failed to fetch'), 'Text'), /Could not connect/i);
  assert.match(humanizeErrorMessage('ERR_CONNECTION_REFUSED'), /not connected yet.*saved/i);
  assert.match(humanizeErrorMessage('HTTP 401 unauthorized'), /access token/i);
  assert.match(humanizeErrorMessage('HTTP 429 rate limit exceeded'), /Too many requests/i);
  assert.match(humanizeErrorMessage('partial metadata warning'), /missing license or size/i);
  assert.match(humanizeErrorMessage('Not enough training text'), /Not enough clean text/i);
});

test('selectDefaultArchitectureForModality selects appropriate strategies for all 5 modalities', () => {
  const textChat = selectDefaultArchitectureForModality({
    modality: 'text',
    description: 'Hindi Hinglish chatbot assistant',
    gpuProfileId: 't4-16',
  });
  assert.equal(textChat.strategyId, 'text-lora-sft');
  assert.equal(textChat.executionMode, 'browser-and-gpu');

  const img = selectDefaultArchitectureForModality({
    modality: 'image',
    task: 'text-to-image',
    description: 'Generate cyberpunk city illustrations',
    gpuProfileId: 't4-16',
  });
  assert.equal(img.strategyId, 'image-sd15-lora');
  assert.equal(img.executionMode, 'colab-gpu-only');

  const imgCls = selectDefaultArchitectureForModality({
    modality: 'image',
    task: 'classification',
    description: 'Classify plant leaf photos',
    gpuProfileId: 't4-16',
  });
  assert.equal(imgCls.strategyId, 'image-cnn-scratch');

  const audGen = selectDefaultArchitectureForModality({
    modality: 'audio',
    task: 'text-to-audio',
    description: 'Relaxing lo-fi music generator',
    gpuProfileId: 't4-16',
  });
  assert.equal(audGen.strategyId, 'audio-musicgen-lora');
  assert.equal(audGen.executionMode, 'colab-gpu-only');

  const audTts = selectDefaultArchitectureForModality({
    modality: 'audio',
    task: 'voice-tts',
    description: 'Natural Hindi voice generator',
    gpuProfileId: 't4-16',
  });
  assert.equal(audTts.strategyId, 'audio-tts-finetune');

  const vidGen = selectDefaultArchitectureForModality({
    modality: 'video',
    task: 'text-to-video',
    description: 'Generate ocean sunset video clips',
    gpuProfileId: 't4-16',
  });
  assert.equal(vidGen.strategyId, 'video-animatediff-lora');

  const vidCog = selectDefaultArchitectureForModality({
    modality: 'video',
    task: 'text-to-video',
    description: 'High-res CogVideoX DiT generator',
    gpuProfileId: 'l4-24',
  });
  assert.equal(vidCog.strategyId, 'video-cogvideox-lora');

  const mm = selectDefaultArchitectureForModality({
    modality: 'multimodal',
    description: 'Understand photos with captions',
    gpuProfileId: 't4-16',
  });
  assert.equal(mm.strategyId, 'multimodal-clip-joint');
});

test('evaluateUnifiedFeasibility reports real VRAM, storage, and time estimates', () => {
  const arch = selectDefaultArchitectureForModality({
    modality: 'text',
    description: 'Research Q&A tutor',
    gpuProfileId: 't4-16',
  });
  const feas = evaluateUnifiedFeasibility({
    architecture: arch,
    gpuProfileId: 't4-16',
    datasetItemCount: 400,
  });
  assert.ok(feas.vramRequiredGb > 0);
  assert.ok(feas.estimatedTimeText.length > 0);
  assert.ok(feas.estimatedStorageText.length > 0);
  assert.equal(feas.gpuProfileId, 't4-16');

  // Generative SD 1.5 LoRA should fit free T4, while CogVideoX-2B should be honestly blocked on T4
  const sdArch = selectDefaultArchitectureForModality({
    modality: 'image',
    task: 'text-to-image',
    description: 'Generate product photos',
    gpuProfileId: 't4-16',
  });
  const sdFeas = evaluateUnifiedFeasibility({
    architecture: sdArch,
    gpuProfileId: 't4-16',
    datasetItemCount: 200,
  });
  assert.equal(sdFeas.compatible, true);
  assert.ok(sdFeas.vramRequiredGb >= 5 && sdFeas.vramRequiredGb <= 15);

  const cogArch = selectDefaultArchitectureForModality({
    modality: 'video',
    task: 'text-to-video',
    description: 'High-res CogVideoX DiT generator',
    gpuProfileId: 'l4-24',
  });
  const cogOnT4 = evaluateUnifiedFeasibility({
    architecture: cogArch,
    gpuProfileId: 't4-16',
    datasetItemCount: 200,
  });
  assert.equal(cogOnT4.compatible, false);
});

test('buildUnifiedPhasedPlan creates a real persistent resumable plan and backup keys include unifiedCreationRuns', () => {
  const arch = selectDefaultArchitectureForModality({
    modality: 'image',
    description: 'Solar panel defect detector',
    gpuProfileId: 't4-16',
  });
  const plan = buildUnifiedPhasedPlan({
    aiName: 'Solar Panel Image AI',
    architecture: arch,
    gpuProfileId: 't4-16',
    datasetLabel: 'solar panel images',
    itemCount: 12,
  });
  assert.equal(plan.config.modality, 'image');
  assert.equal(plan.phases.length, arch.phaseCount);
  assert.ok(plan.phases.every((p) => p.status === 'pending'));
  assert.ok((WORKSPACE_BACKUP_KEYS as readonly string[]).includes('unifiedCreationRuns'));
});

test('computeUnifiedOverallProgress never reports 100% when stages are incomplete or need action', () => {
  let run = createInitialUnifiedRun({
    description: 'Wildlife audio recognizer',
    modality: 'audio',
    gpuProfileId: 't4-16',
  });
  assert.equal(computeUnifiedOverallProgress(run.stages), 0);

  run = updateUnifiedStage(run, 'planning', { status: 'completed', progress: 100 });
  run = updateUnifiedStage(run, 'collecting', { status: 'completed', progress: 100 });
  run = updateUnifiedStage(run, 'validating', { status: 'completed', progress: 100 });
  run = updateUnifiedStage(run, 'architecture', { status: 'completed', progress: 100 });
  run = updateUnifiedStage(run, 'feasibility', { status: 'completed', progress: 100 });
  run = updateUnifiedStage(run, 'training', { status: 'needs-action', progress: 15 });

  const pct = computeUnifiedOverallProgress(run.stages);
  assert.ok(pct > 50 && pct < 80, `Expected honest partial progress, got ${pct}%`);
});
