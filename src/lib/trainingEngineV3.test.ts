import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BpeTokenizer,
  SPECIAL_IDS,
  trainMultilingualByteBpe,
} from './bpeTokenizer';
import {
  assertEngineRunnable,
  listActiveEngines,
  listPlannedEngines,
} from './engineArchitecture';
import {
  compareExperiments,
  computeConfigHash,
  computeScheduledLr,
  createExperimentRecord,
  DEFAULT_MINIGPT_TRAIN_CONFIG,
  getNextModelVersion,
  updateExperimentFromPoll,
  validateGenerationConfig,
  validateMiniGptConfig,
} from './experimentTracker';
import { generateColabNotebook, generateGpuWorkerScript } from './gpuWorkerBridge';

test('bpeTokenizer v2 byte fallback: zero <UNK> across unseen Hindi, English, symbols & emojis', () => {
  // Train ONLY on tiny English corpus
  const art = trainMultilingualByteBpe(
    ['Solar panels convert sunlight into electricity in India.'],
    512
  );
  assert.equal(art.format, 'modelfoundry-bpe-v2');
  assert.equal(art.byteFallback, true);
  assert.equal(art.vocab[SPECIAL_IDS.PAD], '<PAD>');
  assert.equal(art.vocab[SPECIAL_IDS.UNK], '<UNK>');
  assert.equal(art.vocab[SPECIAL_IDS.BOS], '<BOS>');
  assert.equal(art.vocab[SPECIAL_IDS.EOS], '<EOS>');

  const tok = BpeTokenizer.fromJSON(art);
  const unseenMultilingual = 'सौर ऊर्जा (Solar energy) 2026! ⚡ भारत';
  const ids = tok.encode(unseenMultilingual, { addBos: true, addEos: true });
  const contentIds = ids.slice(1, -1);
  assert.equal(contentIds.includes(SPECIAL_IDS.UNK), false, 'Byte-fallback BPE must emit zero <UNK>');
  assert.equal(tok.decode(ids, true), unseenMultilingual);

  assert.throws(() => {
    BpeTokenizer.fromJSON({ ...art, fingerprint: 'bpe_tampered' });
  }, /mismatch/i);
});

test('engineArchitecture: cleanly separates active engines from Colab-only/planned generation modules', () => {
  const active = listActiveEngines();
  const planned = listPlannedEngines();
  assert.ok(active.some((e) => e.id === 'text-minigpt-scratch'));
  assert.ok(active.some((e) => e.id === 'text-lora-qlora'));
  assert.ok(active.some((e) => e.id === 'image-classifier'));
  assert.ok(active.some((e) => e.id === 'audio-classifier'));
  assert.ok(active.some((e) => e.id === 'video-action-classifier'));
  assert.ok(active.some((e) => e.id === 'multimodal-clip'));

  assert.ok(planned.some((e) => e.modality === 'image-diffusion' && !e.implemented));
  assert.ok(planned.some((e) => e.modality === 'video-generation' && !e.implemented));
  assert.ok(planned.some((e) => e.modality === 'audio-generation' && !e.implemented));

  assert.equal(assertEngineRunnable('text-minigpt-scratch').implemented, true);
  assert.equal(assertEngineRunnable('image-classifier').implemented, true);
  assert.equal(assertEngineRunnable('audio-classifier').implemented, true);
  assert.equal(assertEngineRunnable('video-action-classifier').implemented, true);
  assert.equal(assertEngineRunnable('multimodal-clip').implemented, true);
  assert.throws(() => assertEngineRunnable('image-diffusion'), /not implemented/i);
  assert.throws(() => assertEngineRunnable('video-generation'), /not implemented/i);
  assert.throws(() => assertEngineRunnable('audio-generation'), /not implemented/i);
});

test('experimentTracker: validates MiniGPT config, deterministic hashes, versioning, and comparisons', () => {
  assert.equal(validateMiniGptConfig(DEFAULT_MINIGPT_TRAIN_CONFIG).valid, true);
  const bad = validateMiniGptConfig({
    ...DEFAULT_MINIGPT_TRAIN_CONFIG,
    embedDim: 193,
    nHeads: 6,
    nKvHeads: 4,
    vocabSize: 128,
    dropout: 0.9,
  });
  assert.equal(bad.valid, false);
  assert.ok(bad.errors.length >= 4);

  const h1 = computeConfigHash(DEFAULT_MINIGPT_TRAIN_CONFIG);
  const h2 = computeConfigHash({ ...DEFAULT_MINIGPT_TRAIN_CONFIG });
  const h3 = computeConfigHash({ ...DEFAULT_MINIGPT_TRAIN_CONFIG, seed: 99 });
  assert.equal(h1, h2);
  assert.notEqual(h1, h3);

  const exp1 = createExperimentRecord({
    modelName: 'SolarMini',
    engineId: 'text-minigpt-scratch',
    config: DEFAULT_MINIGPT_TRAIN_CONFIG,
    datasetTexts: ['Solar energy is renewable.'],
    datasetWords: 4,
    existing: [],
  });
  assert.equal(exp1.modelVersion, 1);
  const exp1Done = updateExperimentFromPoll(exp1, {
    status: 'completed',
    trainLoss: 1.5,
    valLoss: 2.1,
    bestValLoss: 2.0,
    valTop1Accuracy: 62.5,
  });
  assert.equal(exp1Done.overfitGap, 0.6);
  assert.ok((exp1Done.valPerplexity ?? 0) > 1);

  assert.equal(getNextModelVersion([exp1Done], 'solarmini'), 2);
  const exp2 = createExperimentRecord({
    modelName: 'SolarMini',
    engineId: 'text-minigpt-scratch',
    config: { ...DEFAULT_MINIGPT_TRAIN_CONFIG, dropout: 0.15 },
    datasetTexts: ['Solar energy is renewable.'],
    datasetWords: 4,
    existing: [exp1Done],
  });
  const exp2Done = updateExperimentFromPoll(exp2, {
    status: 'completed',
    trainLoss: 1.6,
    valLoss: 1.8,
    bestValLoss: 1.75,
  });
  const cmp = compareExperiments(exp1Done, exp2Done);
  assert.equal(cmp.valLossDelta, -0.25);
  assert.equal(cmp.winner, 'SolarMini v2');
});

test('experimentTracker: LR schedulers and generation sampling config clamping', () => {
  // Warmup
  const lr0 = computeScheduledLr(0, 100, 1e-3, 10, 'cosine', 0.1);
  const lr9 = computeScheduledLr(9, 100, 1e-3, 10, 'cosine', 0.1);
  const lrEnd = computeScheduledLr(100, 100, 1e-3, 10, 'cosine', 0.1);
  assert.ok(lr0 < lr9);
  assert.ok(Math.abs(lr9 - 1e-3) < 1e-6);
  assert.ok(Math.abs(lrEnd - 1e-4) < 1e-6);

  const linMid = computeScheduledLr(55, 100, 1e-3, 10, 'linear', 0.1);
  assert.ok(linMid > 1e-4 && linMid < 1e-3);
  assert.equal(computeScheduledLr(50, 100, 1e-3, 0, 'constant', 0.1), 1e-3);

  const clamped = validateGenerationConfig({
    temperature: 99,
    topK: -5,
    topP: 0.001,
    repetitionPenalty: 5,
    maxTokens: 9999,
  });
  assert.equal(clamped.temperature, 2.0);
  assert.equal(clamped.topK, 0);
  assert.equal(clamped.topP, 0.05);
  assert.equal(clamped.repetitionPenalty, 2.0);
  assert.equal(clamped.maxTokens, 512);
});

test('worker v3 script and Colab notebook expose full epochs, v3 checkpoints, resume, and top-p sampling', () => {
  const py = generateGpuWorkerScript();
  assert.ok(py.startsWith('#!/usr/bin/env python3'));
  for (const marker of [
    'modelfoundry-bpe-v2',
    'modelfoundry-ckpt-v3',
    'rng_cuda',
    'rng_python',
    'build_epoch_windows',
    'eval_full_split',
    'build_adamw',
    'safe_resolve_artifact',
    '@app.post("/jobs/resume")',
    '@app.post("/models/load")',
    '@app.get("/checkpoints")',
    '@app.get("/experiments")',
    'top_p',
    'repetition_penalty',
  ]) {
    assert.ok(py.includes(marker), `Worker v3 script missing ${marker}`);
  }
  const nb = JSON.parse(generateColabNotebook()) as { cells: Array<{ cell_type: string; source: string[] }> };
  const code = nb.cells.map((c) => c.source.join('')).join('\n');
  assert.ok(code.includes('modelfoundry-ckpt-v3'));
  assert.ok(code.includes('%%writefile modelfoundry_worker.py'));
});
