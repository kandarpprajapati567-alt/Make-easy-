import test from 'node:test';
import assert from 'node:assert/strict';
import {
  escapeHtml,
  generateWorkerAccessToken,
  isAllowedHfBaseModel,
  isValidWorkerToken,
  MemoryRateLimiter,
  computeSha256Hex,
} from './security';
import {
  ARCHITECTURE_PRESETS,
  computeModernTransformerParams,
  estimateTrainingFeasibility,
  GPU_HARDWARE_PROFILES,
  type ModelArchitectureConfig,
} from './modelScaling';
import {
  BpeTokenizer,
  SPECIAL_IDS,
  trainBpeTokenizer,
} from './bpeTokenizer';
import {
  assignDeterministicSplit,
  detectLanguage,
  processDatasetPipeline,
  redactPii,
} from './dataEngine';
import {
  ingestDocumentToChunks,
  searchRagMemory,
} from './ragMemory';
import {
  buildStructuredPlan,
  executePlanStep,
  runAgentPlan,
  TOOL_REGISTRY,
} from './agentPlatform';
import {
  computeTransparentEvalScore,
  measureRepetitionRatio,
} from './evalLab';
import {
  classifyAssetCategory,
  findDuplicateBySha256,
  selectBestDriveAccount,
  type CloudFileIndexEntry,
} from './googleDrive';
import type { VerifiedFact } from '../types';

test('security: rate limiter, HF allowlist, CSPRNG token & HTML escaping', async () => {
  const limiter = new MemoryRateLimiter(2, 60_000);
  assert.equal(limiter.check('1.2.3.4').allowed, true);
  assert.equal(limiter.check('1.2.3.4').allowed, true);
  assert.equal(limiter.check('1.2.3.4').allowed, false);

  assert.equal(isAllowedHfBaseModel('Qwen/Qwen2.5-0.5B-Instruct'), true);
  assert.equal(isAllowedHfBaseModel('evil-org/arbitrary-code-model'), false);

  const tok = generateWorkerAccessToken();
  assert.match(tok, /^mf_[0-9a-f]{48}$/);
  assert.equal(isValidWorkerToken(tok), true);
  assert.equal(isValidWorkerToken('wrong_token'), false);

  assert.equal(escapeHtml('<script>"x\'&'), '&lt;script&gt;&quot;x&#39;&amp;');
  const hash = await computeSha256Hex('modelfoundry');
  assert.equal(hash.length, 64);
});

test('modelScaling: Stage 1 fits T4 while Stage 4 2.7B scratch is honestly blocked on T4', () => {
  const t4 = GPU_HARDWARE_PROFILES.find((g) => g.id === 't4-16')!;
  const p5m = ARCHITECTURE_PRESETS.find((p) => p.id === 'mf-5m-smoke')!;
  const p27b = ARCHITECTURE_PRESETS.find((p) => p.id === 'mf-2.7b-blueprint')!;

  const cfg5m: ModelArchitectureConfig = {
    name: p5m.label,
    family: 'modern-decoder',
    contextLen: 256,
    vocabSize: 4096,
    nLayers: 6,
    nHeads: 8,
    nKvHeads: 4,
    embedDim: 256,
    hiddenDim: 768,
    tieEmbeddings: true,
    useRope: true,
    useRmsNorm: true,
    useSwiGlu: true,
    gradientCheckpointing: true,
    precision: 'fp16',
    microBatchSize: 8,
    gradAccumSteps: 2,
    learningRate: 6e-4,
    warmupSteps: 40,
    weightDecay: 0.01,
    maxSteps: 400,
    evalInterval: 50,
    checkpointInterval: 100,
    scheduler: 'cosine',
    trainingMethod: 'scratch',
  };
  const est5m = estimateTrainingFeasibility(cfg5m, t4, 50_000);
  assert.equal(est5m.compatible, true);
  assert.ok(est5m.parameterCount > 1_000_000);

  const cfg27b: ModelArchitectureConfig = {
    ...cfg5m,
    ...p27b.config,
    name: p27b.label,
    trainingMethod: 'scratch',
  };
  const est27b = estimateTrainingFeasibility(cfg27b, t4, 1_000_000);
  assert.equal(est27b.compatible, false);
  assert.ok(est27b.blockers.length > 0);
  assert.ok(est27b.alternatives.length > 0);
  assert.ok(computeModernTransformerParams(cfg27b) > 2_000_000_000);
});

test('bpeTokenizer: multilingual Hindi/English/mixed/punctuation + fingerprint verification', () => {
  const corpus = [
    'Solar energy produces clean electricity in India.',
    'सौर ऊर्जा स्वच्छ बिजली बनाती है।',
    'Solar ऊर्जा mix 2026! clean clean electricity electricity.',
    '',
  ];
  const artifact = trainBpeTokenizer(corpus, 256);
  assert.equal(artifact.vocab[SPECIAL_IDS.PAD], '<PAD>');
  assert.equal(artifact.vocab[SPECIAL_IDS.UNK], '<UNK>');
  assert.equal(artifact.vocab[SPECIAL_IDS.BOS], '<BOS>');
  assert.equal(artifact.vocab[SPECIAL_IDS.EOS], '<EOS>');

  const tok = BpeTokenizer.fromJSON(artifact);
  const sample = 'सौर ऊर्जा Solar 2026!';
  const ids = tok.encode(sample, { addBos: true, addEos: true });
  assert.equal(ids[0], SPECIAL_IDS.BOS);
  assert.equal(ids[ids.length - 1], SPECIAL_IDS.EOS);
  assert.equal(tok.decode(ids, true), sample);
  assert.equal(tok.encode('').length, 0);

  assert.throws(() => {
    BpeTokenizer.fromJSON({ ...artifact, fingerprint: 'bpe_bad_hash' });
  }, /mismatch/i);
});

test('dataEngine: PII redaction, Hindi detection, near-dup removal, and deterministic split', () => {
  assert.equal(detectLanguage('सौर ऊर्जा एक स्वच्छ स्रोत है'), 'hi');
  assert.equal(detectLanguage('Solar panels convert sunlight into power.'), 'en');
  assert.equal(detectLanguage('Solar ऊर्जा से electricity बनती है'), 'mixed');

  const pii = redactPii('Contact test@example.com or 1234 5678 9012 key sk-abcdefghij1234567890');
  assert.ok(pii.types.includes('email'));
  assert.ok(pii.types.includes('id_number'));
  assert.ok(pii.types.includes('api_key'));
  assert.equal(pii.text.includes('test@example.com'), false);

  const s1 = assignDeterministicSplit('doc_alpha');
  assert.equal(s1, assignDeterministicSplit('doc_alpha'));

  const facts: VerifiedFact[] = [
    { id: 'f1', topic: 'Solar', statement: 'Solar panels convert sunlight directly into electrical power safely.', status: 'verified', confidence: 90, corroborationCount: 2, distinctSources: 2, citations: [], approved: true, addedAt: '' },
    { id: 'f2', topic: 'Solar', statement: 'Solar panels convert sunlight directly into electrical power safely.', status: 'verified', confidence: 90, corroborationCount: 2, distinctSources: 2, citations: [], approved: true, addedAt: '' },
    { id: 'f3', topic: 'Solar', statement: '<b>Solar</b> panels convert sunlight directly into electrical power safely!', status: 'single', confidence: 70, corroborationCount: 1, distinctSources: 1, citations: [], approved: true, addedAt: '' },
    { id: 'f4', topic: 'Privacy', statement: 'User email john@doe.org submitted solar energy feedback report today.', status: 'single', confidence: 70, corroborationCount: 1, distinctSources: 1, citations: [], approved: true, addedAt: '' },
  ];
  const report = processDatasetPipeline(facts, { targetBpeVocab: 256 });
  assert.equal(report.exactDuplicateCount, 1);
  assert.equal(report.nearDuplicateCount, 1);
  assert.equal(report.piiRedactedCount, 1);
  assert.equal(report.splitCounts.train + report.splitCounts.val + report.splitCounts.test, report.cleanDocuments);
  assert.ok(report.totalTokens > 0);
});

test('ragMemory: Hindi/English hybrid retrieval with citations and filters', () => {
  const chunks = [
    ...ingestDocumentToChunks({ docId: 'd1', text: 'Solar photovoltaic panels convert sunlight into electricity cleanly.', sourceLabel: 'Wikipedia', topic: 'Energy', kind: 'fact' }),
    ...ingestDocumentToChunks({ docId: 'd2', text: 'सौर ऊर्जा भारत में सबसे तेज़ी से बढ़ने वाली बिजली है।', sourceLabel: 'Notes', topic: 'Energy', kind: 'long_term_memory' }),
  ];
  const enHits = searchRagMemory(chunks, 'photovoltaic electricity', { kindFilter: 'fact' });
  assert.equal(enHits.length, 1);
  assert.equal(enHits[0].chunk.sourceLabel, 'Wikipedia');

  const hiHits = searchRagMemory(chunks, 'सौर ऊर्जा बिजली');
  assert.ok(hiHits.length >= 1);
  assert.equal(hiHits[0].chunk.kind, 'long_term_memory');
});

test('agentPlatform: permission check, approval gate, and independent QA verification', () => {
  const denied = executePlanStep(
    { id: 's_bad', title: 'Bad perm', agentId: 'research', toolId: 'create_task', input: { text: 'x' }, dependsOn: [], status: 'pending', attempts: 0 },
    {
      facts: [],
      memoryChunks: [],
      defaultArchConfig: {
        name: 't', family: 'modern-decoder', contextLen: 256, vocabSize: 1024, nLayers: 2, nHeads: 4, nKvHeads: 2,
        embedDim: 128, hiddenDim: 256, tieEmbeddings: true, useRope: true, useRmsNorm: true, useSwiGlu: true,
        gradientCheckpointing: false, precision: 'fp16', microBatchSize: 2, gradAccumSteps: 1, learningRate: 1e-3,
        warmupSteps: 10, weightDecay: 0, maxSteps: 100, evalInterval: 50, checkpointInterval: 50, scheduler: 'cosine', trainingMethod: 'scratch',
      },
      gpuId: 't4-16',
      onAddTask: () => {},
      onAddNote: () => {},
      taskTextsSnapshot: () => [],
      noteTextsSnapshot: () => [],
    }
  );
  assert.equal(denied.status, 'failed');
  assert.match(denied.error || '', /Permission denied/);

  assert.equal(TOOL_REGISTRY.find((t) => t.id === 'create_task')?.requiresApproval, true);
  const createdTasks: string[] = [];
  const plan = buildStructuredPlan('calculate 15% of 200 and add task review report');
  const ctx = {
    facts: [],
    memoryChunks: [],
    defaultArchConfig: {
      name: 't', family: 'modern-decoder' as const, contextLen: 256, vocabSize: 1024, nLayers: 2, nHeads: 4, nKvHeads: 2,
      embedDim: 128, hiddenDim: 256, tieEmbeddings: true, useRope: true, useRmsNorm: true, useSwiGlu: true,
      gradientCheckpointing: false, precision: 'fp16' as const, microBatchSize: 2, gradAccumSteps: 1, learningRate: 1e-3,
      warmupSteps: 10, weightDecay: 0, maxSteps: 100, evalInterval: 50, checkpointInterval: 50, scheduler: 'cosine' as const, trainingMethod: 'scratch' as const,
    },
    gpuId: 't4-16',
    onAddTask: (t: string) => createdTasks.push(t),
    onAddNote: () => {},
    taskTextsSnapshot: () => createdTasks,
    noteTextsSnapshot: () => [],
  };

  const paused = runAgentPlan(plan, ctx);
  assert.equal(paused.status, 'awaiting_approval');
  assert.equal(createdTasks.length, 0);

  const taskStep = paused.steps.find((s) => s.toolId === 'create_task')!;
  const completed = runAgentPlan(paused, ctx, new Set([taskStep.id]));
  assert.equal(completed.status, 'completed');
  assert.equal(createdTasks.length, 1);
});

test('evalLab: penalizes repetition, leakage, and overfitting honestly', () => {
  const highRep = measureRepetitionRatio('solar solar solar solar solar solar solar');
  assert.ok(highRep > 0.7);

  const clean = computeTransparentEvalScore({
    trainLoss: 1.8, valLoss: 1.9, top1Accuracy: 70, repetitionRatio: 0.05, leakFreeSplit: true, hasNonEmptyOutput: true,
  });
  const bad = computeTransparentEvalScore({
    trainLoss: 0.4, valLoss: 4.2, top1Accuracy: 20, repetitionRatio: 0.85, leakFreeSplit: false, hasNonEmptyOutput: true,
  });
  assert.ok(clean.score > bad.score + 35);
});

test('googleDrive helpers: real quota allocator never hardcodes 400/800 GB & detects duplicates', () => {
  assert.equal(classifyAssetCategory('job_4ffda7cf.pt'), 'model');
  assert.equal(classifyAssetCategory('lora_adapter.zip'), 'adapter');
  assert.equal(classifyAssetCategory('clean_corpus.jsonl'), 'dataset');

  const slot = selectBestDriveAccount({
    connectedAccounts: [
      { slot: 'A', quota: { limitBytes: 15e9, usageBytes: 14e9, usageInDriveBytes: 1e9, availableBytes: 1e9, userEmail: 'a@example.com', userName: 'A' } },
      { slot: 'B', quota: { limitBytes: 15e9, usageBytes: 2e9, usageInDriveBytes: 1e9, availableBytes: 13e9, userEmail: 'b@example.com', userName: 'B' } },
    ],
    fileSizeBytes: 5e9,
    preference: 'auto-most-free',
  });
  assert.equal(slot, 'B');

  const noneFit = selectBestDriveAccount({
    connectedAccounts: [
      { slot: 'A', quota: { limitBytes: 1e9, usageBytes: 900e6, usageInDriveBytes: 0, availableBytes: 100e6, userEmail: 'a@example.com', userName: 'A' } },
    ],
    fileSizeBytes: 500e6,
    preference: 'auto-most-free',
  });
  assert.equal(noneFit, null);

  const index: CloudFileIndexEntry[] = [{
    id: 'i1', driveFileId: 'df1', accountSlot: 'A', accountEmail: 'a@example.com',
    fileName: 'm.pt', category: 'model', mimeType: 'application/octet-stream', sizeBytes: 100,
    sha256: 'abc123', version: 1, uploadStatus: 'completed', createdAt: '', lastVerifiedAt: '',
  }];
  assert.equal(findDuplicateBySha256(index, 'ABC123', 'A')?.driveFileId, 'df1');
  assert.equal(findDuplicateBySha256(index, 'ABC123', 'B'), undefined);
});
