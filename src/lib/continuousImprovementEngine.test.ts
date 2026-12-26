import assert from 'node:assert/strict';
import test from 'node:test';
import type { SavedModel, VerifiedFact } from '../types';
import {
  buildFrozenTestCorpus,
  buildGpuImprovementPayload,
  createCheckpointSnapshot,
  DEFAULT_PROMOTION_POLICY,
  evaluateCandidateComparison,
  identifyCapabilityGaps,
  prepareImprovementDataset,
  restoreModelFromSnapshot,
  runBrowserImprovementCycle,
  selectImprovementMethod,
  summarizeImprovementHistory,
  type DualEvalMetrics,
} from './continuousImprovementEngine';
import { WORKSPACE_BACKUP_KEYS } from './parallelAgentWorkflow';
import { buildTrainingSamples, NeuralLanguageModel, WordTokenizer } from './neuralEngine';

function makeFact(id: string, topic: string, statement: string, extra: Partial<VerifiedFact> = {}): VerifiedFact {
  return {
    id,
    topic,
    statement,
    status: 'verified',
    confidence: 82,
    corroborationCount: 2,
    distinctSources: 2,
    citations: [
      {
        source: 'wikipedia',
        sourceLabel: 'Wikipedia',
        title: `Source ${id}`,
        url: `https://en.wikipedia.org/wiki/${encodeURIComponent(id)}`,
        excerpt: statement,
      },
    ],
    approved: true,
    addedAt: '2026-01-01T00:00:00.000Z',
    ...extra,
  };
}

function makeTinySavedModel(overrides: Partial<SavedModel> = {}): SavedModel {
  const corpus = [
    'Solar panels convert sunlight directly into clean electricity using photovoltaic cells.',
    'Wind turbines capture kinetic energy from moving air to generate electrical power.',
    'Batteries store renewable electricity for reliable evening and cloudy day demand.',
    'Hydroelectric dams use flowing river water to spin generators efficiently.',
    'Geothermal plants extract underground thermal energy for continuous baseline power.',
    'Smart grids balance energy supply and demand across homes and factories safely.',
  ].join('\n');
  const tok = WordTokenizer.fit(corpus, 512);
  const eng = new NeuralLanguageModel(
    tok,
    { architecture: 'mlp', contextLen: 3, embedDim: 12, hiddenDim: 24 },
    42
  );
  const samples = buildTrainingSamples(corpus, tok, 3);
  let lastLoss = 0;
  for (let i = 0; i < 6; i++) lastLoss = eng.trainBatch(samples, 0.02);
  const weights = eng.serializeWeights(4);
  const tokJson = tok.toJSON();
  return {
    id: 'model_base_1',
    name: 'Energy Mini',
    topic: 'renewable energy',
    architecture: 'mlp',
    parameterCount: eng.getParameterCount(),
    vocabSize: eng.vocabSize,
    contextLen: 3,
    embedDim: 12,
    hiddenDim: 24,
    finalLoss: Number(lastLoss.toFixed(4)),
    finalPerplexity: Number(Math.exp(Math.min(10, lastLoss)).toFixed(2)),
    trainingSteps: 6,
    epochsCompleted: 2,
    datasetFactCount: 6,
    datasetWordCount: corpus.split(/\s+/).length,
    sizeBytes: JSON.stringify(weights).length,
    assignedAccountId: 'acc_1',
    createdAt: '2026-01-01T00:00:00.000Z',
    lossHistory: [],
    sampleOutputs: ['Solar panels convert sunlight into electricity cleanly.'],
    tokenizer: tokJson,
    weights,
    citations: [],
    version: 1,
    valLoss: 1.5,
    valPerplexity: 4.48,
    top1Accuracy: 68,
    weakTokens: [],
    ...overrides,
  };
}

function makeMetrics(valLoss: number, top1Accuracy: number, rep = 0.08, sampleCount = 24): DualEvalMetrics {
  return {
    valLoss,
    valPerplexity: Number(Math.exp(valLoss).toFixed(2)),
    top1Accuracy,
    top5Accuracy: Math.min(100, top1Accuracy + 18),
    sampleCount,
    repetitionRatio: rep,
    weakTokens: [],
    evaluatedAt: '2026-01-02T00:00:00.000Z',
  };
}

test('identifyCapabilityGaps warns against blind retraining when model is healthy and corpus is sufficient', () => {
  const facts = Array.from({ length: 20 }, (_, i) =>
    makeFact(`h_${i}`, 'renewable energy', `Clean renewable energy fact number ${i} explains solar and wind systems effectively.`)
  );
  const healthyModel = makeTinySavedModel({
    valLoss: 1.4,
    finalLoss: 1.2,
    top1Accuracy: 74,
    weakTokens: [],
    sampleOutputs: ['Solar panels convert sunlight into electricity while wind turbines use moving air.'],
  });
  const res = identifyCapabilityGaps({ model: healthyModel, facts });
  assert.equal(res.shouldRetrain, false);
  assert.equal(res.gaps.length, 0);
  assert.match(res.reason, /avoid blind/i);
});

test('identifyCapabilityGaps detects weak tokens, overfitting, high loss, repetition, and thin corpus', () => {
  const model = makeTinySavedModel({
    valLoss: 4.4,
    finalLoss: 1.3,
    top1Accuracy: 22,
    weakTokens: ['photovoltaic', 'inverter', 'lithium', 'turbine'],
    sampleOutputs: ['solar solar solar solar solar solar solar solar'],
  });
  const res = identifyCapabilityGaps({ model, facts: [makeFact('f1', 'renewable energy', 'Solar cells generate clean electricity from daylight.')] });
  assert.equal(res.shouldRetrain, true);
  const kinds = new Set(res.gaps.map((g) => g.kind));
  assert.ok(kinds.has('high-loss'));
  assert.ok(kinds.has('overfitting'));
  assert.ok(kinds.has('weak-tokens'));
  assert.ok(kinds.has('repetition'));
  assert.ok(kinds.has('thin-corpus'));
  assert.ok(res.gaps[0].collectionQueries.length > 0);
});

test('selectImprovementMethod recommends QLoRA for large models, LoRA for medium T4, and browser continue-train for tiny models', () => {
  const tiny = makeTinySavedModel({ parameterCount: 15_000 });
  assert.equal(selectImprovementMethod({ model: tiny, gaps: [], gpuId: 'cpu' }).method, 'browser-continue-train');

  const medium = makeTinySavedModel({ parameterCount: 15_000_000 });
  const mediumRec = selectImprovementMethod({ model: medium, gaps: [], gpuId: 't4-16' });
  assert.equal(mediumRec.method, 'lora-adapter');
  assert.equal(mediumRec.requiresGpuWorker, true);

  const large = makeTinySavedModel({ parameterCount: 1_500_000_000 });
  const largeRec = selectImprovementMethod({ model: large, gaps: [], gpuId: 't4-16' });
  assert.equal(largeRec.method, 'qlora-adapter');
  assert.equal(largeRec.precisionHint, 'qlora-4bit');
});

test('prepareImprovementDataset deduplicates exact & near duplicates, redacts PII, rejects conflicts, and splits train/new-test', () => {
  const existing = [
    makeFact('e1', 'energy', 'Solar panels convert sunlight directly into clean electricity using silicon photovoltaic cells.'),
  ];
  const incoming = [
    // exact dup
    makeFact('i1', 'energy', 'Solar panels convert sunlight directly into clean electricity using silicon photovoltaic cells.'),
    // near dup
    makeFact('i2', 'energy', 'Solar panels convert sunlight directly into clean electricity using silicon photovoltaic modules.'),
    // conflict
    makeFact('i3', 'energy', 'Nuclear power emits zero carbon and also emits massive carbon according to conflicting reports.', { status: 'conflict' }),
    // valid with PII
    makeFact('i4', 'energy', 'Contact researcher@example.com for the latest grid storage battery efficiency measurements in 2026.'),
    // valid fresh items
    makeFact('i5', 'energy', 'Perovskite tandem solar cells reached higher laboratory conversion efficiency in recent trials.'),
    makeFact('i6', 'energy', 'Offshore wind farms capture stronger and steadier coastal breezes than inland installations.'),
    makeFact('i7', 'energy', 'Thermal salt storage retains concentrated solar heat overnight for steady turbine operation.'),
    makeFact('i8', 'energy', 'Bidirectional electric vehicle chargers help stabilize neighborhood electrical distribution networks.'),
  ];

  const prepared = prepareImprovementDataset({
    existingFacts: existing,
    incomingFacts: incoming,
    topic: 'energy',
  });

  assert.equal(prepared.datasetRef.acceptedCount, 5);
  assert.equal(prepared.datasetRef.duplicateCount, 2);
  assert.equal(prepared.datasetRef.piiRedactedCount, 1);
  assert.equal(prepared.datasetRef.rejectedReasons.conflict, 1);
  assert.ok(prepared.trainFacts.length >= 1);
  assert.ok(prepared.newTestFacts.length >= 1);
  assert.equal(prepared.trainFacts.length + prepared.newTestFacts.length, 5);
  assert.ok(prepared.acceptedFacts.every((f) => !f.statement.includes('researcher@example.com')));
  assert.ok(prepared.datasetRef.sourceUrls.length >= 4);
});

test('evaluateCandidateComparison strictly blocks unmeasured, forgetting, regression, repetition, and low-gain candidates', () => {
  // Missing metrics
  const unmeasured = evaluateCandidateComparison({
    oldBaseline: makeMetrics(2.0, 60),
    oldCandidate: null,
    newBaseline: makeMetrics(2.5, 45),
    newCandidate: makeMetrics(2.0, 60),
  });
  assert.equal(unmeasured.verdict, 'reject-unmeasured');
  assert.equal(unmeasured.passed, false);

  // Catastrophic forgetting on OLD test set
  const forgetting = evaluateCandidateComparison({
    oldBaseline: makeMetrics(1.8, 70),
    oldCandidate: makeMetrics(2.4, 58), // -12% acc, +33% loss
    newBaseline: makeMetrics(2.8, 40),
    newCandidate: makeMetrics(2.1, 65),
  });
  assert.equal(forgetting.verdict, 'reject-forgetting');
  assert.equal(forgetting.forgettingDetected, true);
  assert.equal(forgetting.passed, false);

  // Regression on NEW test set
  const regression = evaluateCandidateComparison({
    oldBaseline: makeMetrics(1.8, 70),
    oldCandidate: makeMetrics(1.81, 69.5),
    newBaseline: makeMetrics(2.2, 55),
    newCandidate: makeMetrics(2.6, 48),
  });
  assert.equal(regression.verdict, 'reject-regression');
  assert.equal(regression.regressionDetected, true);
  assert.equal(regression.passed, false);

  // Repetition ceiling breach
  const rep = evaluateCandidateComparison({
    oldBaseline: makeMetrics(1.8, 70, 0.1),
    oldCandidate: makeMetrics(1.8, 70, 0.12),
    newBaseline: makeMetrics(2.4, 50, 0.15),
    newCandidate: makeMetrics(2.1, 56, 0.65),
  });
  assert.equal(rep.verdict, 'reject-repetition');
  assert.equal(rep.passed, false);

  // Insufficient gain
  const lowGain = evaluateCandidateComparison({
    oldBaseline: makeMetrics(1.8, 70),
    oldCandidate: makeMetrics(1.8, 70),
    newBaseline: makeMetrics(2.4, 50),
    newCandidate: makeMetrics(2.38, 50.2),
  });
  assert.equal(lowGain.verdict, 'reject-insufficient-gain');
  assert.equal(lowGain.passed, false);

  // Clear win passes
  const promote = evaluateCandidateComparison({
    oldBaseline: makeMetrics(1.8, 70),
    oldCandidate: makeMetrics(1.82, 69.5),
    newBaseline: makeMetrics(2.6, 42),
    newCandidate: makeMetrics(2.1, 56),
    policy: DEFAULT_PROMOTION_POLICY,
  });
  assert.equal(promote.verdict, 'promote');
  assert.equal(promote.passed, true);
});

test('checkpoint snapshot preserves working weights untouched and restores cleanly', () => {
  const base = makeTinySavedModel({ version: 2 });
  const snap = createCheckpointSnapshot(base, 'Before LoRA upgrade');
  base.version = 99;
  base.weights.arrays.emb[0] = 9999;

  const restored = restoreModelFromSnapshot(snap);
  assert.equal(restored.version, 2);
  assert.notEqual(restored.weights.arrays.emb[0], 9999);
});

test('runBrowserImprovementCycle executes real training and evaluates frozen old and new test sets', () => {
  const base = makeTinySavedModel();
  const oldFacts = [
    makeFact('o1', 'energy', 'Solar panels convert sunlight directly into clean electricity using photovoltaic cells.'),
    makeFact('o2', 'energy', 'Wind turbines capture kinetic energy from moving air to generate electrical power.'),
    makeFact('o3', 'energy', 'Batteries store renewable electricity for reliable evening and cloudy day demand.'),
  ];
  const newTrain = [
    makeFact('nt1', 'storage', 'Solid state batteries replace liquid electrolytes with dense ceramic separators safely.'),
    makeFact('nt2', 'storage', 'Flow batteries store chemical energy inside large external electrolyte tanks cleanly.'),
    makeFact('nt3', 'storage', 'Compressed air caverns preserve surplus renewable electricity for peak evening grids.'),
  ];
  const newTest = [
    makeFact('ne1', 'storage', 'Solid state batteries use ceramic separators while flow batteries use liquid tanks.'),
    makeFact('ne2', 'storage', 'Compressed air caverns store surplus electricity for evening grid reliability.'),
  ];

  const frozenOld = buildFrozenTestCorpus(oldFacts, 6);
  assert.ok(frozenOld.length >= 2);

  const outcome = runBrowserImprovementCycle({
    baseModel: base,
    trainFacts: newTrain,
    oldTestFacts: frozenOld,
    newTestFacts: newTest,
    replayFacts: oldFacts,
    epochs: 4,
    learningRate: 0.015,
    seed: 123,
  });

  assert.ok(outcome.stepsExecuted > 0);
  assert.ok(outcome.oldTestBaseline.sampleCount > 0);
  assert.ok(outcome.oldTestCandidate.sampleCount > 0);
  assert.ok(outcome.newTestBaseline.sampleCount > 0);
  assert.ok(outcome.newTestCandidate.sampleCount > 0);
  assert.equal(outcome.candidateModel.parentModelId, base.id);
  assert.equal(outcome.candidateModel.version, 2);
});

test('buildGpuImprovementPayload sets honest QLoRA flags and WORKSPACE_BACKUP_KEYS includes new state', () => {
  const base = makeTinySavedModel({ version: 3 });
  const prepared = prepareImprovementDataset({
    existingFacts: [],
    incomingFacts: [
      makeFact('g1', 'ai', 'Transformers rely on self attention mechanisms to model long range token context.'),
      makeFact('g2', 'ai', 'Low rank adaptation updates small adapter matrices while keeping base weights frozen.'),
      makeFact('g3', 'ai', 'Quantized four bit weights dramatically shrink GPU memory requirements during fine tuning.'),
    ],
    topic: 'ai',
  });
  const payload = buildGpuImprovementPayload({
    baseModel: base,
    method: 'qlora-adapter',
    trainFacts: prepared.trainFacts,
    datasetRef: prepared.datasetRef,
    learningRate: 1.5e-4,
    epochs: 3,
  });
  assert.equal(payload.mode, 'lora-finetune');
  assert.equal(payload.useQlora, true);
  assert.equal(payload.parentExperimentId, base.id);
  assert.equal(payload.datasetHash, prepared.datasetRef.fingerprint);

  assert.ok((WORKSPACE_BACKUP_KEYS as readonly string[]).includes('improvementHistory'));
  assert.ok((WORKSPACE_BACKUP_KEYS as readonly string[]).includes('modelSnapshots'));

  const s = summarizeImprovementHistory([]);
  assert.equal(s.total, 0);
});
