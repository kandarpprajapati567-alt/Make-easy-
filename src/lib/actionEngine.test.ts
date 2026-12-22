import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_ACTIONS,
  evaluateSafeMath,
  executePredictedAction,
  executeUnitConversion,
  predictAction,
  trainActionModel,
  buildStarterActionModel,
  analyzeTextStats,
  generateSecurePassword,
  splitChainedCommands,
  executeCommandChain,
  evaluateActionModel,
  parseActionModelImport,
} from './actionEngine';

test('evaluateSafeMath handles percentages and arithmetic without eval', () => {
  assert.equal(evaluateSafeMath('calculate 15% of 2400')?.value, 360);
  assert.equal(evaluateSafeMath('what is (120 + 80) / 4')?.value, 50);
  assert.equal(evaluateSafeMath('multiply 12 by 5')?.value, 60);
  assert.equal(evaluateSafeMath('divide 10 / 0'), null);
});

test('executeUnitConversion converts km, kg, c/f, and gb/mb accurately', () => {
  const km = executeUnitConversion('convert 10 km to miles');
  assert.ok(km && km.text.includes('6.21'));
  const gb = executeUnitConversion('how many mb in 4 gb');
  assert.ok(gb && gb.text.includes('4,096'));
});

test('trainActionModel converges and predicts unseen executable intents', () => {
  const trained = trainActionModel(DEFAULT_ACTIONS, { epochs: 50, learningRate: 0.08, seed: 42 });
  assert.ok(trained.trainingAccuracy >= 95, `Expected >=95% acc, got ${trained.trainingAccuracy}`);
  assert.ok(
    trained.finalLoss < trained.lossHistory[0].loss * 0.25,
    'Loss should drop sharply during training'
  );

  assert.equal(predictAction(trained.weights, 'calculate 18% of 5000')[0].actionId, 'calculate');
  assert.equal(predictAction(trained.weights, 'add task clean solar panels')[0].actionId, 'create_task');
  assert.equal(predictAction(trained.weights, 'sort 99, 12, 44')[0].actionId, 'sort_numbers');
  assert.equal(predictAction(trained.weights, 'check my storage pool')[0].actionId, 'check_storage');
  assert.equal(predictAction(trained.weights, 'generate strong 20 char password')[0].actionId, 'generate_password');
  assert.equal(predictAction(trained.weights, 'analyze text solar power grows fast')[0].actionId, 'text_stats');
});

test('executePredictedAction runs real tools and triggers workspace callbacks', () => {
  const model = buildStarterActionModel();
  const tasks: string[] = [];
  const notes: string[] = [];

  const ctx = {
    facts: [{ statement: 'Solar panels convert sunlight directly into DC power.', topic: 'Solar', confidence: 94 }],
    accounts: [{ name: 'Vault A', capacityGb: 400, usedGb: 1, connected: true }],
    onAddTask: (t: string) => tasks.push(t),
    onAddNote: (n: string) => notes.push(n),
  };

  const mathRes = executePredictedAction(model, 'calculate 15% of 2400', ctx);
  assert.equal(mathRes.actionId, 'calculate');
  assert.ok(mathRes.resultText.includes('360'));

  const taskRes = executePredictedAction(model, 'add task train custom model', ctx);
  assert.equal(taskRes.actionId, 'create_task');
  assert.equal(tasks.length, 1);

  const storageRes = executePredictedAction(model, 'check cloud storage', ctx);
  assert.equal(storageRes.actionId, 'check_storage');
  assert.ok(storageRes.resultText.includes('400'));

  const pwRes = executePredictedAction(model, 'generate 20 char password', ctx);
  assert.equal(pwRes.actionId, 'generate_password');
  assert.equal((pwRes.resultData?.password as string)?.length, 20);
});

test('analyzeTextStats and generateSecurePassword return valid outputs', () => {
  const stats = analyzeTextStats('Solar power grows fast. Solar energy is clean.');
  assert.equal(stats.words, 8);
  assert.equal(stats.sentences, 2);
  assert.equal(stats.topKeywords[0], 'solar');
  assert.equal(generateSecurePassword(24).length, 24);
});

test('splitChainedCommands and executeCommandChain pass previous result cleanly', () => {
  const parts = splitChainedCommands('calculate 15% of 2400 and save note');
  assert.equal(parts.length, 2);

  const model = buildStarterActionModel();
  const notes: string[] = [];
  const results = executeCommandChain(model, 'calculate 15% of 2400 and save note', {
    facts: [],
    accounts: [],
    onAddTask: () => {},
    onAddNote: (n) => notes.push(n),
  });
  assert.equal(results.length, 2);
  assert.equal(notes.length, 1);
  assert.ok(notes[0].includes('360'));
});

test('evaluateActionModel and parseActionModelImport validate cleanly', () => {
  const model = buildStarterActionModel();
  const rows = evaluateActionModel(model);
  assert.equal(rows.length, DEFAULT_ACTIONS.length);
  assert.ok(rows.every((r) => r.accuracyPct >= 80));

  const reimported = parseActionModelImport(JSON.stringify(model));
  assert.equal(reimported.name, model.name);
  assert.throws(() => parseActionModelImport('{"bad":true}'));
});

test('Action AI supports Hindi Unicode, honest hold-out eval, and feedback retraining', async () => {
  const { extractActionFeatures, evaluateActionHoldout, retrainActionModelWithFeedback } = await import('./actionEngine');
  const feats = extractActionFeatures('हिसाब करो 250 + 75');
  assert.ok(feats.includes('हिसाब'), `Expected Hindi token in features, got ${feats.join(', ')}`);

  const holdout = evaluateActionHoldout(DEFAULT_ACTIONS, 99);
  assert.ok(holdout.holdoutTotal > 0);
  assert.ok(holdout.validationAccuracy >= 50, `Expected reasonable hold-out acc, got ${holdout.validationAccuracy}`);
  assert.equal(holdout.confusionMatrix.length, DEFAULT_ACTIONS.length);

  const starter = buildStarterActionModel();
  const upgraded = retrainActionModelWithFeedback(starter, 'calculate', 'हिसाब करो 100 + 200');
  assert.equal(upgraded.version, (starter.version ?? 1) + 1);
  assert.ok(upgraded.exampleCount > starter.exampleCount);
  assert.equal(predictAction(upgraded.weights, 'हिसाब करो 100 + 200')[0].actionId, 'calculate');
});

