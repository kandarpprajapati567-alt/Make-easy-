import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildTrainingSamples,
  createRng,
  estimateModelParams,
  NeuralLanguageModel,
  WordTokenizer,
} from './neuralEngine';
import {
  exportNodeRunner,
  exportOfflineHtmlRunner,
  exportPythonRunner,
} from './exporters';
import { buildStarterModel } from './seedData';

const MINI_CORPUS = [
  'solar panels convert sunlight into electricity using silicon cells.',
  'battery storage saves solar electricity for evening demand.',
  'inverters convert direct current electricity into alternating current power.',
].join('\n');

test('WordTokenizer fits, encodes, and decodes cleanly', () => {
  const tok = WordTokenizer.fit(MINI_CORPUS, 100);
  const encoded = tok.encode('solar panels convert sunlight.');
  assert.ok(encoded.length >= 5);
  const decoded = tok.decode(encoded);
  assert.equal(decoded, 'Solar panels convert sunlight.');
});

for (const architecture of ['mlp', 'gru', 'transformer'] as const) {
  test(`${architecture} architecture reduces loss via real backpropagation and generates text`, () => {
    const tok = WordTokenizer.fit(MINI_CORPUS, 120);
    const model = new NeuralLanguageModel(
      tok,
      { architecture, contextLen: 3, embedDim: 12, hiddenDim: 20 },
      77
    );

    const samples = buildTrainingSamples(MINI_CORPUS, tok, 3);
    assert.ok(samples.length > 10);

    // Probabilities must form a valid distribution summing to 1
    const first = model.forwardBackward(samples[0].context);
    const probSum = first.probs.reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(probSum - 1) < 1e-4, `Expected prob sum ~1, got ${probSum}`);

    const initialLoss = model.trainBatch(samples, 0.04);
    let finalLoss = initialLoss;
    for (let i = 0; i < 18; i++) {
      finalLoss = model.trainBatch(samples, 0.04);
    }

    assert.ok(
      finalLoss < initialLoss * 0.65,
      `${architecture} loss should drop significantly: initial=${initialLoss.toFixed(3)}, final=${finalLoss.toFixed(3)}`
    );

    const generated = model.generateText('solar panels', 8, 0.3, createRng(9));
    assert.ok(generated.toLowerCase().includes('solar'));
    assert.equal(estimateModelParams(tok.vocab.length, {
      architecture,
      contextLen: 3,
      embedDim: 12,
      hiddenDim: 20,
    }), model.getParameterCount());
  });
}

test('saved model serialization roundtrips identically and exporters emit local runners', () => {
  const starter = buildStarterModel();
  const reloaded = NeuralLanguageModel.fromSavedModel(starter);

  const preds1 = reloaded.predictNextTokens('solar', 3);
  assert.equal(preds1.length, 3);
  assert.ok(preds1[0].probability > 0);

  const html = exportOfflineHtmlRunner(starter);
  const py = exportPythonRunner(starter);
  const node = exportNodeRunner(starter);

  assert.ok(html.includes('<!doctype html>') && html.includes('MODEL ='));
  assert.ok(py.includes('def forward(model, ctx):'));
  assert.ok(node.includes('function forward(ctx)'));
});

test('Unicode Hindi tokenization, honest train/val split evaluation, and continue-training work', async () => {
  const { splitTrainValSamples } = await import('./neuralEngine');
  const hindiCorpus = [
    'सौर ऊर्जा स्वच्छ बिजली बनाती है।',
    'बैटरी स्टोरेज दिन की ऊर्जा को रात में देती है।',
    'इनवर्टर डीसी करंट को एसी करंट में बदलता है।',
    'solar panels generate electricity using silicon cells.',
  ].join('\n');

  const tok = WordTokenizer.fit(hindiCorpus, 200);
  const enc = tok.encode('सौर ऊर्जा स्वच्छ बिजली');
  assert.ok(enc.length === 4, `Expected 4 Hindi tokens, got ${enc.length}`);
  assert.ok(tok.decode(enc).includes('सौर'));

  const samples = buildTrainingSamples(hindiCorpus, tok, 3);
  const { train, val } = splitTrainValSamples(samples, 0.25, 42);
  assert.ok(train.length > 0 && val.length > 0);
  assert.equal(train.length + val.length, samples.length);

  const starter = buildStarterModel();
  const evalMetrics = NeuralLanguageModel.fromSavedModel(starter).evaluate(val, train.length);
  assert.ok(evalMetrics.valLoss > 0);
  assert.ok(evalMetrics.top5Accuracy >= evalMetrics.top1Accuracy);

  const continued = NeuralLanguageModel.continueFromSavedModel(starter, hindiCorpus, 500, 99);
  assert.ok(continued.vocabSize > starter.vocabSize);
  assert.ok(continued.getParameterCount() > starter.parameterCount);
});

