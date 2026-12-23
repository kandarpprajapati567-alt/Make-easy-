import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildSyntheticImageBenchmark,
  computeBoundingBoxIoU,
  computeSegmentationMetrics,
  extractImageFeatures,
  predictImage,
  trainImageClassifier,
  DEFAULT_IMAGE_PREPROCESS,
} from './imageEngine';
import {
  buildSyntheticAudioBenchmark,
  computeAsrErrorRates,
  computeLogMelAndMfcc,
  trainAudioClassifier,
  predictAudio,
} from './audioEngine';
import {
  buildSyntheticVideoBenchmark,
  extractVideoTemporalFeatures,
  trainVideoActionClassifier,
  predictVideoClip,
} from './videoEngine';
import {
  buildAlignedMultimodalBenchmark,
  scoreCrossModalSimilarity,
  trainMultimodalContrastive,
} from './multimodalEngine';
import { buildWorkerPythonScript } from './workerScriptTemplate';

test('Image Engine: preprocess, augmentation, real Adam training, held-out F1, IoU/Dice, and inference', () => {
  const samples = buildSyntheticImageBenchmark(8, 24);
  const feat = extractImageFeatures(samples[0].rgba, samples[0].width, samples[0].height, DEFAULT_IMAGE_PREPROCESS);
  assert.ok(feat.length > 0);
  assert.ok(feat.every((v) => Number.isFinite(v)));

  const ckpt = trainImageClassifier(samples, 'Test Vision Net', { epochs: 25, hiddenDim: 24 });
  assert.equal(ckpt.schema, 'modelfoundry-image-ckpt-v1');
  assert.ok(ckpt.lossHistory.length === 25);
  assert.ok(
    ckpt.lossHistory[ckpt.lossHistory.length - 1].loss < ckpt.lossHistory[0].loss,
    'Image training loss must decrease via real backpropagation'
  );
  assert.ok(ckpt.metrics.valAccuracy >= 75, `Expected strong val acc on benchmark, got ${ckpt.metrics.valAccuracy}%`);
  assert.ok(ckpt.metrics.macroF1 >= 70);

  const probe = samples.find((s) => s.label === 'warm-sunset')!;
  const preds = predictImage(ckpt, probe.rgba, probe.width, probe.height);
  assert.equal(preds[0].label, 'warm-sunset');

  const iou = computeBoundingBoxIoU({ x1: 0, y1: 0, x2: 10, y2: 10 }, { x1: 5, y1: 0, x2: 15, y2: 10 });
  assert.ok(iou > 0.3 && iou < 0.35);
  const seg = computeSegmentationMetrics([1, 1, 0, 0], [1, 0, 1, 0]);
  assert.equal(seg.dice, 0.5);
  assert.equal(seg.pixelAccuracy, 50);
});

test('Audio Engine: Radix-2 FFT, Log-Mel + MFCC, real training, inference, and WER/CER metrics', () => {
  const samples = buildSyntheticAudioBenchmark(8, 8000);
  const spec = computeLogMelAndMfcc(samples[0].pcm, samples[0].sampleRate);
  assert.ok(spec.frames > 0);
  assert.equal(spec.melBands, 20);
  assert.equal(spec.mfccMean.length, 12);
  assert.ok(spec.featureVector.every((v) => Number.isFinite(v)));

  const ckpt = trainAudioClassifier(samples, 'Test Acoustic Net', { epochs: 30, hiddenDim: 24 });
  assert.equal(ckpt.schema, 'modelfoundry-audio-ckpt-v1');
  assert.ok(ckpt.lossHistory[ckpt.lossHistory.length - 1].loss < ckpt.lossHistory[0].loss);
  assert.ok(ckpt.metrics.valAccuracy >= 75, `Expected strong audio val acc, got ${ckpt.metrics.valAccuracy}%`);

  const probe = samples.find((s) => s.label === 'high-alert-tone')!;
  const preds = predictAudio(ckpt, probe.pcm, probe.sampleRate);
  assert.equal(preds[0].label, 'high-alert-tone');

  const asr = computeAsrErrorRates('hello world solar energy', 'hello world solar panel');
  assert.equal(asr.wer, 25);
  assert.ok(asr.cer > 0 && asr.cer < 40);
});

test('Video Engine: temporal sampling, motion energy, real training, Top-1/Top-5, and clip prediction', () => {
  const clips = buildSyntheticVideoBenchmark(8, 16, 6);
  const staticStats = extractVideoTemporalFeatures(clips.find((c) => c.label === 'static-scene')!.frames);
  const panStats = extractVideoTemporalFeatures(clips.find((c) => c.label === 'pan-right')!.frames);
  assert.ok(panStats.meanMotionEnergy > staticStats.meanMotionEnergy);

  const ckpt = trainVideoActionClassifier(clips, 'Test Video Net', { epochs: 25, hiddenDim: 24 });
  assert.equal(ckpt.schema, 'modelfoundry-video-ckpt-v1');
  assert.ok(ckpt.lossHistory[ckpt.lossHistory.length - 1].loss < ckpt.lossHistory[0].loss);
  assert.ok(ckpt.metrics.top1Accuracy >= 75, `Expected strong video Top-1 acc, got ${ckpt.metrics.top1Accuracy}%`);
  assert.ok(ckpt.metrics.top5Accuracy >= ckpt.metrics.top1Accuracy);

  const probe = clips.find((c) => c.label === 'pulse-flash')!;
  const preds = predictVideoClip(ckpt, probe.frames);
  assert.equal(preds[0].label, 'pulse-flash');
});

test('Multimodal Engine: tri-modal InfoNCE contrastive alignment reduces loss and retrieves matching modalities', () => {
  const pairs = buildAlignedMultimodalBenchmark(6);
  const ckpt = trainMultimodalContrastive(pairs, 'Test TriModal CLIP', { epochs: 45, embedDim: 16 });
  assert.equal(ckpt.schema, 'modelfoundry-multimodal-ckpt-v1');
  assert.ok(
    ckpt.lossHistory[ckpt.lossHistory.length - 1].loss < ckpt.lossHistory[0].loss,
    'Contrastive InfoNCE loss must decrease'
  );
  assert.equal(ckpt.metrics.similarityMatrix.length, ckpt.concepts.length);

  const sunset = pairs.find((p) => p.concept === 'warm-sunset-chirp')!;
  const grid = pairs.find((p) => p.concept === 'static-grid-noise')!;
  const matchScore = scoreCrossModalSimilarity(ckpt, 'warm orange sunset birds chirp', sunset.imageVec, sunset.audioVec);
  const mismatchScore = scoreCrossModalSimilarity(ckpt, 'warm orange sunset birds chirp', grid.imageVec, grid.audioVec);
  assert.ok(matchScore.textImageCosine > mismatchScore.textImageCosine);
});

test('Colab GPU Worker v4 Python script includes specialized PyTorch modality classes & endpoints', () => {
  const py = buildWorkerPythonScript();
  assert.match(py, /class SimpleImageCNN\(nn\.Module\)/);
  assert.match(py, /class SimpleAudioCRNN\(nn\.Module\)/);
  assert.match(py, /class SimpleVideo3DCNN\(nn\.Module\)/);
  assert.match(py, /class DualEncoderCLIP\(nn\.Module\)/);
  assert.match(py, /@app\.get\("\/capabilities"\)/);
  assert.match(py, /@app\.post\("\/multimodal\/train"\)/);
  assert.match(py, /def _run_multimodal_job/);
  // Existing Text v3 endpoints remain intact
  assert.match(py, /@app\.post\("\/train"\)/);
  assert.match(py, /@app\.post\("\/jobs\/resume"\)/);
});
