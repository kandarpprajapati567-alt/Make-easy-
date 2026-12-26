import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildColabMagicLink,
  buildQuickColabCell,
  extractWorkerUrlOnly,
  generatePairingToken,
  parseMagicGpuConnectFromLocation,
} from './gpuPairing';
import {
  BEGINNER_TEMPLATES,
  buildHonestTrainingVerdict,
  explainGpuTrainingError,
  formatElapsed,
} from './autoStudioHelpers';

test('generatePairingToken creates strong unique mf_ hex tokens', () => {
  const t1 = generatePairingToken();
  const t2 = generatePairingToken();
  assert.match(t1, /^mf_[a-f0-9]{32}$/);
  assert.match(t2, /^mf_[a-f0-9]{32}$/);
  assert.notEqual(t1, t2);
});

test('buildColabMagicLink stores token strictly in URL fragment (#) and roundtrips safely', () => {
  const token = 'mf_0123456789abcdef0123456789abcdef';
  const link = buildColabMagicLink(
    'https://ais-dev-example.run.app',
    'https://fast-gpu-42.trycloudflare.com/',
    token
  );
  const parsedUrl = new URL(link);
  assert.equal(parsedUrl.searchParams.get('gpu'), 'https://fast-gpu-42.trycloudflare.com');
  assert.equal(parsedUrl.searchParams.get('gpu_token'), null);
  assert.match(parsedUrl.hash, /#gpu_token=mf_/);

  const recovered = parseMagicGpuConnectFromLocation(parsedUrl.search, parsedUrl.hash);
  assert.deepEqual(recovered, {
    url: 'https://fast-gpu-42.trycloudflare.com',
    token,
  });
});

test('parseMagicGpuConnectFromLocation rejects unsafe URLs and malformed tokens', () => {
  assert.equal(
    parseMagicGpuConnectFromLocation('?gpu=http://169.254.169.254', '#gpu_token=mf_0123456789abcdef'),
    null
  );
  assert.equal(
    parseMagicGpuConnectFromLocation('?gpu=javascript:alert(1)', '#gpu_token=mf_0123456789abcdef'),
    null
  );
  assert.equal(
    parseMagicGpuConnectFromLocation('?gpu=https://demo.trycloudflare.com', '#gpu_token=short'),
    null
  );
});

test('extractWorkerUrlOnly pulls clean trycloudflare URL from messy phone paste or magic link', () => {
  assert.equal(
    extractWorkerUrlOnly('GPU READY! https://my-colab-77.trycloudflare.com/ tap now'),
    'https://my-colab-77.trycloudflare.com'
  );
  assert.equal(
    extractWorkerUrlOnly(
      'https://modelfoundry-1.ai.studio/?gpu=https%3A%2F%2Fmy-gpu-99.trycloudflare.com#gpu_token=mf_0123456789abcdef0123456789abcdef'
    ),
    'https://my-gpu-99.trycloudflare.com'
  );
  assert.equal(extractWorkerUrlOnly('not a url'), null);
});

test('buildQuickColabCell v6 embeds pairing token, CORS *, real PyTorch /train, /multimodal/train, /jobs, /generate, and media endpoints', () => {
  const token = 'mf_abcdef0123456789abcdef0123456789';
  const cell = buildQuickColabCell({
    pairingToken: token,
    appOrigin: 'https://modelfoundry-1.ai.studio',
    saveToDrive: false,
  });
  assert.ok(cell.includes(token));
  assert.ok(cell.includes('SAVE_TO_DRIVE = False'));
  assert.ok(cell.includes('allow_origins=["*"]'));
  assert.ok(cell.includes('allow_credentials=False'));
  assert.ok(cell.includes('hmac.compare_digest'));
  assert.ok(cell.includes('def free_port():'));
  assert.ok(cell.includes('TAP HERE TO CONNECT GPU'));
  assert.ok(cell.includes('7.0-lora'));
  assert.ok(cell.includes('"supportsTrain": True'));
  assert.ok(cell.includes('"supportsLora": True'));
  assert.ok(cell.includes('Qwen/Qwen2.5-0.5B-Instruct'));
  assert.ok(cell.includes('LoraConfig'));
  assert.ok(cell.includes('@app.post("/train")'));
  assert.ok(cell.includes('@app.post("/jobs/resume")'));
  assert.ok(cell.includes('@app.post("/multimodal/train")'));
  assert.ok(cell.includes('@app.get("/jobs/{jid}")'));
  assert.ok(cell.includes('@app.post("/jobs/{jid}/{action}")'));
  assert.ok(cell.includes('"pause"') && cell.includes('"resume"') && cell.includes('"cancel"'));
  assert.ok(cell.includes('@app.post("/generate")'));
  assert.ok(cell.includes('/generate/image'));
  assert.ok(cell.includes('/generate/audio'));
  assert.ok(cell.includes('/generate/video'));
  assert.ok(cell.includes('stable-diffusion-v1-5/stable-diffusion-v1-5'));
  assert.ok(cell.includes('CPU RUNTIME DETECTED'));
  assert.ok(cell.includes('Change runtime type -> T4 GPU'));
  assert.ok(cell.includes('#gpu_token='));
  assert.ok(cell.length < 32000, `Quick cell v7 should stay compact, got ${cell.length} chars`);
});

test('BEGINNER_TEMPLATES covers all 5 modalities with valid starter prompts', () => {
  const modalities = new Set(BEGINNER_TEMPLATES.map((t) => t.modality));
  for (const m of ['text', 'image', 'audio', 'video', 'multimodal']) {
    assert.ok(modalities.has(m as never), `Missing starter template for ${m}`);
  }
  for (const t of BEGINNER_TEMPLATES) {
    assert.ok(t.aiName.trim().length > 2);
    assert.ok(t.description.trim().length > 10);
    assert.ok(t.starterPrompt.trim().length > 2);
  }
});

test('buildHonestTrainingVerdict honestly distinguishes browser starter vs GPU strong vs needs-data', () => {
  const lowData = buildHonestTrainingVerdict({
    startLoss: 3.2,
    finalLoss: 1.5,
    valLoss: 2.0,
    repetitionRatio: 0.2,
    datasetCount: 3,
    trainedOnGpu: false,
    modality: 'text',
  });
  assert.equal(lowData.level, 'needs-data');

  const browserRun = buildHonestTrainingVerdict({
    startLoss: 4.0,
    finalLoss: 2.0,
    valLoss: 2.2,
    repetitionRatio: 0.2,
    datasetCount: 20,
    trainedOnGpu: false,
    modality: 'text',
  });
  assert.equal(browserRun.level, 'starter');
  assert.equal(browserRun.lossDropPct, 50);
  assert.match(browserRun.explanation, /NOT ChatGPT-level/i);

  const gpuRun = buildHonestTrainingVerdict({
    startLoss: 4.0,
    finalLoss: 1.6,
    valLoss: 1.9,
    repetitionRatio: 0.15,
    datasetCount: 30,
    trainedOnGpu: true,
    modality: 'text',
  });
  assert.equal(gpuRun.level, 'strong');
  assert.equal(gpuRun.lossDropPct, 60);
});

test('explainGpuTrainingError translates 422, 400/CPU, runwayml, 524, 404, 401, and network failures', () => {
  assert.match(explainGpuTrainingError(new Error('HTTP 422 validation error')), /Quick Cell v7/i);
  assert.match(explainGpuTrainingError(new Error('video generation failed (HTTP 400): Switch Colab runtime to T4 GPU first')), /T4 GPU/i);
  assert.match(explainGpuTrainingError(new Error('audio generation failed (HTTP 400): CUDA GPU required')), /Change runtime type/i);
  assert.match(explainGpuTrainingError(new Error('404 runwayml/stable-diffusion-v1-5 not found')), /Quick Cell v7/i);
  assert.match(explainGpuTrainingError(new Error('HTTP 524 Gateway Timeout')), /100s timeout/i);
  assert.match(explainGpuTrainingError(new Error('HTTP 404 Not Found')), /Quick Cell v7/i);
  assert.match(explainGpuTrainingError(new Error('401 invalid token')), /TAP HERE TO CONNECT GPU/i);
  assert.match(explainGpuTrainingError(new Error('TypeError: Failed to fetch')), /Colab/i);
  assert.equal(formatElapsed(5), '5s');
  assert.equal(formatElapsed(125), '2m 5s');
});

