import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AI_GOAL_PRESETS,
  buildGoalDatasetJsonl,
  computeMiniGptParams,
  formatParamCount,
  generateColabNotebook,
  generateGpuWorkerScript,
  GPU_MODEL_PRESETS,
  isSafeWorkerUrl,
} from './gpuWorkerBridge.js';

test('generateColabNotebook returns valid Jupyter v4 JSON ready for Google Colab', () => {
  const raw = generateColabNotebook();
  assert.equal(raw.trimStart().startsWith('{'), true, 'Notebook must start with JSON object');

  const nb = JSON.parse(raw) as {
    nbformat: number;
    nbformat_minor: number;
    cells: Array<{ cell_type: string; source: string[] }>;
  };

  assert.equal(nb.nbformat, 4);
  assert.ok(nb.nbformat_minor >= 2);
  assert.ok(Array.isArray(nb.cells) && nb.cells.length >= 4);

  const workerCell = nb.cells.find(
    (c) => c.cell_type === 'code' && c.source.join('').includes('%%writefile modelfoundry_worker.py')
  );
  assert.ok(workerCell, 'Notebook must include a %%writefile modelfoundry_worker.py cell');
  assert.ok(
    workerCell.source.join('').includes('class MiniGPT'),
    'Worker cell must embed the PyTorch MiniGPT server'
  );

  const tunnelCell = nb.cells.find(
    (c) => c.cell_type === 'code' && c.source.join('').includes('trycloudflare\\.com')
  );
  assert.ok(tunnelCell, 'Notebook must launch an HTTPS Quick Tunnel for Colab');
  assert.ok(
    tunnelCell.source.join('').includes('ModelFoundry_Runs'),
    'Notebook must auto-save checkpoints to Google Drive'
  );
});

test('all GPU MiniGPT presets strictly exceed 1M parameters', () => {
  assert.ok(GPU_MODEL_PRESETS.length >= 3);
  for (const preset of GPU_MODEL_PRESETS) {
    const params = computeMiniGptParams({
      vocabSize: 128,
      contextLen: preset.contextLen,
      embedDim: preset.embedDim,
      hiddenDim: preset.hiddenDim,
      nLayers: preset.nLayers,
    });
    assert.ok(
      params >= 1_000_000,
      `Preset ${preset.id} has only ${params} params (expected >= 1,000,000)`
    );
    assert.equal(preset.embedDim % preset.nHeads, 0, `${preset.id} embedDim must be divisible by nHeads`);
  }
  assert.equal(formatParamCount(1_853_696), '1.85M');
});

test('generateGpuWorkerScript still starts with python3 shebang', () => {
  const py = generateGpuWorkerScript();
  assert.equal(py.startsWith('#!/usr/bin/env python3'), true);
});

test('isSafeWorkerUrl allows localhost http and remote https only', () => {
  assert.equal(isSafeWorkerUrl('http://localhost:8787'), true);
  assert.equal(isSafeWorkerUrl('http://127.0.0.1:8787'), true);
  assert.equal(isSafeWorkerUrl('https://abc-123.trycloudflare.com'), true);
  assert.equal(isSafeWorkerUrl('http://evil.example.com:8787'), false);
});

test('AI_GOAL_PRESETS and buildGoalDatasetJsonl shape training examples by goal and language', () => {
  assert.ok(AI_GOAL_PRESETS.length >= 6);
  const jsonl = buildGoalDatasetJsonl(
    [{ topic: 'Solar Energy', statement: 'Solar panels convert sunlight into electricity.', confidence: 95 }],
    {
      aiName: 'Mera Solar Dost',
      aiType: 'hindi-hinglish',
      language: 'Hinglish',
      systemPrompt: 'Answer simply in Hinglish.',
    }
  );
  const lines = jsonl.split('\n').map((l) => JSON.parse(l) as { topic: string; statement: string });
  assert.equal(lines.length, 2);
  assert.ok(lines[0].statement.includes('Mera Solar Dost'));
  assert.ok(lines[1].statement.includes('Assistant (Hinglish):'));
});
