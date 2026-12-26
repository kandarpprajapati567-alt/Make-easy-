import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildAgentTaskSplitPlan,
  GPU_PROVIDERS,
  loadPoolWorkers,
  serializePoolWorkers,
  summarizePoolCompute,
  type GpuPoolWorker,
} from './gpuClusterPlanner';

test('GPU_PROVIDERS includes Kaggle, Lightning AI, Colab, RunPod, Hugging Face, and Local PC', () => {
  const ids = new Set(GPU_PROVIDERS.map((p) => p.id));
  for (const id of ['kaggle', 'lightning', 'colab', 'runpod', 'huggingface', 'local']) {
    assert.ok(ids.has(id as never), `Missing provider ${id}`);
  }
});

test('serializePoolWorkers strips live status and never stores secrets; loadPoolWorkers resets to unchecked', () => {
  const w: GpuPoolWorker = {
    id: 'w1',
    label: 'Kaggle T4',
    provider: 'kaggle',
    url: 'https://demo.trycloudflare.com',
    lastStatus: 'connected',
    device: 'cuda',
    gpuName: 'Tesla T4',
    vramGb: 15,
    busy: false,
    lastCheckedAt: new Date().toISOString(),
    error: null,
  };
  const json = serializePoolWorkers([w]);
  assert.ok(!json.includes('Tesla T4'));
  const restored = loadPoolWorkers(json);
  assert.equal(restored.length, 1);
  assert.equal(restored[0].lastStatus, 'unchecked');
  assert.equal(restored[0].device, 'unknown');
  assert.equal(restored[0].vramGb, null);
});

test('summarizePoolCompute counts only verified online CUDA VRAM truthfully', () => {
  const workers: GpuPoolWorker[] = [
    { id: '1', label: 'Kaggle', provider: 'kaggle', url: 'https://a.example', lastStatus: 'connected', device: 'cuda', gpuName: 'T4', vramGb: 15, busy: false, lastCheckedAt: null, error: null },
    { id: '2', label: 'Lightning', provider: 'lightning', url: 'https://b.example', lastStatus: 'connected', device: 'cuda', gpuName: 'L4', vramGb: 24, busy: false, lastCheckedAt: null, error: null },
    { id: '3', label: 'Colab CPU', provider: 'colab', url: 'https://c.example', lastStatus: 'connected', device: 'cpu', gpuName: 'CPU', vramGb: 0, busy: false, lastCheckedAt: null, error: null },
    { id: '4', label: 'Offline', provider: 'runpod', url: 'https://d.example', lastStatus: 'offline', device: 'cuda', gpuName: 'A100', vramGb: 80, busy: false, lastCheckedAt: null, error: 'down' },
  ];
  const sum = summarizePoolCompute(workers);
  assert.equal(sum.totalWorkers, 4);
  assert.equal(sum.onlineWorkers, 3);
  assert.equal(sum.onlineCudaWorkers, 2);
  assert.equal(sum.totalVerifiedVramGb, 39);
});

test('buildAgentTaskSplitPlan divides rows proportionally by verified VRAM across online workers', () => {
  const workers: GpuPoolWorker[] = [
    { id: '1', label: 'Kaggle T4', provider: 'kaggle', url: 'https://a.example', lastStatus: 'connected', device: 'cuda', gpuName: 'T4', vramGb: 15, busy: false, lastCheckedAt: null, error: null },
    { id: '2', label: 'Lightning L4', provider: 'lightning', url: 'https://b.example', lastStatus: 'connected', device: 'cuda', gpuName: 'L4', vramGb: 24, busy: false, lastCheckedAt: null, error: null },
  ];
  const plan = buildAgentTaskSplitPlan(100, workers);
  assert.equal(plan.length, 2);
  assert.equal(plan[0].workerLabel, 'Lightning L4');
  assert.equal(plan[0].itemCount + plan[1].itemCount, 100);
  assert.ok(plan[0].itemCount > plan[1].itemCount, 'Higher VRAM worker should receive more rows');
  assert.equal(buildAgentTaskSplitPlan(100, []).length, 0);
});
