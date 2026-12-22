import test from 'node:test';
import assert from 'node:assert/strict';
import { parseUploadedDataset } from './datasetParser';
import { isSafeWorkerUrl, generateGpuWorkerScript } from './gpuWorkerBridge';

test('parseUploadedDataset parses TXT, CSV, JSONL, and Hindi text with deduplication', () => {
  const txt = [
    'Solar panels convert sunlight directly into clean electricity.',
    'Solar panels convert sunlight directly into clean electricity.',
    'सौर ऊर्जा भारत में तेजी से बढ़ रही है और बिजली बनाती है।',
    'short',
  ].join('\n');
  const txtRes = parseUploadedDataset('notes.txt', txt, 'Energy');
  assert.equal(txtRes.detectedFormat, 'text');
  assert.equal(txtRes.facts.length, 2);
  assert.ok(txtRes.facts.some((f) => f.statement.includes('सौर')));

  const csv = 'topic,statement\nAI,"Transformers use self attention to model sequences."\n';
  const csvRes = parseUploadedDataset('data.csv', csv);
  assert.equal(csvRes.detectedFormat, 'csv');
  assert.equal(csvRes.facts.length, 1);
  assert.equal(csvRes.facts[0].topic, 'AI');

  const jsonl = '{"topic":"Space","statement":"Rockets reach orbit using multi stage propulsion systems."}\n';
  const jlRes = parseUploadedDataset('corpus.jsonl', jsonl);
  assert.equal(jlRes.detectedFormat, 'jsonl');
  assert.equal(jlRes.facts.length, 1);
});

test('gpuWorkerBridge validates safe URLs and generates self-contained worker script', () => {
  assert.equal(isSafeWorkerUrl('http://localhost:8787'), true);
  assert.equal(isSafeWorkerUrl('http://127.0.0.1:8787'), true);
  assert.equal(isSafeWorkerUrl('https://my-gpu-tunnel.example.com'), true);
  assert.equal(isSafeWorkerUrl('http://evil.example.com:8787'), false);
  assert.equal(isSafeWorkerUrl('ftp://localhost:8787'), false);

  const script = generateGpuWorkerScript();
  assert.ok(script.includes('class MiniGPT'));
  assert.ok(script.includes('def run_lora_finetune'));
  assert.ok(script.includes('@app.post("/train")'));
});
