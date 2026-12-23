import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildDeterministicParallelPlan,
  buildMultimodalDatasetJsonl,
  cleanupAfterModelDelete,
  deduplicateMediaItems,
  evaluateMediaPackReadiness,
  executeParallelLanes,
  normalizeMediaLabel,
  WORKSPACE_BACKUP_KEYS,
  type CollectedMediaItem,
  type CollectedMediaPack,
} from './parallelAgentWorkflow';

test('normalizeMediaLabel produces safe lowercase class slugs', () => {
  assert.equal(normalizeMediaLabel('Solar Energy! 2026 Panels'), 'solar_energy_2026');
  assert.equal(normalizeMediaLabel('   '), 'sample');
});

test('deduplicateMediaItems removes duplicate modality+URL entries', () => {
  const mk = (id: string, url: string): CollectedMediaItem => ({
    id,
    modality: 'image',
    source: 'wikimedia-commons',
    title: 'Sample',
    url,
    mimeType: 'image/jpeg',
    license: 'CC-BY-4.0',
    label: 'solar',
    fetchedAt: '2026-01-01T00:00:00.000Z',
  });
  const result = deduplicateMediaItems([
    mk('1', 'https://upload.wikimedia.org/a.jpg'),
    mk('2', 'HTTPS://UPLOAD.WIKIMEDIA.ORG/A.JPG'),
    mk('3', 'https://upload.wikimedia.org/b.jpg'),
  ]);
  assert.equal(result.length, 2);
  assert.deepEqual(result.map((r) => r.id), ['1', '3']);
});

test('buildDeterministicParallelPlan picks honest local provider and upgrade strategy', () => {
  const plan = buildDeterministicParallelPlan('ocean waves', ['image', 'audio', 'video'], {
    upgradeModelName: 'WaveNet Mini',
    preferredEpochs: 12,
  });
  assert.equal(plan.provider, 'local-deterministic');
  assert.equal(plan.recommendedEpochs, 12);
  assert.equal(plan.recommendedGpuModality, 'image');
  assert.match(plan.upgradeStrategy, /WaveNet Mini/);
  assert.match(plan.queries.audio, /sound/i);
});

test('executeParallelLanes runs lanes concurrently and isolates failures', async () => {
  const events: string[] = [];
  const res = await executeParallelLanes(
    [
      {
        id: 'image-collector',
        label: 'Images',
        modality: 'image',
        run: async () => {
          await new Promise((r) => setTimeout(r, 25));
          return { itemCount: 4, summary: '4 images', data: ['i1', 'i2'] };
        },
      },
      {
        id: 'audio-collector',
        label: 'Audio',
        modality: 'audio',
        run: async () => {
          await new Promise((r) => setTimeout(r, 10));
          throw new Error('upstream timeout');
        },
      },
      {
        id: 'video-collector',
        label: 'Video',
        modality: 'video',
        run: async () => {
          await new Promise((r) => setTimeout(r, 25));
          return { itemCount: 2, summary: '2 videos', data: ['v1'] };
        },
      },
    ],
    (lane) => events.push(`${lane.id}:${lane.status}`)
  );

  assert.equal(res.lanes.length, 3);
  assert.equal(res.results.filter((r) => r.ok).length, 2);
  assert.equal(res.results.filter((r) => !r.ok).length, 1);
  assert.equal(res.lanes.find((l) => l.id === 'audio-collector')?.status, 'failed');
  assert.equal(res.lanes.find((l) => l.id === 'image-collector')?.status, 'completed');
  assert.equal(res.lanes.find((l) => l.id === 'video-collector')?.status, 'completed');
  assert.ok(events.includes('image-collector:running'));
  assert.ok(events.includes('audio-collector:failed'));
});

test('buildMultimodalDatasetJsonl and evaluateMediaPackReadiness produce valid training manifest', () => {
  const pack: CollectedMediaPack = {
    topic: 'wind turbine',
    collectedAt: '2026-01-01T00:00:00.000Z',
    images: [
      {
        id: 'i1',
        modality: 'image',
        source: 'wikimedia-commons',
        title: 'Turbine 1',
        url: 'https://upload.wikimedia.org/t1.jpg',
        mimeType: 'image/jpeg',
        license: 'CC0',
        label: 'wind_turbine',
        fetchedAt: '2026-01-01T00:00:00.000Z',
      },
      {
        id: 'i2',
        modality: 'image',
        source: 'wikimedia-commons',
        title: 'Turbine 2',
        url: 'https://upload.wikimedia.org/t2.jpg',
        mimeType: 'image/jpeg',
        license: 'CC-BY-4.0',
        label: 'wind_turbine',
        fetchedAt: '2026-01-01T00:00:00.000Z',
      },
    ],
    audio: [
      {
        id: 'a1',
        modality: 'audio',
        source: 'internet-archive',
        title: 'Wind Sound',
        url: 'https://archive.org/download/wind1',
        mimeType: 'audio/mpeg',
        license: 'Open',
        label: 'wind_turbine',
        fetchedAt: '2026-01-01T00:00:00.000Z',
      },
    ],
    video: [],
    textFactCount: 5,
    hfDatasets: [],
    notes: [],
  };

  const jsonl = buildMultimodalDatasetJsonl(pack);
  const rows = jsonl.split('\n').map((l) => JSON.parse(l) as Record<string, unknown>);
  assert.equal(rows.length, 3);
  assert.equal(rows[0].modality, 'image');
  assert.equal(rows[2].modality, 'audio');

  const readiness = evaluateMediaPackReadiness(pack);
  assert.equal(readiness.totalMedia, 3);
  assert.equal(readiness.imageReady, true);
  assert.equal(readiness.audioReady, true);
  assert.equal(readiness.videoReady, false);
  assert.equal(readiness.multimodalReady, true);
});

test('cleanupAfterModelDelete purges registry entry and reassigns selectedId safely', () => {
  const models = [{ id: 'm1' }, { id: 'm2' }];
  const reg = [{ id: 'm1' }, { id: 'm2' }, { id: 'm3' }];
  const res = cleanupAfterModelDelete(models, 'm1', 'm1', reg);
  assert.deepEqual(res.nextItems, [{ id: 'm2' }]);
  assert.equal(res.nextSelectedId, 'm2');
  assert.deepEqual(res.nextRegistryIds, ['m2', 'm3']);

  const empty = cleanupAfterModelDelete([{ id: 'm2' }], 'm2', 'm2', [{ id: 'm2' }]);
  assert.equal(empty.nextSelectedId, null);
  assert.deepEqual(empty.nextRegistryIds, []);
});

test('WORKSPACE_BACKUP_KEYS includes critical manifests, backups, multimodal artifacts and BPE tokenizer', () => {
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('datasetManifests'));
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('modelBackups'));
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('multimodalArtifacts'));
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('bpeTokenizerArtifact'));
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('models'));
  assert.ok(WORKSPACE_BACKUP_KEYS.includes('actionModels'));
});
