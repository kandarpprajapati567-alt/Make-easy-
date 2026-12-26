import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classifyLicenseValue,
  cleanPlainText,
  cleanWikimediaMetadata,
  decodeHtmlEntities,
  extractHfTagFacets,
  extractReadmeSummary,
  formatBytes,
  inferFormatFromPath,
  isValidHfRepoId,
  normalizeHfDatasetSummary,
  normalizeMimeType,
  parseIaDurationSeconds,
  selectBestIaMediaFile,
  validateMediaMetadata,
} from './metadataNormalizer.ts';

test('decodeHtmlEntities and cleanPlainText decode named, decimal, hex and double-encoded entities safely', () => {
  assert.equal(decodeHtmlEntities('CC&nbsp;BY-SA&nbsp;4.0 &amp;copy; 2026'), 'CC BY-SA 4.0 © 2026');
  assert.equal(decodeHtmlEntities('Solar&#160;Energy &#8211; Part &#x27;1&#x27;'), "Solar Energy – Part '1'");
  assert.equal(
    cleanPlainText('<a href="https://example.org">Jane &amp; John</a><script>alert(1)</script> &nbsp; CC&nbsp;BY 4.0'),
    'Jane & John CC BY 4.0'
  );
  assert.equal(
    cleanPlainText('&lt;span class=&quot;fn&quot;&gt;Author&amp;nbsp;Name&lt;/span&gt;'),
    'Author Name'
  );
});

test('cleanWikimediaMetadata distinguishes missing vs unknown licenses/authors and cleans attribution', () => {
  const rich = cleanWikimediaMetadata({
    LicenseShortName: { value: 'CC&nbsp;BY-SA&nbsp;4.0' },
    LicenseUrl: { value: 'https://creativecommons.org/licenses/by-sa/4.0' },
    Artist: { value: '<a href="https://commons.wikimedia.org/wiki/User:Test">Test&nbsp;Photo</a>' },
    Attribution: { value: 'Photo by <b>Test&amp;Co</b>' },
  });
  assert.equal(rich.license, 'CC BY-SA 4.0');
  assert.equal(rich.licenseState, 'present');
  assert.equal(rich.licenseUrl, 'https://creativecommons.org/licenses/by-sa/4.0');
  assert.equal(rich.author, 'Test Photo');
  assert.equal(rich.authorState, 'present');
  assert.equal(rich.attribution, 'Photo by Test&Co');

  const missing = cleanWikimediaMetadata({});
  assert.equal(missing.license, null);
  assert.equal(missing.licenseState, 'missing');
  assert.equal(missing.author, null);
  assert.equal(missing.authorState, 'missing');

  const unknown = cleanWikimediaMetadata({
    LicenseShortName: { value: 'Unknown' },
    Artist: { value: 'Unknown author' },
  });
  assert.equal(unknown.license, 'Unknown');
  assert.equal(unknown.licenseState, 'unknown');
  assert.equal(unknown.author, 'Unknown');
  assert.equal(unknown.authorState, 'unknown');
});

test('normalizeMimeType fixes Openverse aliases and never fabricates MIME when missing/unknown', () => {
  assert.equal(normalizeMimeType('jpg', 'image').mimeType, 'image/jpeg');
  assert.equal(normalizeMimeType('svg', 'image').mimeType, 'image/svg+xml');
  assert.equal(normalizeMimeType('tif', 'image').mimeType, 'image/tiff');
  assert.equal(normalizeMimeType('mp3', 'audio').mimeType, 'audio/mpeg');
  assert.equal(normalizeMimeType('m4a', 'audio').mimeType, 'audio/mp4');
  assert.equal(normalizeMimeType('audio/mp3', 'audio').mimeType, 'audio/mpeg');
  assert.equal(normalizeMimeType('image/image/png', 'image').mimeType, 'image/png');
  assert.equal(normalizeMimeType(undefined, 'image', 'https://cdn.example.org/pic.webp?w=600').mimeType, 'image/webp');

  const missing = normalizeMimeType(undefined, 'audio', 'https://cdn.example.org/stream');
  assert.equal(missing.mimeType, null);
  assert.equal(missing.state, 'missing');

  const unknown = normalizeMimeType('mysteryfmt', 'video', 'https://cdn.example.org/clip');
  assert.equal(unknown.mimeType, null);
  assert.equal(unknown.state, 'unknown');

  const mismatch = normalizeMimeType('image/png', 'audio');
  assert.equal(mismatch.state, 'invalid');
});

test('selectBestIaMediaFile picks real downloadable media files with size/duration and ignores junk files', () => {
  const bestAudio = selectBestIaMediaFile(
    'ocean-waves-2026',
    [
      { name: 'ocean-waves_meta.xml', format: 'Metadata', size: '1200' },
      { name: '__ia_thumb.jpg', format: 'JPEG Thumb', size: '4500' },
      { name: 'waves clip.mp3', format: 'VBR MP3', size: '482000', length: '01:15', source: 'original' },
      { name: 'waves.ogg', format: 'Ogg Vorbis', size: '310000', length: '75.2' },
    ],
    'audio'
  );
  assert.ok(bestAudio);
  assert.equal(bestAudio.name, 'waves clip.mp3');
  assert.equal(bestAudio.mimeType, 'audio/mpeg');
  assert.equal(bestAudio.sizeBytes, 482000);
  assert.equal(bestAudio.durationSec, 75);
  assert.equal(bestAudio.downloadUrl, 'https://archive.org/download/ocean-waves-2026/waves%20clip.mp3');

  const none = selectBestIaMediaFile(
    'xml-only',
    [{ name: 'item_meta.xml', format: 'Metadata', size: '500' }],
    'video'
  );
  assert.equal(none, null);
  assert.equal(parseIaDurationSeconds('01:02:03'), 3723);
  assert.equal(parseIaDurationSeconds('bad'), null);
});

test('validateMediaMetadata rejects invalid URLs and distinguishes missing vs unknown fields', () => {
  const bad = validateMediaMetadata({
    modality: 'image',
    url: 'javascript:alert(1)',
    sourceUrl: null,
    mimeType: null,
    license: 'unknown',
    retrievedAt: 'invalid-date',
  });
  assert.equal(bad.valid, false);
  assert.equal(bad.fieldStates.url, 'invalid');
  assert.equal(bad.fieldStates.sourceUrl, 'missing');
  assert.equal(bad.fieldStates.mimeType, 'missing');
  assert.equal(bad.fieldStates.license, 'unknown');
  assert.equal(bad.fieldStates.retrievedAt, 'invalid');

  const good = validateMediaMetadata({
    modality: 'image',
    url: 'https://upload.wikimedia.org/sample.jpg',
    sourceUrl: 'https://commons.wikimedia.org/wiki/File:Sample.jpg',
    mimeType: 'image/jpeg',
    license: 'CC BY 4.0',
    author: 'Photographer',
    sizeBytes: 120000,
    width: 800,
    height: 600,
    retrievedAt: '2026-12-23T10:00:00.000Z',
  });
  assert.equal(good.valid, true);
  assert.equal(good.metadataStatus, 'complete');
  assert.equal(good.warnings.length, 0);
});

test('HF metadata helpers validate repo IDs, extract card/tag facets, and report missing fields honestly', () => {
  assert.equal(isValidHfRepoId('mozilla-foundation/common_voice_17_0'), true);
  assert.equal(isValidHfRepoId('../evil/repo'), false);
  assert.equal(isValidHfRepoId('foo bar'), false);

  const facets = extractHfTagFacets(
    ['language:hi', 'language:en', 'license:apache-2.0', 'modality:audio', 'task_categories:automatic-speech-recognition', 'hindi', 'speech'],
    { size_categories: ['10K<n<100K'] }
  );
  assert.deepEqual(facets.languages, ['hi', 'en']);
  assert.deepEqual(facets.modalities, ['audio']);
  assert.deepEqual(facets.taskCategories, ['automatic-speech-recognition']);
  assert.equal(facets.license, 'apache-2.0');
  assert.equal(facets.licenseState, 'present');
  assert.equal(facets.sizeCategory, '10K<n<100K');
  assert.deepEqual(facets.tags, ['hindi', 'speech']);

  const summary = normalizeHfDatasetSummary(
    { id: 'org/no-meta-ds', downloads: 42, likes: 5, tags: [] },
    '2026-12-23T10:00:00.000Z'
  );
  assert.ok(summary);
  assert.equal(summary.license, null);
  assert.equal(summary.licenseStatus, 'missing');
  assert.equal(summary.metadataStatus, 'partial');
  assert.equal(summary.downloadStatus, 'search-result-only');
  assert.ok(summary.warnings.length >= 3);

  const readme = `---\nlicense: mit\ntags:\n- audio\n---\n# My Dataset\n\n![badge](https://img.shields.io/badge.svg)\nClean **Hindi** &amp; English speech corpus.`;
  assert.equal(extractReadmeSummary(readme), 'My Dataset Clean Hindi & English speech corpus.');
  assert.equal(inferFormatFromPath('data/train-00000.parquet'), 'parquet');
  assert.equal(formatBytes(1536), '1.5 KB');
  assert.equal(formatBytes(null), 'Size unknown');
  assert.equal(classifyLicenseValue('cc-by-4.0').license, 'CC BY 4.0');
});
