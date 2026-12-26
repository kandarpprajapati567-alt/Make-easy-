/**
 * ModelFoundry — Dataset Metadata Normalization, Entity Decoding & Validation
 * Pure TypeScript module (zero React/DOM/Node dependencies).
 * Shared by server.ts, parallelAgentWorkflow.ts, UI components, and unit tests.
 *
 * Principles:
 *   1. Never invent missing license, MIME type, file size, split, or download URL values.
 *   2. Explicitly distinguish `present`, `missing`, `unknown`, and `invalid` field states.
 *   3. Decode HTML entities safely without injecting raw HTML into the DOM.
 *   4. Separate search results / metadata lookups from genuinely downloaded training bytes.
 */

export type MetadataFieldState = 'present' | 'missing' | 'unknown' | 'invalid';

export type DatasetDownloadStatus =
  | 'search-result-only'
  | 'metadata-fetched'
  | 'prepared-manifest'
  | 'downloaded';

export type MediaFieldKey =
  | 'url'
  | 'sourceUrl'
  | 'mimeType'
  | 'license'
  | 'author'
  | 'sizeBytes'
  | 'dimensions'
  | 'durationSec'
  | 'retrievedAt';

export type HfFieldKey =
  | 'sourceUrl'
  | 'license'
  | 'cardSummary'
  | 'tags'
  | 'languages'
  | 'modalities'
  | 'tasks'
  | 'files'
  | 'splits'
  | 'retrievedAt';

export interface HfDatasetFile {
  path: string;
  sizeBytes: number | null;
  format: string | null;
  downloadUrl: string;
  lfsSha256?: string | null;
}

export interface HfDatasetSplit {
  config: string;
  split: string;
  numExamples?: number | null;
}

export interface HfDatasetSummary {
  id: string;
  author: string;
  downloads: number;
  likes: number;
  pipelineTag?: string | null;
  gated: boolean;
  libraryName?: string | null;
  license: string | null;
  licenseStatus: MetadataFieldState;
  tags: string[];
  languages: string[];
  modalities: string[];
  taskCategories: string[];
  sourceUrl: string;
  retrievedAt: string;
  metadataStatus: 'complete' | 'partial';
  downloadStatus: DatasetDownloadStatus;
  warnings: string[];
}

export interface HfDatasetDetail extends HfDatasetSummary {
  description: string | null;
  cardSummary: string | null;
  lastModified: string | null;
  sizeCategory: string | null;
  totalFileBytes: number | null;
  fileCount: number;
  files: HfDatasetFile[];
  splits: HfDatasetSplit[];
  fieldStates: Record<HfFieldKey, MetadataFieldState>;
  partialFailures: string[];
}

export interface NormalizedMimeResult {
  mimeType: string | null;
  state: MetadataFieldState;
  note?: string;
}

export interface IaFileEntry {
  name?: string;
  format?: string;
  size?: string | number;
  length?: string | number;
  width?: string | number;
  height?: string | number;
  source?: string;
  md5?: string;
  sha1?: string;
  original?: string;
}

export interface SelectedIaFile {
  name: string;
  format: string | null;
  mimeType: string | null;
  mimeState: MetadataFieldState;
  sizeBytes: number | null;
  durationSec: number | null;
  width: number | null;
  height: number | null;
  downloadUrl: string;
}

const NAMED_HTML_ENTITIES: Record<string, string> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'",
  nbsp: ' ',
  ensp: ' ',
  emsp: ' ',
  thinsp: ' ',
  copy: '©',
  reg: '®',
  trade: '™',
  ndash: '–',
  mdash: '—',
  lsquo: '‘',
  rsquo: '’',
  ldquo: '“',
  rdquo: '”',
  hellip: '…',
  bull: '•',
  middot: '·',
  deg: '°',
  times: '×',
  divide: '÷',
  plusmn: '±',
  sect: '§',
  para: '¶',
  laquo: '«',
  raquo: '»',
  eacute: 'é',
  egrave: 'è',
  aacute: 'á',
  agrave: 'à',
  oacute: 'ó',
  uacute: 'ú',
  ntilde: 'ñ',
  ccedil: 'ç',
  uuml: 'ü',
  ouml: 'ö',
  auml: 'ä',
  szlig: 'ß',
};

const UNKNOWN_SENTINELS = new Set([
  '',
  'n/a',
  'na',
  'none',
  'null',
  'undefined',
  'unknown',
  'unspecified',
  'not specified',
  'tbd',
  'other',
  'no license',
]);

/**
 * Safely validates http/https URLs (blocks javascript:, data:, file:, etc.).
 */
export function isValidHttpUrl(raw: string | null | undefined): boolean {
  if (!raw || typeof raw !== 'string') return false;
  try {
    const u = new URL(raw.trim());
    return u.protocol === 'https:' || u.protocol === 'http:';
  } catch {
    return false;
  }
}

/**
 * Validates Hugging Face repository IDs (`name` or `namespace/name`).
 */
export function isValidHfRepoId(raw: string): boolean {
  if (!raw || typeof raw !== 'string') return false;
  const trimmed = raw.trim();
  if (trimmed.length < 1 || trimmed.length > 140) return false;
  if (trimmed.includes('..') || trimmed.includes('//')) return false;
  return /^[a-zA-Z0-9._-]+(?:\/[a-zA-Z0-9._-]+)?$/.test(trimmed);
}

/**
 * Decodes HTML/XML named, decimal, and hex entities safely (up to 2 passes for double-encoded
 * Wikimedia metadata like `&amp;copy;` or `&amp;nbsp;`).
 */
export function decodeHtmlEntities(input: string, maxPasses = 2): string {
  if (!input || typeof input !== 'string') return '';
  let out = input;
  const passes = Math.max(1, Math.min(3, maxPasses));
  for (let p = 0; p < passes; p++) {
    const next = out.replace(/&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);/g, (full, entity: string) => {
      if (entity.startsWith('#x') || entity.startsWith('#X')) {
        const code = parseInt(entity.slice(2), 16);
        if (Number.isFinite(code) && code > 0 && code <= 0x10ffff) {
          return String.fromCodePoint(code);
        }
        return full;
      }
      if (entity.startsWith('#')) {
        const code = parseInt(entity.slice(1), 10);
        if (Number.isFinite(code) && code > 0 && code <= 0x10ffff) {
          return String.fromCodePoint(code);
        }
        return full;
      }
      const mapped = NAMED_HTML_ENTITIES[entity.toLowerCase()];
      return mapped !== undefined ? mapped : full;
    });
    if (next === out) break;
    out = next;
  }
  return out.replace(/\u00a0/g, ' ');
}

/**
 * Strips HTML tags and decodes HTML entities into clean plain text safe for React text bindings.
 * Never produces executable markup.
 */
export function cleanPlainText(input: string | null | undefined, maxLen = 400): string {
  if (!input || typeof input !== 'string') return '';
  // First decode in case tags themselves were entity-encoded (&lt;a href=...&gt;)
  let text = decodeHtmlEntities(input, 2);
  // Drop script/style blocks completely before stripping tags
  text = text.replace(/<(script|style)\b[^>]*>[\s\S]*?<\/\1>/gi, ' ');
  // Strip remaining HTML tags
  text = text.replace(/<[^>]+>/g, ' ');
  // Decode entities introduced inside tag text
  text = decodeHtmlEntities(text, 1);
  // Collapse whitespace including non-breaking spaces
  text = text.replace(/[\u00a0\s]+/g, ' ').trim();
  if (maxLen > 0 && text.length > maxLen) {
    return `${text.slice(0, maxLen).trimEnd()}…`;
  }
  return text;
}

/**
 * Normalizes a license string and reports whether it is genuinely present, missing, or unknown.
 */
export function classifyLicenseValue(raw: string | null | undefined): {
  license: string | null;
  state: MetadataFieldState;
} {
  if (raw === null || raw === undefined) {
    return { license: null, state: 'missing' };
  }
  const cleaned = cleanPlainText(String(raw), 96);
  if (!cleaned) {
    return { license: null, state: 'missing' };
  }
  const lower = cleaned.toLowerCase();
  if (UNKNOWN_SENTINELS.has(lower)) {
    return { license: 'Unknown', state: 'unknown' };
  }
  const ccSlug = cleaned.match(/^cc[\s_-]*(0|by(?:-[a-z]{2}){0,2})(?:[\s_-]+(\d+(?:\.\d+)?))?$/i);
  if (ccSlug) {
    const code = ccSlug[1].toUpperCase();
    const ver = ccSlug[2] ? ` ${ccSlug[2]}` : '';
    return { license: `CC ${code}${ver}`.replace(/^CC 0\b/, 'CC0'), state: 'present' };
  }
  if (/^cc[\s_-]*(0|by|by-sa|by-nc|by-nd|by-nc-sa|by-nc-nd)\b/i.test(cleaned)) {
    const normalized = cleaned
      .replace(/^cc[\s_-]+/i, 'CC ')
      .replace(/\s+/g, ' ')
      .trim();
    return { license: normalized, state: 'present' };
  }
  return { license: cleaned, state: 'present' };
}

/**
 * Cleans Wikimedia Commons extmetadata fields (`LicenseShortName`, `UsageTerms`, `LicenseUrl`,
 * `Artist`, `Attribution`, `Credit`) with entity decoding and honest attribution labeling.
 */
export function cleanWikimediaMetadata(ext: {
  LicenseShortName?: { value?: string };
  UsageTerms?: { value?: string };
  LicenseUrl?: { value?: string };
  Artist?: { value?: string };
  Attribution?: { value?: string };
  Credit?: { value?: string };
}): {
  license: string | null;
  licenseState: MetadataFieldState;
  licenseUrl: string | null;
  author: string | null;
  authorState: MetadataFieldState;
  attribution: string | null;
} {
  const rawShort = cleanPlainText(ext.LicenseShortName?.value, 80);
  const rawTerms = cleanPlainText(ext.UsageTerms?.value, 120);
  const rawLicenseUrl = typeof ext.LicenseUrl?.value === 'string' ? ext.LicenseUrl.value.trim() : '';
  const licenseUrl = isValidHttpUrl(rawLicenseUrl) ? rawLicenseUrl : null;

  const pickedLic = rawShort || rawTerms || null;
  const licClassified = classifyLicenseValue(pickedLic);

  let rawAuthor = cleanPlainText(ext.Artist?.value, 100);
  // Remove leading Wikimedia boilerplate like "Own work" or duplicate whitespace
  if (/^(unknown\s+author|anonymous)$/i.test(rawAuthor)) {
    return {
      license: licClassified.license,
      licenseState: licClassified.state,
      licenseUrl,
      author: 'Unknown',
      authorState: 'unknown',
      attribution: cleanPlainText(ext.Attribution?.value || ext.Credit?.value, 180) || null,
    };
  }
  const authorState: MetadataFieldState = !rawAuthor
    ? 'missing'
    : UNKNOWN_SENTINELS.has(rawAuthor.toLowerCase())
      ? 'unknown'
      : 'present';
  const author = authorState === 'present' ? rawAuthor : authorState === 'unknown' ? 'Unknown' : null;

  const rawAttribution = cleanPlainText(ext.Attribution?.value || ext.Credit?.value, 200);
  const attribution = rawAttribution || (author && licClassified.license ? `${author} · ${licClassified.license}` : null);

  return {
    license: licClassified.license,
    licenseState: licClassified.state,
    licenseUrl,
    author,
    authorState,
    attribution,
  };
}

/**
 * Canonical IANA MIME normalization map across image, audio, and video formats.
 */
const EXTENSION_TO_MIME: Record<string, string> = {
  // Image
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  jpe: 'image/jpeg',
  jfif: 'image/jpeg',
  png: 'image/png',
  webp: 'image/webp',
  gif: 'image/gif',
  svg: 'image/svg+xml',
  svgz: 'image/svg+xml',
  tif: 'image/tiff',
  tiff: 'image/tiff',
  bmp: 'image/bmp',
  avif: 'image/avif',
  heic: 'image/heic',
  heif: 'image/heif',
  ico: 'image/x-icon',
  // Audio
  mp3: 'audio/mpeg',
  mpeg: 'audio/mpeg',
  mpga: 'audio/mpeg',
  wav: 'audio/wav',
  wave: 'audio/wav',
  ogg: 'audio/ogg',
  oga: 'audio/ogg',
  opus: 'audio/opus',
  flac: 'audio/flac',
  m4a: 'audio/mp4',
  aac: 'audio/aac',
  weba: 'audio/webm',
  aif: 'audio/aiff',
  aiff: 'audio/aiff',
  wma: 'audio/x-ms-wma',
  mid: 'audio/midi',
  midi: 'audio/midi',
  // Video
  mp4: 'video/mp4',
  m4v: 'video/mp4',
  webm: 'video/webm',
  ogv: 'video/ogg',
  mov: 'video/quicktime',
  qt: 'video/quicktime',
  mkv: 'video/x-matroska',
  avi: 'video/x-msvideo',
  wmv: 'video/x-ms-wmv',
  flv: 'video/x-flv',
  mpg: 'video/mpeg',
  mpegvideo: 'video/mpeg',
  '3gp': 'video/3gpp',
};

const MIME_ALIASES: Record<string, string> = {
  'image/jpg': 'image/jpeg',
  'image/pjpeg': 'image/jpeg',
  'image/svg': 'image/svg+xml',
  'image/tif': 'image/tiff',
  'image/x-png': 'image/png',
  'image/x-ms-bmp': 'image/bmp',
  'audio/mp3': 'audio/mpeg',
  'audio/x-mp3': 'audio/mpeg',
  'audio/mpeg3': 'audio/mpeg',
  'audio/x-mpeg-3': 'audio/mpeg',
  'audio/x-wav': 'audio/wav',
  'audio/vnd.wave': 'audio/wav',
  'audio/x-flac': 'audio/flac',
  'audio/x-m4a': 'audio/mp4',
  'audio/m4a': 'audio/mp4',
  'audio/x-ogg': 'audio/ogg',
  'application/ogg': 'audio/ogg',
  'video/x-mp4': 'video/mp4',
  'video/mov': 'video/quicktime',
  'video/mkv': 'video/x-matroska',
};

/**
 * Extracts lowercase extension/format from a file path or URL without query/hash.
 */
export function inferFormatFromPath(pathOrUrl: string | null | undefined): string | null {
  if (!pathOrUrl || typeof pathOrUrl !== 'string') return null;
  const cleaned = pathOrUrl.split('?')[0].split('#')[0];
  const lastSegment = cleaned.split('/').pop() || '';
  const dot = lastSegment.lastIndexOf('.');
  if (dot <= 0 || dot === lastSegment.length - 1) return null;
  const ext = lastSegment.slice(dot + 1).toLowerCase();
  if (!/^[a-z0-9]{1,12}$/.test(ext)) return null;
  return ext;
}

/**
 * Normalizes MIME types from Openverse (`filetype`), Wikimedia (`mime`), or Internet Archive
 * (`format`/`name`). NEVER fabricates a default MIME type when unknown/missing.
 */
export function normalizeMimeType(
  raw: string | null | undefined,
  modality: 'image' | 'audio' | 'video',
  urlFallback?: string | null
): NormalizedMimeResult {
  const tryValue = (val: string): string | null => {
    const base = val.split(';')[0].trim().toLowerCase();
    if (!base || UNKNOWN_SENTINELS.has(base)) return null;

    if (base.includes('/')) {
      const aliased = MIME_ALIASES[base] || base;
      // Guard against bogus double prefixes like image/image/jpeg
      if (/^(image|audio|video)\/(image|audio|video)\//.test(aliased)) {
        const inner = aliased.replace(/^(image|audio|video)\//, '');
        return MIME_ALIASES[inner] || inner;
      }
      // Check if subtype is an alias extension like image/jpg or audio/mp3
      const [type, subtype] = aliased.split('/');
      if (type === modality && subtype && EXTENSION_TO_MIME[subtype]?.startsWith(`${modality}/`)) {
        return EXTENSION_TO_MIME[subtype];
      }
      // Accept valid RFC-ish MIME matching modality
      if (/^[a-z0-9.+-]+\/[a-z0-9.+-]+$/.test(aliased)) {
        return aliased;
      }
      return null;
    }

    const strippedDot = base.replace(/^\./, '');
    const mapped = EXTENSION_TO_MIME[strippedDot];
    if (mapped) return mapped;

    // Handle Internet Archive descriptive format names
    if (base.includes('vbr mp3') || base.includes('mp3')) return 'audio/mpeg';
    if (base.includes('flac')) return 'audio/flac';
    if (base.includes('ogg vorbis')) return 'audio/ogg';
    if (base.includes('wave') || base.includes('wav')) return 'audio/wav';
    if (base.includes('opus')) return 'audio/opus';
    if (base.includes('mpeg4') || base.includes('mp4') || base.includes('h.264')) return 'video/mp4';
    if (base.includes('webm')) return modality === 'audio' ? 'audio/webm' : 'video/webm';
    if (base.includes('ogg video') || base.includes('theora')) return 'video/ogg';
    if (base.includes('quicktime')) return 'video/quicktime';
    if (base.includes('matroska')) return 'video/x-matroska';
    if (base.includes('jpeg') || base.includes('jpg')) return 'image/jpeg';
    if (base.includes('png')) return 'image/png';
    if (base.includes('webp')) return 'image/webp';
    if (base.includes('tiff')) return 'image/tiff';
    if (base.includes('svg')) return 'image/svg+xml';
    if (base.includes('gif')) return 'image/gif';

    return null;
  };

  if (typeof raw === 'string' && raw.trim()) {
    const normalized = tryValue(raw);
    if (normalized) {
      if (!normalized.startsWith(`${modality}/`)) {
        return {
          mimeType: normalized,
          state: 'invalid',
          note: `MIME "${normalized}" does not match expected modality "${modality}".`,
        };
      }
      return { mimeType: normalized, state: 'present' };
    }
    // Raw value existed but was unrecognized -> try URL extension before reporting unknown
    if (urlFallback) {
      const ext = inferFormatFromPath(urlFallback);
      const fromUrl = ext ? EXTENSION_TO_MIME[ext] : null;
      if (fromUrl && fromUrl.startsWith(`${modality}/`)) {
        return {
          mimeType: fromUrl,
          state: 'present',
          note: `Normalized from URL extension ".${ext}" (unrecognized source value "${raw.trim()}").`,
        };
      }
    }
    return {
      mimeType: null,
      state: 'unknown',
      note: `Unrecognized format/MIME value: "${raw.trim()}".`,
    };
  }

  // Raw missing — inspect URL extension honestly
  if (urlFallback) {
    const ext = inferFormatFromPath(urlFallback);
    const fromUrl = ext ? EXTENSION_TO_MIME[ext] : null;
    if (fromUrl && fromUrl.startsWith(`${modality}/`)) {
      return {
        mimeType: fromUrl,
        state: 'present',
        note: `Derived from real file extension ".${ext}".`,
      };
    }
  }

  return {
    mimeType: null,
    state: 'missing',
    note: 'Source did not provide MIME type or recognized file extension.',
  };
}

/**
 * Parses Internet Archive duration values (`"123.45"`, `"03:25"`, `"01:02:03"`).
 */
export function parseIaDurationSeconds(raw: string | number | null | undefined): number | null {
  if (raw === null || raw === undefined) return null;
  if (typeof raw === 'number') {
    return Number.isFinite(raw) && raw > 0 ? Math.round(raw * 10) / 10 : null;
  }
  const s = String(raw).trim();
  if (!s) return null;
  if (/^\d+(\.\d+)?$/.test(s)) {
    const n = parseFloat(s);
    return Number.isFinite(n) && n > 0 ? Math.round(n * 10) / 10 : null;
  }
  if (/^\d+:\d{1,2}(:\d{1,2}(\.\d+)?)?$/.test(s)) {
    const parts = s.split(':').map(Number);
    if (parts.some((n) => !Number.isFinite(n))) return null;
    const total =
      parts.length === 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1];
    return total > 0 ? Math.round(total * 10) / 10 : null;
  }
  return null;
}

function parsePositiveInt(raw: string | number | null | undefined): number | null {
  if (raw === null || raw === undefined) return null;
  const n = typeof raw === 'number' ? raw : parseInt(String(raw), 10);
  return Number.isFinite(n) && n > 0 ? Math.round(n) : null;
}

function encodePathSegments(filePath: string): string {
  return filePath
    .split('/')
    .map((seg) => encodeURIComponent(seg))
    .join('/');
}

const IA_EXCLUDED_EXTS = new Set([
  'xml',
  'sqlite',
  'torrent',
  'json',
  'txt',
  'md',
  'afpk',
  'png_thumb',
  'thumb',
  'gz',
  'zip',
  'tar',
  'cue',
  'm3u',
  'sfv',
]);

const IA_FORMAT_PRIORITY: Record<'image' | 'audio' | 'video', string[]> = {
  image: ['jpeg', 'jpg', 'png', 'webp', 'gif', 'tiff', 'tif', 'bmp', 'svg'],
  audio: ['mp3', 'ogg', 'flac', 'wav', 'm4a', 'opus', 'aac', 'weba'],
  video: ['mp4', 'webm', 'ogv', 'm4v', 'mov', 'mkv', 'avi'],
};

/**
 * Picks the best real downloadable media file from Internet Archive `metadata/{id}` `files[]`.
 * Returns null if no genuine file matches the modality (never guesses directory URLs!).
 */
export function selectBestIaMediaFile(
  identifier: string,
  files: IaFileEntry[] | null | undefined,
  modality: 'image' | 'audio' | 'video'
): SelectedIaFile | null {
  if (!identifier || !Array.isArray(files) || files.length === 0) return null;
  const priorities = IA_FORMAT_PRIORITY[modality];

  const candidates: Array<SelectedIaFile & { score: number }> = [];
  for (const f of files) {
    const name = typeof f.name === 'string' ? f.name.trim() : '';
    if (!name || name.startsWith('__') || name.includes('..')) continue;
    const lower = name.toLowerCase();
    // Skip IA generated thumbnails when picking full image/audio/video files
    if (lower.includes('_thumb') || lower.includes('__ia_thumb')) continue;
    const ext = inferFormatFromPath(name);
    if (ext && IA_EXCLUDED_EXTS.has(ext)) continue;

    const mimeResult = normalizeMimeType(f.format || ext, modality, name);
    if (!mimeResult.mimeType || !mimeResult.mimeType.startsWith(`${modality}/`)) continue;

    const pIdx = ext ? priorities.indexOf(ext) : -1;
    let score = pIdx >= 0 ? 100 - pIdx * 5 : 40;
    if (f.source === 'original') score += 10;
    const sizeBytes = parsePositiveInt(f.size);
    if (sizeBytes !== null) score += 2;

    candidates.push({
      name,
      format: f.format ? cleanPlainText(f.format, 48) : ext,
      mimeType: mimeResult.mimeType,
      mimeState: mimeResult.state,
      sizeBytes,
      durationSec: parseIaDurationSeconds(f.length),
      width: parsePositiveInt(f.width),
      height: parsePositiveInt(f.height),
      downloadUrl: `https://archive.org/download/${encodeURIComponent(identifier)}/${encodePathSegments(name)}`,
      score,
    });
  }

  if (candidates.length === 0) return null;
  candidates.sort((a, b) => b.score - a.score);
  const { score: _s, ...best } = candidates[0];
  return best;
}

/**
 * Validates every metadata field of a collected media item before saving or exporting.
 * Returns explicit field states (`present` / `missing` / `unknown` / `invalid`), warnings, and
 * whether the item is safe to save (hard-rejects invalid primary URLs).
 */
export function validateMediaMetadata(item: {
  modality: 'image' | 'audio' | 'video';
  url?: string | null;
  sourceUrl?: string | null;
  mimeType?: string | null;
  license?: string | null;
  author?: string | null;
  sizeBytes?: number | null;
  width?: number | null;
  height?: number | null;
  durationSec?: number | null;
  retrievedAt?: string | null;
}): {
  valid: boolean;
  metadataStatus: 'complete' | 'partial';
  fieldStates: Record<MediaFieldKey, MetadataFieldState>;
  warnings: string[];
  errors: string[];
} {
  const warnings: string[] = [];
  const errors: string[] = [];

  const urlOk = isValidHttpUrl(item.url);
  if (!urlOk) errors.push('Invalid or missing primary download URL.');

  const sourceUrlState: MetadataFieldState = !item.sourceUrl
    ? 'missing'
    : isValidHttpUrl(item.sourceUrl)
      ? 'present'
      : 'invalid';
  if (sourceUrlState !== 'present') {
    warnings.push(
      sourceUrlState === 'missing'
        ? 'Original source page URL is missing.'
        : 'Original source page URL is invalid.'
    );
  }

  const mimeRes = normalizeMimeType(item.mimeType, item.modality, item.url);
  if (mimeRes.state !== 'present') {
    warnings.push(mimeRes.note || `MIME type is ${mimeRes.state}.`);
  }

  const licRes = classifyLicenseValue(item.license);
  if (licRes.state !== 'present') {
    warnings.push(`License metadata is ${licRes.state}.`);
  }

  const authorState: MetadataFieldState = !item.author
    ? 'missing'
    : UNKNOWN_SENTINELS.has(item.author.trim().toLowerCase())
      ? 'unknown'
      : 'present';

  const sizeState: MetadataFieldState =
    item.sizeBytes === null || item.sizeBytes === undefined
      ? 'missing'
      : Number.isFinite(item.sizeBytes) && item.sizeBytes > 0
        ? 'present'
        : 'invalid';

  const dimensionsState: MetadataFieldState =
    item.modality === 'audio'
      ? 'missing'
      : item.width && item.height && item.width > 0 && item.height > 0
        ? 'present'
        : item.width !== undefined || item.height !== undefined
          ? 'invalid'
          : 'missing';

  const durationState: MetadataFieldState =
    item.modality === 'image'
      ? 'missing'
      : item.durationSec !== null && item.durationSec !== undefined
        ? Number.isFinite(item.durationSec) && item.durationSec > 0
          ? 'present'
          : 'invalid'
        : 'missing';

  const retrievedState: MetadataFieldState = !item.retrievedAt
    ? 'missing'
    : Number.isNaN(Date.parse(item.retrievedAt))
      ? 'invalid'
      : 'present';
  if (retrievedState !== 'present') {
    warnings.push('Retrieval timestamp is missing or invalid.');
  }

  const fieldStates: Record<MediaFieldKey, MetadataFieldState> = {
    url: urlOk ? 'present' : 'invalid',
    sourceUrl: sourceUrlState,
    mimeType: mimeRes.state,
    license: licRes.state,
    author: authorState,
    sizeBytes: sizeState,
    dimensions: dimensionsState,
    durationSec: durationState,
    retrievedAt: retrievedState,
  };

  const hasCoreGap =
    sourceUrlState !== 'present' ||
    mimeRes.state !== 'present' ||
    licRes.state !== 'present' ||
    retrievedState !== 'present';

  return {
    valid: errors.length === 0,
    metadataStatus: hasCoreGap ? 'partial' : 'complete',
    fieldStates,
    warnings,
    errors,
  };
}

/**
 * Strips YAML frontmatter from a Hugging Face README.md dataset card and returns a clean
 * plain-text excerpt safe to display in UI text nodes.
 */
export function extractReadmeSummary(rawMarkdown: string | null | undefined, maxLen = 420): string | null {
  if (!rawMarkdown || typeof rawMarkdown !== 'string') return null;
  let body = rawMarkdown;
  // Strip YAML frontmatter block if present
  if (body.startsWith('---')) {
    const endIdx = body.indexOf('\n---', 3);
    if (endIdx > 0) {
      body = body.slice(endIdx + 4);
    }
  }
  // Remove markdown image badges, HTML tags, headings markers, and code fences
  body = body
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/!\[[^\]]*\]\([^)]+\)/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/[*_`>|]/g, ' ');
  const clean = cleanPlainText(body, maxLen);
  return clean || null;
}

/**
 * Extracts structured tags (`language:`, `license:`, `modality:`, `task_categories:`, `size_categories:`)
 * from Hugging Face Hub `tags[]` and `cardData` without fabricating missing fields.
 */
export function extractHfTagFacets(
  tagsInput: unknown,
  cardDataInput?: Record<string, unknown> | null
): {
  tags: string[];
  languages: string[];
  modalities: string[];
  taskCategories: string[];
  license: string | null;
  licenseState: MetadataFieldState;
  sizeCategory: string | null;
} {
  const rawTags = Array.isArray(tagsInput)
    ? tagsInput.filter((t): t is string => typeof t === 'string' && t.trim().length > 0).map((t) => t.trim())
    : [];
  const card = cardDataInput && typeof cardDataInput === 'object' ? cardDataInput : {};

  const pickStringArray = (val: unknown): string[] => {
    if (typeof val === 'string' && val.trim()) return [val.trim()];
    if (Array.isArray(val)) {
      return val.filter((x): x is string => typeof x === 'string' && x.trim().length > 0).map((x) => x.trim());
    }
    return [];
  };

  const extractPrefixed = (prefix: string): string[] =>
    rawTags
      .filter((t) => t.toLowerCase().startsWith(prefix))
      .map((t) => t.slice(prefix.length).trim())
      .filter(Boolean);

  const uniq = (arr: string[]) => Array.from(new Set(arr)).slice(0, 20);

  const languages = uniq([...pickStringArray(card.language), ...extractPrefixed('language:')]);
  const modalities = uniq([...pickStringArray(card.modality), ...extractPrefixed('modality:')]);
  const taskCategories = uniq([
    ...pickStringArray(card.task_categories),
    ...extractPrefixed('task_categories:'),
  ]);
  const sizeCategories = uniq([
    ...pickStringArray(card.size_categories),
    ...extractPrefixed('size_categories:'),
  ]);

  const cardLicenses = pickStringArray(card.license);
  const tagLicenses = extractPrefixed('license:');
  const rawLicense = cardLicenses[0] ?? tagLicenses[0] ?? null;
  const licClassified = classifyLicenseValue(rawLicense);

  const generalTags = uniq(
    rawTags.filter((t) => {
      const lower = t.toLowerCase();
      return (
        !lower.startsWith('language:') &&
        !lower.startsWith('license:') &&
        !lower.startsWith('modality:') &&
        !lower.startsWith('task_categories:') &&
        !lower.startsWith('size_categories:')
      );
    })
  );

  return {
    tags: generalTags,
    languages,
    modalities,
    taskCategories,
    license: licClassified.license,
    licenseState: licClassified.state,
    sizeCategory: sizeCategories[0] ?? null,
  };
}

/**
 * Formats byte counts cleanly without guessing unknown sizes.
 */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || !Number.isFinite(bytes) || bytes <= 0) {
    return 'Size unknown';
  }
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/**
 * Validates and builds a normalized Hugging Face dataset summary object from Hub search results.
 */
export function normalizeHfDatasetSummary(
  raw: Record<string, unknown>,
  retrievedAt: string
): HfDatasetSummary | null {
  const id = typeof raw.id === 'string' ? raw.id.trim() : '';
  if (!isValidHfRepoId(id)) return null;

  const cardData = raw.cardData && typeof raw.cardData === 'object' ? (raw.cardData as Record<string, unknown>) : null;
  const facets = extractHfTagFacets(raw.tags, cardData);
  const warnings: string[] = [];
  if (facets.licenseState !== 'present') warnings.push(`License is ${facets.licenseState}.`);
  if (facets.languages.length === 0) warnings.push('Language metadata missing.');
  if (facets.modalities.length === 0) warnings.push('Modality metadata missing.');
  if (facets.taskCategories.length === 0) warnings.push('Task category metadata missing.');

  const sourceUrl = `https://huggingface.co/datasets/${id}`;
  return {
    id,
    author: typeof raw.author === 'string' && raw.author.trim() ? raw.author.trim().slice(0, 80) : id.includes('/') ? id.split('/')[0] : 'Unknown',
    downloads: Number.isFinite(Number(raw.downloads)) ? Math.max(0, Number(raw.downloads)) : 0,
    likes: Number.isFinite(Number(raw.likes)) ? Math.max(0, Number(raw.likes)) : 0,
    pipelineTag: typeof raw.pipeline_tag === 'string' ? raw.pipeline_tag : null,
    gated: Boolean(raw.gated),
    libraryName: typeof raw.library_name === 'string' ? raw.library_name : null,
    license: facets.license,
    licenseStatus: facets.licenseState,
    tags: facets.tags,
    languages: facets.languages,
    modalities: facets.modalities,
    taskCategories: facets.taskCategories,
    sourceUrl,
    retrievedAt,
    metadataStatus: warnings.length > 0 ? 'partial' : 'complete',
    downloadStatus: 'search-result-only',
    warnings,
  };
}
