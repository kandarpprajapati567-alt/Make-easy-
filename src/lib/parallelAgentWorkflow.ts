/**
 * ModelFoundry — Parallel Multi-Agent Media Collection & GPU Upgrade Workflow
 * Pure, testable TypeScript module (zero React/DOM dependencies).
 *
 * Orchestrates concurrent agents via Promise.allSettled:
 *   - Image Collector Agent (open CC-licensed images via Wikimedia Commons)
 *   - Audio Collector Agent (open audio clips via Wikimedia Commons / Internet Archive)
 *   - Video Collector Agent (open video clips via Wikimedia Commons / Internet Archive)
 *   - Text Knowledge Agent (Wikipedia / OpenAlex / arXiv)
 *   - Hugging Face Hub Agent (open models & datasets metadata)
 *   - GPU Upgrade Planner Agent (prepares real Colab PyTorch v4 training/upgrade payloads)
 */

import type {
  DatasetDownloadStatus,
  HfDatasetDetail,
  HfDatasetSummary,
  MediaFieldKey,
  MetadataFieldState,
} from './metadataNormalizer.ts';

export type {
  DatasetDownloadStatus,
  HfDatasetDetail,
  HfDatasetSummary,
  MediaFieldKey,
  MetadataFieldState,
};

export type MediaModality = 'image' | 'audio' | 'video' | 'text' | 'multimodal';

export type AgentLaneId =
  | 'image-collector'
  | 'audio-collector'
  | 'video-collector'
  | 'text-collector'
  | 'hf-dataset-finder'
  | 'gpu-upgrade-planner';

export type AgentLaneStatus = 'pending' | 'running' | 'completed' | 'failed' | 'skipped';

export interface CollectedMediaItem {
  id: string;
  modality: 'image' | 'audio' | 'video';
  source: 'openverse' | 'wikimedia-commons' | 'internet-archive';
  title: string;
  url: string;
  thumbnailUrl?: string;
  pageUrl?: string;
  sourceUrl?: string;
  mimeType: string | null;
  license: string | null;
  licenseUrl?: string | null;
  author?: string | null;
  attribution?: string | null;
  width?: number | null;
  height?: number | null;
  durationSec?: number | null;
  sizeBytes?: number | null;
  label: string;
  fetchedAt: string;
  retrievedAt?: string;
  downloadStatus?: DatasetDownloadStatus;
  metadataStatus?: 'complete' | 'partial';
  fieldStates?: Partial<Record<MediaFieldKey, MetadataFieldState>>;
  metadataWarnings?: string[];
}

export interface CollectedMediaPack {
  topic: string;
  collectedAt: string;
  images: CollectedMediaItem[];
  audio: CollectedMediaItem[];
  video: CollectedMediaItem[];
  textFactCount: number;
  hfDatasets: HfDatasetSummary[];
  hfDatasetDetails?: Record<string, HfDatasetDetail>;
  warnings?: string[];
  downloadedImageCount?: number;
  datasetReadinessStatus?:
    | 'search-results-only'
    | 'metadata-prepared'
    | 'partially-downloaded'
    | 'ready-for-training';
  notes: string[];
}

export interface ParallelAgentLaneState {
  id: AgentLaneId;
  label: string;
  modality: MediaModality | 'hub' | 'gpu';
  status: AgentLaneStatus;
  startedAt?: string;
  finishedAt?: string;
  latencyMs?: number;
  itemCount: number;
  summary: string;
  error?: string;
}

export interface AgentProviderStatus {
  openrouter: boolean;
  groq: boolean;
  gemini: boolean;
  hfToken: boolean;
  activeProvider: 'openrouter' | 'groq' | 'gemini' | 'local-deterministic';
  activeModel: string;
  freeMediaSources: string[];
}

export interface ParallelAgentPlanResult {
  provider: string;
  model: string;
  topic: string;
  queries: {
    image: string;
    audio: string;
    video: string;
    text: string;
    hf: string;
  };
  targetModalities: MediaModality[];
  recommendedGpuModality: 'image' | 'audio' | 'video' | 'multimodal' | 'text';
  recommendedEpochs: number;
  upgradeStrategy: string;
  rationale: string;
}

export interface ParallelAgentRunReport {
  runId: string;
  topic: string;
  provider: string;
  startedAt: string;
  finishedAt: string;
  totalDurationMs: number;
  lanes: ParallelAgentLaneState[];
  mediaPack: CollectedMediaPack;
  succeededCount: number;
  failedCount: number;
}

export const EMPTY_MEDIA_PACK = (topic = ''): CollectedMediaPack => ({
  topic,
  collectedAt: new Date().toISOString(),
  images: [],
  audio: [],
  video: [],
  textFactCount: 0,
  hfDatasets: [],
  hfDatasetDetails: {},
  warnings: [],
  downloadedImageCount: 0,
  datasetReadinessStatus: 'search-results-only',
  notes: [],
});

/**
 * Safe label slug derived from topic query (used for automatic class labels).
 */
export function normalizeMediaLabel(raw: string): string {
  const cleaned = raw
    .toLowerCase()
    .replace(/[^a-z0-9\s-]/g, ' ')
    .trim()
    .split(/\s+/)
    .slice(0, 3)
    .join('_');
  return cleaned || 'sample';
}

/**
 * Deduplicates collected media items across URL and normalized title.
 */
export function deduplicateMediaItems(items: CollectedMediaItem[]): CollectedMediaItem[] {
  const seen = new Set<string>();
  const out: CollectedMediaItem[] = [];
  for (const item of items) {
    const key = `${item.modality}:${item.url.trim().toLowerCase()}`;
    if (!item.url || seen.has(key)) continue;
    seen.add(key);
    out.push(item);
  }
  return out;
}

/**
 * Builds an honest deterministic parallel multi-agent plan when no cloud LLM key is configured
 * on the server (or as schema fallback).
 */
export function buildDeterministicParallelPlan(
  topic: string,
  targetModalities: MediaModality[],
  options?: { upgradeModelName?: string; preferredEpochs?: number }
): ParallelAgentPlanResult {
  const cleanTopic = topic.trim() || 'solar energy';
  const mods: MediaModality[] = targetModalities.length > 0 ? targetModalities : ['image', 'audio', 'video', 'text'];
  const primaryGpuModality: ParallelAgentPlanResult['recommendedGpuModality'] =
    mods.includes('multimodal')
      ? 'multimodal'
      : mods.includes('image')
        ? 'image'
        : mods.includes('audio')
          ? 'audio'
          : mods.includes('video')
            ? 'video'
            : 'text';

  const upgradeStrategy = options?.upgradeModelName
    ? `Mirror-backup "${options.upgradeModelName}" before upgrading, then train on newly gathered ${mods.join(', ')} data.`
    : `Collect fresh open-licensed ${mods.join(', ')} data concurrently, verify artifacts, and launch Colab GPU v4 training.`;

  return {
    provider: 'local-deterministic',
    model: 'rule-based-parallel-planner',
    topic: cleanTopic,
    queries: {
      image: cleanTopic,
      audio: `${cleanTopic} sound`,
      video: cleanTopic,
      text: cleanTopic,
      hf: cleanTopic.split(/\s+/).slice(0, 2).join(' '),
    },
    targetModalities: mods,
    recommendedGpuModality: primaryGpuModality,
    recommendedEpochs: Math.max(4, Math.min(40, options?.preferredEpochs ?? 10)),
    upgradeStrategy,
    rationale: 'Local deterministic planner ran in parallel without external API spend.',
  };
}

/**
 * Runs an arbitrary list of independent agent tasks simultaneously using Promise.allSettled.
 * A failure in one lane (e.g., upstream video timeout) never cancels or corrupts the others.
 */
export async function executeParallelLanes<T>(
  definitions: Array<{
    id: AgentLaneId;
    label: string;
    modality: ParallelAgentLaneState['modality'];
    run: () => Promise<{ itemCount: number; summary: string; data: T }>;
  }>,
  onLaneUpdate?: (lane: ParallelAgentLaneState) => void
): Promise<{
  lanes: ParallelAgentLaneState[];
  results: Array<{ id: AgentLaneId; ok: boolean; data?: T; error?: string }>;
  totalDurationMs: number;
}> {
  const t0 = Date.now();
  const initialLanes: ParallelAgentLaneState[] = definitions.map((d) => ({
    id: d.id,
    label: d.label,
    modality: d.modality,
    status: 'running',
    startedAt: new Date().toISOString(),
    itemCount: 0,
    summary: 'Running in parallel...',
  }));

  for (const lane of initialLanes) {
    onLaneUpdate?.(lane);
  }

  const settled = await Promise.allSettled(
    definitions.map(async (def, idx) => {
      const s = Date.now();
      try {
        const res = await def.run();
        const done: ParallelAgentLaneState = {
          ...initialLanes[idx],
          status: 'completed',
          finishedAt: new Date().toISOString(),
          latencyMs: Date.now() - s,
          itemCount: res.itemCount,
          summary: res.summary,
        };
        onLaneUpdate?.(done);
        return { lane: done, data: res.data };
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Agent lane failed.';
        const failed: ParallelAgentLaneState = {
          ...initialLanes[idx],
          status: 'failed',
          finishedAt: new Date().toISOString(),
          latencyMs: Date.now() - s,
          itemCount: 0,
          summary: 'Failed — other lanes unaffected.',
          error: message,
        };
        onLaneUpdate?.(failed);
        throw { lane: failed, message };
      }
    })
  );

  const lanes: ParallelAgentLaneState[] = [];
  const results: Array<{ id: AgentLaneId; ok: boolean; data?: T; error?: string }> = [];

  for (let i = 0; i < settled.length; i++) {
    const item = settled[i];
    const id = definitions[i].id;
    if (item.status === 'fulfilled') {
      lanes.push(item.value.lane);
      results.push({ id, ok: true, data: item.value.data });
    } else {
      const reason = item.reason as { lane?: ParallelAgentLaneState; message?: string } | undefined;
      lanes.push(
        reason?.lane ?? {
          ...initialLanes[i],
          status: 'failed',
          finishedAt: new Date().toISOString(),
          error: reason?.message || 'Unexpected lane error.',
          summary: 'Failed',
        }
      );
      results.push({ id, ok: false, error: reason?.message || 'Unexpected lane error.' });
    }
  }

  return {
    lanes,
    results,
    totalDurationMs: Date.now() - t0,
  };
}

/**
 * Exports collected multimodal media metadata into a clean JSONL manifest suitable for
 * Google Colab GPU download & PyTorch training pipelines.
 * Clearly distinguishes metadata entries from genuinely downloaded training bytes.
 */
export function buildMultimodalDatasetJsonl(pack: CollectedMediaPack): string {
  const rows: string[] = [];
  const pushItem = (item: CollectedMediaItem) => {
    const retrievedAt = item.retrievedAt || item.fetchedAt;
    rows.push(
      JSON.stringify({
        modality: item.modality,
        label: item.label,
        title: item.title,
        url: item.url,
        thumbnailUrl: item.thumbnailUrl ?? null,
        sourceUrl: item.sourceUrl ?? item.pageUrl ?? null,
        pageUrl: item.pageUrl ?? item.sourceUrl ?? null,
        mimeType: item.mimeType ?? null,
        license: item.license ?? null,
        licenseUrl: item.licenseUrl ?? null,
        author: item.author ?? null,
        attribution: item.attribution ?? null,
        source: item.source,
        width: item.width ?? null,
        height: item.height ?? null,
        durationSec: item.durationSec ?? null,
        sizeBytes: item.sizeBytes ?? null,
        downloadStatus: item.downloadStatus ?? 'search-result-only',
        metadataStatus: item.metadataStatus ?? 'partial',
        fieldStates: item.fieldStates ?? null,
        metadataWarnings: item.metadataWarnings ?? [],
        topic: pack.topic,
        retrievedAt,
        collectedAt: item.fetchedAt,
      })
    );
  };
  for (const img of pack.images) pushItem(img);
  for (const aud of pack.audio) pushItem(aud);
  for (const vid of pack.video) pushItem(vid);
  return rows.join('\n');
}

/**
 * Summarizes real training-readiness for a collected media pack honestly.
 * Search results and metadata records are NEVER treated as downloaded training data.
 */
export function evaluateMediaPackReadiness(pack: CollectedMediaPack): {
  totalMedia: number;
  metadataVerifiedCount: number;
  downloadedCount: number;
  partialMetadataCount: number;
  imageReady: boolean;
  audioReady: boolean;
  videoReady: boolean;
  multimodalReady: boolean;
  hasDownloadedTrainingData: boolean;
  message: string;
} {
  const allItems = [...pack.images, ...pack.audio, ...pack.video];
  const totalMedia = allItems.length;
  const metadataVerifiedCount = allItems.filter(
    (it) => it.downloadStatus === 'metadata-fetched' || it.downloadStatus === 'downloaded'
  ).length;
  const partialMetadataCount = allItems.filter((it) => it.metadataStatus === 'partial').length;
  const downloadedCount =
    Math.max(
      pack.downloadedImageCount ?? 0,
      allItems.filter((it) => it.downloadStatus === 'downloaded').length
    );

  const imageReady = pack.images.length >= 2;
  const audioReady = pack.audio.length >= 1;
  const videoReady = pack.video.length >= 1;
  const multimodalReady = imageReady && (audioReady || pack.textFactCount > 0);
  const hasDownloadedTrainingData = downloadedCount >= 2;

  const parts: string[] = [];
  if (pack.images.length > 0) parts.push(`${pack.images.length} images`);
  if (pack.audio.length > 0) parts.push(`${pack.audio.length} audio`);
  if (pack.video.length > 0) parts.push(`${pack.video.length} video`);
  if (pack.hfDatasets.length > 0) parts.push(`${pack.hfDatasets.length} HF datasets`);
  if (pack.textFactCount > 0) parts.push(`${pack.textFactCount} text facts`);

  let message = 'No media indexed yet. Run parallel agents to search and inspect open-licensed datasets.';
  if (parts.length > 0) {
    const dlNote =
      downloadedCount > 0
        ? ` · ${downloadedCount} image bytes verified/downloaded`
        : ' · Search metadata only (not yet downloaded)';
    const gapNote = partialMetadataCount > 0 ? ` · ${partialMetadataCount} partial metadata` : '';
    message = `Indexed: ${parts.join(' · ')}${dlNote}${gapNote}`;
  }

  return {
    totalMedia,
    metadataVerifiedCount,
    downloadedCount,
    partialMetadataCount,
    imageReady,
    audioReady,
    videoReady,
    multimodalReady,
    hasDownloadedTrainingData,
    message,
  };
}

/**
 * Safe helper to purge a deleted model ID from registry entries and pick the next active selection.
 */
export function cleanupAfterModelDelete<T extends { id: string }>(
  items: T[],
  deletedId: string,
  currentSelectedId: string | null,
  registryIds: Array<{ id: string }>
): {
  nextItems: T[];
  nextSelectedId: string | null;
  nextRegistryIds: string[];
} {
  const nextItems = items.filter((it) => it.id !== deletedId);
  const nextSelectedId =
    currentSelectedId === deletedId ? (nextItems[0]?.id ?? null) : currentSelectedId;
  const nextRegistryIds = registryIds.filter((r) => r.id !== deletedId).map((r) => r.id);
  return { nextItems, nextSelectedId, nextRegistryIds };
}

/**
 * Complete list of workspace backup keys (used by export/restore & unit tests).
 */
export const WORKSPACE_BACKUP_KEYS = [
  'accounts',
  'strategy',
  'shards',
  'facts',
  'models',
  'actionModels',
  'tasks',
  'notes',
  'actionLogs',
  'cloudFileIndex',
  'datasetManifests',
  'modelBackups',
  'ragChunks',
  'conversationMemory',
  'modelRegistry',
  'auditLogs',
  'agentPlans',
  'multimodalArtifacts',
  'bpeTokenizerArtifact',
  'phasedPlans',
  'improvementHistory',
  'modelSnapshots',
  'unifiedCreationRuns',
] as const;

export type WorkspaceBackupKey = (typeof WORKSPACE_BACKUP_KEYS)[number];
