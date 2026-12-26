import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  ExternalLink,
  Film,
  Globe,
  Image as ImageIcon,
  Loader2,
  Play,
  RefreshCw,
  Server,
  XCircle,
} from 'lucide-react';
import {
  buildMultimodalDatasetJsonl,
  deduplicateMediaItems,
  evaluateMediaPackReadiness,
  executeParallelLanes,
  type AgentProviderStatus,
  type CollectedMediaItem,
  type CollectedMediaPack,
  type HfDatasetDetail,
  type HfDatasetSummary,
  type MediaModality,
  type ParallelAgentLaneState,
  type ParallelAgentPlanResult,
} from '../lib/parallelAgentWorkflow';
import { formatBytes } from '../lib/metadataNormalizer';
import {
  pollGpuJobStatus,
  submitMultimodalGpuJob,
  controlGpuJob,
} from '../lib/gpuWorkerBridge';
import { trainImageClassifier, type ImageSample } from '../lib/imageEngine';
import { downloadTextFile, slugify } from '../lib/exporters';
import type { PersistedMultimodalArtifacts, PersistedMultimodalItem } from '../lib/storageDb';
import type { SavedModel } from '../types';
import { LossChart } from './LossChart';
import { HfDatasetInspector } from './HfDatasetInspector';

interface ParallelAgentHubProps {
  sharedWorkerUrl: string;
  sharedWorkerToken: string;
  onChangeSharedWorkerUrl: (url: string) => void;
  onChangeSharedWorkerToken: (token: string) => void;
  savedTextModels: SavedModel[];
  collectedMediaPack: CollectedMediaPack | null;
  onUpdateMediaPack: (pack: CollectedMediaPack) => void;
  onQuickCollectText: (
    topic: string,
    language: string
  ) => Promise<{ added: number; totalApproved: number; totalWords: number }>;
  onSaveMultimodalArtifact: (
    modality: keyof PersistedMultimodalArtifacts,
    item: PersistedMultimodalItem
  ) => void;
  onOpenMultimodalLab: () => void;
}

function rasterizeImageBlobToSample(blob: Blob, label: string, size = 24): Promise<ImageSample> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext('2d');
        if (!ctx) throw new Error('Canvas unavailable.');
        ctx.drawImage(img, 0, 0, size, size);
        const data = ctx.getImageData(0, 0, size, size);
        resolve({
          id: `web_img_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          label,
          width: size,
          height: size,
          rgba: data.data,
          origin: 'upload',
        });
      } catch (err) {
        reject(err);
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode fetched image.'));
    };
    img.src = url;
  });
}

export function ParallelAgentHub({
  sharedWorkerUrl,
  sharedWorkerToken,
  onChangeSharedWorkerUrl,
  onChangeSharedWorkerToken,
  savedTextModels,
  collectedMediaPack,
  onUpdateMediaPack,
  onQuickCollectText,
  onSaveMultimodalArtifact,
  onOpenMultimodalLab,
}: ParallelAgentHubProps) {
  const [providerStatus, setProviderStatus] = useState<AgentProviderStatus | null>(null);
  const [topic, setTopic] = useState(collectedMediaPack?.topic || 'solar energy');
  const [selectedMods, setSelectedMods] = useState<MediaModality[]>([
    'image',
    'audio',
    'video',
    'text',
  ]);
  const [upgradeTargetId, setUpgradeTargetId] = useState<string>('');
  const [mediaLimit, setMediaLimit] = useState(6);

  const [running, setRunning] = useState(false);
  const [lanes, setLanes] = useState<ParallelAgentLaneState[]>([]);
  const [planResult, setPlanResult] = useState<ParallelAgentPlanResult | null>(null);
  const [runSummary, setRunSummary] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [mediaTab, setMediaTab] = useState<'image' | 'audio' | 'video' | 'hf'>('image');

  // Instant browser Image CNN training on real collected web images
  const [trainingWebCnn, setTrainingWebCnn] = useState(false);
  const [webCnnResult, setWebCnnResult] = useState<string | null>(null);

  // Full Hugging Face dataset metadata inspector state
  const [hfLoadingId, setHfLoadingId] = useState<string | null>(null);
  const [hfInspectError, setHfInspectError] = useState<string | null>(null);
  const [openHfDetailId, setOpenHfDetailId] = useState<string | null>(null);
  const [hfDetailsMap, setHfDetailsMap] = useState<Record<string, HfDatasetDetail>>(
    collectedMediaPack?.hfDatasetDetails ?? {}
  );

  // Live Colab GPU multimodal upgrade job polling
  const [gpuBusy, setGpuBusy] = useState(false);
  const [gpuJobId, setGpuJobId] = useState<string | null>(null);
  const [gpuJobMsg, setGpuJobMsg] = useState<string | null>(null);
  const [gpuJobState, setGpuJobState] = useState<{
    status: string;
    progress: number;
    lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number }>;
  } | null>(null);
  const pollRef = useRef<number | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/agents/status')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (active && data) setProviderStatus(data as AgentProviderStatus);
      })
      .catch(() => {
        // leave null
      });
    return () => {
      active = false;
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, []);

  const toggleModality = (mod: MediaModality) => {
    setSelectedMods((prev) =>
      prev.includes(mod) ? (prev.length > 1 ? prev.filter((m) => m !== mod) : prev) : [...prev, mod]
    );
  };

  const readiness = useMemo(
    () => (collectedMediaPack ? evaluateMediaPackReadiness(collectedMediaPack) : null),
    [collectedMediaPack]
  );

  const handleRunParallelAgents = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleanTopic = topic.trim();
    if (cleanTopic.length < 2) {
      setRunError('Enter a topic with at least 2 characters.');
      return;
    }

    setRunning(true);
    setRunError(null);
    setRunSummary(null);
    setWebCnnResult(null);

    const upgradeModel = savedTextModels.find((m) => m.id === upgradeTargetId);

    try {
      // Step 1: Ask server-side free AI router (OpenRouter :free / Groq / Gemini / Local) for parallel plan
      let plan: ParallelAgentPlanResult;
      const planRes = await fetch('/api/agents/plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          topic: cleanTopic,
          modalities: selectedMods,
          upgradeModelName: upgradeModel?.name,
          preferredEpochs: 10,
        }),
      });
      if (!planRes.ok) {
        const errData = await planRes.json().catch(() => ({}));
        throw new Error(errData.error || `Planner HTTP ${planRes.status}`);
      }
      plan = (await planRes.json()) as ParallelAgentPlanResult;
      setPlanResult(plan);

      // Step 2: Execute selected modality agents SIMULTANEOUSLY via Promise.allSettled
      const imagesCollected: CollectedMediaItem[] = [];
      const audioCollected: CollectedMediaItem[] = [];
      const videoCollected: CollectedMediaItem[] = [];
      const collectWarnings: string[] = [];
      let textFactsAdded = 0;
      const hfFound: HfDatasetSummary[] = [];

      const laneDefs: Parameters<typeof executeParallelLanes>[0] = [];

      if (selectedMods.includes('image') || selectedMods.includes('multimodal')) {
        laneDefs.push({
          id: 'image-collector',
          label: 'Image Collector Agent',
          modality: 'image',
          run: async () => {
            const res = await fetch('/api/media/collect', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                modality: 'image',
                query: plan.queries.image,
                fallbackQuery: cleanTopic,
                limit: mediaLimit,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || 'Image search failed');
            const items = Array.isArray(data.items) ? (data.items as CollectedMediaItem[]) : [];
            const warns = Array.isArray(data.warnings) ? (data.warnings as string[]) : [];
            collectWarnings.push(...warns.map((w) => `[Image] ${w}`));
            imagesCollected.push(...items);
            const partialN = items.filter((it) => it.metadataStatus === 'partial').length;
            return {
              itemCount: items.length,
              summary:
                `${items.length} image metadata refs indexed (not downloaded)` +
                (partialN > 0 ? ` · ${partialN} partial` : ''),
              data: items,
            };
          },
        });
      }

      if (selectedMods.includes('audio') || selectedMods.includes('multimodal')) {
        laneDefs.push({
          id: 'audio-collector',
          label: 'Audio Collector Agent',
          modality: 'audio',
          run: async () => {
            const res = await fetch('/api/media/collect', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                modality: 'audio',
                query: plan.queries.audio,
                fallbackQuery: cleanTopic,
                limit: mediaLimit,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || 'Audio search failed');
            const items = Array.isArray(data.items) ? (data.items as CollectedMediaItem[]) : [];
            const warns = Array.isArray(data.warnings) ? (data.warnings as string[]) : [];
            collectWarnings.push(...warns.map((w) => `[Audio] ${w}`));
            audioCollected.push(...items);
            const partialN = items.filter((it) => it.metadataStatus === 'partial').length;
            return {
              itemCount: items.length,
              summary:
                `${items.length} audio metadata refs indexed (not downloaded)` +
                (partialN > 0 ? ` · ${partialN} partial` : ''),
              data: items,
            };
          },
        });
      }

      if (selectedMods.includes('video') || selectedMods.includes('multimodal')) {
        laneDefs.push({
          id: 'video-collector',
          label: 'Video Collector Agent',
          modality: 'video',
          run: async () => {
            const res = await fetch('/api/media/collect', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                modality: 'video',
                query: plan.queries.video,
                fallbackQuery: cleanTopic,
                limit: mediaLimit,
              }),
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || 'Video search failed');
            const items = Array.isArray(data.items) ? (data.items as CollectedMediaItem[]) : [];
            const warns = Array.isArray(data.warnings) ? (data.warnings as string[]) : [];
            collectWarnings.push(...warns.map((w) => `[Video] ${w}`));
            videoCollected.push(...items);
            const partialN = items.filter((it) => it.metadataStatus === 'partial').length;
            return {
              itemCount: items.length,
              summary:
                `${items.length} video metadata refs indexed (not downloaded)` +
                (partialN > 0 ? ` · ${partialN} partial` : ''),
              data: items,
            };
          },
        });
      }

      if (selectedMods.includes('text') || selectedMods.includes('multimodal')) {
        laneDefs.push({
          id: 'text-collector',
          label: 'Text Knowledge Agent',
          modality: 'text',
          run: async () => {
            const res = await onQuickCollectText(plan.queries.text, 'English');
            textFactsAdded = res.added;
            return {
              itemCount: res.added,
              summary: `${res.added} new facts (${res.totalApproved} approved total)`,
              data: res,
            };
          },
        });
      }

      laneDefs.push({
        id: 'hf-dataset-finder',
        label: 'Hugging Face Dataset Agent',
        modality: 'hub',
        run: async () => {
          const candidates = Array.from(
            new Set([plan.queries.hf, cleanTopic, cleanTopic.split(/\s+/)[0] || cleanTopic].filter(Boolean))
          );
          const seen = new Set<string>();
          const items: HfDatasetSummary[] = [];
          for (const q of candidates) {
            if (items.length >= 6) break;
            const qs = new URLSearchParams({ kind: 'datasets', q });
            const res = await fetch(`/api/hf/search?${qs.toString()}`);
            const data = await res.json();
            if (!res.ok) {
              if (items.length === 0 && q === candidates[candidates.length - 1]) {
                throw new Error(data.error || 'HF search failed');
              }
              continue;
            }
            const batch = Array.isArray(data.items) ? (data.items as HfDatasetSummary[]) : [];
            for (const ds of batch) {
              if (!seen.has(ds.id)) {
                seen.add(ds.id);
                items.push(ds);
              }
            }
          }
          hfFound.push(...items.slice(0, 10));
          return {
            itemCount: Math.min(10, items.length),
            summary: `${Math.min(10, items.length)} open datasets indexed`,
            data: items.slice(0, 10),
          };
        },
      });

      laneDefs.push({
        id: 'gpu-upgrade-planner',
        label: 'GPU Upgrade Planner Agent',
        modality: 'gpu',
        run: async () => {
          const readyNote = upgradeModel
            ? `Ready to upgrade ${upgradeModel.name} v${upgradeModel.version ?? 1} on Colab GPU`
            : `Prepared ${plan.recommendedGpuModality} Colab GPU v4 recipe (${plan.recommendedEpochs} epochs)`;
          return {
            itemCount: 1,
            summary: readyNote,
            data: plan,
          };
        },
      });

      setLanes(
        laneDefs.map((d) => ({
          id: d.id,
          label: d.label,
          modality: d.modality,
          status: 'running',
          itemCount: 0,
          summary: 'Starting...',
        }))
      );

      const exec = await executeParallelLanes(laneDefs, (updated) => {
        setLanes((prev) => prev.map((l) => (l.id === updated.id ? updated : l)));
      });

      const nextPack: CollectedMediaPack = {
        topic: cleanTopic,
        collectedAt: new Date().toISOString(),
        images: deduplicateMediaItems(imagesCollected),
        audio: deduplicateMediaItems(audioCollected),
        video: deduplicateMediaItems(videoCollected),
        textFactCount: textFactsAdded,
        hfDatasets: hfFound,
        hfDatasetDetails: hfDetailsMap,
        warnings: Array.from(new Set(collectWarnings)).slice(0, 12),
        downloadedImageCount: 0,
        datasetReadinessStatus: 'metadata-prepared',
        notes: [plan.upgradeStrategy],
      };
      onUpdateMediaPack(nextPack);

      const okCount = exec.lanes.filter((l) => l.status === 'completed').length;
      const failCount = exec.lanes.filter((l) => l.status === 'failed').length;
      setRunSummary(
        `Finished ${okCount}/${exec.lanes.length} parallel agents in ${(exec.totalDurationMs / 1000).toFixed(1)}s` +
          (failCount > 0 ? ` (${failCount} partial error — other metadata saved)` : '') +
          `. Indexed ${nextPack.images.length} images, ${nextPack.audio.length} audio, ${nextPack.video.length} video, ${nextPack.hfDatasets.length} HF datasets (metadata only — download bytes before training).`
      );
      if (nextPack.images.length > 0) setMediaTab('image');
      else if (nextPack.audio.length > 0) setMediaTab('audio');
      else if (nextPack.video.length > 0) setMediaTab('video');
      else setMediaTab('hf');
    } catch (err) {
      setRunError(err instanceof Error ? err.message : 'Parallel agent workflow failed.');
    } finally {
      setRunning(false);
    }
  };

  const handleTrainBrowserImageOnCollected = async () => {
    const items = collectedMediaPack?.images ?? [];
    if (items.length < 2) {
      setWebCnnResult('Collect at least 2 images first so the CNN has positive samples.');
      return;
    }
    setTrainingWebCnn(true);
    setWebCnnResult('Downloading allowlisted CC thumbnails & extracting RGB tensors...');
    try {
      const targetLabel = collectedMediaPack?.images[0]?.label || 'topic';
      const realSamples: ImageSample[] = [];
      for (const it of items.slice(0, 10)) {
        const src = it.thumbnailUrl || it.url;
        const res = await fetch(`/api/media/image-proxy?url=${encodeURIComponent(src)}`);
        if (!res.ok) continue;
        const blob = await res.blob();
        const sample = await rasterizeImageBlobToSample(blob, targetLabel, 24);
        realSamples.push(sample);
      }
      if (realSamples.length < 2) {
        setWebCnnResult('Could not decode enough thumbnails via the image proxy. Try another topic or upload locally.');
        return;
      }

      // Add a contrasting background class so binary classification learns real visual separation
      const bgSamples: ImageSample[] = Array.from({ length: Math.min(6, realSamples.length) }, (_, idx) => {
        const rgba = new Uint8ClampedArray(24 * 24 * 4);
        for (let i = 0; i < 24 * 24; i++) {
          const base = 30 + ((idx * 17 + (i % 24) * 3) % 45);
          rgba[i * 4] = base;
          rgba[i * 4 + 1] = base + 10;
          rgba[i * 4 + 2] = base + 18;
          rgba[i * 4 + 3] = 255;
        }
        return {
          id: `bg_contrast_${idx}`,
          label: 'background_control',
          width: 24,
          height: 24,
          rgba,
          origin: 'benchmark' as const,
        };
      });

      const ckpt = trainImageClassifier(
        [...realSamples, ...bgSamples],
        `Agent Vision: ${collectedMediaPack?.topic || targetLabel}`,
        { epochs: 14, hiddenDim: 24 }
      );
      onSaveMultimodalArtifact('image', {
        id: `mm_agent_img_${Date.now()}`,
        name: ckpt.name,
        schema: ckpt.schema,
        summary: `Trained from ${realSamples.length} downloaded web images (${collectedMediaPack?.topic}) · held-out ${ckpt.metrics.valAccuracy}%`,
        createdAt: new Date().toISOString(),
        payload: JSON.stringify(ckpt),
      });
      if (collectedMediaPack) {
        onUpdateMediaPack({
          ...collectedMediaPack,
          downloadedImageCount: realSamples.length,
          datasetReadinessStatus: 'partially-downloaded',
        });
      }
      setWebCnnResult(
        `Downloaded & decoded ${realSamples.length} of ${Math.min(10, items.length)} real web images, trained "${ckpt.name}" (${ckpt.parameterCount.toLocaleString()} weights, held-out acc ${ckpt.metrics.valAccuracy}%). Visible in Registry & Eval and Multimodal Lab.`
      );
    } catch (err) {
      setWebCnnResult(err instanceof Error ? err.message : 'Browser image training failed.');
    } finally {
      setTrainingWebCnn(false);
    }
  };

  const handleInspectHfDataset = async (datasetId: string) => {
    if (openHfDetailId === datasetId && hfDetailsMap[datasetId]) {
      setOpenHfDetailId(null);
      return;
    }
    setOpenHfDetailId(datasetId);
    setHfInspectError(null);
    if (hfDetailsMap[datasetId]) return;

    setHfLoadingId(datasetId);
    try {
      const res = await fetch(`/api/hf/dataset?id=${encodeURIComponent(datasetId)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Metadata lookup HTTP ${res.status}`);
      const detail = data as HfDatasetDetail;
      const nextMap = { ...hfDetailsMap, [datasetId]: detail };
      setHfDetailsMap(nextMap);
      if (collectedMediaPack) {
        onUpdateMediaPack({
          ...collectedMediaPack,
          hfDatasetDetails: nextMap,
        });
      }
    } catch (err) {
      setHfInspectError(err instanceof Error ? err.message : 'Could not fetch Hugging Face metadata.');
    } finally {
      setHfLoadingId(null);
    }
  };

  const handleExportDatasetJsonl = () => {
    if (!collectedMediaPack) return;
    const jsonl = buildMultimodalDatasetJsonl(collectedMediaPack);
    downloadTextFile(
      jsonl,
      `mf-media-${slugify(collectedMediaPack.topic || 'dataset')}.jsonl`,
      'application/x-ndjson'
    );
  };

  const handleLaunchGpuUpgrade = async (modality: 'image' | 'audio' | 'video' | 'multimodal') => {
    setGpuBusy(true);
    setGpuJobMsg(null);
    setGpuJobId(null);
    setGpuJobState(null);
    try {
      const res = await submitMultimodalGpuJob(sharedWorkerUrl, sharedWorkerToken, {
        modality,
        jobName: `mf_agent_${modality}_${slugify(topic || 'run')}`,
        epochs: planResult?.recommendedEpochs ?? 8,
        learningRate: 1e-3,
        batchSize: 8,
        numClasses: 4,
        embedDim: 128,
        imageSize: 64,
        numFrames: 8,
        melBands: 40,
      });
      setGpuJobId(res.jobId);
      setGpuJobMsg(`Launched ${modality} GPU job ${res.jobId}. Polling progress...`);

      if (pollRef.current !== null) window.clearInterval(pollRef.current);
      const tick = async () => {
        try {
          const st = await pollGpuJobStatus(sharedWorkerUrl, res.jobId, sharedWorkerToken);
          setGpuJobMsg(st.message);
          setGpuJobState({
            status: st.status,
            progress: st.progress,
            lossHistory: (st.lossHistory ?? []).map((p, i) => ({
              step: p.step ?? i + 1,
              epoch: p.epoch ?? i + 1,
              loss: p.trainLoss,
              perplexity: Math.exp(Math.min(8, p.trainLoss)),
            })),
          });
          if (st.status === 'completed' || st.status === 'failed' || st.status === 'cancelled') {
            if (pollRef.current !== null) {
              window.clearInterval(pollRef.current);
              pollRef.current = null;
            }
          }
        } catch (err) {
          setGpuJobMsg(err instanceof Error ? err.message : 'Polling failed.');
        }
      };
      void tick();
      pollRef.current = window.setInterval(() => void tick(), 2000);
    } catch (err) {
      setGpuJobMsg(err instanceof Error ? err.message : 'Colab worker unreachable.');
    } finally {
      setGpuBusy(false);
    }
  };

  const activeMediaList =
    mediaTab === 'image'
      ? collectedMediaPack?.images ?? []
      : mediaTab === 'audio'
        ? collectedMediaPack?.audio ?? []
        : mediaTab === 'video'
          ? collectedMediaPack?.video ?? []
          : [];

  return (
    <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
      {/* Header + Free Server AI Router Status */}
      <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4 border-b border-slate-100 pb-4">
        <div className="space-y-1">
          <h2 className="text-xl font-bold text-slate-900">
            Parallel Multi-Agent Data &amp; GPU Trainer
          </h2>
          <p className="text-xs text-slate-600 max-w-2xl leading-relaxed">
            Runs Image, Audio, Video, Text, and Hugging Face dataset agents simultaneously using open
            internet sources (Openverse, Wikimedia Commons &amp; Internet Archive), trains real browser Image
            weights, and dispatches live Colab GPU jobs.
          </p>
        </div>
        <div className="rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-[11px] space-y-0.5 shrink-0 max-w-sm">
          <div className="flex items-center gap-1.5 font-semibold text-slate-900">
            <Server className="h-3.5 w-3.5 text-slate-600 shrink-0" aria-hidden="true" />
            <span>Planner: {providerStatus?.activeProvider || 'checking...'}</span>
          </div>
          <p className="text-slate-600 font-mono truncate">
            {providerStatus?.activeModel || 'Loading server config'}
          </p>
          <p className="text-slate-500">
            OpenRouter / Groq keys live strictly in server <span className="font-mono">.env</span> (free-tier safe).
          </p>
        </div>
      </div>

      {/* Form Controls */}
      <form onSubmit={handleRunParallelAgents} className="space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-6">
            <label htmlFor="parallel-topic" className="block text-xs font-semibold text-slate-800 mb-1">
              Topic or training target
            </label>
            <input
              id="parallel-topic"
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              placeholder="e.g. ocean waves, wind turbine, forest birds"
              className="w-full rounded-lg border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900"
            />
          </div>
          <div className="md:col-span-3">
            <label htmlFor="parallel-upgrade-model" className="block text-xs font-semibold text-slate-800 mb-1">
              Optional model to upgrade
            </label>
            <select
              id="parallel-upgrade-model"
              value={upgradeTargetId}
              onChange={(e) => setUpgradeTargetId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-xs text-slate-900"
            >
              <option value="">New model / dataset run</option>
              {savedTextModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} v{m.version ?? 1}
                </option>
              ))}
            </select>
          </div>
          <div className="md:col-span-1">
            <label htmlFor="parallel-limit" className="block text-xs font-semibold text-slate-800 mb-1">
              Items
            </label>
            <input
              id="parallel-limit"
              type="number"
              min={2}
              max={12}
              value={mediaLimit}
              onChange={(e) => setMediaLimit(Math.max(2, Math.min(12, Number(e.target.value) || 6)))}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2.5 text-xs font-mono tabular-nums"
            />
          </div>
          <div className="md:col-span-2">
            <button
              type="submit"
              disabled={running}
              className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
            >
              {running ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Running...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  Run Agents
                </>
              )}
            </button>
          </div>
        </div>

        {/* Modality Toggle Row (Interactive buttons) */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-500 font-medium mr-1">Active agents:</span>
          {(
            [
              { id: 'image', label: 'Image', icon: ImageIcon },
              { id: 'audio', label: 'Audio', icon: AudioWaveform },
              { id: 'video', label: 'Video', icon: Film },
              { id: 'text', label: 'Text Facts', icon: Globe },
              { id: 'multimodal', label: 'Multimodal', icon: Database },
            ] as const
          ).map((m) => {
            const Icon = m.icon;
            const active = selectedMods.includes(m.id);
            return (
              <button
                key={m.id}
                type="button"
                aria-pressed={active}
                onClick={() => toggleModality(m.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 font-semibold transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'border-blue-600 bg-blue-50 text-blue-800'
                    : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                }`}
              >
                <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                {m.label}
              </button>
            );
          })}
        </div>
      </form>

      {runError && (
        <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-3">
          {runError}
        </p>
      )}
      {runSummary && (
        <p className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg p-3">
          {runSummary}
        </p>
      )}

      {/* Parallel Agent Execution Lanes */}
      {lanes.length > 0 && (
        <div className="space-y-2">
          <p className="text-xs font-semibold text-slate-700">Parallel Execution Lanes</p>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {lanes.map((lane) => (
              <div
                key={lane.id}
                className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900 truncate">{lane.label}</span>
                  {lane.status === 'running' && (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600 shrink-0" />
                  )}
                  {lane.status === 'completed' && (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
                  )}
                  {lane.status === 'failed' && (
                    <XCircle className="h-3.5 w-3.5 text-red-600 shrink-0" />
                  )}
                </div>
                <p className="text-[11px] text-slate-600 leading-snug">{lane.summary}</p>
                <p className="text-[11px] font-mono tabular-nums text-slate-500">
                  {lane.status} · {lane.itemCount} items
                  {lane.latencyMs !== undefined ? ` · ${lane.latencyMs} ms` : ''}
                </p>
                {lane.error && <p className="text-[11px] text-red-700">{lane.error}</p>}
              </div>
            ))}
          </div>
        </div>
      )}

      {planResult && (
        <p className="text-xs text-slate-600 border-t border-slate-100 pt-3">
          <strong className="text-slate-800">Plan ({planResult.provider}):</strong>{' '}
          {planResult.upgradeStrategy} · Recommended GPU modality:{' '}
          <span className="font-mono text-slate-900">{planResult.recommendedGpuModality}</span> (
          {planResult.recommendedEpochs} epochs)
        </p>
      )}

      {/* Collected Media Pack & Direct Training Actions */}
      {collectedMediaPack && (
        <div className="border-t border-slate-200 pt-5 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900">
                Collected Internet Media Pack: {collectedMediaPack.topic}
              </h3>
              <p className="text-xs text-slate-600 mt-0.5 tabular-nums">
                {readiness?.message}
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={trainingWebCnn || collectedMediaPack.images.length < 2}
                onClick={handleTrainBrowserImageOnCollected}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
              >
                {trainingWebCnn ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Train Image CNN
              </button>
              <button
                type="button"
                onClick={handleExportDatasetJsonl}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSONL
              </button>
              <button
                type="button"
                onClick={onOpenMultimodalLab}
                className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-800 hover:bg-blue-100 whitespace-nowrap"
              >
                Open Multimodal Lab
              </button>
            </div>
          </div>

          {webCnnResult && (
            <p className="text-xs text-slate-800 bg-slate-50 border border-slate-200 rounded-lg p-3">
              {webCnnResult}
            </p>
          )}

          {collectedMediaPack.warnings && collectedMediaPack.warnings.length > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 space-y-1 text-[11px] text-amber-900">
              <p className="font-semibold">
                Partial metadata notes ({collectedMediaPack.warnings.length}) — missing fields are not invented
              </p>
              <ul className="list-disc pl-4 space-y-0.5">
                {collectedMediaPack.warnings.slice(0, 6).map((w, idx) => (
                  <li key={idx}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Media Result Tabs */}
          <div className="flex flex-wrap gap-1 border-b border-slate-200 pb-2 text-xs">
            {(
              [
                { id: 'image', label: `Images (${collectedMediaPack.images.length})` },
                { id: 'audio', label: `Audio (${collectedMediaPack.audio.length})` },
                { id: 'video', label: `Video (${collectedMediaPack.video.length})` },
                { id: 'hf', label: `HF Datasets (${collectedMediaPack.hfDatasets.length})` },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setMediaTab(t.id)}
                className={`px-3 py-1.5 rounded-md font-semibold whitespace-nowrap ${
                  mediaTab === t.id
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {mediaTab === 'image' && (
            collectedMediaPack.images.length === 0 ? (
              <p className="text-xs text-slate-500">No open image metadata returned for this query.</p>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {collectedMediaPack.images.map((item) => {
                  const licText =
                    item.license ??
                    (item.fieldStates?.license === 'unknown' ? 'License unknown' : 'License missing');
                  const mimeText =
                    item.mimeType ??
                    (item.fieldStates?.mimeType === 'unknown' ? 'MIME unknown' : 'MIME missing');
                  return (
                    <article
                      key={item.id}
                      className="rounded-lg border border-slate-200 bg-white overflow-hidden flex flex-col"
                    >
                      <div className="h-32 bg-slate-100 flex items-center justify-center overflow-hidden">
                        <img
                          src={`/api/media/image-proxy?url=${encodeURIComponent(item.thumbnailUrl || item.url)}`}
                          alt={item.title}
                          referrerPolicy="no-referrer"
                          loading="lazy"
                          onError={(e) => {
                            e.currentTarget.style.display = 'none';
                          }}
                          className="w-full h-full object-cover"
                        />
                      </div>
                      <div className="p-3 space-y-1 text-xs flex-1 flex flex-col justify-between">
                        <div className="space-y-0.5">
                          <p className="font-semibold text-slate-900 line-clamp-1">{item.title}</p>
                          <p className="text-[11px] text-slate-600 truncate">
                            {item.source === 'openverse'
                              ? 'Openverse'
                              : item.source === 'wikimedia-commons'
                                ? 'Wikimedia'
                                : 'Internet Archive'}{' '}
                            · {licText}
                          </p>
                          <p className="text-[11px] font-mono text-slate-500 truncate">
                            {mimeText} · {item.width ?? '?'}×{item.height ?? '?'} · {formatBytes(item.sizeBytes)}
                          </p>
                          {item.attribution && (
                            <p className="text-[10px] text-slate-500 truncate" title={item.attribution}>
                              Attr: {item.attribution}
                            </p>
                          )}
                        </div>
                        <div className="flex items-center justify-between gap-2 pt-1 text-[10px] text-slate-500">
                          <span className="truncate">
                            {item.metadataStatus === 'partial' ? 'Partial metadata' : 'Metadata verified'}
                          </span>
                          {(item.sourceUrl || item.pageUrl) && (
                            <a
                              href={item.sourceUrl || item.pageUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-700 hover:underline shrink-0"
                            >
                              Source <ExternalLink className="h-3 w-3" />
                            </a>
                          )}
                        </div>
                      </div>
                    </article>
                  );
                })}
              </div>
            )
          )}

          {(mediaTab === 'audio' || mediaTab === 'video') && (
            activeMediaList.length === 0 ? (
              <p className="text-xs text-slate-500">
                No verified open {mediaTab} files found for this query. Try broader keywords (e.g. rain, birds, traffic, ocean).
              </p>
            ) : (
              <div className="divide-y divide-slate-200 border border-slate-200 rounded-lg">
                {activeMediaList.map((item) => {
                  const licText =
                    item.license ??
                    (item.fieldStates?.license === 'unknown' ? 'License unknown' : 'License missing');
                  const mimeText =
                    item.mimeType ??
                    (item.fieldStates?.mimeType === 'unknown' ? 'MIME unknown' : 'MIME missing');
                  return (
                    <div
                      key={item.id}
                      className="p-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs"
                    >
                      <div className="min-w-0 space-y-0.5">
                        <p className="font-semibold text-slate-900 truncate">{item.title}</p>
                        <p className="text-[11px] text-slate-600">
                          {item.source === 'openverse'
                            ? 'Openverse (CC)'
                            : item.source === 'wikimedia-commons'
                              ? 'Wikimedia Commons'
                              : 'Internet Archive'}{' '}
                          · {licText} · <span className="font-mono">{mimeText}</span>
                          {item.durationSec ? ` · ${item.durationSec}s` : ''} · {formatBytes(item.sizeBytes)}
                        </p>
                        <p className="text-[10px] text-slate-500">
                          {item.attribution ? `${item.attribution} · ` : ''}
                          {item.metadataStatus === 'partial' ? 'Partial metadata' : 'Metadata verified'} · Retrieved{' '}
                          {new Date(item.retrievedAt || item.fetchedAt).toLocaleTimeString()} · Not downloaded
                        </p>
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <a
                          href={item.sourceUrl || item.pageUrl || item.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap"
                        >
                          Source <ExternalLink className="h-3 w-3" />
                        </a>
                        <a
                          href={item.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                        >
                          File URL
                        </a>
                      </div>
                    </div>
                  );
                })}
              </div>
            )
          )}

          {mediaTab === 'hf' && (
            collectedMediaPack.hfDatasets.length === 0 ? (
              <p className="text-xs text-slate-500">No Hugging Face datasets returned.</p>
            ) : (
              <div className="space-y-2">
                {hfInspectError && (
                  <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-2.5">
                    {hfInspectError}
                  </p>
                )}
                <div className="divide-y divide-slate-200 border border-slate-200 rounded-lg">
                  {collectedMediaPack.hfDatasets.map((ds) => {
                    const detail = hfDetailsMap[ds.id];
                    const isOpen = openHfDetailId === ds.id;
                    const licText =
                      ds.license ??
                      (ds.licenseStatus === 'unknown' ? 'License unknown' : 'License missing');
                    return (
                      <div key={ds.id} className="p-3 space-y-2 text-xs">
                        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                          <div className="min-w-0 space-y-0.5">
                            <a
                              href={ds.sourceUrl || `https://huggingface.co/datasets/${ds.id}`}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="font-semibold text-blue-700 hover:underline inline-flex items-center gap-1 break-all"
                            >
                              {ds.id}
                              <ExternalLink className="h-3 w-3 shrink-0" />
                            </a>
                            <p className="text-[11px] text-slate-500">
                              {licText}
                              {ds.languages?.length ? ` · Lang: ${ds.languages.slice(0, 3).join(', ')}` : ''}
                              {ds.modalities?.length ? ` · ${ds.modalities.slice(0, 2).join(', ')}` : ''}
                              {ds.gated ? ' · Gated' : ''}
                            </p>
                          </div>
                          <div className="flex items-center gap-2 shrink-0">
                            <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                              {ds.downloads.toLocaleString()} dl · {ds.likes} likes
                            </span>
                            <button
                              type="button"
                              disabled={hfLoadingId === ds.id}
                              onClick={() => void handleInspectHfDataset(ds.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
                            >
                              {hfLoadingId === ds.id && <Loader2 className="h-3 w-3 animate-spin" />}
                              {isOpen && detail ? 'Hide Metadata' : 'Inspect Metadata'}
                            </button>
                          </div>
                        </div>
                        {isOpen && detail && (
                          <HfDatasetInspector
                            detail={detail}
                            onClose={() => setOpenHfDetailId(null)}
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )
          )}

          {/* Direct Colab GPU v4 Upgrade Dispatch (Shared Tunnel & Token) */}
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-blue-700" aria-hidden="true" />
                <p className="text-xs font-bold text-slate-900">
                  Launch Colab GPU v4 Modality Training (Shared Connection)
                </p>
              </div>
              <span className="text-[11px] text-slate-500">
                Bearer token stays in browser memory only
              </span>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <input
                type="url"
                aria-label="Shared Colab worker URL"
                value={sharedWorkerUrl}
                onChange={(e) => onChangeSharedWorkerUrl(e.target.value)}
                placeholder="https://...trycloudflare.com"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
              />
              <input
                type="password"
                aria-label="Shared Colab Bearer token"
                value={sharedWorkerToken}
                onChange={(e) => onChangeSharedWorkerToken(e.target.value)}
                placeholder="Colab Access Token (mf_...)"
                className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
              />
            </div>
            <div className="flex flex-wrap gap-2">
              {(['image', 'audio', 'video', 'multimodal'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  disabled={gpuBusy}
                  onClick={() => handleLaunchGpuUpgrade(m)}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-100 disabled:opacity-50 whitespace-nowrap"
                >
                  <RefreshCw className="h-3 w-3" aria-hidden="true" />
                  Train {m} on GPU
                </button>
              ))}
            </div>
            {gpuJobMsg && <p className="text-xs text-slate-700">{gpuJobMsg}</p>}
            {gpuJobId && gpuJobState && (
              <div className="space-y-2 pt-1">
                <div className="flex items-center justify-between text-xs font-mono">
                  <span>
                    {gpuJobId} · {gpuJobState.status} ({gpuJobState.progress}%)
                  </span>
                  <div className="flex gap-2">
                    {gpuJobState.status === 'running' && (
                      <button
                        type="button"
                        onClick={() =>
                          void controlGpuJob(sharedWorkerUrl, gpuJobId, 'cancel', sharedWorkerToken)
                        }
                        className="text-red-700 hover:underline font-semibold"
                      >
                        Cancel
                      </button>
                    )}
                    {gpuJobState.status === 'completed' && (
                      <a
                        href={`${sharedWorkerUrl.replace(/\/+$/, '')}/jobs/${encodeURIComponent(gpuJobId)}/download`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-emerald-700 hover:underline font-semibold"
                      >
                        Download .pt
                      </a>
                    )}
                  </div>
                </div>
                <div className="h-2 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full bg-blue-600 transition-all"
                    style={{ width: `${Math.max(2, gpuJobState.progress)}%` }}
                  />
                </div>
                {gpuJobState.lossHistory.length > 0 && (
                  <LossChart points={gpuJobState.lossHistory} height={110} />
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
