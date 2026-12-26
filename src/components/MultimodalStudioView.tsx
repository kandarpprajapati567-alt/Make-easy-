import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AudioWaveform,
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  Film,
  Image as ImageIcon,
  Layers,
  Loader2,
  Play,
  Search,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  buildSyntheticImageBenchmark,
  computeBoundingBoxIoU,
  computeSegmentationMetrics,
  DEFAULT_IMAGE_TRAIN_CONFIG,
  predictImage,
  trainImageClassifier,
  type ImageModelCheckpoint,
  type ImageSample,
} from '../lib/imageEngine';
import {
  buildSyntheticAudioBenchmark,
  computeAsrErrorRates,
  computeLogMelAndMfcc,
  decodeWavPcm,
  DEFAULT_AUDIO_PREPROCESS,
  DEFAULT_AUDIO_TRAIN_CONFIG,
  predictAudio,
  trainAudioClassifier,
  type AudioModelCheckpoint,
  type AudioSample,
} from '../lib/audioEngine';
import {
  buildSyntheticVideoBenchmark,
  DEFAULT_VIDEO_PREPROCESS,
  DEFAULT_VIDEO_TRAIN_CONFIG,
  extractVideoTemporalFeatures,
  predictVideoClip,
  trainVideoActionClassifier,
  type VideoClipSample,
  type VideoModelCheckpoint,
} from '../lib/videoEngine';
import {
  buildAlignedMultimodalBenchmark,
  DEFAULT_MULTIMODAL_CONFIG,
  scoreCrossModalSimilarity,
  trainMultimodalContrastive,
  type MultimodalCheckpoint,
} from '../lib/multimodalEngine';
import {
  TRAINING_ENGINE_REGISTRY,
  type TrainingEnginePlugin,
} from '../lib/engineArchitecture';
import {
  controlGpuJob,
  fetchWorkerCapabilities,
  pollGpuJobStatus,
  submitMultimodalGpuJob,
  type WorkerCapabilitiesResponse,
} from '../lib/gpuWorkerBridge';
import type { PersistedMultimodalArtifacts, PersistedMultimodalItem } from '../lib/storageDb';
import type { CollectedMediaPack } from '../lib/parallelAgentWorkflow';
import type { HfDatasetDetail, MetadataFieldState } from '../lib/metadataNormalizer';
import { downloadTextFile, slugify } from '../lib/exporters';
import { LossChart } from './LossChart';
import { HfDatasetInspector } from './HfDatasetInspector';

interface MultimodalStudioViewProps {
  sharedWorkerUrl?: string;
  sharedWorkerToken?: string;
  onChangeSharedWorkerUrl?: (url: string) => void;
  onChangeSharedWorkerToken?: (token: string) => void;
  persistedArtifacts?: PersistedMultimodalArtifacts;
  onSaveArtifact?: (modality: keyof PersistedMultimodalArtifacts, item: PersistedMultimodalItem) => void;
  collectedMediaPack?: CollectedMediaPack | null;
}

type ModalityTab = 'image' | 'audio' | 'video' | 'multimodal' | 'hub';

interface HfHubItem {
  id: string;
  author: string;
  downloads: number;
  likes: number;
  pipelineTag?: string | null;
  gated: boolean;
  libraryName?: string | null;
  license?: string | null;
  licenseStatus?: MetadataFieldState;
  languages?: string[];
  modalities?: string[];
  taskCategories?: string[];
  sourceUrl?: string;
}

function MelSpectrogramCanvas({ matrix }: { matrix: number[][] }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || matrix.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const rows = matrix[0].length;
    const cols = matrix.length;
    let minV = Infinity;
    let maxV = -Infinity;
    for (const col of matrix) {
      for (const v of col) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
    const span = Math.max(1e-6, maxV - minV);
    canvas.width = cols;
    canvas.height = rows;
    for (let t = 0; t < cols; t++) {
      for (let m = 0; m < rows; m++) {
        const norm = (matrix[t][m] - minV) / span;
        const r = Math.round(Math.min(255, Math.max(0, norm * 255 * 1.15)));
        const g = Math.round(Math.min(255, Math.max(0, Math.pow(norm, 1.3) * 200 + 25)));
        const b = Math.round(Math.min(255, Math.max(0, (1 - norm) * 190 + 45)));
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(t, rows - 1 - m, 1, 1);
      }
    }
  }, [matrix]);

  return (
    <canvas
      ref={ref}
      className="w-full h-24 rounded-lg border border-slate-200 bg-slate-900"
      style={{ imageRendering: 'pixelated' }}
      aria-label="Log-Mel spectrogram preview"
    />
  );
}

function readImageFileToRgba(file: File, size = 32): Promise<ImageSample> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      try {
        const c = document.createElement('canvas');
        c.width = size;
        c.height = size;
        const ctx = c.getContext('2d');
        if (!ctx) throw new Error('Canvas 2D unavailable.');
        ctx.drawImage(img, 0, 0, size, size);
        const data = ctx.getImageData(0, 0, size, size);
        const rawLabel = file.name.replace(/\.[^.]+$/, '').split(/[-_\s]/)[0] || 'custom';
        resolve({
          id: `up_img_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          label: rawLabel.toLowerCase(),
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
      reject(new Error(`Could not decode image "${file.name}".`));
    };
    img.src = url;
  });
}

export function MultimodalStudioView({
  sharedWorkerUrl,
  sharedWorkerToken,
  onChangeSharedWorkerUrl,
  onChangeSharedWorkerToken,
  persistedArtifacts,
  onSaveArtifact,
  collectedMediaPack,
}: MultimodalStudioViewProps = {}) {
  const [tab, setTab] = useState<ModalityTab>('image');

  // --- Shared Colab GPU v4 Connection ---
  const [localWorkerUrl, setLocalWorkerUrl] = useState(() => {
    try {
      return localStorage.getItem('mf_gpu_worker_url_v1') || 'http://localhost:8787';
    } catch {
      return 'http://localhost:8787';
    }
  });
  const [localWorkerToken, setLocalWorkerToken] = useState(''); // RAM only
  const workerUrl = sharedWorkerUrl ?? localWorkerUrl;
  const setWorkerUrl = onChangeSharedWorkerUrl ?? setLocalWorkerUrl;
  const workerToken = sharedWorkerToken ?? localWorkerToken;
  const setWorkerToken = onChangeSharedWorkerToken ?? setLocalWorkerToken;

  const [workerCaps, setWorkerCaps] = useState<WorkerCapabilitiesResponse | null>(null);
  const [gpuMsg, setGpuMsg] = useState<string | null>(null);
  const [gpuBusy, setGpuBusy] = useState(false);
  const [gpuJobId, setGpuJobId] = useState<string | null>(null);
  const [gpuJobStatus, setGpuJobStatus] = useState<{
    status: string;
    progress: number;
    message: string;
    lossHistory: Array<{ step: number; epoch: number; loss: number; perplexity: number }>;
    artifactSha256?: string;
    paramCount?: number;
  } | null>(null);
  const pollTimerRef = useRef<number | null>(null);
  const [importingWebMedia, setImportingWebMedia] = useState(false);
  const [webImportNote, setWebImportNote] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
        pollTimerRef.current = null;
      }
    };
  }, []);

  // --- IMAGE ENGINE STATE ---
  const [imgSamples, setImgSamples] = useState<ImageSample[]>(() => buildSyntheticImageBenchmark(10, 24));
  const [imgEpochs, setImgEpochs] = useState(DEFAULT_IMAGE_TRAIN_CONFIG.epochs);
  const [imgHidden, setImgHidden] = useState(DEFAULT_IMAGE_TRAIN_CONFIG.hiddenDim);
  const [imgAugFlip, setImgAugFlip] = useState(true);
  const [imgCkpt, setImgCkpt] = useState<ImageModelCheckpoint | null>(() => {
    const latest = persistedArtifacts?.image?.[0];
    if (!latest) return null;
    try { return JSON.parse(latest.payload) as ImageModelCheckpoint; } catch { return null; }
  });
  const [imgPreds, setImgPreds] = useState<Array<{ label: string; probability: number }> | null>(null);
  const [imgBusy, setImgBusy] = useState(false);
  const [imgError, setImgError] = useState<string | null>(null);
  const [detIouDemo] = useState(() =>
    computeBoundingBoxIoU({ x1: 10, y1: 10, x2: 60, y2: 60 }, { x1: 20, y1: 15, x2: 65, y2: 65 })
  );
  const [segDemo] = useState(() =>
    computeSegmentationMetrics([1, 1, 1, 0, 0, 1, 0, 0], [1, 1, 0, 0, 0, 1, 1, 0])
  );

  // --- AUDIO ENGINE STATE ---
  const [audSamples, setAudSamples] = useState<AudioSample[]>(() => buildSyntheticAudioBenchmark(8, 8000));
  const [audEpochs, setAudEpochs] = useState(DEFAULT_AUDIO_TRAIN_CONFIG.epochs);
  const [audMelBands, setAudMelBands] = useState(DEFAULT_AUDIO_PREPROCESS.numMelBands);
  const [audCkpt, setAudCkpt] = useState<AudioModelCheckpoint | null>(() => {
    const latest = persistedArtifacts?.audio?.[0];
    if (!latest) return null;
    try { return JSON.parse(latest.payload) as AudioModelCheckpoint; } catch { return null; }
  });
  const [audPreds, setAudPreds] = useState<Array<{ label: string; probability: number }> | null>(null);
  const [audBusy, setAudBusy] = useState(false);
  const [audError, setAudError] = useState<string | null>(null);
  const [asrRef, setAsrRef] = useState('solar energy produces clean electricity');
  const [asrHyp, setAsrHyp] = useState('solar energy produce clean electric');

  const previewSpec = useMemo(() => {
    const sample = audSamples[1] ?? audSamples[0];
    if (!sample) return null;
    return computeLogMelAndMfcc(sample.pcm, sample.sampleRate, {
      ...DEFAULT_AUDIO_PREPROCESS,
      numMelBands: audMelBands,
    });
  }, [audSamples, audMelBands]);

  const asrEval = useMemo(() => computeAsrErrorRates(asrRef, asrHyp), [asrRef, asrHyp]);

  // --- VIDEO ENGINE STATE ---
  const [vidClips, setVidClips] = useState<VideoClipSample[]>(() => buildSyntheticVideoBenchmark(8, 16, 6));
  const [vidEpochs, setVidEpochs] = useState(DEFAULT_VIDEO_TRAIN_CONFIG.epochs);
  const [vidFrames, setVidFrames] = useState(DEFAULT_VIDEO_PREPROCESS.numFrames);
  const [vidCkpt, setVidCkpt] = useState<VideoModelCheckpoint | null>(() => {
    const latest = persistedArtifacts?.video?.[0];
    if (!latest) return null;
    try { return JSON.parse(latest.payload) as VideoModelCheckpoint; } catch { return null; }
  });
  const [vidPreds, setVidPreds] = useState<Array<{ label: string; probability: number }> | null>(null);
  const [vidBusy, setVidBusy] = useState(false);
  const [vidError, setVidError] = useState<string | null>(null);

  const previewMotion = useMemo(() => {
    const sample = vidClips.find((c) => c.label === 'pan-right') ?? vidClips[0];
    if (!sample) return null;
    return extractVideoTemporalFeatures(sample.frames, { ...DEFAULT_VIDEO_PREPROCESS, numFrames: vidFrames });
  }, [vidClips, vidFrames]);

  // --- MULTIMODAL ENGINE STATE ---
  const [mmPairs] = useState(() => buildAlignedMultimodalBenchmark(6));
  const [mmEpochs, setMmEpochs] = useState(DEFAULT_MULTIMODAL_CONFIG.epochs);
  const [mmEmbedDim, setMmEmbedDim] = useState(DEFAULT_MULTIMODAL_CONFIG.embedDim);
  const [mmCkpt, setMmCkpt] = useState<MultimodalCheckpoint | null>(() => {
    const latest = persistedArtifacts?.multimodal?.[0];
    if (!latest) return null;
    try { return JSON.parse(latest.payload) as MultimodalCheckpoint; } catch { return null; }
  });
  const [mmQuery, setMmQuery] = useState('warm orange sunset evening chirp');
  const [mmBusy, setMmBusy] = useState(false);
  const [mmError, setMmError] = useState<string | null>(null);

  const mmRetrieval = useMemo(() => {
    if (!mmCkpt) return null;
    return mmCkpt.concepts.map((concept) => {
      const sample = mmPairs.find((p) => p.concept === concept)!;
      const scores = scoreCrossModalSimilarity(mmCkpt, mmQuery, sample.imageVec, sample.audioVec);
      return { concept, ...scores };
    }).sort((a, b) => b.textImageCosine - a.textImageCosine);
  }, [mmCkpt, mmQuery, mmPairs]);

  // --- HUGGING FACE HUB SEARCH STATE ---
  const [hfKind, setHfKind] = useState<'models' | 'datasets'>('models');
  const [hfTask, setHfTask] = useState('image-classification');
  const [hfQuery, setHfQuery] = useState('');
  const [hfItems, setHfItems] = useState<HfHubItem[]>([]);
  const [hfBusy, setHfBusy] = useState(false);
  const [hfError, setHfError] = useState<string | null>(null);
  const [hfDetailLoadingId, setHfDetailLoadingId] = useState<string | null>(null);
  const [hfOpenDetailId, setHfOpenDetailId] = useState<string | null>(null);
  const [hfDetailsMap, setHfDetailsMap] = useState<Record<string, HfDatasetDetail>>({});

  const handleSearchHf = async (e?: React.FormEvent) => {
    e?.preventDefault();
    setHfBusy(true);
    setHfError(null);
    setHfOpenDetailId(null);
    try {
      const qs = new URLSearchParams({ kind: hfKind, q: hfQuery, task: hfKind === 'models' ? hfTask : '' });
      const res = await fetch(`/api/hf/search?${qs.toString()}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Search failed.');
      setHfItems(Array.isArray(data.items) ? data.items : []);
    } catch (err) {
      setHfError(err instanceof Error ? err.message : 'Hugging Face Hub search failed.');
    } finally {
      setHfBusy(false);
    }
  };

  const handleInspectHfDataset = async (datasetId: string) => {
    if (hfOpenDetailId === datasetId && hfDetailsMap[datasetId]) {
      setHfOpenDetailId(null);
      return;
    }
    setHfOpenDetailId(datasetId);
    setHfError(null);
    if (hfDetailsMap[datasetId]) return;
    setHfDetailLoadingId(datasetId);
    try {
      const res = await fetch(`/api/hf/dataset?id=${encodeURIComponent(datasetId)}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `Metadata HTTP ${res.status}`);
      setHfDetailsMap((prev) => ({ ...prev, [datasetId]: data as HfDatasetDetail }));
    } catch (err) {
      setHfError(err instanceof Error ? err.message : 'Could not fetch Hugging Face dataset metadata.');
    } finally {
      setHfDetailLoadingId(null);
    }
  };

  const handleCheckWorkerCaps = async () => {
    setGpuBusy(true);
    setGpuMsg(null);
    try {
      const caps = await fetchWorkerCapabilities(workerUrl, workerToken);
      setWorkerCaps(caps);
      setGpuMsg(`Connected to Worker v${caps.workerVersion} (${caps.gpuName || caps.device}).`);
    } catch (err) {
      setWorkerCaps(null);
      setGpuMsg(err instanceof Error ? err.message : 'Worker unreachable.');
    } finally {
      setGpuBusy(false);
    }
  };

  const startPollingMultimodalJob = (targetUrl: string, jobId: string) => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    const tick = async () => {
      try {
        const st = await pollGpuJobStatus(targetUrl, jobId, workerToken);
        const lh = (st.lossHistory ?? []).map((p, idx) => ({
          step: p.step ?? idx + 1,
          epoch: p.epoch ?? p.step ?? idx + 1,
          loss: p.trainLoss,
          perplexity: Math.exp(Math.min(8, p.trainLoss)),
        }));
        setGpuJobStatus({
          status: st.status,
          progress: st.progress,
          message: st.message,
          lossHistory: lh,
          artifactSha256: st.checkpointSha256,
          paramCount: st.paramCount,
        });
        setGpuMsg(st.message);
        if (st.status === 'completed' || st.status === 'failed' || st.status === 'cancelled') {
          if (pollTimerRef.current !== null) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
        }
      } catch (err) {
        setGpuMsg(err instanceof Error ? err.message : 'Lost connection while polling GPU job.');
      }
    };
    void tick();
    pollTimerRef.current = window.setInterval(() => void tick(), 2000);
  };

  const handleLaunchGpuModality = async (modality: 'image' | 'audio' | 'video' | 'multimodal') => {
    setGpuBusy(true);
    setGpuMsg(null);
    setGpuJobId(null);
    setGpuJobStatus(null);
    try {
      const res = await submitMultimodalGpuJob(workerUrl, workerToken, {
        modality,
        jobName: `mf_${modality}_colab`,
        epochs: 8,
        learningRate: 1e-3,
        batchSize: 8,
        numClasses: 4,
        embedDim: 128,
        imageSize: 64,
        numFrames: 8,
        melBands: 40,
      });
      setGpuJobId(res.jobId);
      setGpuMsg(`Submitted PyTorch ${res.modality} job ${res.jobId}. Polling live progress...`);
      startPollingMultimodalJob(workerUrl, res.jobId);
    } catch (err) {
      setGpuMsg(err instanceof Error ? err.message : 'Could not launch GPU job.');
    } finally {
      setGpuBusy(false);
    }
  };

  const handleImportCollectedImages = async () => {
    const items = collectedMediaPack?.images ?? [];
    if (items.length === 0) return;
    setImportingWebMedia(true);
    setWebImportNote(null);
    const loaded: ImageSample[] = [];
    let failed = 0;
    for (const it of items.slice(0, 12)) {
      const target = it.thumbnailUrl || it.url;
      try {
        const res = await fetch(`/api/media/image-proxy?url=${encodeURIComponent(target)}`);
        if (!res.ok) {
          failed++;
          continue;
        }
        const blob = await res.blob();
        const file = new File([blob], `${it.label}.jpg`, { type: blob.type || 'image/jpeg' });
        const sample = await readImageFileToRgba(file, 24);
        loaded.push({ ...sample, label: it.label || collectedMediaPack?.topic.toLowerCase() || 'web' });
      } catch {
        failed++;
      }
    }
    if (loaded.length > 0) {
      setImgSamples((prev) => [...loaded, ...prev]);
      setWebImportNote(`Imported ${loaded.length} real web image tensor(s)${failed > 0 ? ` (${failed} skipped)` : ''}. Ready to train.`);
    } else {
      setWebImportNote('Could not fetch thumbnails from the proxy. Upload local images or retry.');
    }
    setImportingWebMedia(false);
  };

  const statusBadge = (plugin: TrainingEnginePlugin) => {
    if (plugin.status === 'active') {
      return (
        <span className="text-[10px] font-semibold uppercase tracking-wide text-emerald-700 bg-emerald-50 border border-emerald-200 px-2 py-0.5 rounded">
          Active
        </span>
      );
    }
    if (plugin.status === 'colab-recipe') {
      return (
        <span className="text-[10px] font-semibold uppercase tracking-wide text-amber-800 bg-amber-50 border border-amber-200 px-2 py-0.5 rounded">
          Colab Only
        </span>
      );
    }
    return (
      <span className="text-[10px] font-semibold uppercase tracking-wide text-slate-600 bg-slate-100 border border-slate-200 px-2 py-0.5 rounded">
        Planned
      </span>
    );
  };

  const imgClasses = Array.from(new Set(imgSamples.map((s) => s.label))).sort();
  const audClasses = Array.from(new Set(audSamples.map((s) => s.label))).sort();
  const vidClasses = Array.from(new Set(vidClips.map((c) => c.label))).sort();

  return (
    <div className="space-y-6">
      {/* Header + Modality Switcher */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <Layers className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xl font-bold text-slate-900">
                Multimodal AI Lab (Specialized Modality Engines)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5 max-w-2xl">
                Every modality uses its own dedicated preprocessing, neural architecture, loss function,
                and honest held-out evaluation—trainable locally right now or scalable to PyTorch on
                your connected Colab GPU Worker v4.
              </p>
            </div>
          </div>
          <span className="text-[11px] font-semibold text-blue-700 bg-blue-50 border border-blue-200 px-2.5 py-1 rounded-lg whitespace-nowrap self-start shrink-0">
            Text Engine is in Text AI &amp; Colab GPU
          </span>
        </div>

        <div className="flex overflow-x-auto gap-1.5 border-b border-slate-200 pb-2 -mx-1 px-1">
          {[
            { id: 'image' as const, label: 'Image Engine', icon: ImageIcon },
            { id: 'audio' as const, label: 'Audio & Voice', icon: AudioWaveform },
            { id: 'video' as const, label: 'Video Engine', icon: Film },
            { id: 'multimodal' as const, label: 'Multimodal Fusion', icon: Sparkles },
            { id: 'hub' as const, label: 'HF Hub & Engines', icon: Search },
          ].map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold whitespace-nowrap shrink-0 transition-colors ${
                tab === id
                  ? 'bg-slate-900 text-white'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              <Icon className="h-3.5 w-3.5" aria-hidden="true" />
              {label}
            </button>
          ))}
        </div>
      </section>

      {/* ==================== IMAGE ENGINE ==================== */}
      {tab === 'image' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Image Engine — SpatialEdgeMLP Classifier &amp; Colab Conv2d CNN
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Bilinear resize, RGB color histogram, Sobel edge descriptors, horizontal-flip/brightness
                augmentation, Adam backprop &amp; stratified Macro-F1.
              </p>
            </div>
            <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 shrink-0">
              <label className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer whitespace-nowrap">
                <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                Add Images
                <input
                  type="file"
                  accept="image/*"
                  multiple
                  className="sr-only"
                  onChange={async (e) => {
                    const files = Array.from(e.target.files ?? []);
                    if (files.length === 0) return;
                    try {
                      const decoded = await Promise.all(files.slice(0, 20).map((f) => readImageFileToRgba(f, 24)));
                      setImgSamples((prev) => [...decoded, ...prev]);
                      setImgError(null);
                    } catch (err) {
                      setImgError(err instanceof Error ? err.message : 'Failed loading images.');
                    } finally {
                      e.target.value = '';
                    }
                  }}
                />
              </label>
              <button
                type="button"
                disabled={imgBusy}
                onClick={() => {
                  setImgBusy(true);
                  setImgError(null);
                  window.setTimeout(() => {
                    try {
                      const ckpt = trainImageClassifier(imgSamples, 'Vision Classifier v1', {
                        epochs: imgEpochs,
                        hiddenDim: imgHidden,
                        preprocess: { ...DEFAULT_IMAGE_TRAIN_CONFIG.preprocess, augmentFlip: imgAugFlip },
                      });
                      setImgCkpt(ckpt);
                      onSaveArtifact?.('image', {
                        id: `mm_img_${Date.now()}`,
                        name: ckpt.name,
                        schema: ckpt.schema,
                        summary: `${ckpt.labels.length} classes · ${ckpt.parameterCount} weights · held-out ${ckpt.metrics.valAccuracy}%`,
                        createdAt: new Date().toISOString(),
                        payload: JSON.stringify(ckpt),
                      });
                      const probe = imgSamples[0];
                      setImgPreds(predictImage(ckpt, probe.rgba, probe.width, probe.height));
                    } catch (err) {
                      setImgError(err instanceof Error ? err.message : 'Image training failed.');
                    } finally {
                      setImgBusy(false);
                    }
                  }, 20);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
              >
                {imgBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Train Image Model
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] font-semibold text-slate-500 uppercase">Dataset</p>
              <p className="text-sm font-bold text-slate-900 mt-0.5 tabular-nums">
                {imgSamples.length} images · {imgClasses.length} classes
              </p>
              <p className="text-[11px] text-slate-500 mt-0.5 truncate" title={imgClasses.join(', ')}>
                {imgClasses.join(', ')}
              </p>
            </div>
            <label className="rounded-lg border border-slate-200 bg-white p-3 block">
              <span className="text-[11px] font-semibold text-slate-600">Epochs ({imgEpochs})</span>
              <input
                type="range"
                min={10}
                max={80}
                value={imgEpochs}
                onChange={(e) => setImgEpochs(Number(e.target.value))}
                className="w-full mt-2 accent-blue-600"
              />
            </label>
            <label className="rounded-lg border border-slate-200 bg-white p-3 block">
              <span className="text-[11px] font-semibold text-slate-600">Hidden units ({imgHidden})</span>
              <input
                type="range"
                min={12}
                max={64}
                step={4}
                value={imgHidden}
                onChange={(e) => setImgHidden(Number(e.target.value))}
                className="w-full mt-2 accent-blue-600"
              />
            </label>
            <label className="rounded-lg border border-slate-200 bg-white p-3 flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={imgAugFlip}
                onChange={(e) => setImgAugFlip(e.target.checked)}
                className="accent-blue-600"
              />
              <span className="text-[11px] font-semibold text-slate-700">Flip + Brightness Augment</span>
            </label>
          </div>

          <p className="text-[11px] text-slate-500">
            Starter dataset is a clearly labeled <strong>synthetic geometric/color benchmark</strong> for honest
            end-to-end verification. Upload your own photos (filename prefix = class label, e.g. <code>cat_01.jpg</code>)
            to train on custom classes. Detection IoU helper check: <strong>{detIouDemo}</strong> · Segmentation Dice check: <strong>{segDemo.dice}</strong> (Colab DETR/UNet training requires GPU packages).
          </p>

          {imgError && <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-3">{imgError}</p>}

          {imgCkpt && (
            <div className="border-t border-slate-200 pt-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="text-xs">
                  <p className="font-bold text-emerald-700 flex items-center gap-1.5">
                    <CheckCircle2 className="h-4 w-4" />
                    Trained {imgCkpt.name} ({imgCkpt.parameterCount.toLocaleString()} weights)
                  </p>
                  <p className="text-slate-600 mt-0.5 tabular-nums">
                    Held-out Val Acc: <strong>{imgCkpt.metrics.valAccuracy}%</strong> · Macro-F1:{' '}
                    <strong>{imgCkpt.metrics.macroF1}%</strong> · Val Loss: <strong>{imgCkpt.metrics.valLoss}</strong>{' '}
                    ({imgCkpt.metrics.trainSamples} train / {imgCkpt.metrics.valSamples} val)
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => downloadTextFile(`${slugify(imgCkpt.name)}-image-ckpt.json`, JSON.stringify(imgCkpt, null, 2))}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <Download className="h-3.5 w-3.5" /> Export Checkpoint
                </button>
              </div>
              <LossChart points={imgCkpt.lossHistory} height={140} />
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
                <div className="rounded-lg border border-slate-200 p-3 space-y-2">
                  <p className="font-semibold text-slate-800">Test Inference on Uploaded Image</p>
                  <label className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 cursor-pointer">
                    <Upload className="h-3.5 w-3.5" /> Classify Image
                    <input
                      type="file"
                      accept="image/*"
                      className="sr-only"
                      onChange={async (e) => {
                        const f = e.target.files?.[0];
                        if (!f) return;
                        const s = await readImageFileToRgba(f, 24);
                        setImgPreds(predictImage(imgCkpt, s.rgba, s.width, s.height));
                        e.target.value = '';
                      }}
                    />
                  </label>
                  {imgPreds && (
                    <div className="space-y-1 pt-1">
                      {imgPreds.slice(0, 4).map((p) => (
                        <div key={p.label} className="flex items-center gap-2">
                          <span className="w-28 truncate font-medium text-slate-700">{p.label}</span>
                          <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                            <div className="h-full bg-blue-600" style={{ width: `${Math.max(1, p.probability)}%` }} />
                          </div>
                          <span className="font-mono tabular-nums w-12 text-right">{p.probability}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
                <div className="rounded-lg border border-slate-200 p-3 overflow-x-auto">
                  <p className="font-semibold text-slate-800 mb-2">Per-Class Validation F1</p>
                  <div className="space-y-1">
                    {imgCkpt.metrics.confusion.map((row) => (
                      <div key={row.label} className="flex items-center justify-between gap-2 text-[11px] font-mono tabular-nums">
                        <span className="font-sans font-medium text-slate-700 truncate">{row.label}</span>
                        <span>P:{row.precision}% R:{row.recall}% <strong>F1:{row.f1}%</strong></span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* ==================== AUDIO & VOICE ENGINE ==================== */}
      {tab === 'audio' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Audio &amp; Voice Engine — Log-Mel + MFCC Classifier &amp; ASR Eval
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Real Hann window, Radix-2 FFT, Mel filterbank, DCT-II MFCC, RMS/ZCR/Centroid features,
                PCM <code>.wav</code> decoding &amp; honest WER/CER speech evaluation.
              </p>
            </div>
            <div className="flex flex-wrap sm:flex-nowrap items-center gap-2 shrink-0">
              <label className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer whitespace-nowrap">
                <Upload className="h-3.5 w-3.5" />
                Add .WAV Audio
                <input
                  type="file"
                  accept="audio/wav,.wav"
                  multiple
                  className="sr-only"
                  onChange={async (e) => {
                    const files = Array.from(e.target.files ?? []);
                    if (files.length === 0) return;
                    try {
                      const next: AudioSample[] = [];
                      for (const f of files.slice(0, 12)) {
                        const decoded = decodeWavPcm(await f.arrayBuffer());
                        const label = f.name.replace(/\.[^.]+$/, '').split(/[-_\s]/)[0] || 'custom';
                        next.push({
                          id: `up_aud_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
                          label: label.toLowerCase(),
                          sampleRate: decoded.sampleRate,
                          pcm: decoded.pcm,
                          origin: 'upload',
                        });
                      }
                      setAudSamples((prev) => [...next, ...prev]);
                      setAudError(null);
                    } catch (err) {
                      setAudError(err instanceof Error ? err.message : 'WAV decoding failed.');
                    } finally {
                      e.target.value = '';
                    }
                  }}
                />
              </label>
              <button
                type="button"
                disabled={audBusy}
                onClick={() => {
                  setAudBusy(true);
                  setAudError(null);
                  window.setTimeout(() => {
                    try {
                      const ckpt = trainAudioClassifier(audSamples, 'Acoustic Classifier v1', {
                        epochs: audEpochs,
                        preprocess: { ...DEFAULT_AUDIO_PREPROCESS, numMelBands: audMelBands },
                      });
                      setAudCkpt(ckpt);
                      onSaveArtifact?.('audio', {
                        id: `mm_aud_${Date.now()}`,
                        name: ckpt.name,
                        schema: ckpt.schema,
                        summary: `${ckpt.labels.length} classes · ${ckpt.parameterCount} weights · held-out ${ckpt.metrics.valAccuracy}%`,
                        createdAt: new Date().toISOString(),
                        payload: JSON.stringify(ckpt),
                      });
                      setAudPreds(predictAudio(ckpt, audSamples[0].pcm, audSamples[0].sampleRate));
                    } catch (err) {
                      setAudError(err instanceof Error ? err.message : 'Audio training failed.');
                    } finally {
                      setAudBusy(false);
                    }
                  }, 20);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
              >
                {audBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                Train Audio Model
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
            <div className="lg:col-span-5 space-y-2">
              <p className="text-[11px] font-semibold text-slate-600 uppercase">
                Live Log-Mel Spectrogram ({previewSpec?.frames ?? 0} frames × {audMelBands} Mel bands)
              </p>
              {previewSpec && <MelSpectrogramCanvas matrix={previewSpec.melMatrix} />}
            </div>
            <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                <p className="text-[11px] font-semibold text-slate-500 uppercase">Audio Corpus</p>
                <p className="text-sm font-bold text-slate-900 mt-0.5 tabular-nums">
                  {audSamples.length} clips · {audClasses.length} classes
                </p>
                <p className="text-[11px] text-slate-500 truncate">{audClasses.join(', ')}</p>
              </div>
              <label className="rounded-lg border border-slate-200 p-3 block">
                <span className="text-[11px] font-semibold text-slate-600">Mel Bands ({audMelBands})</span>
                <input
                  type="range"
                  min={12}
                  max={32}
                  step={4}
                  value={audMelBands}
                  onChange={(e) => setAudMelBands(Number(e.target.value))}
                  className="w-full mt-2 accent-blue-600"
                />
              </label>
              <label className="rounded-lg border border-slate-200 p-3 block">
                <span className="text-[11px] font-semibold text-slate-600">Epochs ({audEpochs})</span>
                <input
                  type="range"
                  min={15}
                  max={80}
                  value={audEpochs}
                  onChange={(e) => setAudEpochs(Number(e.target.value))}
                  className="w-full mt-2 accent-blue-600"
                />
              </label>
            </div>
          </div>

          {audError && <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-3">{audError}</p>}

          {audCkpt && (
            <div className="border-t border-slate-200 pt-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <p className="font-bold text-emerald-700 tabular-nums">
                  Trained {audCkpt.name} · Val Acc {audCkpt.metrics.valAccuracy}% · Macro-F1 {audCkpt.metrics.macroF1}% · Loss {audCkpt.metrics.valLoss}
                </p>
                <button
                  type="button"
                  onClick={() => downloadTextFile(`${slugify(audCkpt.name)}-audio-ckpt.json`, JSON.stringify(audCkpt, null, 2))}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <Download className="h-3.5 w-3.5" /> Export Checkpoint
                </button>
              </div>
              <LossChart points={audCkpt.lossHistory} height={135} />
              {audPreds && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                  {audPreds.slice(0, 4).map((p) => (
                    <div key={p.label} className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
                      <p className="font-semibold text-slate-800 truncate">{p.label}</p>
                      <p className="font-mono text-[11px] text-blue-700 tabular-nums">{p.probability}%</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Real WER / CER ASR Evaluator */}
          <div className="border-t border-slate-200 pt-4 space-y-3 text-xs">
            <p className="font-bold text-slate-900">Speech-to-Text Evaluation Tool (WER / CER)</p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <input
                type="text"
                value={asrRef}
                onChange={(e) => setAsrRef(e.target.value)}
                aria-label="Reference transcript"
                placeholder="Reference transcript"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
              <input
                type="text"
                value={asrHyp}
                onChange={(e) => setAsrHyp(e.target.value)}
                aria-label="Predicted hypothesis transcript"
                placeholder="Hypothesis transcript"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
            </div>
            <p className="text-[11px] text-slate-600 tabular-nums">
              Word Error Rate (WER): <strong>{asrEval.wer}%</strong> · Character Error Rate (CER):{' '}
              <strong>{asrEval.cer}%</strong> (Full Whisper LoRA &amp; TTS training require Colab GPU packages.)
            </p>
          </div>
        </section>
      )}

      {/* ==================== VIDEO ENGINE ==================== */}
      {tab === 'video' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Video Engine — Temporal Motion Action Classifier &amp; Colab Conv3d
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Uniform frame sampling, inter-frame motion energy &amp; directional centroid velocity
                tracking, Top-1 / Top-5 / Macro-F1 evaluation.
              </p>
            </div>
            <button
              type="button"
              disabled={vidBusy}
              onClick={() => {
                setVidBusy(true);
                setVidError(null);
                window.setTimeout(() => {
                  try {
                    const ckpt = trainVideoActionClassifier(vidClips, 'Video Action v1', {
                      epochs: vidEpochs,
                      preprocess: { ...DEFAULT_VIDEO_PREPROCESS, numFrames: vidFrames },
                    });
                    setVidCkpt(ckpt);
                    onSaveArtifact?.('video', {
                      id: `mm_vid_${Date.now()}`,
                      name: ckpt.name,
                      schema: ckpt.schema,
                      summary: `${ckpt.labels.length} classes · ${ckpt.parameterCount} weights · Top-1 ${ckpt.metrics.top1Accuracy}%`,
                      createdAt: new Date().toISOString(),
                      payload: JSON.stringify(ckpt),
                    });
                    setVidPreds(predictVideoClip(ckpt, vidClips[1].frames));
                  } catch (err) {
                    setVidError(err instanceof Error ? err.message : 'Video training failed.');
                  } finally {
                    setVidBusy(false);
                  }
                }, 20);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
            >
              {vidBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Train Video Classifier
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] font-semibold text-slate-500 uppercase">Video Clips (Synthetic Motion Benchmark)</p>
              <p className="text-sm font-bold text-slate-900 mt-0.5 tabular-nums">
                {vidClips.length} clips · {vidClasses.length} actions
              </p>
              <p className="text-[11px] text-slate-500 truncate">{vidClasses.join(', ')}</p>
            </div>
            <label className="rounded-lg border border-slate-200 p-3 block">
              <span className="text-[11px] font-semibold text-slate-600">Sampled Frames ({vidFrames})</span>
              <input
                type="range"
                min={3}
                max={12}
                value={vidFrames}
                onChange={(e) => setVidFrames(Number(e.target.value))}
                className="w-full mt-2 accent-blue-600"
              />
            </label>
            <label className="rounded-lg border border-slate-200 p-3 block">
              <span className="text-[11px] font-semibold text-slate-600">Epochs ({vidEpochs})</span>
              <input
                type="range"
                min={10}
                max={80}
                value={vidEpochs}
                onChange={(e) => setVidEpochs(Number(e.target.value))}
                className="w-full mt-2 accent-blue-600"
              />
            </label>
          </div>

          {previewMotion && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-2">
              <p className="font-semibold text-slate-800 flex items-center gap-1.5">
                <Activity className="h-3.5 w-3.5 text-blue-600" />
                Inter-Frame Motion Energy (mean: {previewMotion.meanMotionEnergy}, peak frame #{previewMotion.peakMotionFrame + 1})
              </p>
              <div className="flex items-end gap-1.5 h-12">
                {previewMotion.motionEnergyPerStep.map((val, idx) => (
                  <div key={idx} className="flex-1 flex flex-col items-center gap-1">
                    <div
                      className="w-full bg-blue-600 rounded-t"
                      style={{ height: `${Math.max(8, Math.min(100, val * 450))}%` }}
                      title={`t=${idx + 1}: ${val}`}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          {vidError && <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-3">{vidError}</p>}

          {vidCkpt && (
            <div className="border-t border-slate-200 pt-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <p className="font-bold text-emerald-700 tabular-nums">
                  Trained {vidCkpt.name} · Top-1: {vidCkpt.metrics.top1Accuracy}% · Top-5: {vidCkpt.metrics.top5Accuracy}% · Macro-F1: {vidCkpt.metrics.macroF1}%
                </p>
                <button
                  type="button"
                  onClick={() => downloadTextFile(`${slugify(vidCkpt.name)}-video-ckpt.json`, JSON.stringify(vidCkpt, null, 2))}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <Download className="h-3.5 w-3.5" /> Export Checkpoint
                </button>
              </div>
              <LossChart points={vidCkpt.lossHistory} height={135} />
              {vidPreds && (
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                  {vidPreds.map((p) => (
                    <div key={p.label} className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
                      <p className="font-semibold text-slate-800 truncate">{p.label}</p>
                      <p className="font-mono text-[11px] text-blue-700 tabular-nums">{p.probability}%</p>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* ==================== MULTIMODAL FUSION ENGINE ==================== */}
      {tab === 'multimodal' && (
        <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Multimodal Engine — Tri-Modal Contrastive Alignment (Text ↔ Image ↔ Audio)
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                CLIP-style projection heads into a shared L2-normalized embedding space trained with
                symmetric InfoNCE contrastive loss and Recall@1 retrieval evaluation.
              </p>
            </div>
            <button
              type="button"
              disabled={mmBusy}
              onClick={() => {
                setMmBusy(true);
                setMmError(null);
                window.setTimeout(() => {
                  try {
                    const ckpt = trainMultimodalContrastive(mmPairs, 'TriModal CLIP-Lite v1', {
                      epochs: mmEpochs,
                      embedDim: mmEmbedDim,
                    });
                    setMmCkpt(ckpt);
                    onSaveArtifact?.('multimodal', {
                      id: `mm_tri_${Date.now()}`,
                      name: ckpt.name,
                      schema: ckpt.schema,
                      summary: `${ckpt.concepts.length} concepts · embed ${ckpt.embedDim}d · T→I R@1 ${ckpt.metrics.textToImageRecall1}%`,
                      createdAt: new Date().toISOString(),
                      payload: JSON.stringify(ckpt),
                    });
                  } catch (err) {
                    setMmError(err instanceof Error ? err.message : 'Multimodal training failed.');
                  } finally {
                    setMmBusy(false);
                  }
                }, 20);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
            >
              {mmBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Train Contrastive Alignment
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] font-semibold text-slate-500 uppercase">Aligned Tri-Modal Pairs</p>
              <p className="text-sm font-bold text-slate-900 mt-0.5 tabular-nums">{mmPairs.length} paired samples</p>
              <p className="text-[11px] text-slate-500">Text (EN + HI) · Image · Audio</p>
            </div>
            <label className="rounded-lg border border-slate-200 p-3 block">
              <span className="text-[11px] font-semibold text-slate-600">Shared Embed Dim ({mmEmbedDim})</span>
              <input
                type="range"
                min={8}
                max={32}
                step={4}
                value={mmEmbedDim}
                onChange={(e) => setMmEmbedDim(Number(e.target.value))}
                className="w-full mt-2 accent-blue-600"
              />
            </label>
            <label className="rounded-lg border border-slate-200 p-3 block">
              <span className="text-[11px] font-semibold text-slate-600">Epochs ({mmEpochs})</span>
              <input
                type="range"
                min={20}
                max={100}
                step={10}
                value={mmEpochs}
                onChange={(e) => setMmEpochs(Number(e.target.value))}
                className="w-full mt-2 accent-blue-600"
              />
            </label>
          </div>

          {mmError && <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-3">{mmError}</p>}

          {mmCkpt && (
            <div className="border-t border-slate-200 pt-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <p className="font-bold text-emerald-700 tabular-nums">
                  Trained {mmCkpt.name} · Val T→I R@1: {mmCkpt.metrics.textToImageRecall1}% · I→T R@1:{' '}
                  {mmCkpt.metrics.imageToTextRecall1}% · T→A R@1: {mmCkpt.metrics.textToAudioRecall1}%
                </p>
                <button
                  type="button"
                  onClick={() => downloadTextFile(`${slugify(mmCkpt.name)}-multimodal-ckpt.json`, JSON.stringify(mmCkpt, null, 2))}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                >
                  <Download className="h-3.5 w-3.5" /> Export Checkpoint
                </button>
              </div>
              <LossChart points={mmCkpt.lossHistory} height={135} />

              <div className="space-y-2 text-xs">
                <label htmlFor="mm-query" className="font-semibold text-slate-800 block">
                  Cross-Modal Retrieval Test (English or Hindi text → matching Image &amp; Audio)
                </label>
                <input
                  id="mm-query"
                  type="text"
                  value={mmQuery}
                  onChange={(e) => setMmQuery(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
                />
                {mmRetrieval && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                    {mmRetrieval.map((r) => (
                      <div key={r.concept} className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 flex items-center justify-between">
                        <span className="font-semibold text-slate-800 truncate">{r.concept}</span>
                        <span className="font-mono text-[11px] tabular-nums text-blue-700">
                          T↔I {r.textImageCosine} · T↔A {r.textAudioCosine ?? '—'}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}

      {/* ==================== HF HUB, REGISTRY & COLAB GPU v4 ==================== */}
      {tab === 'hub' && (
        <div className="space-y-6">
          {/* Honest Modality Engine Registry */}
          <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-3">
            <h3 className="text-base font-bold text-slate-900">Honest Engine Capability Registry</h3>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {TRAINING_ENGINE_REGISTRY.map((eng) => (
                <article key={eng.id} className="rounded-lg border border-slate-200 p-3.5 space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-xs font-bold text-slate-900">{eng.name}</p>
                    {statusBadge(eng)}
                  </div>
                  <p className="text-[11px] text-slate-600 leading-relaxed">{eng.summary}</p>
                  <p className="text-[10px] font-mono text-slate-500">
                    Modality: {eng.modality} · Backends: {eng.supportedBackends.join(', ')}
                  </p>
                </article>
              ))}
            </div>
          </section>

          {/* Colab GPU Worker v4 Capabilities & Multimodal Launch */}
          <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-blue-600" />
              <h3 className="text-base font-bold text-slate-900">Colab GPU Worker v4 — PyTorch Multimodal Launcher</h3>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              <input
                type="url"
                value={workerUrl}
                onChange={(e) => setWorkerUrl(e.target.value)}
                placeholder="https://...trycloudflare.com"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
              <input
                type="password"
                value={workerToken}
                onChange={(e) => setWorkerToken(e.target.value)}
                placeholder="Bearer token (mf_... RAM only)"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
              <button
                type="button"
                disabled={gpuBusy}
                onClick={handleCheckWorkerCaps}
                className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
              >
                Inspect Capabilities
              </button>
            </div>
            <div className="flex flex-wrap gap-2">
              {(['image', 'audio', 'video', 'multimodal'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  disabled={gpuBusy}
                  onClick={() => handleLaunchGpuModality(m)}
                  className="rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-100 disabled:opacity-50"
                >
                  Run PyTorch {m} on GPU
                </button>
              ))}
            </div>
            {collectedMediaPack && collectedMediaPack.images.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-blue-200 bg-blue-50/50 px-3.5 py-2.5 text-xs">
                <span className="text-slate-800">
                  Parallel agent collected <strong>{collectedMediaPack.images.length}</strong> open images for{' '}
                  <strong>{collectedMediaPack.topic}</strong>
                </span>
                <button
                  type="button"
                  disabled={importingWebMedia}
                  onClick={handleImportCollectedImages}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap"
                >
                  {importingWebMedia ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Download className="h-3.5 w-3.5" />}
                  Import Into Image Trainer
                </button>
              </div>
            )}
            {webImportNote && (
              <p className="text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded-lg p-2.5">
                {webImportNote}
              </p>
            )}
            {gpuMsg && <p className="text-xs text-slate-700 bg-slate-50 border border-slate-200 rounded-lg p-3">{gpuMsg}</p>}
            {gpuJobId && gpuJobStatus && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-mono font-semibold text-slate-900">
                    Job {gpuJobId} · {gpuJobStatus.status.toUpperCase()} ({gpuJobStatus.progress}%)
                  </span>
                  <div className="flex items-center gap-2">
                    {gpuJobStatus.status === 'running' && (
                      <button
                        type="button"
                        onClick={() => void controlGpuJob(workerUrl, gpuJobId, 'cancel', workerToken)}
                        className="rounded-lg border border-red-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-red-700 hover:bg-red-50"
                      >
                        Cancel
                      </button>
                    )}
                    {gpuJobStatus.status === 'completed' && (
                      <a
                        href={`${workerUrl.replace(/\/+$/, '')}/jobs/${encodeURIComponent(gpuJobId)}/download`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                      >
                        <Download className="h-3 w-3" />
                        Download .pt
                      </a>
                    )}
                  </div>
                </div>
                <div className="h-2 w-full rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className="h-full bg-blue-600 transition-all"
                    style={{ width: `${Math.max(2, gpuJobStatus.progress)}%` }}
                  />
                </div>
                {gpuJobStatus.lossHistory.length > 0 && (
                  <LossChart points={gpuJobStatus.lossHistory} height={120} />
                )}
              </div>
            )}
            {workerCaps && (
              <p className="text-[11px] font-mono text-emerald-700">
                Installed on worker: {Object.entries(workerCaps.packages).filter(([, ok]) => ok).map(([k]) => k).join(', ') || 'none reported'}
              </p>
            )}
          </section>

          {/* Hugging Face Hub Live Search */}
          <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
            <h3 className="text-base font-bold text-slate-900">Hugging Face Hub Integration (Models &amp; Datasets)</h3>
            <form onSubmit={handleSearchHf} className="grid grid-cols-1 sm:grid-cols-4 gap-2">
              <select
                value={hfKind}
                onChange={(e) => setHfKind(e.target.value as 'models' | 'datasets')}
                aria-label="Hugging Face resource type"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs bg-white"
              >
                <option value="models">Models</option>
                <option value="datasets">Datasets</option>
              </select>
              <select
                value={hfTask}
                disabled={hfKind === 'datasets'}
                onChange={(e) => setHfTask(e.target.value)}
                aria-label="Hugging Face task filter"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs bg-white disabled:opacity-50"
              >
                <option value="text-generation">text-generation</option>
                <option value="image-classification">image-classification</option>
                <option value="object-detection">object-detection</option>
                <option value="image-segmentation">image-segmentation</option>
                <option value="text-to-image">text-to-image</option>
                <option value="audio-classification">audio-classification</option>
                <option value="automatic-speech-recognition">automatic-speech-recognition</option>
                <option value="text-to-speech">text-to-speech</option>
                <option value="video-classification">video-classification</option>
                <option value="zero-shot-image-classification">zero-shot-image-classification</option>
              </select>
              <input
                type="text"
                value={hfQuery}
                onChange={(e) => setHfQuery(e.target.value)}
                placeholder="Search query (e.g. resnet, whisper, hindi)"
                className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
              <button
                type="submit"
                disabled={hfBusy}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                {hfBusy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
                Search Hub
              </button>
            </form>
            {hfError && <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg p-3">{hfError}</p>}
            {hfItems.length > 0 && (
              <div className="divide-y divide-slate-100 border border-slate-200 rounded-lg">
                {hfItems.map((it) => {
                  const detail = hfDetailsMap[it.id];
                  const isOpen = hfOpenDetailId === it.id;
                  const licLabel =
                    hfKind === 'datasets'
                      ? it.license ?? (it.licenseStatus === 'unknown' ? 'License unknown' : 'License missing')
                      : null;
                  return (
                    <div key={it.id} className="px-3.5 py-2.5 space-y-2 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="min-w-0">
                          <a
                            href={it.sourceUrl || `https://huggingface.co/${hfKind === 'datasets' ? 'datasets/' : ''}${it.id}`}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="font-semibold text-blue-700 hover:underline inline-flex items-center gap-1 break-all"
                          >
                            {it.id}
                            <ExternalLink className="h-3 w-3 shrink-0" />
                          </a>
                          <p className="text-[11px] text-slate-500">
                            {hfKind === 'datasets'
                              ? [
                                  licLabel,
                                  it.languages?.length ? `Lang: ${it.languages.slice(0, 3).join(', ')}` : null,
                                  it.modalities?.length ? it.modalities.slice(0, 2).join(', ') : null,
                                  it.taskCategories?.length ? it.taskCategories.slice(0, 2).join(', ') : null,
                                  it.gated ? 'Gated' : null,
                                ]
                                  .filter(Boolean)
                                  .join(' · ')
                              : `${it.pipelineTag || it.libraryName || hfKind}${it.gated ? ' · Gated' : ''}`}
                          </p>
                        </div>
                        <div className="flex items-center gap-2 shrink-0">
                          <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                            {it.downloads.toLocaleString()} dl · {it.likes} ♥
                          </span>
                          {hfKind === 'datasets' && (
                            <button
                              type="button"
                              disabled={hfDetailLoadingId === it.id}
                              onClick={() => void handleInspectHfDataset(it.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
                            >
                              {hfDetailLoadingId === it.id && <Loader2 className="h-3 w-3 animate-spin" />}
                              {isOpen && detail ? 'Hide Metadata' : 'Inspect Metadata'}
                            </button>
                          )}
                        </div>
                      </div>
                      {hfKind === 'datasets' && isOpen && detail && (
                        <HfDatasetInspector
                          detail={detail}
                          onClose={() => setHfOpenDetailId(null)}
                        />
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
