import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
  ShieldAlert,
  Sparkles,
  Type,
} from 'lucide-react';
import type { VerifiedFact } from '../types';
import {
  ARCHITECTURE_PRESETS,
  computeModernTransformerParams,
  estimateTrainingFeasibility,
  GPU_HARDWARE_PROFILES,
  type ModelArchitectureConfig,
  type PrecisionMode,
} from '../lib/modelScaling';
import { BpeTokenizer, trainBpeTokenizer, trainMultilingualByteBpe } from '../lib/bpeTokenizer';
import { formatParamCount } from '../lib/gpuWorkerBridge';

interface ModelStudioViewProps {
  facts: VerifiedFact[];
  archConfig: ModelArchitectureConfig;
  selectedGpuId: string;
  savedBpeTokenizerJson?: string | null;
  onSaveBpeTokenizer?: (artifactJson: string | null) => void;
  onChangeArchConfig: (cfg: ModelArchitectureConfig) => void;
  onChangeGpuId: (gpuId: string) => void;
  onOpenTrainer: () => void;
}

export function ModelStudioView({
  facts,
  archConfig,
  selectedGpuId,
  savedBpeTokenizerJson = null,
  onSaveBpeTokenizer,
  onChangeArchConfig,
  onChangeGpuId,
  onOpenTrainer,
}: ModelStudioViewProps) {
  const [tokTargetVocab, setTokTargetVocab] = useState(1024);
  const [tokByteFallback, setTokByteFallback] = useState(true);
  const [tokTestText, setTokTestText] = useState('सौर ऊर्जा (Solar energy) produces clean electricity in 2026!');
  const [trainedTokJson, setTrainedTokJson] = useState<string | null>(savedBpeTokenizerJson);
  const [bpeTokenizer, setBpeTokenizer] = useState<BpeTokenizer | null>(() => {
    if (!savedBpeTokenizerJson) return null;
    try {
      return new BpeTokenizer(JSON.parse(savedBpeTokenizerJson));
    } catch {
      return null;
    }
  });
  const [tokTrainMs, setTokTrainMs] = useState<number | null>(null);

  const selectedGpu =
    GPU_HARDWARE_PROFILES.find((g) => g.id === selectedGpuId) || GPU_HARDWARE_PROFILES[1];

  const approvedTexts = useMemo(
    () => facts.filter((f) => f.approved && f.status !== 'conflict').map((f) => f.statement),
    [facts]
  );

  const approxCorpusTokens = useMemo(() => {
    const words = approvedTexts.reduce(
      (sum, t) => sum + t.split(/\s+/).filter(Boolean).length,
      0
    );
    return bpeTokenizer
      ? approvedTexts.reduce((sum, t) => sum + bpeTokenizer.encode(t, { addBos: true, addEos: true }).length, 0)
      : Math.round(words * 1.35);
  }, [approvedTexts, bpeTokenizer]);

  const estimate = useMemo(
    () => estimateTrainingFeasibility(archConfig, selectedGpu, approxCorpusTokens),
    [archConfig, selectedGpu, approxCorpusTokens]
  );

  const exactParams = useMemo(() => computeModernTransformerParams(archConfig), [archConfig]);

  const vramBarPct =
    selectedGpu.vramGb > 0
      ? Math.min(100, (estimate.totalVramGb / selectedGpu.vramGb) * 100)
      : 100;

  const updateField = <K extends keyof ModelArchitectureConfig>(
    key: K,
    val: ModelArchitectureConfig[K]
  ) => {
    onChangeArchConfig({ ...archConfig, [key]: val });
  };

  const handleApplyPreset = (presetId: string) => {
    const found = ARCHITECTURE_PRESETS.find((p) => p.id === presetId);
    if (!found) return;
    onChangeArchConfig({
      ...archConfig,
      ...found.config,
      name: found.label,
    });
  };

  const handleTrainTokenizer = () => {
    const texts = approvedTexts.length > 0 ? approvedTexts : [tokTestText];
    const t0 = performance.now();
    const artifact = tokByteFallback
      ? trainMultilingualByteBpe(texts, tokTargetVocab)
      : trainBpeTokenizer(texts, tokTargetVocab);
    const dt = performance.now() - t0;
    const tok = new BpeTokenizer(artifact);
    const serialized = JSON.stringify(artifact);
    setBpeTokenizer(tok);
    setTrainedTokJson(serialized);
    onSaveBpeTokenizer?.(serialized);
    setTokTrainMs(Number(dt.toFixed(1)));
  };

  const encodedTest = useMemo(() => {
    if (!bpeTokenizer) return null;
    const ids = bpeTokenizer.encode(tokTestText, { addBos: true, addEos: true });
    const unkCount = ids.filter((id) => id === 1).length;
    const decoded = bpeTokenizer.decode(ids, true);
    return { ids, unkCount, decoded };
  }, [bpeTokenizer, tokTestText]);

  return (
    <div className="space-y-6">
      {/* Header & Stage 1-4 Preset Selector */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <Layers className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xl font-bold text-slate-900">
                Model Architecture Studio &amp; Scaling Calculator
              </h2>
              <p className="text-xs text-slate-600 mt-0.5 max-w-2xl">
                Design ModernGPT decoders (RMSNorm, RoPE, GQA, SwiGLU, Flash/SDPA) and inspect
                honest GPU VRAM, optimizer, checkpoint, and Chinchilla token requirements before
                launching a Colab run.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onOpenTrainer}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap shrink-0"
          >
            <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            Open GPU Runner
          </button>
        </div>

        {/* Stage 1-4 Blueprint Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
          {ARCHITECTURE_PRESETS.map((preset) => {
            const isSelected = archConfig.name === preset.label;
            return (
              <button
                key={preset.id}
                type="button"
                onClick={() => handleApplyPreset(preset.id)}
                className={`text-left rounded-lg border p-3 transition-colors ${
                  isSelected
                    ? 'border-blue-600 bg-blue-50/60 ring-1 ring-blue-600'
                    : 'border-slate-200 bg-slate-50/50 hover:border-slate-300'
                }`}
              >
                <p className="text-[10px] font-semibold text-slate-500 uppercase tracking-wide truncate">
                  {preset.stage.split(':')[0]}
                </p>
                <p className="text-xs font-bold text-slate-900 mt-0.5 truncate">{preset.label}</p>
                <p className="text-[11px] text-slate-600 mt-1 leading-snug line-clamp-2">
                  {preset.summary}
                </p>
              </button>
            );
          })}
        </div>
      </section>

      {/* Builder + Live Feasibility Side-by-Side */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Architecture Controls */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <h3 className="text-sm font-bold text-slate-900">Architecture Parameters</h3>
            <span className="text-xs font-mono font-semibold text-blue-700 tabular-nums">
              {formatParamCount(exactParams)} exact params
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div>
              <label htmlFor="ms-family" className="block font-semibold text-slate-700 mb-1">
                Decoder family
              </label>
              <select
                id="ms-family"
                value={archConfig.family}
                onChange={(e) =>
                  updateField('family', e.target.value as ModelArchitectureConfig['family'])
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
              >
                <option value="modern-decoder">ModernGPT (RoPE/RMSNorm/GQA/SwiGLU)</option>
                <option value="gpt-classic">Classic GPT (LayerNorm + Bias + GELU)</option>
              </select>
            </div>
            <div>
              <label htmlFor="ms-method" className="block font-semibold text-slate-700 mb-1">
                Training method
              </label>
              <select
                id="ms-method"
                value={archConfig.trainingMethod}
                onChange={(e) =>
                  updateField(
                    'trainingMethod',
                    e.target.value as ModelArchitectureConfig['trainingMethod']
                  )
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
              >
                <option value="scratch">Scratch Pretraining (Random Init)</option>
                <option value="continued-pretrain">Continued Pretraining</option>
                <option value="sft">Supervised Fine-Tuning (SFT)</option>
                <option value="lora">LoRA Adapter Fine-Tune</option>
                <option value="qlora">4-bit QLoRA Fine-Tune</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <div>
              <label htmlFor="ms-layers" className="block font-semibold text-slate-700 mb-1">
                Layers (L)
              </label>
              <input
                id="ms-layers"
                type="number"
                min={1}
                max={80}
                value={archConfig.nLayers}
                onChange={(e) => updateField('nLayers', Math.max(1, Number(e.target.value) || 1))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-heads" className="block font-semibold text-slate-700 mb-1">
                Attn Heads (H)
              </label>
              <input
                id="ms-heads"
                type="number"
                min={1}
                max={64}
                value={archConfig.nHeads}
                onChange={(e) => updateField('nHeads', Math.max(1, Number(e.target.value) || 1))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-kv" className="block font-semibold text-slate-700 mb-1">
                GQA KV Heads
              </label>
              <input
                id="ms-kv"
                type="number"
                min={1}
                max={archConfig.nHeads}
                value={archConfig.nKvHeads}
                onChange={(e) => updateField('nKvHeads', Math.max(1, Number(e.target.value) || 1))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-ctx" className="block font-semibold text-slate-700 mb-1">
                Context Len
              </label>
              <input
                id="ms-ctx"
                type="number"
                min={64}
                max={16384}
                step={64}
                value={archConfig.contextLen}
                onChange={(e) =>
                  updateField('contextLen', Math.max(64, Number(e.target.value) || 64))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-embed" className="block font-semibold text-slate-700 mb-1">
                Embed Dim (D)
              </label>
              <input
                id="ms-embed"
                type="number"
                min={64}
                max={8192}
                step={64}
                value={archConfig.embedDim}
                onChange={(e) =>
                  updateField('embedDim', Math.max(64, Number(e.target.value) || 64))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-ffn" className="block font-semibold text-slate-700 mb-1">
                FFN Hidden (H)
              </label>
              <input
                id="ms-ffn"
                type="number"
                min={128}
                max={32768}
                step={128}
                value={archConfig.hiddenDim}
                onChange={(e) =>
                  updateField('hiddenDim', Math.max(128, Number(e.target.value) || 128))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-vocab" className="block font-semibold text-slate-700 mb-1">
                Vocab Size (V)
              </label>
              <input
                id="ms-vocab"
                type="number"
                min={128}
                max={128000}
                step={256}
                value={archConfig.vocabSize}
                onChange={(e) =>
                  updateField('vocabSize', Math.max(128, Number(e.target.value) || 128))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-prec" className="block font-semibold text-slate-700 mb-1">
                Precision
              </label>
              <select
                id="ms-prec"
                value={archConfig.precision}
                onChange={(e) => updateField('precision', e.target.value as PrecisionMode)}
                className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
              >
                <option value="fp16">FP16 + GradScaler</option>
                <option value="bf16">BF16 (L4/A100)</option>
                <option value="fp32">FP32</option>
                <option value="qlora-4bit">4-bit QLoRA</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 text-xs">
            <div>
              <label htmlFor="ms-batch" className="block font-semibold text-slate-700 mb-1">
                Micro-batch
              </label>
              <input
                id="ms-batch"
                type="number"
                min={1}
                max={64}
                value={archConfig.microBatchSize}
                onChange={(e) =>
                  updateField('microBatchSize', Math.max(1, Number(e.target.value) || 1))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-accum" className="block font-semibold text-slate-700 mb-1">
                Grad Accum
              </label>
              <input
                id="ms-accum"
                type="number"
                min={1}
                max={128}
                value={archConfig.gradAccumSteps}
                onChange={(e) =>
                  updateField('gradAccumSteps', Math.max(1, Number(e.target.value) || 1))
                }
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="ms-steps" className="block font-semibold text-slate-700 mb-1">
                Max Steps
              </label>
              <input
                id="ms-steps"
                type="number"
                min={50}
                max={200000}
                step={100}
                value={archConfig.maxSteps}
                onChange={(e) => updateField('maxSteps', Math.max(50, Number(e.target.value) || 50))}
                className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-x-4 gap-y-2 pt-2 border-t border-slate-100 text-xs">
            {(
              [
                ['useRope', 'RoPE Positional'],
                ['useRmsNorm', 'RMSNorm'],
                ['useSwiGlu', 'SwiGLU FFN'],
                ['tieEmbeddings', 'Tie Embeddings'],
                ['gradientCheckpointing', 'Grad Checkpointing'],
              ] as const
            ).map(([field, label]) => (
              <label key={field} className="inline-flex items-center gap-1.5 cursor-pointer text-slate-700">
                <input
                  type="checkbox"
                  checked={archConfig[field]}
                  onChange={(e) => updateField(field, e.target.checked)}
                  className="accent-blue-600"
                />
                {label}
              </label>
            ))}
          </div>
        </section>

        {/* Right: Real Hardware Feasibility Check */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
          <div className="space-y-2">
            <label htmlFor="ms-gpu" className="block text-xs font-bold text-slate-900">
              Target Training Hardware
            </label>
            <select
              id="ms-gpu"
              value={selectedGpuId}
              onChange={(e) => onChangeGpuId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900"
            >
              {GPU_HARDWARE_PROFILES.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.label} — {g.colabTier}
                </option>
              ))}
            </select>
          </div>

          <div
            className={`rounded-lg border p-3.5 text-xs flex items-start gap-2.5 ${
              estimate.compatible
                ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                : 'bg-red-50 border-red-200 text-red-900'
            }`}
          >
            {estimate.compatible ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-600 mt-0.5 shrink-0" />
            ) : (
              <ShieldAlert className="h-4 w-4 text-red-600 mt-0.5 shrink-0" />
            )}
            <div className="space-y-1 min-w-0">
              <p className="font-bold">
                {estimate.compatible
                  ? `Fits ${selectedGpu.label}`
                  : `Blocked — Exceeds ${selectedGpu.label}`}
              </p>
              <p className="text-[11px]">{estimate.stage}</p>
            </div>
          </div>

          {/* VRAM Bar */}
          <div className="space-y-1.5 text-xs">
            <div className="flex items-center justify-between tabular-nums">
              <span className="font-semibold text-slate-700">Estimated VRAM</span>
              <span className="font-mono font-bold text-slate-900">
                {estimate.totalVramGb.toFixed(2)} GB / {selectedGpu.vramGb} GB
              </span>
            </div>
            <div className="h-2.5 rounded-full bg-slate-100 overflow-hidden">
              <div
                className={`h-full rounded-full transition-all ${
                  !estimate.compatible
                    ? 'bg-red-600'
                    : vramBarPct > 85
                      ? 'bg-amber-500'
                      : 'bg-blue-600'
                }`}
                style={{ width: `${Math.max(2, vramBarPct)}%` }}
              />
            </div>
            <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] text-slate-600 tabular-nums pt-1">
              <span>Weights: <strong>{estimate.weightMemoryGb} GB</strong></span>
              <span>Gradients: <strong>{estimate.gradientMemoryGb} GB</strong></span>
              <span>Optimizer: <strong>{estimate.optimizerMemoryGb} GB</strong></span>
              <span>Activations: <strong>{estimate.activationMemoryGb} GB</strong></span>
              <span>Checkpoint: <strong>{estimate.checkpointSizeGb} GB</strong></span>
              <span>Est. Time: <strong>{estimate.estimatedHours} hrs</strong></span>
            </div>
          </div>

          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 text-[11px] text-slate-700 space-y-1 tabular-nums">
            <p>
              <strong>Corpus readiness:</strong> {approxCorpusTokens.toLocaleString()} tokens in
              workspace
            </p>
            <p>
              <strong>Chinchilla target (scratch):</strong>{' '}
              {(estimate.datasetTokensTarget / 1e6).toFixed(1)}M tokens
            </p>
            <p>
              <strong>Planned tokens/run:</strong>{' '}
              {(estimate.plannedTokensPerRun / 1e6).toFixed(2)}M tokens
            </p>
          </div>

          {estimate.blockers.length > 0 && (
            <div className="space-y-1.5 text-xs text-red-800">
              {estimate.blockers.map((b, idx) => (
                <p key={idx} className="flex items-start gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                  <span>{b}</span>
                </p>
              ))}
            </div>
          )}

          {estimate.warnings.length > 0 && (
            <div className="space-y-1.5 text-[11px] text-amber-800">
              {estimate.warnings.map((w, idx) => (
                <p key={idx} className="flex items-start gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 mt-0.5 shrink-0 text-amber-600" />
                  <span>{w}</span>
                </p>
              ))}
            </div>
          )}

          {estimate.alternatives.length > 0 && (
            <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-3 text-[11px] text-blue-900 space-y-1">
              <p className="font-bold flex items-center gap-1">
                <Sparkles className="h-3 w-3" /> Recommended Alternatives
              </p>
              <ul className="list-disc pl-4 space-y-0.5">
                {estimate.alternatives.map((alt, idx) => (
                  <li key={idx}>{alt}</li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      {/* BPE Tokenizer Lab */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-9 w-9 rounded-lg bg-blue-50 text-blue-700 flex items-center justify-center shrink-0">
              <Type className="h-4 w-4" aria-hidden="true" />
            </span>
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Multilingual BPE Tokenizer Lab (Hindi / English / Mixed)
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Trains a reproducible subword vocabulary with explicit{' '}
                <code>&lt;PAD&gt;=0, &lt;UNK&gt;=1, &lt;BOS&gt;=2, &lt;EOS&gt;=3</code> and
                fingerprint hash for checkpoint compatibility.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <label className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-700 cursor-pointer mr-1">
              <input
                type="checkbox"
                checked={tokByteFallback}
                onChange={(e) => setTokByteFallback(e.target.checked)}
                className="accent-blue-600"
              />
              UTF-8 byte fallback (0 &lt;UNK&gt;)
            </label>
            <input
              type="number"
              min={128}
              max={4096}
              step={128}
              aria-label="Target BPE vocabulary size"
              value={tokTargetVocab}
              onChange={(e) => setTokTargetVocab(Math.max(128, Math.min(4096, Number(e.target.value) || 1024)))}
              className="w-24 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-mono tabular-nums"
            />
            <button
              type="button"
              onClick={handleTrainTokenizer}
              className="rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
            >
              Train BPE Tokenizer
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
          <div className="space-y-2">
            <label htmlFor="bpe-test-input" className="block font-semibold text-slate-700">
              Test text (English, Hindi, Hinglish, numbers, punctuation)
            </label>
            <textarea
              id="bpe-test-input"
              rows={2}
              value={tokTestText}
              onChange={(e) => setTokTestText(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            />
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-1.5">
            {!bpeTokenizer ? (
              <p className="text-slate-500">
                Click <strong>Train BPE Tokenizer</strong> to build a real subword vocabulary from
                your approved corpus ({approvedTexts.length} docs).
              </p>
            ) : (
              <>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold text-slate-900">
                    Vocab: {bpeTokenizer.vocabSize} · Merges: {bpeTokenizer.artifact.merges.length}
                  </span>
                  <span className="font-mono text-[11px] text-blue-700">
                    {bpeTokenizer.fingerprint}
                  </span>
                </div>
                {tokTrainMs !== null && (
                  <p className="text-[11px] text-emerald-700">
                    Trained in {tokTrainMs} ms (JSON artifact {trainedTokJson ? `${(trainedTokJson.length / 1024).toFixed(1)} KB` : '—'})
                  </p>
                )}
                {encodedTest && (
                  <div className="space-y-1 pt-1 border-t border-slate-200">
                    <p className="text-[11px] text-slate-600 font-mono break-all">
                      IDs ({encodedTest.ids.length}): [{encodedTest.ids.slice(0, 32).join(', ')}
                      {encodedTest.ids.length > 32 ? ', ...' : ''}]
                    </p>
                    <p className="text-[11px] text-slate-900">
                      <strong>Decoded:</strong> {encodedTest.decoded}
                    </p>
                    {encodedTest.unkCount > 0 && (
                      <p className="text-[11px] text-amber-800">
                        {encodedTest.unkCount} unseen token(s) mapped to <code>&lt;UNK&gt;</code>{' '}
                        (id 1) because those characters are absent from your {approvedTexts.length}{' '}
                        approved corpus doc(s). Add Hindi/mixed data in Data to include them.
                      </p>
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
