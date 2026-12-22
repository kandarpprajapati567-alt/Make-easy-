import { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Pause,
  Play,
  RotateCcw,
  Save,
  Square,
} from 'lucide-react';
import type {
  ArchitectureType,
  LossPoint,
  SavedModel,
  StorageAccount,
  TrainingConfig,
  VerifiedFact,
} from '../types';
import {
  buildTrainingSamples,
  estimateModelParams,
  NeuralLanguageModel,
  splitTrainValSamples,
  WordTokenizer,
} from '../lib/neuralEngine';
import type { EvalMetrics } from '../types';
import { buildTrainingCorpus, estimateBytes } from '../lib/verifier';
import { LossChart } from './LossChart';

const ARCH_OPTIONS: Array<{
  id: ArchitectureType;
  label: string;
  desc: string;
}> = [
  {
    id: 'mlp',
    label: 'Fast Neural MLP',
    desc: 'Best for quick training on focused facts and low memory.',
  },
  {
    id: 'transformer',
    label: 'Causal Transformer',
    desc: 'Mini GPT-style self-attention architecture built from zero.',
  },
  {
    id: 'gru',
    label: 'Gated GRU',
    desc: 'Recurrent sequence memory network trained with BPTT.',
  },
];

interface TrainViewProps {
  facts: VerifiedFact[];
  accounts: StorageAccount[];
  onSaveModel: (model: SavedModel) => void;
  onGoToCollect: () => void;
}

export function TrainView({
  facts,
  accounts,
  onSaveModel,
  onGoToCollect,
}: TrainViewProps) {
  const [config, setConfig] = useState<TrainingConfig>({
    modelName: 'Custom Verified Mini AI',
    topic: facts[0]?.topic || 'General Knowledge',
    architecture: 'transformer',
    contextLen: 4,
    embedDim: 20,
    hiddenDim: 36,
    learningRate: 0.03,
    epochs: 12,
    batchSize: 16,
    minConfidence: 60,
    assignedAccountId: accounts[0]?.id || '',
  });
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [status, setStatus] = useState<'idle' | 'running' | 'paused' | 'done'>('idle');
  const [lossHistory, setLossHistory] = useState<LossPoint[]>([]);
  const [currentEpoch, setCurrentEpoch] = useState(0);
  const [currentStep, setCurrentStep] = useState(0);
  const [totalSteps, setTotalSteps] = useState(0);
  const [liveSamples, setLiveSamples] = useState<string[]>([]);
  const [valMetrics, setValMetrics] = useState<EvalMetrics | null>(null);
  const [savedNotice, setSavedNotice] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);

  const engineRef = useRef<NeuralLanguageModel | null>(null);
  const timerRef = useRef<number | null>(null);
  const pausedRef = useRef(false);
  const stoppedRef = useRef(false);

  const corpus = buildTrainingCorpus(facts, config.minConfidence, true);
  const previewTokenizer = WordTokenizer.fit(
    corpus.text || 'solar panels convert sunlight into electricity',
    4096
  );
  const estimatedParams = estimateModelParams(previewTokenizer.vocab.length, config);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
      stoppedRef.current = true;
    };
  }, []);

  const stopTraining = () => {
    stoppedRef.current = true;
    pausedRef.current = false;
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setStatus(lossHistory.length > 0 ? 'done' : 'idle');
  };

  const resetRun = () => {
    stopTraining();
    engineRef.current = null;
    setLossHistory([]);
    setCurrentEpoch(0);
    setCurrentStep(0);
    setTotalSteps(0);
    setLiveSamples([]);
    setSavedNotice(false);
    setTrainError(null);
    setStatus('idle');
  };

  const togglePause = () => {
    if (status === 'running') {
      pausedRef.current = true;
      setStatus('paused');
    } else if (status === 'paused') {
      pausedRef.current = false;
      setStatus('running');
    }
  };

  const startTraining = () => {
    setTrainError(null);
    setSavedNotice(false);

    if (corpus.factCount === 0 || corpus.wordCount < 10) {
      setTrainError(
        'Need at least 10 approved words in your verified corpus. Lower the minimum confidence or collect data first.'
      );
      return;
    }

    const tok = WordTokenizer.fit(corpus.text, 4096);
    const allSamples = buildTrainingSamples(corpus.text, tok, config.contextLen);
    if (allSamples.length === 0) {
      setTrainError('Dataset is too short to form training windows.');
      return;
    }
    const { train: samples, val: valSamples } = splitTrainValSamples(allSamples, 0.2, 42);

    const model = new NeuralLanguageModel(
      tok,
      {
        architecture: config.architecture,
        contextLen: config.contextLen,
        embedDim: config.embedDim,
        hiddenDim: config.hiddenDim,
      },
      Date.now() & 0xffff
    );
    engineRef.current = model;

    const batchSize = Math.max(4, Math.min(samples.length, config.batchSize));
    const stepsPerEpoch = Math.max(1, Math.ceil(samples.length / batchSize));
    const plannedTotal = stepsPerEpoch * config.epochs;

    setLossHistory([]);
    setValMetrics(null);
    setCurrentEpoch(0);
    setCurrentStep(0);
    setTotalSteps(plannedTotal);
    setLiveSamples([]);
    stoppedRef.current = false;
    pausedRef.current = false;
    setStatus('running');

    const promptSeed = tok.vocab.find((w) => w.length >= 4 && !w.startsWith('<')) || '';
    let stepIdx = 0;

    const tick = () => {
      if (stoppedRef.current) return;
      if (pausedRef.current) {
        timerRef.current = window.setTimeout(tick, 120);
        return;
      }

      // Run 1–2 small batches per frame tick so UI stays responsive at 60fps
      const batchStart = (stepIdx * batchSize) % samples.length;
      const batch = samples.slice(batchStart, batchStart + batchSize);
      const effectiveBatch = batch.length > 0 ? batch : samples.slice(0, batchSize);
      const loss = model.trainBatch(effectiveBatch, config.learningRate);

      stepIdx += 1;
      const epoch = Math.min(config.epochs, Math.ceil(stepIdx / stepsPerEpoch));
      const perp = Math.exp(Math.min(10, loss));

      const shouldEval =
        stepIdx === 1 || stepIdx % Math.max(4, Math.floor(plannedTotal / 6)) === 0 || stepIdx >= plannedTotal;
      const evalRes = shouldEval ? model.evaluate(valSamples, samples.length) : null;
      if (evalRes) setValMetrics(evalRes);

      setCurrentStep(stepIdx);
      setCurrentEpoch(epoch);
      setLossHistory((prev) => [
        ...prev.slice(-149),
        {
          step: stepIdx,
          epoch,
          loss: Number(loss.toFixed(4)),
          perplexity: Number(perp.toFixed(2)),
          ...(evalRes ? { valLoss: evalRes.valLoss, valPerplexity: evalRes.valPerplexity } : {}),
        },
      ]);

      if (shouldEval) {
        const s1 = model.generateText(promptSeed, 18, 0.45);
        const s2 = model.generateText('', 16, 0.65);
        setLiveSamples([s1, s2].filter(Boolean));
      }

      if (stepIdx >= plannedTotal) {
        setStatus('done');
        timerRef.current = null;
        return;
      }

      timerRef.current = window.setTimeout(tick, 24);
    };

    timerRef.current = window.setTimeout(tick, 20);
  };

  const handleSave = () => {
    const engine = engineRef.current;
    if (!engine || lossHistory.length === 0) return;

    const finalPoint = lossHistory[lossHistory.length - 1];
    const weights = engine.serializeWeights(4);
    const tokenizerJson = engine.tokenizer.toJSON();
    const sizeBytes = estimateBytes(weights) + estimateBytes(tokenizerJson);

    const saved: SavedModel = {
      id: `model_${Date.now()}`,
      name: config.modelName.trim() || 'Untitled Custom AI',
      topic: corpus.factCount > 0 ? facts.find((f) => f.approved)?.topic || config.topic : config.topic,
      architecture: engine.architecture,
      parameterCount: engine.getParameterCount(),
      vocabSize: engine.vocabSize,
      contextLen: engine.contextLen,
      embedDim: engine.embedDim,
      hiddenDim: engine.hiddenDim,
      finalLoss: finalPoint.loss,
      finalPerplexity: finalPoint.perplexity,
      trainingSteps: currentStep,
      epochsCompleted: currentEpoch,
      datasetFactCount: corpus.factCount,
      datasetWordCount: corpus.wordCount,
      sizeBytes,
      assignedAccountId: config.assignedAccountId || accounts[0]?.id || '',
      createdAt: new Date().toISOString(),
      lossHistory,
      sampleOutputs: liveSamples,
      tokenizer: tokenizerJson,
      weights,
      citations: corpus.citations,
      version: 1,
      valLoss: valMetrics?.valLoss,
      valPerplexity: valMetrics?.valPerplexity,
      top1Accuracy: valMetrics?.top1Accuracy,
      top5Accuracy: valMetrics?.top5Accuracy,
      trainSampleCount: valMetrics?.trainSampleCount,
      valSampleCount: valMetrics?.valSampleCount,
      weakTokens: valMetrics?.weakTokens,
    };

    onSaveModel(saved);
    setSavedNotice(true);
  };

  const latest = lossHistory[lossHistory.length - 1];
  const progressPct = totalSteps > 0 ? Math.min(100, (currentStep / totalSteps) * 100) : 0;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Easy Model Builder Configuration */}
      <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div>
          <h2 className="text-xl font-bold text-slate-900">Build &amp; Train From Zero</h2>
          <p className="text-sm text-slate-600 mt-1">
            Initialize fresh random neural weights and train directly on your cross-verified data.
          </p>
        </div>

        <div className="space-y-4">
          <div>
            <label htmlFor="model-name" className="block text-xs font-semibold text-slate-800 mb-1.5">
              Model name
            </label>
            <input
              id="model-name"
              type="text"
              value={config.modelName}
              disabled={status === 'running'}
              onChange={(e) => setConfig({ ...config, modelName: e.target.value })}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:border-blue-600 disabled:bg-slate-50"
            />
          </div>

          <fieldset disabled={status === 'running'}>
            <legend className="text-xs font-semibold text-slate-800 mb-1.5">
              AI Architecture (brain style)
            </legend>
            <div className="space-y-2">
              {ARCH_OPTIONS.map((opt) => {
                const selected = config.architecture === opt.id;
                return (
                  <label
                    key={opt.id}
                    className={`flex items-start gap-2.5 rounded-lg border p-3 cursor-pointer transition-colors ${
                      selected
                        ? 'border-blue-600 bg-blue-50/50'
                        : 'border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <input
                      type="radio"
                      name="arch"
                      checked={selected}
                      onChange={() => setConfig({ ...config, architecture: opt.id })}
                      className="mt-0.5 accent-blue-600"
                    />
                    <span>
                      <span className="block text-xs font-semibold text-slate-900">{opt.label}</span>
                      <span className="block text-xs text-slate-500 mt-0.5">{opt.desc}</span>
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>

          <div>
            <label
              htmlFor="assign-vault"
              className="block text-xs font-semibold text-slate-800 mb-1.5"
            >
              Save to storage vault
            </label>
            <select
              id="assign-vault"
              value={config.assignedAccountId}
              disabled={status === 'running'}
              onChange={(e) => setConfig({ ...config, assignedAccountId: e.target.value })}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
            >
              {accounts.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name} ({a.capacityGb} GB)
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-3 pt-1">
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <label htmlFor="epochs-range" className="font-semibold text-slate-800">
                  Training passes (Epochs)
                </label>
                <span className="font-mono tabular-nums text-slate-600">{config.epochs}</span>
              </div>
              <input
                id="epochs-range"
                type="range"
                min={3}
                max={30}
                value={config.epochs}
                disabled={status === 'running'}
                onChange={(e) => setConfig({ ...config, epochs: Number(e.target.value) })}
                className="w-full accent-blue-600"
              />
              <p className="text-[11px] text-slate-500">
                How many times the AI reads through your verified facts.
              </p>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <label htmlFor="lr-range" className="font-semibold text-slate-800">
                  Learning speed (Rate)
                </label>
                <span className="font-mono tabular-nums text-slate-600">
                  {config.learningRate.toFixed(3)}
                </span>
              </div>
              <input
                id="lr-range"
                type="range"
                min={0.005}
                max={0.06}
                step={0.005}
                value={config.learningRate}
                disabled={status === 'running'}
                onChange={(e) => setConfig({ ...config, learningRate: Number(e.target.value) })}
                className="w-full accent-blue-600"
              />
              <p className="text-[11px] text-slate-500">
                Higher learns faster; lower is steadier and smoother.
              </p>
            </div>
          </div>

          {/* Advanced collapsible */}
          <div className="border-t border-slate-200 pt-3">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              aria-expanded={showAdvanced}
              className="flex w-full items-center justify-between text-xs font-semibold text-slate-700 hover:text-slate-900"
            >
              <span>Advanced settings</span>
              {showAdvanced ? (
                <ChevronUp className="h-4 w-4" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
            {showAdvanced && (
              <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label htmlFor="ctx-input" className="block text-slate-600 mb-1">
                    Context words
                  </label>
                  <input
                    id="ctx-input"
                    type="number"
                    min={2}
                    max={12}
                    value={config.contextLen}
                    disabled={status === 'running'}
                    onChange={(e) => setConfig({ ...config, contextLen: Number(e.target.value) })}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="emb-input" className="block text-slate-600 mb-1">
                    Embedding size
                  </label>
                  <input
                    id="emb-input"
                    type="number"
                    min={8}
                    max={128}
                    step={4}
                    value={config.embedDim}
                    disabled={status === 'running'}
                    onChange={(e) => setConfig({ ...config, embedDim: Number(e.target.value) })}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="hid-input" className="block text-slate-600 mb-1">
                    Hidden layer
                  </label>
                  <input
                    id="hid-input"
                    type="number"
                    min={16}
                    max={256}
                    step={4}
                    value={config.hiddenDim}
                    disabled={status === 'running'}
                    onChange={(e) => setConfig({ ...config, hiddenDim: Number(e.target.value) })}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="min-conf-input" className="block text-slate-600 mb-1">
                    Min verify %
                  </label>
                  <input
                    id="min-conf-input"
                    type="number"
                    min={30}
                    max={95}
                    step={5}
                    value={config.minConfidence}
                    disabled={status === 'running'}
                    onChange={(e) => setConfig({ ...config, minConfidence: Number(e.target.value) })}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 font-mono tabular-nums"
                  />
                </div>
              </div>
            )}
          </div>

          <div className="rounded-lg bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-xs text-slate-600 flex items-center justify-between tabular-nums">
            <span>
              Dataset: <strong className="text-slate-900">{corpus.factCount} facts</strong> ({corpus.wordCount} words)
            </span>
            <span>
              ~<strong className="text-slate-900">{estimatedParams.toLocaleString()}</strong> params
            </span>
          </div>
          {corpus.factCount === 0 && (
            <button
              type="button"
              onClick={onGoToCollect}
              className="text-xs font-semibold text-blue-700 hover:underline"
            >
              No approved facts yet — go collect &amp; verify data first
            </button>
          )}
        </div>
      </section>

      {/* Right: Live Training Monitor */}
      <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h3 className="text-lg font-semibold text-slate-900">Live Training Progress</h3>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              {status === 'idle' && 'Ready to train from freshly initialized random weights'}
              {status === 'running' && `Training epoch ${currentEpoch} of ${config.epochs} · step ${currentStep}/${totalSteps}`}
              {status === 'paused' && `Paused at step ${currentStep}/${totalSteps}`}
              {status === 'done' && `Training finished (${currentStep} steps completed)`}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(status === 'idle' || status === 'done') && (
              <button
                type="button"
                onClick={startTraining}
                className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                {status === 'done' ? 'Train Again' : 'Start Training'}
              </button>
            )}
            {(status === 'running' || status === 'paused') && (
              <>
                <button
                  type="button"
                  onClick={togglePause}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
                >
                  {status === 'paused' ? (
                    <>
                      <Play className="h-3.5 w-3.5" aria-hidden="true" /> Resume
                    </>
                  ) : (
                    <>
                      <Pause className="h-3.5 w-3.5" aria-hidden="true" /> Pause
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={stopTraining}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 px-3 py-2 text-xs font-semibold text-red-700 hover:bg-red-50 whitespace-nowrap"
                >
                  <Square className="h-3.5 w-3.5" aria-hidden="true" /> Stop
                </button>
              </>
            )}
            {lossHistory.length > 0 && status !== 'running' && (
              <>
                <button
                  type="button"
                  onClick={handleSave}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700 whitespace-nowrap"
                >
                  <Save className="h-3.5 w-3.5" aria-hidden="true" />
                  Save to Library
                </button>
                <button
                  type="button"
                  onClick={resetRun}
                  aria-label="Reset training run"
                  className="inline-flex items-center justify-center rounded-lg border border-slate-200 p-2 text-slate-500 hover:bg-slate-50 hover:text-slate-900"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </>
            )}
          </div>
        </div>

        {trainError && (
          <div role="alert" className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
            {trainError}
          </div>
        )}

        {savedNotice && (
          <div role="status" className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs text-emerald-800 font-medium">
            Model saved to your Library and linked to your selected cloud vault. You can test or export it locally anytime.
          </div>
        )}

        {/* Progress Bar */}
        <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
          <div
            className="h-full rounded-full bg-blue-600 transition-all duration-150"
            style={{ width: `${progressPct}%` }}
          />
        </div>

        {/* Metrics strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 border border-slate-200 rounded-lg divide-x divide-slate-200 bg-slate-50/60">
          <div className="p-3.5">
            <p className="text-[11px] font-medium text-slate-500">Train Loss</p>
            <p className="mt-0.5 text-lg font-bold font-mono tabular-nums text-slate-900">
              {latest ? latest.loss.toFixed(3) : '—'}
            </p>
          </div>
          <div className="p-3.5">
            <p className="text-[11px] font-medium text-slate-500">Val Loss (Unseen)</p>
            <p className="mt-0.5 text-lg font-bold font-mono tabular-nums text-amber-700">
              {valMetrics ? valMetrics.valLoss.toFixed(3) : '—'}
            </p>
          </div>
          <div className="p-3.5">
            <p className="text-[11px] font-medium text-slate-500">Top-1 / Top-5 Acc</p>
            <p className="mt-0.5 text-base font-bold font-mono tabular-nums text-blue-700">
              {valMetrics ? `${valMetrics.top1Accuracy}% / ${valMetrics.top5Accuracy}%` : '—'}
            </p>
          </div>
          <div className="p-3.5">
            <p className="text-[11px] font-medium text-slate-500">Vocab Size</p>
            <p className="mt-0.5 text-lg font-bold font-mono tabular-nums text-slate-900">
              {previewTokenizer.vocab.length}
            </p>
          </div>
        </div>

        <LossChart points={lossHistory} />

        {/* Live Output Samples */}
        <div className="border-t border-slate-200 pt-4">
          <h4 className="text-xs font-semibold text-slate-800 mb-2">
            Live sample predictions from your model
          </h4>
          {liveSamples.length === 0 ? (
            <p className="text-xs text-slate-500">
              Sample sentences generated by your model&apos;s own weights will appear here as it learns.
            </p>
          ) : (
            <div className="space-y-2">
              {liveSamples.map((sample, i) => (
                <p
                  key={i}
                  className="rounded-lg bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-800 leading-relaxed"
                >
                  {sample}
                </p>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
