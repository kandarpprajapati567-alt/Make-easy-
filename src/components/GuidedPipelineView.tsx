import { useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Bot,
  CheckCircle2,
  ClipboardList,
  Cloud,
  Cpu,
  Database,
  Layers,
  Play,
  RefreshCw,
} from 'lucide-react';
import type { NavSection, SavedModel, VerifiedFact } from '../types';
import type { SavedActionModel } from '../lib/actionEngine';
import type { PersistedMultimodalArtifacts } from '../lib/storageDb';
import type { CollectedMediaPack } from '../lib/parallelAgentWorkflow';
import type { ModelBackupRecord } from '../lib/mirrorBackup';
import { formatParamCount } from '../lib/gpuWorkerBridge';

interface GuidedPipelineViewProps {
  facts: VerifiedFact[];
  textModels: SavedModel[];
  actionModels: SavedActionModel[];
  multimodalArtifacts: PersistedMultimodalArtifacts;
  collectedMediaPack: CollectedMediaPack | null;
  modelBackups: ModelBackupRecord[];
  driveConnectedCount: number;
  hasWorkerUrl: boolean;
  onNavigate: (
    section: NavSection,
    options?: {
      createSub?: 'simple' | 'builder' | 'studio' | 'phased' | 'manual' | 'improvement' | 'guide';
      modelsSub?: 'status' | 'run' | 'registry' | 'improvement';
      dataSub?: 'collect' | 'agents';
      resourcesSub?: 'gpu' | 'storage' | 'security';
      createMode?: 'action' | 'text' | 'multimodal';
      improveId?: string | null;
      selectedId?: string;
      selectedKind?: 'action' | 'text';
    }
  ) => void;
  onBackupModelBeforeUpgrade?: (model: SavedModel) => Promise<ModelBackupRecord>;
}

const STEPS = [
  { num: 1, title: 'Create or Select Model', short: 'Model' },
  { num: 2, title: 'Collect Data & Media', short: 'Data' },
  { num: 3, title: 'Train (Browser or GPU)', short: 'Train' },
  { num: 4, title: 'Test & Evaluate', short: 'Evaluate' },
  { num: 5, title: 'Use & Export', short: 'Use' },
  { num: 6, title: 'Upgrade & Mirror Backup', short: 'Upgrade' },
] as const;

export function GuidedPipelineView({
  facts,
  textModels,
  actionModels,
  multimodalArtifacts,
  collectedMediaPack,
  modelBackups,
  driveConnectedCount,
  hasWorkerUrl,
  onNavigate,
  onBackupModelBeforeUpgrade,
}: GuidedPipelineViewProps) {
  const [step, setStep] = useState<number>(1);
  const [targetType, setTargetType] = useState<'text' | 'multimodal' | 'action'>('text');
  const [selectedTextModelId, setSelectedTextModelId] = useState<string>(textModels[0]?.id || '');
  const [backupMsg, setBackupMsg] = useState<string | null>(null);
  const [backingUp, setBackingUp] = useState(false);

  const approvedFactsCount = facts.filter((f) => f.approved && f.status !== 'conflict').length;
  const totalMultimodalCount =
    multimodalArtifacts.image.length +
    multimodalArtifacts.audio.length +
    multimodalArtifacts.video.length +
    multimodalArtifacts.multimodal.length;
  const collectedMediaTotal =
    (collectedMediaPack?.images.length ?? 0) +
    (collectedMediaPack?.audio.length ?? 0) +
    (collectedMediaPack?.video.length ?? 0);

  const activeTextModel =
    textModels.find((m) => m.id === selectedTextModelId) || textModels[0] || null;

  const stepDone = (n: number): boolean => {
    if (n === 1) return textModels.length > 0 || actionModels.length > 0 || totalMultimodalCount > 0;
    if (n === 2) return approvedFactsCount >= 3 || collectedMediaTotal >= 2;
    if (n === 3) return textModels.length > 0 || totalMultimodalCount > 0;
    if (n === 4) return Boolean(activeTextModel?.valLoss !== undefined || actionModels.length > 0);
    if (n === 5) return textModels.length > 0 || actionModels.length > 0;
    if (n === 6) return modelBackups.length > 0;
    return false;
  };

  const handleManualMirrorBackup = async () => {
    if (!activeTextModel || !onBackupModelBeforeUpgrade) return;
    setBackingUp(true);
    setBackupMsg(null);
    try {
      const rec = await onBackupModelBeforeUpgrade(activeTextModel);
      setBackupMsg(`Backup status: ${rec.status} (${rec.filename})`);
    } catch (err) {
      setBackupMsg(err instanceof Error ? err.message : 'Mirror backup failed.');
    } finally {
      setBackingUp(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <div>
            <h1 className="text-2xl font-bold text-slate-900">Guided Model Pipeline</h1>
            <p className="text-xs text-slate-600 mt-1">
              One sequential workflow connecting model setup, internet media collection, training,
              evaluation, deployment export, and safe upgrades.
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500 shrink-0">
            Step {step} / 6
          </span>
        </div>

        {/* Stepper Bar */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2" role="tablist" aria-label="Model pipeline steps">
          {STEPS.map((s) => {
            const active = step === s.num;
            const done = stepDone(s.num);
            return (
              <button
                key={s.num}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setStep(s.num)}
                className={`text-left rounded-lg border px-3 py-2.5 transition-colors text-xs ${
                  active
                    ? 'border-blue-600 bg-blue-50/70 text-blue-900'
                    : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                <div className="flex items-center justify-between gap-1 font-mono text-[11px]">
                  <span>0{s.num}</span>
                  {done && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" />}
                </div>
                <p className="font-semibold mt-0.5 truncate">{s.short}</p>
              </button>
            );
          })}
        </div>

        {/* Step Body */}
        <div className="border-t border-slate-100 pt-5 space-y-4">
          {step === 1 && (
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">01. Create or Select Model</h2>
                <p className="text-xs text-slate-600 mt-1">
                  Choose the type of AI you want to build or pick an existing model to continue training.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {(
                  [
                    { id: 'text', icon: Cpu, title: 'Text LLM / Colab GPU', desc: `${textModels.length} saved · ModernGPT / LoRA / Auto-Loop` },
                    { id: 'multimodal', icon: Layers, title: 'Image / Audio / Video', desc: `${totalMultimodalCount} saved · CNN, CRNN, Video & CLIP` },
                    { id: 'action', icon: Play, title: 'Action AI (Tasks)', desc: `${actionModels.length} saved · Intent tools & math` },
                  ] as const
                ).map((opt) => {
                  const Icon = opt.icon;
                  const chosen = targetType === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setTargetType(opt.id)}
                      aria-pressed={chosen}
                      className={`text-left rounded-lg border p-4 space-y-1.5 transition-colors ${
                        chosen
                          ? 'border-blue-600 bg-blue-50/50'
                          : 'border-slate-200 bg-white hover:bg-slate-50'
                      }`}
                    >
                      <Icon className="h-4 w-4 text-slate-800" aria-hidden="true" />
                      <p className="text-sm font-bold text-slate-900">{opt.title}</p>
                      <p className="text-xs text-slate-600">{opt.desc}</p>
                    </button>
                  );
                })}
              </div>
              {targetType === 'text' && textModels.length > 0 && (
                <div className="max-w-md">
                  <label htmlFor="pipeline-model-select" className="block text-xs font-semibold text-slate-700 mb-1">
                    Active Text Model
                  </label>
                  <select
                    id="pipeline-model-select"
                    value={activeTextModel?.id || ''}
                    onChange={(e) => setSelectedTextModelId(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
                  >
                    {textModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name} v{m.version ?? 1} · {formatParamCount(m.parameterCount)} params
                      </option>
                    ))}
                  </select>
                </div>
              )}
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => onNavigate('create', { createSub: 'studio' })}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
                >
                  Open Model Studio (Architecture &amp; BPE)
                </button>
                <button
                  type="button"
                  onClick={() => setStep(2)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                >
                  Next: Data &amp; Media <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">02. Collect Verified Data &amp; Open Media</h2>
                <p className="text-xs text-slate-600 mt-1">
                  Run simultaneous AI agents to fetch open Images, Audio, Video, Text facts, and
                  Hugging Face datasets — or upload your own sharded dataset to Google Drive.
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                  <p className="text-slate-500">Approved Text Facts</p>
                  <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                    {approvedFactsCount}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                  <p className="text-slate-500">Collected Web Media</p>
                  <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                    {collectedMediaTotal}
                  </p>
                  <p className="text-[11px] text-slate-500">
                    {collectedMediaPack?.images.length ?? 0} img · {collectedMediaPack?.audio.length ?? 0} aud · {collectedMediaPack?.video.length ?? 0} vid
                  </p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                  <p className="text-slate-500">Drive Accounts Online</p>
                  <p className="text-xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                    {driveConnectedCount} / 2
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => onNavigate('data', { dataSub: 'agents' })}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Bot className="h-3.5 w-3.5" /> Run Parallel Media Agents
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('data', { dataSub: 'collect' })}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
                >
                  <Database className="h-3.5 w-3.5" /> Open Data Engine
                </button>
                <button
                  type="button"
                  onClick={() => setStep(3)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                >
                  Next: Train <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">03. Train in Browser or Colab GPU</h2>
                <p className="text-xs text-slate-600 mt-1">
                  Your Colab worker URL is shared across Text GPU, Multimodal Lab, and Parallel Agents.
                  Current worker URL configured: <strong>{hasWorkerUrl ? 'Yes' : 'Not set yet'}</strong>.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    onNavigate('create', {
                      createSub: 'builder',
                      createMode: targetType,
                    })
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Cpu className="h-3.5 w-3.5" />
                  Launch {targetType === 'multimodal' ? 'Multimodal Lab' : targetType === 'action' ? 'Action Builder' : 'Text & Colab GPU Trainer'}
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('create', { createSub: 'phased' })}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
                >
                  <Layers className="h-3.5 w-3.5" /> Open Phased Engine
                </button>
                <button
                  type="button"
                  onClick={() => setStep(4)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                >
                  Next: Test &amp; Evaluate <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">04. Test &amp; Evaluate Honestly</h2>
                <p className="text-xs text-slate-600 mt-1">
                  Inspect held-out validation loss, accuracy, repetition ratio, and compare model
                  versions side by side in Registry &amp; Eval.
                </p>
              </div>
              {activeTextModel && (
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs space-y-1 tabular-nums">
                  <p className="font-bold text-slate-900">
                    {activeTextModel.name} v{activeTextModel.version ?? 1}
                  </p>
                  <p className="text-slate-600">
                    Params: {formatParamCount(activeTextModel.parameterCount)} · Train Loss:{' '}
                    {activeTextModel.finalLoss.toFixed(3)} · Val Loss:{' '}
                    {activeTextModel.valLoss !== undefined ? activeTextModel.valLoss.toFixed(3) : 'N/A'}
                  </p>
                </div>
              )}
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => onNavigate('models', { modelsSub: 'registry' })}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <ClipboardList className="h-3.5 w-3.5" /> Open Registry &amp; Eval Scorecard
                </button>
                <button
                  type="button"
                  onClick={() => setStep(5)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                >
                  Next: Use &amp; Export <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {step === 5 && (
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">05. Use, Run &amp; Export Artifacts</h2>
                <p className="text-xs text-slate-600 mt-1">
                  Run your trained model live, test prompts or actions, and export JSON weights or
                  save directly to Google Drive A/B using Auto-Shard.
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    onNavigate('models', {
                      modelsSub: 'run',
                      selectedId: activeTextModel?.id || actionModels[0]?.id,
                      selectedKind: activeTextModel ? 'text' : 'action',
                    })
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Play className="h-3.5 w-3.5" /> Run &amp; Export Model
                </button>
                <button
                  type="button"
                  onClick={() => onNavigate('resources', { resourcesSub: 'storage' })}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap"
                >
                  <Cloud className="h-3.5 w-3.5" /> Manage Cloud Storage
                </button>
                <button
                  type="button"
                  onClick={() => setStep(6)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                >
                  Next: Upgrade <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

          {step === 6 && (
            <div className="space-y-4">
              <div>
                <h2 className="text-base font-bold text-slate-900">06. Safe Upgrade &amp; Mirror Backup</h2>
                <p className="text-xs text-slate-600 mt-1">
                  Mirror backup activates strictly when upgrading an existing model so previous
                  checkpoints stay protected across both Google Drive accounts.
                </p>
              </div>
              <p className="text-xs text-slate-700 tabular-nums">
                Recorded upgrade backups: <strong>{modelBackups.length}</strong> · Connected Drive
                accounts: <strong>{driveConnectedCount} / 2</strong>
              </p>
              {backupMsg && (
                <p className="text-xs text-slate-800 bg-slate-50 border border-slate-200 rounded-lg p-3">
                  {backupMsg}
                </p>
              )}
              <div className="flex flex-wrap gap-2">
                {activeTextModel && onBackupModelBeforeUpgrade && (
                  <button
                    type="button"
                    disabled={backingUp || driveConnectedCount < 2}
                    onClick={handleManualMirrorBackup}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
                  >
                    <Cloud className="h-3.5 w-3.5" />
                    {backingUp ? 'Backing up...' : 'Mirror Backup Selected Model'}
                  </button>
                )}
                {activeTextModel && (
                  <button
                    type="button"
                    onClick={() =>
                      onNavigate('create', {
                        createSub: 'builder',
                        createMode: 'text',
                        improveId: activeTextModel.id,
                      })
                    }
                    className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
                  >
                    <RefreshCw className="h-3.5 w-3.5" /> Start Upgrade Run (v{(activeTextModel.version ?? 1) + 1})
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => onNavigate('data', { dataSub: 'agents' })}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                >
                  <Bot className="h-3.5 w-3.5" /> Run Parallel Upgrade Agents
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Footer Previous / Next navigation */}
        <div className="flex items-center justify-between border-t border-slate-100 pt-4">
          <button
            type="button"
            disabled={step === 1}
            onClick={() => setStep((s) => Math.max(1, s - 1))}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
          >
            <ArrowLeft className="h-3.5 w-3.5" /> Previous
          </button>
          <button
            type="button"
            disabled={step === 6}
            onClick={() => setStep((s) => Math.min(6, s + 1))}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
          >
            Next Step <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </section>
    </div>
  );
}
