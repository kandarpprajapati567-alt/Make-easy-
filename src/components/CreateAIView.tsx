import { useEffect, useState } from 'react';
import {
  ArrowRight,
  Check,
  Edit3,
  Layers,
  Loader2,
  MessageSquareText,
  Play,
  Plus,
  Trash2,
  Upload,
  Zap,
} from 'lucide-react';
import type {
  AutoLoopLogEntry,
  LossPoint,
  RoundMetric,
  SavedModel,
  StorageAccount,
  VerifiedFact,
} from '../types';
import {
  DEFAULT_ACTIONS,
  evaluateActionHoldout,
  evaluateActionModel,
  parseActionModelImport,
  trainActionModel,
  type ActionDefinition,
  type SavedActionModel,
} from '../lib/actionEngine';
import { LossChart } from './LossChart';
import { AutoLoopStudio, type AutoLoopRunConfig } from './AutoLoopStudio';
import { MultimodalStudioView } from './MultimodalStudioView';
import type { ModelBackupRecord } from '../lib/mirrorBackup';
import type { PersistedMultimodalArtifacts, PersistedMultimodalItem } from '../lib/storageDb';
import type { CollectedMediaPack } from '../lib/parallelAgentWorkflow';
import type { PhasedTrainingPlan } from '../lib/phasedTrainingEngine';
import type { UnifiedCreationRun } from '../lib/unifiedCreationEngine';
import type { GpuHealthState } from '../lib/workspaceStatus';
import { UnifiedCreatePanel } from './UnifiedCreatePanel';

interface CreateAIViewProps {
  accounts: StorageAccount[];
  facts: VerifiedFact[];
  savedTextModels: SavedModel[];
  initialMode?: 'action' | 'text' | 'multimodal';
  initialImproveModelId?: string | null;
  autoLoopRunning: boolean;
  autoLoopProgress: number;
  autoLoopMessage: string;
  autoLoopLogs: AutoLoopLogEntry[];
  autoLoopRounds: RoundMetric[];
  autoLoopLossHistory: LossPoint[];
  autoLoopLatestModel: SavedModel | null;
  onSaveActionModel: (model: SavedActionModel) => void;
  onStartAutoLoop: (cfg: AutoLoopRunConfig) => void;
  onStopAutoLoop: () => void;
  onGoToRun: (id: string, kind: 'action' | 'text') => void;
  onOpenAdvancedTextTrainer: () => void;
  onQuickCollectForGpu?: (
    topic: string,
    language: string
  ) => Promise<{ added: number; totalApproved: number; totalWords: number }>;
  driveConnectedCount?: number;
  onBackupModelBeforeUpgrade?: (model: SavedModel) => Promise<ModelBackupRecord>;
  sharedWorkerUrl?: string;
  sharedWorkerToken?: string;
  gpuHealth?: GpuHealthState;
  onOpenGpuSettings?: () => void;
  onChangeSharedWorkerUrl?: (url: string) => void;
  onChangeSharedWorkerToken?: (token: string) => void;
  persistedMultimodalArtifacts?: PersistedMultimodalArtifacts;
  onSaveMultimodalArtifact?: (modality: keyof PersistedMultimodalArtifacts, item: PersistedMultimodalItem) => void;
  collectedMediaPack?: CollectedMediaPack | null;
  unifiedRuns?: UnifiedCreationRun[];
  phasedPlans?: PhasedTrainingPlan[];
  onSaveUnifiedRun?: (run: UnifiedCreationRun) => void;
  onAddPhasedPlan?: (plan: PhasedTrainingPlan) => void;
  onMergeFacts?: (incoming: VerifiedFact[], label: string) => void;
  onUpdateMediaPack?: (pack: CollectedMediaPack) => void;
  onSaveTextModel?: (model: SavedModel) => void;
  onOpenPhasedEngine?: () => void;
  onOpenImprovement?: () => void;
  onOpenLibrary?: () => void;
  onOpenAdvancedMode?: () => void;
  forceAdvancedBuilder?: boolean;
}

export function CreateAIView({
  accounts,
  facts,
  savedTextModels,
  initialMode = 'text',
  initialImproveModelId = null,
  autoLoopRunning,
  autoLoopProgress,
  autoLoopMessage,
  autoLoopLogs,
  autoLoopRounds,
  autoLoopLossHistory,
  autoLoopLatestModel,
  onSaveActionModel,
  onStartAutoLoop,
  onStopAutoLoop,
  onGoToRun,
  onOpenAdvancedTextTrainer,
  onQuickCollectForGpu,
  driveConnectedCount = 0,
  onBackupModelBeforeUpgrade,
  sharedWorkerUrl,
  sharedWorkerToken,
  gpuHealth,
  onOpenGpuSettings,
  onChangeSharedWorkerUrl,
  onChangeSharedWorkerToken,
  persistedMultimodalArtifacts,
  onSaveMultimodalArtifact,
  collectedMediaPack,
  unifiedRuns = [],
  phasedPlans = [],
  onSaveUnifiedRun,
  onAddPhasedPlan,
  onMergeFacts,
  onUpdateMediaPack,
  onSaveTextModel,
  onOpenPhasedEngine,
  onOpenImprovement,
  onOpenLibrary,
  onOpenAdvancedMode,
  forceAdvancedBuilder = false,
}: CreateAIViewProps) {
  const [mode, setMode] = useState<'action' | 'text' | 'multimodal'>(initialMode);
  const [showAdvancedMode, setShowAdvancedMode] = useState<boolean>(
    forceAdvancedBuilder || Boolean(initialImproveModelId) || initialMode === 'action' || initialMode === 'multimodal'
  );

  useEffect(() => {
    setMode(initialMode);
    if (forceAdvancedBuilder || initialImproveModelId || initialMode === 'action' || initialMode === 'multimodal') {
      setShowAdvancedMode(true);
    }
  }, [initialMode, initialImproveModelId, forceAdvancedBuilder]);

  // Action AI studio state
  const [agentName, setAgentName] = useState('My Action Assistant');
  const [enabledIds, setEnabledIds] = useState<string[]>(DEFAULT_ACTIONS.map((a) => a.id));
  const [customActions, setCustomActions] = useState<ActionDefinition[]>([]);
  const [phraseOverrides, setPhraseOverrides] = useState<Record<string, string[]>>({});
  const [editingActionId, setEditingActionId] = useState<string | null>(null);
  const [newPhraseText, setNewPhraseText] = useState('');
  const [showAddCustom, setShowAddCustom] = useState(false);
  const [customLabel, setCustomLabel] = useState('');
  const [customExamples, setCustomExamples] = useState('');
  const [customTemplate, setCustomTemplate] = useState('Done! Ran "{label}" on: {input}');
  const [trainedPreview, setTrainedPreview] = useState<SavedActionModel | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [isTrainingAction, setIsTrainingAction] = useState(false);

  const allActions: ActionDefinition[] = [...DEFAULT_ACTIONS, ...customActions].map((a) => ({
    ...a,
    examples: [...a.examples, ...(phraseOverrides[a.id] ?? [])],
  }));

  const toggleAction = (id: string) => {
    setEnabledIds((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev, id]
    );
  };

  const handleAddCustomAction = (e: React.FormEvent) => {
    e.preventDefault();
    const label = customLabel.trim();
    const examples = customExamples
      .split('\n')
      .map((l) => l.trim())
      .filter((l) => l.length >= 3);
    if (!label || examples.length < 2) {
      setActionError('Enter a skill name and at least 2 example commands (one per line).');
      return;
    }
    const id = `custom_${label.toLowerCase().replace(/[^a-z0-9]+/g, '_')}_${Date.now().toString(36).slice(-3)}`;
    const newAction: ActionDefinition = {
      id,
      label,
      description: 'Your custom executable action.',
      examples,
      isCustom: true,
      responseTemplate: customTemplate.trim() || `Executed "${label}": {input}`,
    };
    setCustomActions((prev) => [...prev, newAction]);
    setEnabledIds((prev) => [...prev, id]);
    setCustomLabel('');
    setCustomExamples('');
    setShowAddCustom(false);
    setActionError(null);
  };

  const handleTrainAction = () => {
    setActionError(null);
    const chosen = allActions.filter((a) => enabledIds.includes(a.id));
    if (chosen.length < 2) {
      setActionError('Select at least 2 actions so your AI can learn to choose between them.');
      return;
    }
    setIsTrainingAction(true);

    window.setTimeout(() => {
      try {
        const result = trainActionModel(chosen, {
          hiddenDim: 24,
          epochs: 50,
          learningRate: 0.08,
          seed: Date.now() & 0xffff,
        });
        const holdout = evaluateActionHoldout(chosen, 99);
        const bytes = new TextEncoder().encode(JSON.stringify(result.weights)).length;
        const saved: SavedActionModel = {
          id: `action_${Date.now()}`,
          kind: 'action',
          name: agentName.trim() || 'My Action AI',
          description: `v1 · ${chosen.length} actions · ${holdout.validationAccuracy}% held-out val acc (${holdout.holdoutTotal} unseen tests).`,
          actions: chosen,
          weights: result.weights,
          parameterCount: result.parameterCount,
          finalLoss: result.finalLoss,
          trainingAccuracy: result.trainingAccuracy,
          validationAccuracy: holdout.validationAccuracy,
          holdoutTotal: holdout.holdoutTotal,
          confusionMatrix: holdout.confusionMatrix,
          version: 1,
          trainingSteps: 50,
          exampleCount: chosen.reduce((sum, a) => sum + a.examples.length, 0),
          lossHistory: result.lossHistory,
          assignedAccountId: accounts[0]?.id || '',
          sizeBytes: bytes,
          createdAt: new Date().toISOString(),
        };
        onSaveActionModel(saved);
        setTrainedPreview(saved);
      } catch (err) {
        setActionError(err instanceof Error ? err.message : 'Training failed.');
      } finally {
        setIsTrainingAction(false);
      }
    }, 30);
  };

  if (!forceAdvancedBuilder && !showAdvancedMode && onSaveUnifiedRun && onAddPhasedPlan && onMergeFacts && onUpdateMediaPack && onSaveTextModel) {
    return (
      <div className="max-w-5xl mx-auto">
        <UnifiedCreatePanel
          accounts={accounts}
          facts={facts}
          unifiedRuns={unifiedRuns}
          phasedPlans={phasedPlans}
          sharedWorkerUrl={sharedWorkerUrl || 'http://localhost:8787'}
          sharedWorkerToken={sharedWorkerToken || ''}
          gpuHealth={gpuHealth}
          onOpenGpuSettings={onOpenGpuSettings}
          onSaveUnifiedRun={onSaveUnifiedRun}
          onAddPhasedPlan={onAddPhasedPlan}
          onMergeFacts={onMergeFacts}
          onUpdateMediaPack={onUpdateMediaPack}
          onSaveTextModel={onSaveTextModel}
          onOpenPhasedEngine={onOpenPhasedEngine || (() => setShowAdvancedMode(true))}
          onOpenImprovement={onOpenImprovement || (() => setShowAdvancedMode(true))}
          onOpenLibrary={onOpenLibrary}
          onOpenRunModel={(id) => onGoToRun(id, 'text')}
          onOpenAdvancedMode={() => {
            if (onOpenAdvancedMode) onOpenAdvancedMode();
            else setShowAdvancedMode(true);
          }}
        />
      </div>
    );
  }

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 py-1">
        <div className="space-y-1">
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900">
            Advanced AI Builder
          </h1>
          <p className="text-xs sm:text-sm text-slate-600">
            Full expert controls for Text GPU training, Multimodal Lab, and Action AI assistants.
          </p>
        </div>
        {onSaveUnifiedRun && !forceAdvancedBuilder && (
          <button
            type="button"
            onClick={() => setShowAdvancedMode(false)}
            className="self-start sm:self-auto rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            ← Simple One-Click Mode
          </button>
        )}
      </div>

      {/* Big Simple 3-Choice Modality Selector */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <button
          type="button"
          onClick={() => setMode('text')}
          aria-pressed={mode === 'text'}
          className={`text-left rounded-xl border p-5 transition-colors flex items-start gap-3.5 ${
            mode === 'text'
              ? 'border-blue-600 bg-blue-50/50 ring-1 ring-blue-600'
              : 'border-slate-200 bg-white hover:border-slate-300'
          }`}
        >
          <span
            className={`h-10 w-10 rounded-lg flex items-center justify-center shrink-0 ${
              mode === 'text' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-700'
            }`}
          >
            <MessageSquareText className="h-5 w-5" aria-hidden="true" />
          </span>
          <div className="min-w-0">
            <p className="text-sm font-bold text-slate-900">Text AI &amp; Colab GPU</p>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              MiniGPT/ModernGPT v3, Hindi BPE, LoRA/QLoRA &amp; self-improving Auto-Loop.
            </p>
          </div>
        </button>

        <button
          type="button"
          onClick={() => setMode('multimodal')}
          aria-pressed={mode === 'multimodal'}
          className={`text-left rounded-xl border p-5 transition-colors flex items-start gap-3.5 ${
            mode === 'multimodal'
              ? 'border-blue-600 bg-blue-50/50 ring-1 ring-blue-600'
              : 'border-slate-200 bg-white hover:border-slate-300'
          }`}
        >
          <span
            className={`h-10 w-10 rounded-lg flex items-center justify-center shrink-0 ${
              mode === 'multimodal' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-700'
            }`}
          >
            <Layers className="h-5 w-5" aria-hidden="true" />
          </span>
          <div className="min-w-0">
            <p className="text-sm font-bold text-slate-900">Multimodal Lab</p>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              Image CNN/MLP, Audio Log-Mel/MFCC, Video motion, CLIP fusion &amp; HF Hub.
            </p>
          </div>
        </button>

        <button
          type="button"
          onClick={() => setMode('action')}
          aria-pressed={mode === 'action'}
          className={`text-left rounded-xl border p-5 transition-colors flex items-start gap-3.5 ${
            mode === 'action'
              ? 'border-blue-600 bg-blue-50/50 ring-1 ring-blue-600'
              : 'border-slate-200 bg-white hover:border-slate-300'
          }`}
        >
          <span
            className={`h-10 w-10 rounded-lg flex items-center justify-center shrink-0 ${
              mode === 'action' ? 'bg-blue-600 text-white' : 'bg-slate-100 text-slate-700'
            }`}
          >
            <Zap className="h-5 w-5" aria-hidden="true" />
          </span>
          <div className="min-w-0">
            <p className="text-sm font-bold text-slate-900">Action AI (Tasks)</p>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              Math, units, tasks, notes &amp; chained commands with held-out validation.
            </p>
          </div>
        </button>
      </div>

      {/* MULTIMODAL LAB */}
      {mode === 'multimodal' && (
        <MultimodalStudioView
          sharedWorkerUrl={sharedWorkerUrl}
          sharedWorkerToken={sharedWorkerToken}
          onChangeSharedWorkerUrl={onChangeSharedWorkerUrl}
          onChangeSharedWorkerToken={onChangeSharedWorkerToken}
          persistedArtifacts={persistedMultimodalArtifacts}
          onSaveArtifact={onSaveMultimodalArtifact}
          collectedMediaPack={collectedMediaPack}
        />
      )}

      {/* LIVE SELF-IMPROVING TEXT AI + GPU WORKER */}
      {mode === 'text' && (
        <AutoLoopStudio
          accounts={accounts}
          facts={facts}
          savedTextModels={savedTextModels}
          initialBaseModelId={initialImproveModelId}
          running={autoLoopRunning}
          progress={autoLoopProgress}
          stageMessage={autoLoopMessage}
          logs={autoLoopLogs}
          roundHistory={autoLoopRounds}
          lossHistory={autoLoopLossHistory}
          latestModel={autoLoopLatestModel}
          onStartAutoLoop={onStartAutoLoop}
          onStopAutoLoop={onStopAutoLoop}
          onGoToRun={(id) => onGoToRun(id, 'text')}
          onOpenAdvancedTextTrainer={onOpenAdvancedTextTrainer}
          onQuickCollectForGpu={onQuickCollectForGpu}
          driveConnectedCount={driveConnectedCount}
          onBackupModelBeforeUpgrade={onBackupModelBeforeUpgrade}
          sharedWorkerUrl={sharedWorkerUrl}
          sharedWorkerToken={sharedWorkerToken}
          onChangeSharedWorkerUrl={onChangeSharedWorkerUrl}
          onChangeSharedWorkerToken={onChangeSharedWorkerToken}
        />
      )}

      {/* ACTION AI BUILDER */}
      {mode === 'action' && (
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
            <div className="flex-1">
              <label htmlFor="agent-name" className="block text-sm font-semibold text-slate-900 mb-1.5">
                Name your Action AI
              </label>
              <input
                id="agent-name"
                type="text"
                value={agentName}
                onChange={(e) => setAgentName(e.target.value)}
                placeholder="e.g. My Daily Helper AI"
                className="w-full rounded-lg border border-slate-300 px-4 py-2.5 text-sm text-slate-900 focus:border-blue-600"
              />
            </div>
            <button
              type="button"
              onClick={handleTrainAction}
              disabled={isTrainingAction}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-6 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              {isTrainingAction ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Training &amp; Validating...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" aria-hidden="true" />
                  Train Action AI
                </>
              )}
            </button>
          </div>

          <div>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <p className="text-sm font-semibold text-slate-900">
                Choose skills ({enabledIds.length} selected)
              </p>
              <div className="flex items-center gap-3">
                <label className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer whitespace-nowrap">
                  <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                  Import .json
                  <input
                    type="file"
                    accept="application/json,.json"
                    className="sr-only"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      try {
                        const text = await file.text();
                        const imported = parseActionModelImport(text);
                        onSaveActionModel(imported);
                        setTrainedPreview(imported);
                        setActionError(null);
                      } catch (err) {
                        setActionError(
                          err instanceof Error ? err.message : 'Could not import JSON file.'
                        );
                      } finally {
                        e.target.value = '';
                      }
                    }}
                  />
                </label>
                <button
                  type="button"
                  onClick={() => setShowAddCustom((v) => !v)}
                  className="inline-flex items-center gap-1 text-xs font-semibold text-blue-700 hover:underline whitespace-nowrap"
                >
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  Add Custom Action
                </button>
              </div>
            </div>

            {showAddCustom && (
              <form
                onSubmit={handleAddCustomAction}
                className="mb-4 rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3"
              >
                <p className="text-xs font-semibold text-slate-800">
                  Teach your AI a brand-new custom action
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="custom-act-label" className="block text-xs text-slate-600 mb-1">
                      Action name
                    </label>
                    <input
                      id="custom-act-label"
                      type="text"
                      value={customLabel}
                      onChange={(e) => setCustomLabel(e.target.value)}
                      placeholder="e.g. Deploy Checklist"
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
                    />
                  </div>
                  <div>
                    <label htmlFor="custom-act-tpl" className="block text-xs text-slate-600 mb-1">
                      Result message (use {'{input}'})
                    </label>
                    <input
                      id="custom-act-tpl"
                      type="text"
                      value={customTemplate}
                      onChange={(e) => setCustomTemplate(e.target.value)}
                      className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
                    />
                  </div>
                </div>
                <div>
                  <label htmlFor="custom-act-ex" className="block text-xs text-slate-600 mb-1">
                    Example commands (one per line, at least 2)
                  </label>
                  <textarea
                    id="custom-act-ex"
                    rows={3}
                    value={customExamples}
                    onChange={(e) => setCustomExamples(e.target.value)}
                    placeholder={'run deploy checklist\nstart release checks\ncheck app before launch'}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
                  />
                </div>
                <div className="flex items-center gap-2">
                  <button
                    type="submit"
                    className="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-800"
                  >
                    Save Action
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowAddCustom(false)}
                    className="rounded-lg px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-200"
                  >
                    Cancel
                  </button>
                </div>
              </form>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
              {allActions.map((act) => {
                const selected = enabledIds.includes(act.id);
                return (
                  <div
                    key={act.id}
                    className={`rounded-lg border p-3 flex items-start gap-2.5 transition-colors ${
                      selected
                        ? 'border-blue-500 bg-blue-50/40'
                        : 'border-slate-200 bg-white hover:border-slate-300'
                    }`}
                  >
                    <button
                      type="button"
                      onClick={() => toggleAction(act.id)}
                      aria-pressed={selected}
                      className={`mt-0.5 h-4 w-4 rounded border flex items-center justify-center shrink-0 ${
                        selected
                          ? 'bg-blue-600 border-blue-600 text-white'
                          : 'border-slate-300 bg-white'
                      }`}
                    >
                      {selected && <Check className="h-3 w-3" aria-hidden="true" />}
                    </button>
                    <button
                      type="button"
                      onClick={() => toggleAction(act.id)}
                      className="text-left flex-1 min-w-0"
                    >
                      <span className="block text-xs font-semibold text-slate-900 truncate">
                        {act.label}
                      </span>
                      <span className="block text-[11px] text-slate-500 mt-0.5 leading-snug">
                        {act.description}
                      </span>
                    </button>
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() =>
                          setEditingActionId((cur) => (cur === act.id ? null : act.id))
                        }
                        aria-label={`Edit training phrases for ${act.label}`}
                        title="Add custom phrases"
                        className="text-slate-400 hover:text-blue-600 p-0.5"
                      >
                        <Edit3 className="h-3.5 w-3.5" />
                      </button>
                      {act.isCustom && (
                        <button
                          type="button"
                          onClick={() => {
                            setCustomActions((prev) => prev.filter((c) => c.id !== act.id));
                            setEnabledIds((prev) => prev.filter((id) => id !== act.id));
                          }}
                          aria-label={`Remove custom action ${act.label}`}
                          className="text-slate-400 hover:text-red-600 p-0.5"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {editingActionId && (() => {
              const targetAct = allActions.find((a) => a.id === editingActionId);
              if (!targetAct) return null;
              const addedPhrases = phraseOverrides[targetAct.id] ?? [];
              return (
                <div className="mt-4 rounded-xl border border-blue-200 bg-blue-50/40 p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <p className="text-xs font-bold text-slate-900">
                      Train custom phrases for &ldquo;{targetAct.label}&rdquo; (हिंदी, Hinglish, or English)
                    </p>
                    <button
                      type="button"
                      onClick={() => setEditingActionId(null)}
                      className="text-xs font-medium text-slate-600 hover:text-slate-900"
                    >
                      Done
                    </button>
                  </div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={newPhraseText}
                      onChange={(e) => setNewPhraseText(e.target.value)}
                      placeholder='e.g. "हिसाब करो 250 + 75" or "list me add karo dudh"'
                      className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        const clean = newPhraseText.trim();
                        if (clean.length < 3) return;
                        setPhraseOverrides((prev) => ({
                          ...prev,
                          [targetAct.id]: [...(prev[targetAct.id] ?? []), clean],
                        }));
                        setNewPhraseText('');
                      }}
                      className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
                    >
                      Add Phrase
                    </button>
                  </div>
                  <p className="text-[11px] text-slate-500">
                    Total examples used for training: {targetAct.examples.length} (including{' '}
                    {addedPhrases.length} custom added)
                  </p>
                </div>
              );
            })()}
          </div>

          {actionError && (
            <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3.5 py-2.5">
              {actionError}
            </p>
          )}

          {trainedPreview && (
            <div className="border-t border-slate-200 pt-5 space-y-4">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-bold text-emerald-700">
                    Trained and validated: {trainedPreview.name}
                  </p>
                  <p className="text-xs text-slate-600 mt-0.5 tabular-nums">
                    Held-out Val Acc{' '}
                    <strong className="text-blue-700">
                      {trainedPreview.validationAccuracy ?? trainedPreview.trainingAccuracy}%
                    </strong>{' '}
                    (unseen 25% split) · In-sample {trainedPreview.trainingAccuracy}% · Loss{' '}
                    {trainedPreview.finalLoss.toFixed(3)} · {trainedPreview.parameterCount.toLocaleString()} weights
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onGoToRun(trainedPreview.id, 'action')}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
                >
                  Run &amp; Test My Action AI
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              </div>
              <LossChart points={trainedPreview.lossHistory} height={140} />
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                {evaluateActionModel(trainedPreview).map((row) => (
                  <div
                    key={row.actionId}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs"
                  >
                    <p className="font-semibold text-slate-800 truncate">{row.label}</p>
                    <p className="font-mono tabular-nums text-[11px] text-slate-500 mt-0.5">
                      {row.correct}/{row.total} in-sample · {row.avgConfidencePct}% conf
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
