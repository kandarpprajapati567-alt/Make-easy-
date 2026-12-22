import { useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  CheckSquare,
  Cloud,
  Code2,
  Download,
  FileJson,
  FolderOpen,
  Globe,
  MessageSquareText,
  Play,
  Square,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react';
import type { NextTokenPrediction, SavedModel, StorageAccount } from '../types';
import type {
  ActionLogEntry,
  SavedActionModel,
  WorkspaceNote,
  WorkspaceTask,
} from '../lib/actionEngine';
import { NeuralLanguageModel } from '../lib/neuralEngine';
import {
  downloadTextFile,
  exportJsonWeights,
  exportNodeRunner,
  exportOfflineHtmlRunner,
  exportPythonRunner,
  formatBytes,
  slugify,
} from '../lib/exporters';
import {
  exportActionModelJson,
  exportExecutableHtmlAgent,
  exportExecutablePythonAgent,
} from '../lib/actionExporters';

interface RunExportViewProps {
  actionModels: SavedActionModel[];
  textModels: SavedModel[];
  selectedKind: 'action' | 'text';
  selectedId: string | null;
  accounts: StorageAccount[];
  logs: ActionLogEntry[];
  tasks: WorkspaceTask[];
  notes: WorkspaceNote[];
  onSelect: (id: string, kind: 'action' | 'text') => void;
  onExecuteAction: (model: SavedActionModel, command: string) => void;
  onDeleteActionModel: (id: string) => void;
  onDeleteTextModel: (id: string) => void;
  onToggleTask: (id: string) => void;
  onDeleteTask: (id: string) => void;
  onDeleteNote: (id: string) => void;
  onFeedbackRetrainAction: (model: SavedActionModel, targetActionId: string, phrase: string) => void;
  onImproveTextModel: (modelId: string) => void;
  onGoToCreate: () => void;
  driveConnected: boolean;
  onSaveActionModelToDrive: (model: SavedActionModel) => void;
  onSaveTextModelToDrive: (model: SavedModel) => void;
  localFolderName: string | null;
  onSaveActionModelToFolder: (model: SavedActionModel) => void;
  onGoToStorage: () => void;
}

const QUICK_COMMANDS = [
  'calculate 15% of 2400 and save note',
  'convert 10 km to miles',
  'add task review my AI',
  'sort 42, 7, 19, 3',
  'analyze text solar power grows fast',
  'generate 20 char password',
  'check cloud storage',
];

export function RunExportView({
  actionModels,
  textModels,
  selectedKind,
  selectedId,
  accounts,
  logs,
  tasks,
  notes,
  onSelect,
  onExecuteAction,
  onDeleteActionModel,
  onDeleteTextModel,
  onToggleTask,
  onDeleteTask,
  onDeleteNote,
  onFeedbackRetrainAction,
  onImproveTextModel,
  onGoToCreate,
  driveConnected,
  onSaveActionModelToDrive,
  onSaveTextModelToDrive,
  localFolderName,
  onSaveActionModelToFolder,
  onGoToStorage,
}: RunExportViewProps) {
  const [command, setCommand] = useState('');
  const [prompt, setPrompt] = useState('solar');
  const [textOutput, setTextOutput] = useState('');
  const [predictions, setPredictions] = useState<NextTokenPrediction[]>([]);
  const [fixingLogId, setFixingLogId] = useState<string | null>(null);
  const [fixTargetActionId, setFixTargetActionId] = useState<string>('');
  const [pendingDelete, setPendingDelete] = useState<{
    kind: 'action' | 'text' | 'task' | 'note';
    id: string;
    label: string;
  } | null>(null);

  const activeActionModel =
    (selectedKind === 'action' && actionModels.find((m) => m.id === selectedId)) ||
    actionModels[0] ||
    null;

  const activeTextModel =
    (selectedKind === 'text' && textModels.find((m) => m.id === selectedId)) ||
    textModels[0] ||
    null;

  const effectiveKind: 'action' | 'text' =
    selectedKind === 'text' && activeTextModel
      ? 'text'
      : activeActionModel
        ? 'action'
        : 'text';

  const loadedTextEngine = useMemo(() => {
    if (!activeTextModel) return null;
    try {
      return NeuralLanguageModel.fromSavedModel(activeTextModel);
    } catch {
      return null;
    }
  }, [activeTextModel]);

  if (actionModels.length === 0 && textModels.length === 0) {
    return (
      <div className="max-w-xl mx-auto bg-white border border-slate-200 rounded-xl p-10 text-center space-y-3">
        <h2 className="text-lg font-bold text-slate-900">No models saved yet</h2>
        <p className="text-sm text-slate-600">
          Create your first Action AI or Text AI in a few seconds.
        </p>
        <button
          type="button"
          onClick={onGoToCreate}
          className="rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-700"
        >
          Create My First AI
        </button>
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Simple Saved Models List */}
      <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-4 py-3.5 border-b border-slate-200">
          <h2 className="text-sm font-bold text-slate-900">
            My Saved AIs ({actionModels.length + textModels.length})
          </h2>
        </div>

        <div className="divide-y divide-slate-200">
          {actionModels.map((m) => {
            const isActive = effectiveKind === 'action' && activeActionModel?.id === m.id;
            return (
              <div
                key={m.id}
                className={`flex items-center justify-between gap-2 px-4 py-3 ${
                  isActive ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelect(m.id, 'action')}
                  className="flex-1 text-left min-w-0 flex items-start gap-2.5"
                >
                  <Zap
                    className={`h-4 w-4 mt-0.5 shrink-0 ${isActive ? 'text-blue-600' : 'text-slate-400'}`}
                    aria-hidden="true"
                  />
                  <span className="min-w-0">
                    <span className={`block text-sm font-semibold truncate ${isActive ? 'text-blue-800' : 'text-slate-900'}`}>
                      {m.name}
                    </span>
                    <span className="block text-xs text-slate-500 tabular-nums">
                      Action AI · v{m.version ?? 1} · Val {m.validationAccuracy ?? m.trainingAccuracy}%
                    </span>
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => setPendingDelete({ kind: 'action', id: m.id, label: m.name })}
                  aria-label={`Delete ${m.name}`}
                  className="p-1.5 text-slate-400 hover:text-red-600 rounded-lg"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })}

          {textModels.map((m) => {
            const isActive = effectiveKind === 'text' && activeTextModel?.id === m.id;
            return (
              <div
                key={m.id}
                className={`flex items-center justify-between gap-2 px-4 py-3 ${
                  isActive ? 'bg-blue-50/70' : 'hover:bg-slate-50'
                }`}
              >
                <button
                  type="button"
                  onClick={() => {
                    onSelect(m.id, 'text');
                    setTextOutput('');
                    setPredictions([]);
                  }}
                  className="flex-1 text-left min-w-0 flex items-start gap-2.5"
                >
                  <MessageSquareText
                    className={`h-4 w-4 mt-0.5 shrink-0 ${isActive ? 'text-blue-600' : 'text-slate-400'}`}
                    aria-hidden="true"
                  />
                  <span className="min-w-0">
                    <span className={`block text-sm font-semibold truncate ${isActive ? 'text-blue-800' : 'text-slate-900'}`}>
                      {m.name}
                    </span>
                    <span className="block text-xs text-slate-500 tabular-nums">
                      Text AI · {m.architecture.toUpperCase()} · {formatBytes(m.sizeBytes)}
                    </span>
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => setPendingDelete({ kind: 'text', id: m.id, label: m.name })}
                  aria-label={`Delete ${m.name}`}
                  className="p-1.5 text-slate-400 hover:text-red-600 rounded-lg"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            );
          })}
        </div>
      </aside>

      {/* Right: Executable Action AI Workspace */}
      <div className="lg:col-span-8 space-y-5">
        {effectiveKind === 'action' && activeActionModel && (
          <>
            <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
              <div>
                <h2 className="text-xl font-bold text-slate-900">
                  {activeActionModel.name}{' '}
                  <span className="text-xs font-mono font-medium text-slate-400">
                    v{activeActionModel.version ?? 1}
                  </span>
                </h2>
                <p className="text-xs text-slate-500 mt-1 tabular-nums">
                  {activeActionModel.actions.length} actions · Held-out Val Acc{' '}
                  <strong className="text-blue-700">
                    {activeActionModel.validationAccuracy ?? activeActionModel.trainingAccuracy}%
                  </strong>{' '}
                  ({activeActionModel.holdoutTotal ?? '—'} unseen tests) · In-sample{' '}
                  {activeActionModel.trainingAccuracy}% · Runs 100% locally
                </p>
              </div>

              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const cleaned = command.trim();
                  if (!cleaned) return;
                  onExecuteAction(activeActionModel, cleaned);
                  setCommand('');
                }}
                className="flex flex-col sm:flex-row gap-2.5"
              >
                <label htmlFor="action-cmd" className="sr-only">
                  Command for your Action AI
                </label>
                <input
                  id="action-cmd"
                  type="text"
                  value={command}
                  onChange={(e) => setCommand(e.target.value)}
                  placeholder="Try a single or chained command (e.g. calculate 15% of 2400 and save note)..."
                  className="flex-1 rounded-lg border border-slate-300 px-4 py-2.5 text-sm text-slate-900 focus:border-blue-600"
                />
                <button
                  type="submit"
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 whitespace-nowrap shrink-0"
                >
                  <Play className="h-4 w-4" aria-hidden="true" />
                  Run Action
                </button>
              </form>

              <div className="flex flex-wrap gap-2">
                {QUICK_COMMANDS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => onExecuteAction(activeActionModel, q)}
                    className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-700 hover:bg-blue-50 hover:border-blue-300 hover:text-blue-800 transition-colors"
                  >
                    {q}
                  </button>
                ))}
              </div>

              {/* Live Executed Results */}
              <div className="border-t border-slate-200 pt-4 space-y-2.5">
                <h3 className="text-xs font-semibold text-slate-600">Executed Actions</h3>
                {logs.length === 0 ? (
                  <p className="text-sm text-slate-500 py-4 text-center border border-dashed border-slate-200 rounded-lg">
                    Click any quick command above or type your own to watch your AI execute real
                    tasks.
                  </p>
                ) : (
                  <div className="space-y-2.5 max-h-[340px] overflow-y-auto pr-1">
                    {logs.map((entry) => (
                      <div
                        key={entry.id}
                        className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5 space-y-1"
                      >
                        <div className="flex items-center justify-between text-xs gap-2">
                          <span className="font-semibold text-blue-700">
                            {entry.actionLabel}
                          </span>
                          <span className="font-mono tabular-nums text-slate-500">
                            {entry.confidence}% confidence
                          </span>
                        </div>
                        <p className="text-xs text-slate-500">Command: &ldquo;{entry.input}&rdquo;</p>
                        <p className="text-sm font-semibold text-slate-900 whitespace-pre-line">
                          {entry.resultText}
                        </p>
                        <div className="pt-1 flex flex-wrap items-center justify-between gap-2 border-t border-slate-200/70">
                          {fixingLogId === entry.id ? (
                            <div className="flex flex-wrap items-center gap-2 w-full">
                              <select
                                value={fixTargetActionId || activeActionModel.actions[0]?.id || ''}
                                onChange={(e) => setFixTargetActionId(e.target.value)}
                                className="rounded border border-slate-300 bg-white px-2 py-1 text-[11px]"
                              >
                                {activeActionModel.actions.map((a) => (
                                  <option key={a.id} value={a.id}>
                                    Should be: {a.label}
                                  </option>
                                ))}
                              </select>
                              <button
                                type="button"
                                onClick={() => {
                                  const target =
                                    fixTargetActionId || activeActionModel.actions[0]?.id;
                                  if (target) {
                                    onFeedbackRetrainAction(activeActionModel, target, entry.input);
                                  }
                                  setFixingLogId(null);
                                }}
                                className="rounded bg-blue-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-blue-700"
                              >
                                Save &amp; Retrain
                              </button>
                              <button
                                type="button"
                                onClick={() => setFixingLogId(null)}
                                className="text-[11px] text-slate-500 hover:text-slate-900"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => {
                                setFixingLogId(entry.id);
                                setFixTargetActionId(entry.actionId);
                              }}
                              className="text-[11px] font-medium text-slate-500 hover:text-blue-700 underline underline-offset-2"
                            >
                              Wrong action? Fix &amp; retrain
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* Live Tasks & Notes created by the AI */}
            <section className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-white border border-slate-200 rounded-xl p-5">
                <h3 className="text-sm font-bold text-slate-900 mb-3">
                  Tasks Created by AI ({tasks.length})
                </h3>
                {tasks.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Try running &ldquo;add task buy groceries&rdquo; above.
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {tasks.map((t) => (
                      <li key={t.id} className="flex items-center justify-between gap-2 text-xs">
                        <button
                          type="button"
                          onClick={() => onToggleTask(t.id)}
                          className="flex items-center gap-2 text-left flex-1 min-w-0"
                        >
                          {t.done ? (
                            <CheckSquare className="h-4 w-4 text-emerald-600 shrink-0" aria-hidden="true" />
                          ) : (
                            <Square className="h-4 w-4 text-slate-400 shrink-0" aria-hidden="true" />
                          )}
                          <span className={`truncate ${t.done ? 'line-through text-slate-400' : 'text-slate-800'}`}>
                            {t.text}
                          </span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setPendingDelete({ kind: 'task', id: t.id, label: t.text })}
                          aria-label={`Delete task ${t.text}`}
                          className="text-slate-400 hover:text-red-600"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              <div className="bg-white border border-slate-200 rounded-xl p-5">
                <h3 className="text-sm font-bold text-slate-900 mb-3">
                  Notes Saved by AI ({notes.length})
                </h3>
                {notes.length === 0 ? (
                  <p className="text-xs text-slate-500">
                    Try running &ldquo;save note meeting at 5pm&rdquo; above.
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {notes.map((n) => (
                      <li
                        key={n.id}
                        className="flex items-center justify-between gap-2 text-xs text-slate-800 bg-slate-50 rounded-lg px-2.5 py-2"
                      >
                        <span className="truncate flex-1">{n.text}</span>
                        <button
                          type="button"
                          onClick={() => setPendingDelete({ kind: 'note', id: n.id, label: n.text })}
                          aria-label={`Delete note ${n.text}`}
                          className="text-slate-400 hover:text-red-600"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </section>

            {/* Export Executable Agent */}
            <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
              <h3 className="text-sm font-bold text-slate-900">
                Download &amp; Run Locally (No Internet Needed)
              </h3>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `${slugify(activeActionModel.name)}-offline-agent.html`,
                      exportExecutableHtmlAgent(activeActionModel),
                      'text/html;charset=utf-8'
                    )
                  }
                  className="flex flex-col items-start gap-1 rounded-lg border border-blue-200 bg-blue-50/60 p-3 text-left hover:bg-blue-50"
                >
                  <Globe className="h-4 w-4 text-blue-700" aria-hidden="true" />
                  <span className="text-xs font-semibold text-slate-900">Offline HTML App</span>
                  <span className="text-[11px] text-slate-600">Double-click &amp; execute tasks</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `run_${slugify(activeActionModel.name).replace(/-/g, '_')}.py`,
                      exportExecutablePythonAgent(activeActionModel),
                      'text/x-python'
                    )
                  }
                  className="flex flex-col items-start gap-1 rounded-lg border border-slate-200 bg-white p-3 text-left hover:bg-slate-50"
                >
                  <Terminal className="h-4 w-4 text-slate-700" aria-hidden="true" />
                  <span className="text-xs font-semibold text-slate-900">Python Agent (.py)</span>
                  <span className="text-[11px] text-slate-600">Executes tasks in terminal</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `${slugify(activeActionModel.name)}-agent.json`,
                      exportActionModelJson(activeActionModel),
                      'application/json'
                    )
                  }
                  className="flex flex-col items-start gap-1 rounded-lg border border-slate-200 bg-white p-3 text-left hover:bg-slate-50"
                >
                  <FileJson className="h-4 w-4 text-slate-700" aria-hidden="true" />
                  <span className="text-xs font-semibold text-slate-900">Agent Weights JSON</span>
                  <span className="text-[11px] text-slate-600">{formatBytes(activeActionModel.sizeBytes)}</span>
                </button>
              </div>
              <div className="pt-2 border-t border-slate-100 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    driveConnected
                      ? onSaveActionModelToDrive(activeActionModel)
                      : onGoToStorage()
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-white px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-50"
                >
                  <Cloud className="h-3.5 w-3.5" aria-hidden="true" />
                  {driveConnected ? 'Save to Google Drive' : 'Connect Google Drive'}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    localFolderName
                      ? onSaveActionModelToFolder(activeActionModel)
                      : onGoToStorage()
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />
                  {localFolderName ? `Save to ${localFolderName}` : 'Mount Disk Folder'}
                </button>
              </div>
            </section>
          </>
        )}

        {/* TEXT AI PLAYGROUND */}
        {effectiveKind === 'text' && activeTextModel && (
          <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
              <div>
                <h2 className="text-xl font-bold text-slate-900">
                  {activeTextModel.name}{' '}
                  <span className="text-xs font-mono font-medium text-slate-400">
                    v{activeTextModel.version ?? 1}
                  </span>
                </h2>
                <p className="text-xs text-slate-500 mt-1 tabular-nums">
                  {activeTextModel.architecture.toUpperCase()} ·{' '}
                  {activeTextModel.parameterCount.toLocaleString()} params · Train Loss{' '}
                  {activeTextModel.finalLoss.toFixed(3)} ·{' '}
                  {activeTextModel.valLoss !== undefined
                    ? `Val Loss ${activeTextModel.valLoss.toFixed(3)} · Top-1 ${activeTextModel.top1Accuracy ?? 0}% · Top-5 ${activeTextModel.top5Accuracy ?? 0}%`
                    : `Vault: ${accounts.find((a) => a.id === activeTextModel.assignedAccountId)?.name || 'Local'}`}
                </p>
                {activeTextModel.weakTokens && activeTextModel.weakTokens.length > 0 && (
                  <p className="text-[11px] text-amber-700 mt-1">
                    Weakest unseen words: {activeTextModel.weakTokens.slice(0, 5).join(', ')}
                  </p>
                )}
              </div>
              <button
                type="button"
                onClick={() => onImproveTextModel(activeTextModel.id)}
                className="rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
              >
                Improve / Continue Train
              </button>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!loadedTextEngine) return;
                setPredictions(loadedTextEngine.predictNextTokens(prompt, 5));
                setTextOutput(loadedTextEngine.generateText(prompt, 24, 0.55));
              }}
              className="flex gap-2"
            >
              <label htmlFor="text-prompt" className="sr-only">
                Starting prompt
              </label>
              <input
                id="text-prompt"
                type="text"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Type a starting word (e.g. solar)..."
                className="flex-1 rounded-lg border border-slate-300 px-3.5 py-2 text-sm"
              />
              <button
                type="submit"
                className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 whitespace-nowrap"
              >
                Generate
              </button>
            </form>

            <div className="rounded-lg bg-slate-50 border border-slate-200 p-4 text-sm text-slate-900 min-h-[60px]">
              {textOutput || activeTextModel.sampleOutputs[0] || 'Click Generate to run.'}
            </div>

            {predictions.length > 0 && (
              <div className="space-y-1.5">
                {predictions.map((p, i) => (
                  <div key={i} className="flex items-center gap-3 text-xs">
                    <span className="w-24 font-mono truncate">{p.token}</span>
                    <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                      <div
                        className="h-full bg-blue-600 rounded-full"
                        style={{ width: `${Math.max(2, p.probability * 100)}%` }}
                      />
                    </div>
                    <span className="w-12 text-right font-mono tabular-nums text-slate-600">
                      {(p.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            )}

            <div className="border-t border-slate-200 pt-4">
              <p className="text-xs font-semibold text-slate-700 mb-2 flex items-center gap-1.5">
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Export to run locally
              </p>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `${slugify(activeTextModel.name)}-offline.html`,
                      exportOfflineHtmlRunner(activeTextModel),
                      'text/html'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50/60 px-3 py-1.5 text-xs font-semibold text-blue-800 hover:bg-blue-50"
                >
                  <Globe className="h-3.5 w-3.5" /> Offline HTML
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `run_${slugify(activeTextModel.name).replace(/-/g, '_')}.py`,
                      exportPythonRunner(activeTextModel),
                      'text/x-python'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <Terminal className="h-3.5 w-3.5" /> Python (.py)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `run-${slugify(activeTextModel.name)}.mjs`,
                      exportNodeRunner(activeTextModel),
                      'text/javascript'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <Code2 className="h-3.5 w-3.5" /> Node.js (.mjs)
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `${slugify(activeTextModel.name)}-weights.json`,
                      exportJsonWeights(activeTextModel),
                      'application/json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <FileJson className="h-3.5 w-3.5" /> Weights JSON
                </button>
                <button
                  type="button"
                  onClick={() =>
                    driveConnected
                      ? onSaveTextModelToDrive(activeTextModel)
                      : onGoToStorage()
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-white px-3 py-1.5 text-xs font-semibold text-blue-700 hover:bg-blue-50"
                >
                  <Cloud className="h-3.5 w-3.5" />
                  {driveConnected ? 'Save to Google Drive' : 'Connect Google Drive'}
                </button>
              </div>
            </div>
          </section>
        )}
      </div>

      {pendingDelete &&
        createPortal(
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4" role="dialog" aria-modal="true">
            <div className="w-full max-w-sm rounded-2xl bg-white border border-slate-200 shadow-xl p-5 space-y-4">
              <h3 className="text-base font-bold text-slate-900">Confirm deletion</h3>
              <p className="text-xs text-slate-600">
                Permanently remove <strong className="break-words">{pendingDelete.label}</strong> from this workspace?
              </p>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setPendingDelete(null)}
                  className="rounded-lg border border-slate-200 px-3.5 py-2 text-xs font-medium text-slate-700"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={() => {
                    if (pendingDelete.kind === 'action') onDeleteActionModel(pendingDelete.id);
                    else if (pendingDelete.kind === 'text') onDeleteTextModel(pendingDelete.id);
                    else if (pendingDelete.kind === 'task') onDeleteTask(pendingDelete.id);
                    else onDeleteNote(pendingDelete.id);
                    setPendingDelete(null);
                  }}
                  className="rounded-lg bg-red-600 px-3.5 py-2 text-xs font-semibold text-white"
                >
                  Confirm Delete
                </button>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
