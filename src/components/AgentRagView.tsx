import { useMemo, useState } from 'react';
import {
  Bot,
  CheckCircle2,
  Database,
  Play,
  Plus,
  Search,
  ShieldCheck,
  Trash2,
  Wrench,
  XCircle,
} from 'lucide-react';
import type { VerifiedFact } from '../types';
import type { ModelArchitectureConfig } from '../lib/modelScaling';
import {
  buildStructuredPlan,
  runAgentPlan,
  SPECIALIST_AGENTS,
  TOOL_REGISTRY,
  type AgentPlan,
} from '../lib/agentPlatform';
import {
  ingestDocumentToChunks,
  searchRagMemory,
  type ConversationTurn,
  type MemoryChunk,
} from '../lib/ragMemory';
import type { SavedModel } from '../types';
import type { CollectedMediaPack } from '../lib/parallelAgentWorkflow';
import type { PersistedMultimodalArtifacts, PersistedMultimodalItem } from '../lib/storageDb';
import { ParallelAgentHub } from './ParallelAgentHub';

interface AgentRagViewProps {
  facts: VerifiedFact[];
  archConfig: ModelArchitectureConfig;
  selectedGpuId: string;
  ragChunks: MemoryChunk[];
  conversationMemory: ConversationTurn[];
  agentPlans: AgentPlan[];
  onUpdateRagChunks: (chunks: MemoryChunk[]) => void;
  onAddConversationTurn: (turn: ConversationTurn) => void;
  onSaveAgentPlans: (plans: AgentPlan[]) => void;
  onAddTask: (text: string) => void;
  onAddNote: (text: string) => void;
  taskTextsSnapshot: () => string[];
  noteTextsSnapshot: () => string[];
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

export function AgentRagView({
  facts,
  archConfig,
  selectedGpuId,
  ragChunks,
  conversationMemory,
  agentPlans,
  onUpdateRagChunks,
  onAddConversationTurn,
  onSaveAgentPlans,
  onAddTask,
  onAddNote,
  taskTextsSnapshot,
  noteTextsSnapshot,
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
}: AgentRagViewProps) {
  const [goal, setGoal] = useState('audit dataset quality and check GPU VRAM fit for training');
  const [activePlan, setActivePlan] = useState<AgentPlan | null>(agentPlans[0] || null);
  const [approvedStepIds, setApprovedStepIds] = useState<string[]>([]);
  const [rejectedStepIds, setRejectedStepIds] = useState<string[]>([]);
  const [showToolsDrawer, setShowToolsDrawer] = useState(false);

  // RAG Memory controls
  const [ragQuery, setRagQuery] = useState('solar energy');
  const [ragKindFilter, setRagKindFilter] = useState<MemoryChunk['kind'] | 'all'>('all');
  const [customDocTitle, setCustomDocTitle] = useState('');
  const [customDocText, setCustomDocText] = useState('');
  const [memoryNote, setMemoryNote] = useState<string | null>(null);

  const ragHits = useMemo(
    () =>
      ragQuery.trim()
        ? searchRagMemory(ragChunks, ragQuery, { topK: 6, kindFilter: ragKindFilter })
        : [],
    [ragChunks, ragQuery, ragKindFilter]
  );

  const runWithApprovals = (plan: AgentPlan, approved: string[], rejected: string[]) => {
    const executed = runAgentPlan(
      plan,
      {
        facts,
        memoryChunks: ragChunks,
        defaultArchConfig: archConfig,
        gpuId: selectedGpuId,
        onAddTask,
        onAddNote,
        taskTextsSnapshot,
        noteTextsSnapshot,
      },
      new Set(approved),
      new Set(rejected)
    );
    setActivePlan(executed);
    onSaveAgentPlans([executed, ...agentPlans.filter((p) => p.id !== executed.id)].slice(0, 10));
    onAddConversationTurn({
      id: `turn_${Date.now()}`,
      role: 'assistant',
      text: `Plan "${executed.goal}" finished with status: ${executed.status} (${executed.steps.filter((s) => s.status === 'completed').length}/${executed.steps.length} verified).`,
      createdAt: new Date().toISOString(),
    });
  };

  const handlePlanAndRun = (e: React.FormEvent) => {
    e.preventDefault();
    if (!goal.trim()) return;
    setApprovedStepIds([]);
    setRejectedStepIds([]);
    const plan = buildStructuredPlan(goal.trim());
    onAddConversationTurn({
      id: `turn_u_${Date.now()}`,
      role: 'user',
      text: goal.trim(),
      createdAt: new Date().toISOString(),
    });
    runWithApprovals(plan, [], []);
  };

  const handleApproveStep = (stepId: string) => {
    if (!activePlan) return;
    const nextApproved = [...new Set([...approvedStepIds, stepId])];
    setApprovedStepIds(nextApproved);
    runWithApprovals(activePlan, nextApproved, rejectedStepIds);
  };

  const handleRejectStep = (stepId: string) => {
    if (!activePlan) return;
    const nextRejected = [...new Set([...rejectedStepIds, stepId])];
    setRejectedStepIds(nextRejected);
    runWithApprovals(activePlan, approvedStepIds, nextRejected);
  };

  const handleIndexFactsIntoRag = () => {
    const approved = facts.filter((f) => f.approved && f.status !== 'conflict');
    const existingDocIds = new Set(ragChunks.map((c) => c.docId));
    const added: MemoryChunk[] = [];
    for (const f of approved) {
      if (existingDocIds.has(f.id)) continue;
      added.push(
        ...ingestDocumentToChunks({
          docId: f.id,
          text: f.statement,
          sourceLabel: f.citations[0]?.sourceLabel || 'Verified Corpus',
          sourceUrl: f.citations[0]?.url,
          topic: f.topic,
          kind: 'fact',
          approved: true,
        })
      );
    }
    if (added.length > 0) {
      onUpdateRagChunks([...added, ...ragChunks]);
      setMemoryNote(`Indexed ${added.length} new chunk(s) into persistent RAG memory.`);
    } else {
      setMemoryNote('All approved facts are already indexed in RAG memory.');
    }
  };

  const handleAddLongTermMemory = (e: React.FormEvent) => {
    e.preventDefault();
    if (customDocText.trim().length < 10) return;
    const chunks = ingestDocumentToChunks({
      docId: `ltm_${Date.now()}`,
      text: customDocText.trim(),
      sourceLabel: customDocTitle.trim() || 'User Memory',
      topic: customDocTitle.trim() || 'Personal',
      kind: 'long_term_memory',
      approved: true,
    });
    onUpdateRagChunks([...chunks, ...ragChunks]);
    setCustomDocTitle('');
    setCustomDocText('');
    setMemoryNote(`Saved ${chunks.length} user-approved long-term memory chunk(s).`);
  };

  const handleDeleteChunk = (id: string) => {
    onUpdateRagChunks(ragChunks.filter((c) => c.id !== id));
  };

  return (
    <div className="space-y-6">
      <ParallelAgentHub
        sharedWorkerUrl={sharedWorkerUrl}
        sharedWorkerToken={sharedWorkerToken}
        onChangeSharedWorkerUrl={onChangeSharedWorkerUrl}
        onChangeSharedWorkerToken={onChangeSharedWorkerToken}
        savedTextModels={savedTextModels}
        collectedMediaPack={collectedMediaPack}
        onUpdateMediaPack={onUpdateMediaPack}
        onQuickCollectText={onQuickCollectText}
        onSaveMultimodalArtifact={onSaveMultimodalArtifact}
        onOpenMultimodalLab={onOpenMultimodalLab}
      />

      {/* 1. Structured Agent Control Center */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <Bot className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xl font-bold text-slate-900">
                Agent Control Center (Scoped Permissions &amp; Approval Gates)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5 max-w-2xl">
                Deterministic local orchestrator converts goals into tool-validated DAGs with
                specialist agents, explicit human approval for side-effects, and independent QA
                verification.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowToolsDrawer((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            <Wrench className="h-3.5 w-3.5" />
            {showToolsDrawer ? 'Hide Tool Registry' : `Tool Registry (${TOOL_REGISTRY.length})`}
          </button>
        </div>

        <form onSubmit={handlePlanAndRun} className="flex flex-col sm:flex-row gap-2.5">
          <label htmlFor="agent-goal" className="sr-only">
            Goal for agent planner
          </label>
          <input
            id="agent-goal"
            type="text"
            value={goal}
            onChange={(e) => setGoal(e.target.value)}
            placeholder="e.g. calculate 18% of 4500 and save note tax estimate"
            className="flex-1 rounded-lg border border-slate-300 px-4 py-2.5 text-sm text-slate-900"
          />
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-5 py-2.5 text-xs font-semibold text-white hover:bg-blue-700 whitespace-nowrap shrink-0"
          >
            <Play className="h-3.5 w-3.5" />
            Plan &amp; Execute DAG
          </button>
        </form>

        <div className="flex flex-wrap gap-2 text-[11px]">
          {[
            'audit dataset quality and check GPU VRAM fit',
            'calculate 15% of 2400 and add task verify invoice',
            'search solar energy facts in memory and save note summary',
          ].map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => setGoal(preset)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-slate-700 hover:border-blue-400 hover:text-blue-700"
            >
              {preset}
            </button>
          ))}
        </div>

        {showToolsDrawer && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
            {TOOL_REGISTRY.map((t) => (
              <div key={t.id} className="rounded-lg bg-white border border-slate-200 p-3 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-bold text-slate-900">{t.name}</span>
                  <span
                    className={`text-[10px] font-semibold px-1.5 py-0.5 rounded ${
                      t.requiresApproval
                        ? 'bg-amber-100 text-amber-900'
                        : 'bg-emerald-50 text-emerald-700'
                    }`}
                  >
                    {t.requiresApproval ? 'Approval Required' : 'Read/Safe'}
                  </span>
                </div>
                <p className="text-[11px] text-slate-600">{t.description}</p>
                <p className="text-[10px] font-mono text-slate-400">
                  id: {t.id} · timeout: {t.timeoutMs}ms
                </p>
              </div>
            ))}
          </div>
        )}

        {/* Active DAG Execution Trace */}
        {activePlan && (
          <div className="border border-slate-200 rounded-xl overflow-hidden">
            <div className="px-4 py-2.5 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-bold text-slate-900 truncate">
                Plan: {activePlan.goal}
              </span>
              <span className="font-mono font-semibold text-blue-700 uppercase">
                {activePlan.status}
              </span>
            </div>

            <div className="divide-y divide-slate-200">
              {activePlan.steps.map((step, idx) => {
                const agent = SPECIALIST_AGENTS.find((a) => a.id === step.agentId);
                return (
                  <div key={step.id} className="p-4 space-y-2 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="font-mono text-[11px] text-slate-400">#{idx + 1}</span>
                        <span className="font-bold text-slate-900">{step.title}</span>
                        <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-slate-100 text-slate-700">
                          {agent?.name || step.agentId} · {step.toolId}
                        </span>
                      </div>
                      <span
                        className={`text-[10px] font-bold uppercase px-2 py-0.5 rounded ${
                          step.status === 'completed'
                            ? 'bg-emerald-50 text-emerald-700'
                            : step.status === 'awaiting_approval'
                              ? 'bg-amber-100 text-amber-900'
                              : step.status === 'failed' || step.status === 'rejected'
                                ? 'bg-red-50 text-red-700'
                                : 'bg-slate-100 text-slate-600'
                        }`}
                      >
                        {step.status.replace('_', ' ')}
                      </span>
                    </div>

                    {step.status === 'awaiting_approval' && (
                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        <span className="text-[11px] text-amber-900">
                          Side-effect action paused for your approval:
                        </span>
                        <button
                          type="button"
                          onClick={() => handleApproveStep(step.id)}
                          className="inline-flex items-center gap-1 rounded bg-emerald-600 px-3 py-1 text-[11px] font-semibold text-white hover:bg-emerald-700"
                        >
                          <CheckCircle2 className="h-3 w-3" /> Approve &amp; Run
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRejectStep(step.id)}
                          className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-3 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
                        >
                          <XCircle className="h-3 w-3" /> Reject
                        </button>
                      </div>
                    )}

                    {step.outputSummary && (
                      <pre className="rounded-lg bg-slate-50 border border-slate-200 p-2.5 text-[11px] font-mono text-slate-800 whitespace-pre-wrap break-words">
                        {step.outputSummary}
                      </pre>
                    )}

                    {step.error && (
                      <p className="text-[11px] text-red-700 font-medium">{step.error}</p>
                    )}

                    {step.verificationNote && (
                      <p className="text-[11px] text-slate-500 inline-flex items-center gap-1">
                        <ShieldCheck className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
                        {step.verificationNote}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* 2. Persistent Hybrid RAG & Memory */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-blue-600 text-white flex items-center justify-center shrink-0">
              <Database className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-lg font-bold text-slate-900">
                Hybrid RAG &amp; Memory ({ragChunks.length} chunks in IndexedDB)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Uses BM25 + TF-IDF + Unicode char 3-gram cosine retrieval (Hindi/English safe,
                zero paid vector DB required). Distinct from neural dense embeddings.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleIndexFactsIntoRag}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
          >
            <Plus className="h-3.5 w-3.5" />
            Index Approved Corpus
          </button>
        </div>

        {memoryNote && (
          <p role="status" className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-3.5 py-2">
            {memoryNote}
          </p>
        )}

        {/* Retrieval Search */}
        <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5 text-xs">
          <div className="sm:col-span-8 relative">
            <Search className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="search"
              value={ragQuery}
              onChange={(e) => setRagQuery(e.target.value)}
              placeholder="Search memory in English, Hindi, or Hinglish..."
              className="w-full rounded-lg border border-slate-300 pl-8 pr-3 py-2 text-xs"
            />
          </div>
          <div className="sm:col-span-4">
            <select
              value={ragKindFilter}
              onChange={(e) => setRagKindFilter(e.target.value as MemoryChunk['kind'] | 'all')}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
            >
              <option value="all">All Memory Types</option>
              <option value="fact">Verified Corpus Facts</option>
              <option value="long_term_memory">Long-Term User Memory</option>
              <option value="document">Uploaded Documents</option>
            </select>
          </div>
        </div>

        {ragHits.length > 0 ? (
          <div className="space-y-2">
            {ragHits.map((hit) => (
              <div
                key={hit.chunk.id}
                className="rounded-lg border border-slate-200 bg-slate-50 p-3 flex items-start justify-between gap-3 text-xs"
              >
                <div className="space-y-1 min-w-0">
                  <p className="text-slate-900 leading-relaxed">{hit.chunk.text}</p>
                  <p className="text-[11px] text-slate-500 tabular-nums">
                    Score <strong className="text-blue-700">{hit.score.toFixed(2)}</strong> ·{' '}
                    {hit.chunk.sourceLabel} · {hit.chunk.topic} ·{' '}
                    <span className="font-mono">{hit.chunk.kind}</span>
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => handleDeleteChunk(hit.chunk.id)}
                  aria-label="Delete memory chunk"
                  className="p-1 text-slate-400 hover:text-red-600 shrink-0"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        ) : (
          <p className="text-xs text-slate-500 border border-dashed border-slate-200 rounded-lg py-5 text-center">
            {ragChunks.length === 0
              ? 'Click "Index Approved Corpus" or add a custom long-term memory below.'
              : 'No matching chunks found for this query.'}
          </p>
        )}

        {/* User-Approved Long-Term Memory Form */}
        <form onSubmit={handleAddLongTermMemory} className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-2.5 text-xs">
          <p className="font-bold text-slate-900">Add User-Approved Long-Term Memory</p>
          <input
            type="text"
            value={customDocTitle}
            onChange={(e) => setCustomDocTitle(e.target.value)}
            placeholder="Title / Topic (e.g. Project Goal)"
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
          />
          <textarea
            rows={2}
            value={customDocText}
            onChange={(e) => setCustomDocText(e.target.value)}
            placeholder="Store durable facts, preferences, or notes for RAG retrieval..."
            className="w-full rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
          />
          <button
            type="submit"
            disabled={customDocText.trim().length < 10}
            className="rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
          >
            Save to Persistent Memory
          </button>
        </form>

        {/* Recent Conversation Memory */}
        {conversationMemory.length > 0 && (
          <div className="border-t border-slate-200 pt-3 space-y-1.5">
            <p className="text-xs font-bold text-slate-700">
              Recent Agent Conversation Log ({conversationMemory.length})
            </p>
            <div className="max-h-36 overflow-y-auto space-y-1 text-[11px]">
              {conversationMemory.slice(0, 12).map((t) => (
                <p key={t.id} className="text-slate-600">
                  <strong className="uppercase text-slate-800">{t.role}:</strong> {t.text}
                </p>
              ))}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
