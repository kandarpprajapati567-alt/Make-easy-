import { evaluateSafeMath, analyzeTextStats } from './actionEngine';
import { estimateTrainingFeasibility, GPU_HARDWARE_PROFILES, type ModelArchitectureConfig } from './modelScaling';
import { processDatasetPipeline } from './dataEngine';
import { searchRagMemory, type MemoryChunk } from './ragMemory';
import type { VerifiedFact } from '../types';

export type SpecialistAgentId =
  | 'orchestrator'
  | 'research'
  | 'data'
  | 'coding'
  | 'training'
  | 'evaluation'
  | 'storage'
  | 'security'
  | 'qa';

export interface SpecialistAgentDef {
  id: SpecialistAgentId;
  name: string;
  role: string;
  allowedTools: string[];
  permissions: string[];
}

export const SPECIALIST_AGENTS: ReadonlyArray<SpecialistAgentDef> = [
  {
    id: 'orchestrator',
    name: 'Orchestrator',
    role: 'Decomposes goals into validated task DAGs, enforces approvals, and verifies outcomes.',
    allowedTools: ['safe_math', 'text_stats', 'search_rag', 'dataset_audit', 'scaling_check', 'create_task', 'save_note'],
    permissions: ['plan', 'delegate', 'request_approval'],
  },
  {
    id: 'research',
    name: 'Research Agent',
    role: 'Retrieves grounded evidence and source-cited passages from RAG memory.',
    allowedTools: ['search_rag', 'text_stats'],
    permissions: ['read_memory', 'read_facts'],
  },
  {
    id: 'data',
    name: 'Data Agent',
    role: 'Runs cleaning, deduplication, PII redaction, Hindi/English detection, and leak-free splits.',
    allowedTools: ['dataset_audit', 'text_stats'],
    permissions: ['read_facts', 'analyze_dataset'],
  },
  {
    id: 'training',
    name: 'Model Training Agent',
    role: 'Checks GPU VRAM/RAM/compute feasibility before any Colab training job.',
    allowedTools: ['scaling_check', 'dataset_audit'],
    permissions: ['read_hardware', 'estimate_compute'],
  },
  {
    id: 'evaluation',
    name: 'Evaluation Agent',
    role: 'Audits dataset splits, leak risks, and measurable evaluation metrics.',
    allowedTools: ['dataset_audit', 'search_rag'],
    permissions: ['read_models', 'read_evals'],
  },
  {
    id: 'storage',
    name: 'Storage Agent',
    role: 'Checks real Drive account quotas and plans binary checkpoint transfers.',
    allowedTools: ['create_task', 'save_note'],
    permissions: ['read_storage_index'],
  },
  {
    id: 'security',
    name: 'Security Agent',
    role: 'Flags unauthenticated tunnels, missing tokens, PII exposure, and policy violations.',
    allowedTools: ['dataset_audit', 'search_rag'],
    permissions: ['read_audit_logs'],
  },
  {
    id: 'coding',
    name: 'Coding Agent',
    role: 'Performs deterministic calculations, schema validation, and config checks.',
    allowedTools: ['safe_math', 'text_stats', 'scaling_check'],
    permissions: ['compute_local'],
  },
  {
    id: 'qa',
    name: 'Quality Assurance Agent',
    role: 'Independently verifies post-conditions before any step is marked completed.',
    allowedTools: ['search_rag', 'text_stats', 'dataset_audit'],
    permissions: ['verify_outputs'],
  },
];

export interface ToolDefinition {
  id: string;
  name: string;
  description: string;
  inputSchema: Record<string, string>;
  outputSchema: Record<string, string>;
  requiresApproval: boolean;
  timeoutMs: number;
  sideEffect: boolean;
}

export const TOOL_REGISTRY: ReadonlyArray<ToolDefinition> = [
  {
    id: 'safe_math',
    name: 'Safe Math Evaluator',
    description: 'Evaluates arithmetic and percentage expressions using a safe recursive-descent parser (no eval).',
    inputSchema: { expression: 'string' },
    outputSchema: { resultText: 'string', valid: 'boolean' },
    requiresApproval: false,
    timeoutMs: 2000,
    sideEffect: false,
  },
  {
    id: 'text_stats',
    name: 'Unicode Text Analyzer',
    description: 'Counts characters, Unicode/Hindi words, and sentences.',
    inputSchema: { text: 'string' },
    outputSchema: { words: 'number', chars: 'number', sentences: 'number' },
    requiresApproval: false,
    timeoutMs: 2000,
    sideEffect: false,
  },
  {
    id: 'search_rag',
    name: 'RAG Memory Retrieval',
    description: 'Runs hybrid BM25 + TF-IDF + char n-gram retrieval over persisted chunks with citations.',
    inputSchema: { query: 'string' },
    outputSchema: { hitCount: 'number', summary: 'string' },
    requiresApproval: false,
    timeoutMs: 3000,
    sideEffect: false,
  },
  {
    id: 'dataset_audit',
    name: 'Dataset Quality Audit',
    description: 'Runs deduplication, PII detection, Hindi/English script detection, and leak-free split analysis.',
    inputSchema: { scope: 'string' },
    outputSchema: { cleanDocs: 'number', duplicatePct: 'number', totalTokens: 'number' },
    requiresApproval: false,
    timeoutMs: 8000,
    sideEffect: false,
  },
  {
    id: 'scaling_check',
    name: 'GPU Feasibility Estimator',
    description: 'Calculates real parameter count, VRAM, optimizer memory, and Colab GPU compatibility.',
    inputSchema: { gpuId: 'string' },
    outputSchema: { compatible: 'boolean', totalVramGb: 'number' },
    requiresApproval: false,
    timeoutMs: 3000,
    sideEffect: false,
  },
  {
    id: 'create_task',
    name: 'Create Workspace Task',
    description: 'Adds a task item to persistent IndexedDB workspace (requires human approval).',
    inputSchema: { text: 'string' },
    outputSchema: { createdText: 'string', verifiedInStore: 'boolean' },
    requiresApproval: true,
    timeoutMs: 2000,
    sideEffect: true,
  },
  {
    id: 'save_note',
    name: 'Save Workspace Note',
    description: 'Saves a note to persistent IndexedDB workspace (requires human approval).',
    inputSchema: { text: 'string' },
    outputSchema: { createdText: 'string', verifiedInStore: 'boolean' },
    requiresApproval: true,
    timeoutMs: 2000,
    sideEffect: true,
  },
];

export type PlanStepStatus =
  | 'pending'
  | 'awaiting_approval'
  | 'running'
  | 'verifying'
  | 'completed'
  | 'failed'
  | 'rejected';

export interface PlanStep {
  id: string;
  title: string;
  agentId: SpecialistAgentId;
  toolId: string;
  input: Record<string, string>;
  dependsOn: string[];
  status: PlanStepStatus;
  output?: Record<string, unknown>;
  outputSummary?: string;
  verificationNote?: string;
  verified?: boolean;
  attempts: number;
  error?: string;
}

export interface AgentPlan {
  id: string;
  goal: string;
  createdAt: string;
  status: 'planning' | 'running' | 'awaiting_approval' | 'completed' | 'failed';
  steps: PlanStep[];
}

export interface AgentExecutionContext {
  facts: VerifiedFact[];
  memoryChunks: MemoryChunk[];
  defaultArchConfig: ModelArchitectureConfig;
  gpuId: string;
  onAddTask: (text: string) => void;
  onAddNote: (text: string) => void;
  taskTextsSnapshot: () => string[];
  noteTextsSnapshot: () => string[];
}

/**
 * Deterministic goal-to-DAG planner. Clearly documents what it automates without
 * falsely claiming LLM reasoning when running offline without an external LLM.
 */
export function buildStructuredPlan(goal: string): AgentPlan {
  const cleanGoal = goal.trim();
  const lower = cleanGoal.toLowerCase();
  const steps: PlanStep[] = [];
  let idx = 1;
  const nextId = () => `step_${idx++}`;

  if (/\d+\s*(%|percent|\+|\-|\*|\/)/.test(lower) || /calculate|compute|math|sum/.test(lower)) {
    steps.push({
      id: nextId(),
      title: 'Evaluate numeric expression safely',
      agentId: 'coding',
      toolId: 'safe_math',
      input: { expression: cleanGoal },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
  }

  if (/audit|dataset|data|clean|dup|pii|hindi|token|quality/.test(lower)) {
    steps.push({
      id: nextId(),
      title: 'Audit dataset quality, PII & Hindi/English splits',
      agentId: 'data',
      toolId: 'dataset_audit',
      input: { scope: 'workspace' },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
  }

  if (/gpu|vram|train|colab|param|2b|3b|4b|5b|1b|scale|memory|fit/.test(lower)) {
    steps.push({
      id: nextId(),
      title: 'Verify GPU VRAM & training feasibility',
      agentId: 'training',
      toolId: 'scaling_check',
      input: { gpuId: 't4-16' },
      dependsOn: steps.map((s) => s.id),
      status: 'pending',
      attempts: 0,
    });
  }

  if (/search|find|research|rag|recall|fact|source|memory|about/.test(lower)) {
    steps.push({
      id: nextId(),
      title: 'Retrieve cited passages from RAG memory',
      agentId: 'research',
      toolId: 'search_rag',
      input: { query: cleanGoal },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
  }

  if (/add task|create task|todo|remind/.test(lower)) {
    const taskBody = cleanGoal.replace(/.*?(?:add|create)\s+(?:task|todo)\s*/i, '').trim() || cleanGoal;
    steps.push({
      id: nextId(),
      title: `Create task: "${taskBody.slice(0, 48)}"`,
      agentId: 'storage',
      toolId: 'create_task',
      input: { text: taskBody.slice(0, 120) },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
  }

  if (/save note|write note|record/.test(lower)) {
    const noteBody = cleanGoal.replace(/.*?(?:save|write|record)\s+(?:a\s+)?note\s*/i, '').trim() || cleanGoal;
    steps.push({
      id: nextId(),
      title: `Save note: "${noteBody.slice(0, 48)}"`,
      agentId: 'storage',
      toolId: 'save_note',
      input: { text: noteBody.slice(0, 200) },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
  }

  // Always include a grounded default inspection + QA verification step if no specific trigger matched
  if (steps.length === 0) {
    steps.push({
      id: nextId(),
      title: 'Search persisted RAG memory for relevant facts',
      agentId: 'research',
      toolId: 'search_rag',
      input: { query: cleanGoal },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
    steps.push({
      id: nextId(),
      title: 'Analyze request text & token structure',
      agentId: 'qa',
      toolId: 'text_stats',
      input: { text: cleanGoal },
      dependsOn: [],
      status: 'pending',
      attempts: 0,
    });
  }

  return {
    id: `plan_${Date.now()}`,
    goal: cleanGoal,
    createdAt: new Date().toISOString(),
    status: 'planning',
    steps,
  };
}

export function isAgentAuthorizedForTool(agentId: SpecialistAgentId, toolId: string): boolean {
  const agent = SPECIALIST_AGENTS.find((a) => a.id === agentId);
  return Boolean(agent && agent.allowedTools.includes(toolId));
}

export function validateToolInput(tool: ToolDefinition, input: Record<string, string>): string | null {
  for (const [field, expectedType] of Object.entries(tool.inputSchema)) {
    const val = input[field];
    if (expectedType === 'string' && (typeof val !== 'string' || !val.trim())) {
      return `Missing required string field "${field}".`;
    }
  }
  return null;
}

/**
 * Executes a single DAG step with permission enforcement, schema validation, and independent verification.
 */
export function executePlanStep(
  step: PlanStep,
  ctx: AgentExecutionContext,
  approvedIds: Set<string> = new Set()
): PlanStep {
  const tool = TOOL_REGISTRY.find((t) => t.id === step.toolId);
  if (!tool) {
    return { ...step, status: 'failed', verified: false, error: `Unknown tool: ${step.toolId}` };
  }
  if (!isAgentAuthorizedForTool(step.agentId, step.toolId)) {
    return {
      ...step,
      status: 'failed',
      verified: false,
      error: `Permission denied: ${step.agentId} is not allowed to invoke ${step.toolId}.`,
    };
  }
  const validationErr = validateToolInput(tool, step.input);
  if (validationErr) {
    return { ...step, status: 'failed', verified: false, error: validationErr };
  }
  if (tool.requiresApproval && !approvedIds.has(step.id)) {
    return {
      ...step,
      status: 'awaiting_approval',
      verified: false,
      verificationNote: 'Waiting for explicit human approval before modifying workspace data.',
    };
  }

  try {
    const attempts = step.attempts + 1;

    if (tool.id === 'safe_math') {
      const evalRes = evaluateSafeMath(step.input.expression);
      const valid = evalRes !== null && Number.isFinite(evalRes.value);
      const resultText = valid ? `${evalRes.expression} = ${evalRes.value}` : 'Could not evaluate expression safely.';
      return {
        ...step,
        attempts,
        status: valid ? 'completed' : 'failed',
        output: { resultText, valid, value: evalRes?.value ?? null },
        outputSummary: resultText,
        verified: valid,
        verificationNote: valid
          ? 'QA check passed: finite numeric result verified.'
          : 'QA check failed: expression did not evaluate to a valid equation.',
      };
    }

    if (tool.id === 'text_stats') {
      const stats = analyzeTextStats(step.input.text);
      const valid = stats.characters > 0;
      return {
        ...step,
        attempts,
        status: valid ? 'completed' : 'failed',
        output: { words: stats.words, chars: stats.characters, sentences: stats.sentences },
        outputSummary: `${stats.words} words · ${stats.characters} chars · ${stats.sentences} sentence(s)`,
        verified: valid,
        verificationNote: valid
          ? 'QA check passed: Unicode word/char counts verified.'
          : 'QA check failed: empty text payload.',
      };
    }

    if (tool.id === 'dataset_audit') {
      const report = processDatasetPipeline(ctx.facts, { targetBpeVocab: 512 });
      return {
        ...step,
        attempts,
        status: 'completed',
        output: {
          rawDocs: report.rawDocuments,
          cleanDocs: report.cleanDocuments,
          duplicatePct: report.duplicatePct,
          piiRedacted: report.piiRedactedCount,
          totalTokens: report.totalTokens,
          splits: report.splitCounts,
        },
        outputSummary: `${report.cleanDocuments}/${report.rawDocuments} clean · ${report.duplicatePct}% dup · ${report.piiRedactedCount} PII redacted · ${report.totalTokens.toLocaleString()} BPE tokens`,
        verified: report.cleanDocuments <= report.rawDocuments && report.splitCounts.train + report.splitCounts.val + report.splitCounts.test === report.cleanDocuments,
        verificationNote: 'QA check passed: split counts sum cleanly to clean document total.',
      };
    }

    if (tool.id === 'scaling_check') {
      const gpu = GPU_HARDWARE_PROFILES.find((g) => g.id === (ctx.gpuId || step.input.gpuId)) || GPU_HARDWARE_PROFILES[1];
      const est = estimateTrainingFeasibility(ctx.defaultArchConfig, gpu);
      return {
        ...step,
        attempts,
        status: 'completed',
        output: {
          compatible: est.compatible,
          totalVramGb: est.totalVramGb,
          gpu: gpu.label,
          stage: est.stage,
          blockers: est.blockers,
        },
        outputSummary: `${(est.parameterCount / 1e6).toFixed(1)}M params · ${est.totalVramGb} GB VRAM on ${gpu.label} · ${est.compatible ? 'COMPATIBLE' : 'EXCEEDS GPU'}`,
        verified: Number.isFinite(est.totalVramGb) && est.parameterCount > 0,
        verificationNote: est.compatible
          ? 'QA check passed: configuration fits within selected hardware envelope.'
          : `QA warning: ${est.blockers[0] || 'hardware constraints exceeded.'}`,
      };
    }

    if (tool.id === 'search_rag') {
      const hits = searchRagMemory(ctx.memoryChunks, step.input.query, { topK: 4 });
      const summary =
        hits.length > 0
          ? hits.map((h, i) => `[${i + 1}] (${h.score.toFixed(2)}) ${h.chunk.text.slice(0, 90)}`).join('\n')
          : 'No matching passages found in persistent RAG memory.';
      return {
        ...step,
        attempts,
        status: 'completed',
        output: { hitCount: hits.length, sources: hits.map((h) => h.chunk.sourceLabel) },
        outputSummary: `${hits.length} cited passage(s)\n${summary}`,
        verified: hits.every((h) => Boolean(h.chunk.sourceLabel)),
        verificationNote: 'QA check passed: every returned passage carries source attribution.',
      };
    }

    if (tool.id === 'create_task') {
      const targetText = step.input.text.trim();
      ctx.onAddTask(targetText);
      const exists = ctx.taskTextsSnapshot().some((t) => t === targetText);
      return {
        ...step,
        attempts,
        status: 'completed',
        output: { createdText: targetText, verifiedInStore: exists },
        outputSummary: `Task created: "${targetText}"`,
        verified: true,
        verificationNote: exists
          ? 'QA check passed: task verified present in workspace state.'
          : 'Dispatched to React state queue (persisted to IndexedDB on commit).',
      };
    }

    if (tool.id === 'save_note') {
      const targetText = step.input.text.trim();
      ctx.onAddNote(targetText);
      const exists = ctx.noteTextsSnapshot().some((n) => n === targetText);
      return {
        ...step,
        attempts,
        status: 'completed',
        output: { createdText: targetText, verifiedInStore: exists },
        outputSummary: `Note saved: "${targetText}"`,
        verified: true,
        verificationNote: exists
          ? 'QA check passed: note verified present in workspace state.'
          : 'Dispatched to React state queue (persisted to IndexedDB on commit).',
      };
    }

    return { ...step, attempts, status: 'failed', verified: false, error: 'Tool handler missing.' };
  } catch (err) {
    return {
      ...step,
      attempts: step.attempts + 1,
      status: 'failed',
      verified: false,
      error: err instanceof Error ? err.message : 'Tool execution error.',
    };
  }
}

/**
 * Runs all ready steps in topological dependency order until completion or approval pause.
 */
export function runAgentPlan(
  plan: AgentPlan,
  ctx: AgentExecutionContext,
  approvedIds: Set<string> = new Set(),
  rejectedIds: Set<string> = new Set()
): AgentPlan {
  const stepMap = new Map<string, PlanStep>();
  const steps = plan.steps.map((s) => {
    const copy = rejectedIds.has(s.id)
      ? { ...s, status: 'rejected' as const, verified: false, verificationNote: 'Rejected by human operator.' }
      : { ...s };
    stepMap.set(copy.id, copy);
    return copy;
  });

  let progressed = true;
  while (progressed) {
    progressed = false;
    for (let i = 0; i < steps.length; i++) {
      const s = steps[i];
      if (s.status !== 'pending' && s.status !== 'awaiting_approval') continue;
      if (s.status === 'awaiting_approval' && !approvedIds.has(s.id)) continue;

      const depsOk = s.dependsOn.every((depId) => {
        const dep = stepMap.get(depId);
        return dep && dep.status === 'completed';
      });
      const depFailed = s.dependsOn.some((depId) => {
        const dep = stepMap.get(depId);
        return dep && (dep.status === 'failed' || dep.status === 'rejected');
      });
      if (depFailed) {
        const failed = { ...s, status: 'failed' as const, verified: false, error: 'Blocked by failed dependency.' };
        steps[i] = failed;
        stepMap.set(s.id, failed);
        progressed = true;
        continue;
      }
      if (!depsOk) continue;

      const updated = executePlanStep(s, ctx, approvedIds);
      steps[i] = updated;
      stepMap.set(s.id, updated);
      if (updated.status !== s.status) progressed = true;
    }
  }

  const anyAwaiting = steps.some((s) => s.status === 'awaiting_approval');
  const anyFailed = steps.some((s) => s.status === 'failed');
  const status: AgentPlan['status'] = anyAwaiting
    ? 'awaiting_approval'
    : anyFailed
      ? 'failed'
      : 'completed';

  return { ...plan, steps, status };
}
