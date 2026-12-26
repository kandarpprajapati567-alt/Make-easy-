import type {
  AllocationStrategy,
  DatasetShard,
  SavedModel,
  StorageAccount,
  VerifiedFact,
} from '../types';
import type {
  ActionLogEntry,
  SavedActionModel,
  WorkspaceNote,
  WorkspaceTask,
} from './actionEngine';
import type { CloudFileIndexEntry } from './googleDrive';
import type { MemoryChunk, ConversationTurn } from './ragMemory';
import type { ModelRegistryEntry } from './evalLab';
import type { AuditLogEntry } from './security';
import type { AgentPlan } from './agentPlatform';
import type { ExperimentRun } from './experimentTracker';
import type { DatasetShardManifest } from './autoShard';
import type { ModelBackupRecord } from './mirrorBackup';
import type { PhasedTrainingPlan } from './phasedTrainingEngine';
import type {
  ImprovementCycleRecord,
  PreservedModelSnapshot,
} from './continuousImprovementEngine';
import type { UnifiedCreationRun } from './unifiedCreationEngine';

const DB_NAME = 'modelfoundry_db_v1';
const DB_VERSION = 1;
const STORE_KV = 'state';

export interface PersistedMultimodalItem {
  id: string;
  name: string;
  schema: string;
  summary: string;
  createdAt: string;
  payload: string;
}

export interface PersistedMultimodalArtifacts {
  image: PersistedMultimodalItem[];
  audio: PersistedMultimodalItem[];
  video: PersistedMultimodalItem[];
  multimodal: PersistedMultimodalItem[];
}

export const EMPTY_MULTIMODAL_ARTIFACTS = (): PersistedMultimodalArtifacts => ({
  image: [],
  audio: [],
  video: [],
  multimodal: [],
});

export interface PersistedWorkspace {
  accounts: StorageAccount[];
  strategy: AllocationStrategy;
  shards: DatasetShard[];
  facts: VerifiedFact[];
  models: SavedModel[];
  actionModels?: SavedActionModel[];
  tasks?: WorkspaceTask[];
  notes?: WorkspaceNote[];
  actionLogs?: ActionLogEntry[];
  cloudFileIndex?: CloudFileIndexEntry[];
  ragChunks?: MemoryChunk[];
  conversationMemory?: ConversationTurn[];
  modelRegistry?: ModelRegistryEntry[];
  auditLogs?: AuditLogEntry[];
  agentPlans?: AgentPlan[];
  experiments?: ExperimentRun[];
  datasetManifests?: DatasetShardManifest[];
  modelBackups?: ModelBackupRecord[];
  multimodalArtifacts?: PersistedMultimodalArtifacts;
  bpeTokenizerArtifact?: string | null;
  phasedPlans?: PhasedTrainingPlan[];
  improvementHistory?: ImprovementCycleRecord[];
  modelSnapshots?: PreservedModelSnapshot[];
  unifiedCreationRuns?: UnifiedCreationRun[];
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB unavailable'));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_KV)) {
        db.createObjectStore(STORE_KV);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error('Failed to open IndexedDB'));
  });
}

async function idbGet<T>(key: string): Promise<T | null> {
  try {
    const db = await openDb();
    return await new Promise<T | null>((resolve, reject) => {
      const tx = db.transaction(STORE_KV, 'readonly');
      const store = tx.objectStore(STORE_KV);
      const req = store.get(key);
      req.onsuccess = () => resolve((req.result as T) ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

async function idbSet<T>(key: string, value: T): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_KV, 'readwrite');
      const store = tx.objectStore(STORE_KV);
      const req = store.put(value, key);
      req.onsuccess = () => resolve();
      req.onerror = () => reject(req.error);
    });
  } catch {
    // Fallback to localStorage for compact metadata if IndexedDB is blocked
    try {
      localStorage.setItem(`${DB_NAME}:${key}`, JSON.stringify(value));
    } catch {
      // Ignore quota errors on fallback
    }
  }
}

export async function loadWorkspaceState(): Promise<PersistedWorkspace | null> {
  const normalize = (ws: PersistedWorkspace): PersistedWorkspace => {
    const rawStrat = ws.strategy as string | undefined;
    return {
      ...ws,
      strategy: rawStrat === 'fill-primary' ? 'fill-primary' : 'auto-shard',
    };
  };

  const fromIdb = await idbGet<PersistedWorkspace>('workspace');
  if (fromIdb && Array.isArray(fromIdb.accounts)) return normalize(fromIdb);

  try {
    const raw = localStorage.getItem(`${DB_NAME}:workspace`);
    if (raw) {
      const parsed = JSON.parse(raw) as PersistedWorkspace;
      if (Array.isArray(parsed.accounts)) return normalize(parsed);
    }
  } catch {
    // ignore malformed fallback
  }
  return null;
}

export async function saveWorkspaceState(state: PersistedWorkspace): Promise<void> {
  await idbSet('workspace', state);
}

/**
 * Selects which cloud storage account receives the next dataset shard or model checkpoint.
 */
export function pickTargetAccount(
  accounts: StorageAccount[],
  strategy: AllocationStrategy,
  shards: DatasetShard[],
  models: SavedModel[]
): StorageAccount | undefined {
  const active = accounts.filter((a) => a.connected);
  const pool = active.length > 0 ? active : accounts;
  if (pool.length === 0) return undefined;

  if (strategy === 'fill-primary') {
    return pool.find((a) => a.usedGb < a.capacityGb * 0.95) ?? pool[0];
  }

  // Auto-shard selects the account with lowest tracked item bytes first to balance evenly
  const usageBytes = new Map<string, number>();
  for (const a of pool) usageBytes.set(a.id, 0);
  for (const s of shards) {
    usageBytes.set(s.accountId, (usageBytes.get(s.accountId) ?? 0) + s.sizeBytes);
  }
  for (const m of models) {
    usageBytes.set(m.assignedAccountId, (usageBytes.get(m.assignedAccountId) ?? 0) + m.sizeBytes);
  }

  return [...pool].sort(
    (a, b) => (usageBytes.get(a.id) ?? 0) - (usageBytes.get(b.id) ?? 0)
  )[0];
}
