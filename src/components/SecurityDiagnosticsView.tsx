import { useEffect, useState } from 'react';
import {
  Activity,
  CheckCircle2,
  Download,
  Gauge,
  RefreshCw,
  ShieldCheck,
  Upload,
} from 'lucide-react';
import type { VerifiedFact } from '../types';
import type { AuditLogEntry } from '../lib/security';
import { processDatasetPipeline } from '../lib/dataEngine';
import { trainBpeTokenizer, BpeTokenizer } from '../lib/bpeTokenizer';
import { searchRagMemory, type MemoryChunk } from '../lib/ragMemory';
import { downloadTextFile } from '../lib/exporters';

interface DiagnosticsResponse {
  ok: boolean;
  nodeVersion: string;
  uptimeSec: number;
  webSearchConfigured: boolean;
  rateLimits: {
    collectPerMin: number;
    crossVerifyPerMin: number;
    maxBodyBytes: string;
    maxUpstreamBytes: number;
  };
  persistenceMode: string;
  cloudDbConfigured: boolean;
}

interface SecurityDiagnosticsViewProps {
  facts: VerifiedFact[];
  ragChunks: MemoryChunk[];
  auditLogs: AuditLogEntry[];
  onExportWorkspaceBackup: () => string;
  onRestoreWorkspaceBackup: (json: string) => void;
}

interface BenchmarkResult {
  name: string;
  measuredMs: number;
  detail: string;
}

export function SecurityDiagnosticsView({
  facts,
  ragChunks,
  auditLogs,
  onExportWorkspaceBackup,
  onRestoreWorkspaceBackup,
}: SecurityDiagnosticsViewProps) {
  const [diag, setDiag] = useState<DiagnosticsResponse | null>(null);
  const [diagErr, setDiagErr] = useState<string | null>(null);
  const [loadingDiag, setLoadingDiag] = useState(false);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResult[]>([]);
  const [restoreMsg, setRestoreMsg] = useState<string | null>(null);

  const loadDiagnostics = async () => {
    setLoadingDiag(true);
    setDiagErr(null);
    try {
      const res = await fetch('/api/diagnostics');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as DiagnosticsResponse;
      setDiag(data);
    } catch (err) {
      setDiagErr(err instanceof Error ? err.message : 'Diagnostics endpoint unavailable.');
    } finally {
      setLoadingDiag(false);
    }
  };

  useEffect(() => {
    void loadDiagnostics();
  }, []);

  const runRealBenchmarks = () => {
    const out: BenchmarkResult[] = [];

    const t0 = performance.now();
    const ds = processDatasetPipeline(facts, { targetBpeVocab: 512 });
    const t1 = performance.now();
    out.push({
      name: 'Data Cleaning + Dedup + PII + Split',
      measuredMs: Number((t1 - t0).toFixed(2)),
      detail: `${ds.cleanDocuments}/${ds.rawDocuments} docs · ${ds.totalTokens} BPE tokens`,
    });

    const t2 = performance.now();
    const art = trainBpeTokenizer(
      facts.map((f) => f.statement),
      512
    );
    const tok = new BpeTokenizer(art);
    const ids = tok.encode('सौर ऊर्जा Solar energy test benchmark 2026', { addBos: true, addEos: true });
    tok.decode(ids);
    const t3 = performance.now();
    out.push({
      name: 'Multilingual BPE Train + Encode/Decode',
      measuredMs: Number((t3 - t2).toFixed(2)),
      detail: `vocab ${art.vocabSize} · fingerprint ${art.fingerprint}`,
    });

    const t4 = performance.now();
    const hits = searchRagMemory(ragChunks, 'solar energy clean power', { topK: 5 });
    const t5 = performance.now();
    out.push({
      name: 'Hybrid RAG Retrieval (BM25 + Char 3-gram)',
      measuredMs: Number((t5 - t4).toFixed(2)),
      detail: `${hits.length} hits over ${ragChunks.length} persisted chunks`,
    });

    setBenchmarks(out);
  };

  const securityChecks = [
    { label: 'Colab Worker Bearer Token Auth', detail: 'CSPRNG mf_ token verified via hmac.compare_digest' },
    { label: 'Strict Worker CORS Allowlist', detail: 'Wildcard origins removed; only AI Studio & localhost allowed' },
    { label: 'HuggingFace Base Model Allowlist', detail: 'Prevents arbitrary remote code/model execution on Colab' },
    { label: 'Single-GPU Concurrency Mutex', detail: 'Rejects overlapping training jobs (HTTP 409) & caps history' },
    { label: 'In-Memory Dual Drive OAuth Tokens', detail: 'Account A & B tokens never written to localStorage/IndexedDB' },
    { label: 'Express SSRF & Rate Limit Hardening', detail: 'Private IP blocking, 2 MB upstream cap, per-IP throttling' },
    { label: 'XSS & Unicode Export Escaping', detail: 'HTML-escaped agent outputs, JSON U+2028/U+2029 escaped' },
    { label: 'Dataset PII Redaction', detail: 'Flags/masks API keys, emails, phone & 12-digit ID numbers' },
  ];

  return (
    <div className="space-y-6">
      {/* 1. Live Server Diagnostics */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="h-10 w-10 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <Activity className="h-5 w-5" aria-hidden="true" />
            </span>
            <div>
              <h2 className="text-xl font-bold text-slate-900">
                Security, Diagnostics &amp; Real Benchmarks
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Live server status (secrets never exposed), security checklist, real{' '}
                <code>performance.now()</code> timings, and workspace backup export/restore.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={loadDiagnostics}
            disabled={loadingDiag}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingDiag ? 'animate-spin' : ''}`} />
            Refresh Status
          </button>
        </div>

        {diagErr && (
          <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
            Diagnostics error: {diagErr}
          </p>
        )}

        {diag && (
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs tabular-nums">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Server Runtime</p>
              <p className="text-sm font-bold font-mono text-slate-900 mt-0.5">
                Node {diag.nodeVersion} · up {diag.uptimeSec}s
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Persistence Mode</p>
              <p className="text-xs font-bold text-slate-900 mt-0.5 break-words">
                IndexedDB + Google Drive
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Collect / Verify Limits</p>
              <p className="text-sm font-bold font-mono text-slate-900 mt-0.5">
                {diag.rateLimits.collectPerMin}/m · {diag.rateLimits.crossVerifyPerMin}/m
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-[11px] text-slate-500">Upstream Cap / Web AI</p>
              <p className="text-sm font-bold text-slate-900 mt-0.5">
                {(diag.rateLimits.maxUpstreamBytes / (1024 * 1024)).toFixed(0)} MB ·{' '}
                {diag.webSearchConfigured ? 'Configured' : 'Not set'}
              </p>
            </div>
          </div>
        )}
      </section>

      {/* 2. Security Checklist */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-3">
        <h3 className="text-base font-bold text-slate-900 flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-emerald-600" /> Active Security Controls
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
          {securityChecks.map((chk) => (
            <div
              key={chk.label}
              className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 flex items-start gap-2.5"
            >
              <CheckCircle2 className="h-4 w-4 text-emerald-600 mt-0.5 shrink-0" />
              <div>
                <p className="font-semibold text-slate-900">{chk.label}</p>
                <p className="text-[11px] text-slate-600 mt-0.5">{chk.detail}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 3. Measured Benchmarks + Backup/Restore */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900 flex items-center gap-1.5">
                <Gauge className="h-4 w-4 text-blue-600" /> Measured Browser Benchmarks
              </h3>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Real client-side <code>performance.now()</code> timings on your current workspace
                data (no fake multipliers).
              </p>
            </div>
            <button
              type="button"
              onClick={runRealBenchmarks}
              className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 whitespace-nowrap"
            >
              Run Benchmark
            </button>
          </div>

          {benchmarks.length === 0 ? (
            <p className="text-xs text-slate-500 py-4 text-center border border-dashed border-slate-200 rounded-lg">
              Click <strong>Run Benchmark</strong> to measure actual execution times in this browser.
            </p>
          ) : (
            <div className="divide-y divide-slate-200 text-xs">
              {benchmarks.map((b) => (
                <div key={b.name} className="py-2.5 flex items-center justify-between gap-3">
                  <div>
                    <p className="font-semibold text-slate-900">{b.name}</p>
                    <p className="text-[11px] text-slate-500">{b.detail}</p>
                  </div>
                  <span className="font-mono font-bold tabular-nums text-blue-700 shrink-0">
                    {b.measuredMs} ms
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>

        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 space-y-3 text-xs">
          <h3 className="text-sm font-bold text-slate-900">Workspace Metadata Backup</h3>
          <p className="text-[11px] text-slate-600">
            Export or restore your IndexedDB workspace metadata (corpus, registry, cloud file
            index, RAG chunks, audit logs). OAuth access tokens are never included.
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  `modelfoundry-backup-${new Date().toISOString().slice(0, 10)}.json`,
                  onExportWorkspaceBackup(),
                  'application/json'
                )
              }
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              <Download className="h-3.5 w-3.5" /> Export Backup JSON
            </button>
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 cursor-pointer">
              <Upload className="h-3.5 w-3.5" /> Restore JSON
              <input
                type="file"
                accept=".json,application/json"
                className="sr-only"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (!file) return;
                  try {
                    const txt = await file.text();
                    onRestoreWorkspaceBackup(txt);
                    setRestoreMsg(`Restored backup from "${file.name}".`);
                  } catch (err) {
                    setRestoreMsg(err instanceof Error ? err.message : 'Invalid backup file.');
                  } finally {
                    e.target.value = '';
                  }
                }}
              />
            </label>
          </div>
          {restoreMsg && <p className="text-[11px] text-emerald-700 font-medium">{restoreMsg}</p>}
        </section>
      </div>

      {/* 4. Audit Log Viewer */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 flex items-center justify-between">
          <h3 className="text-xs font-bold text-slate-800">Audit Log ({auditLogs.length})</h3>
        </div>
        {auditLogs.length === 0 ? (
          <p className="p-5 text-center text-xs text-slate-500">
            No security or cloud actions logged yet in this session.
          </p>
        ) : (
          <div className="max-h-56 overflow-y-auto divide-y divide-slate-100 text-[11px] font-mono">
            {auditLogs.slice(0, 40).map((log) => (
              <div key={log.id} className="px-4 py-2 flex flex-wrap items-center gap-x-3 gap-y-0.5">
                <span className="text-slate-400 tabular-nums">{log.timestamp.slice(11, 19)}</span>
                <span
                  className={`font-bold uppercase ${
                    log.severity === 'critical'
                      ? 'text-red-600'
                      : log.severity === 'warn'
                        ? 'text-amber-700'
                        : 'text-emerald-700'
                  }`}
                >
                  {log.category}
                </span>
                <span className="text-slate-700 break-all">{log.message}</span>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
