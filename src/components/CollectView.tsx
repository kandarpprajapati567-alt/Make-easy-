import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Database,
  Download,
  ExternalLink,
  Globe,
  Loader2,
  Plus,
  Search,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import type {
  RawSourceDocument,
  SourceId,
  SourceStatus,
  VerificationStatus,
  VerifiedFact,
} from '../types';
import { downloadTextFile, exportJsonlCorpus } from '../lib/exporters';
import { parseUploadedDataset } from '../lib/datasetParser';
import { processDatasetPipeline } from '../lib/dataEngine';

const SOURCE_OPTIONS: Array<{ id: SourceId; label: string; desc: string }> = [
  { id: 'wikipedia', label: 'Wikipedia', desc: 'Encyclopedia summaries' },
  { id: 'openalex', label: 'OpenAlex', desc: 'Peer-reviewed papers' },
  { id: 'arxiv', label: 'arXiv', desc: 'Science preprints' },
  { id: 'hackernews', label: 'Hacker News', desc: 'Tech discussions' },
  { id: 'websearch', label: 'Web Search', desc: 'Live grounded web' },
];

interface CollectViewProps {
  facts: VerifiedFact[];
  lastDocuments: RawSourceDocument[];
  lastStatuses: SourceStatus[];
  onCollect: (topic: string, sources: SourceId[]) => Promise<void>;
  onDeepCrossVerify: (topic: string) => Promise<void>;
  onToggleApprove: (factId: string) => void;
  onDeleteFact: (factId: string) => void;
  onAddManualFact: (topic: string, statement: string) => void;
  onImportBulkFacts: (facts: VerifiedFact[], label: string) => void;
  onGoToTrain: () => void;
  onIndexToRag?: (cleanDocs: Array<{ id: string; topic: string; sourceLabel: string; cleanText: string }>) => void;
  collecting: boolean;
  verifyingAi: boolean;
  errorMessage: string | null;
}

const STATUS_META: Record<
  VerificationStatus,
  { label: string; textClass: string }
> = {
  verified: { label: 'Verified', textClass: 'text-emerald-700' },
  partial: { label: 'Partial Match', textClass: 'text-blue-700' },
  single: { label: 'Single Source', textClass: 'text-amber-700' },
  conflict: { label: 'Conflict Found', textClass: 'text-red-700' },
};

export function CollectView({
  facts,
  lastDocuments,
  lastStatuses,
  onCollect,
  onDeepCrossVerify,
  onToggleApprove,
  onDeleteFact,
  onAddManualFact,
  onImportBulkFacts,
  onGoToTrain,
  onIndexToRag,
  collecting,
  verifyingAi,
  errorMessage,
}: CollectViewProps) {
  const [topic, setTopic] = useState('Solar & Clean Energy');
  const [selectedSources, setSelectedSources] = useState<SourceId[]>([
    'wikipedia',
    'openalex',
    'arxiv',
    'websearch',
  ]);
  const [statusFilter, setStatusFilter] = useState<'all' | VerificationStatus>('all');
  const [query, setQuery] = useState('');
  const [customText, setCustomText] = useState('');
  const [showCustomForm, setShowCustomForm] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const toggleSource = (id: SourceId) => {
    setSelectedSources((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((s) => s !== id)
          : prev
        : [...prev, id]
    );
  };

  const handleFetch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!topic.trim() || collecting) return;
    await onCollect(topic.trim(), selectedSources);
  };

  const handleAddCustom = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = customText.trim();
    if (cleaned.length < 20) return;
    onAddManualFact(topic.trim() || 'Custom Knowledge', cleaned);
    setCustomText('');
    setShowCustomForm(false);
  };

  const filtered = facts.filter((f) => {
    if (statusFilter !== 'all' && f.status !== statusFilter) return false;
    if (query.trim()) {
      const q = query.toLowerCase();
      return (
        f.statement.toLowerCase().includes(q) ||
        f.topic.toLowerCase().includes(q)
      );
    }
    return true;
  });

  const approvedCount = facts.filter((f) => f.approved && f.status !== 'conflict').length;
  const counts: Record<'all' | VerificationStatus, number> = {
    all: facts.length,
    verified: facts.filter((f) => f.status === 'verified').length,
    partial: facts.filter((f) => f.status === 'partial').length,
    single: facts.filter((f) => f.status === 'single').length,
    conflict: facts.filter((f) => f.status === 'conflict').length,
  };

  const [showQualityDetails, setShowQualityDetails] = useState(false);
  const qualityReport = useMemo(
    () => processDatasetPipeline(facts, { targetBpeVocab: 512 }),
    [facts]
  );

  return (
    <div className="space-y-6">
      {/* Real Data Engine Quality Dashboard */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-slate-900">
              Data Engine Quality Report (BPE Tokenized &amp; Leak-Free Split)
            </h2>
            <p className="text-xs text-slate-600 mt-0.5 tabular-nums">
              Unicode/Hindi normalized · PII masked · Jaccard near-dup filtered · Doc-level 80/10/10 split
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            {onIndexToRag && (
              <button
                type="button"
                onClick={() => onIndexToRag(qualityReport.documents)}
                disabled={qualityReport.cleanDocuments === 0}
                className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50 px-3 py-1.5 text-xs font-semibold text-blue-800 hover:bg-blue-100 disabled:opacity-50"
              >
                <Database className="h-3.5 w-3.5" />
                Send Clean Docs to RAG
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowQualityDetails((v) => !v)}
              className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              {showQualityDetails ? 'Hide Details' : 'Inspect Splits & Rejected'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs tabular-nums">
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
            <p className="text-[10px] text-slate-500">Clean / Raw</p>
            <p className="text-sm font-bold font-mono text-slate-900">
              {qualityReport.cleanDocuments} / {qualityReport.rawDocuments}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
            <p className="text-[10px] text-slate-500">Duplicates</p>
            <p className="text-sm font-bold font-mono text-slate-900">
              {qualityReport.duplicatePct}%
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
            <p className="text-[10px] text-slate-500">PII Redacted</p>
            <p className="text-sm font-bold font-mono text-emerald-700">
              {qualityReport.piiRedactedCount}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
            <p className="text-[10px] text-slate-500">BPE Tokens</p>
            <p className="text-sm font-bold font-mono text-blue-700">
              {qualityReport.totalTokens.toLocaleString()}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
            <p className="text-[10px] text-slate-500">Train/Val/Test</p>
            <p className="text-sm font-bold font-mono text-slate-900">
              {qualityReport.splitCounts.train}/{qualityReport.splitCounts.val}/{qualityReport.splitCounts.test}
            </p>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
            <p className="text-[10px] text-slate-500">EN / HI / Mix</p>
            <p className="text-sm font-bold font-mono text-slate-900">
              {qualityReport.languageDistribution.en}/{qualityReport.languageDistribution.hi}/{qualityReport.languageDistribution.mixed}
            </p>
          </div>
        </div>

        {showQualityDetails && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2 border-t border-slate-100 text-xs">
            <div className="space-y-1.5">
              <p className="font-bold text-slate-800">Source Distribution</p>
              <div className="flex flex-wrap gap-2">
                {Object.entries(qualityReport.sourceDistribution).map(([src, cnt]) => (
                  <span key={src} className="rounded bg-slate-100 px-2 py-1 text-[11px] text-slate-700 tabular-nums">
                    {src}: <strong>{cnt}</strong>
                  </span>
                ))}
              </div>
              <p className="text-[11px] text-slate-500 pt-1">
                Tokenizer fingerprint: <span className="font-mono">{qualityReport.tokenizerFingerprint}</span> (avg quality {qualityReport.avgQualityScore}/100)
              </p>
            </div>
            <div className="space-y-1.5">
              <p className="font-bold text-slate-800">
                Rejected Records ({qualityReport.rejectedCount})
              </p>
              {qualityReport.rejected.length === 0 ? (
                <p className="text-[11px] text-slate-500">Zero records rejected.</p>
              ) : (
                <div className="max-h-28 overflow-y-auto space-y-1 text-[11px]">
                  {qualityReport.rejected.slice(0, 10).map((rej) => (
                    <p key={`${rej.id}-${rej.reason}`} className="text-slate-600 truncate">
                      <span className="font-mono text-amber-700 uppercase">[{rej.reason}]</span>{' '}
                      {rej.preview || '(empty)'}
                    </p>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </section>
      {/* Multi-API Collector Card */}
      <section className="bg-white border border-slate-200 rounded-xl p-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-5">
          <div>
            <h2 className="text-xl font-bold text-slate-900">
              Collect &amp; Cross-Verify Internet Data
            </h2>
            <p className="text-sm text-slate-600 mt-1">
              Fetch real articles from multiple APIs simultaneously. Every sentence is scored for
              source agreement and numeric conflicts before joining your training dataset.
            </p>
          </div>
        </div>

        <form onSubmit={handleFetch} className="space-y-4">
          <div className="flex flex-col sm:flex-row gap-2.5">
            <div className="flex-1">
              <label htmlFor="collect-topic" className="sr-only">
                Research topic
              </label>
              <input
                id="collect-topic"
                type="text"
                value={topic}
                onChange={(e) => setTopic(e.target.value)}
                placeholder="Enter a topic to collect verified facts..."
                className="w-full rounded-lg border border-slate-300 px-4 py-2.5 text-sm text-slate-900 focus:border-blue-600"
              />
            </div>
            <button
              type="submit"
              disabled={collecting || topic.trim().length < 2}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              {collecting ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Fetching APIs...
                </>
              ) : (
                <>
                  <Globe className="h-4 w-4" aria-hidden="true" />
                  Collect from APIs
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => onDeepCrossVerify(topic.trim() || 'General')}
              disabled={verifyingAi || lastDocuments.length === 0}
              className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap shrink-0"
            >
              {verifyingAi ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Cross-Checking...
                </>
              ) : (
                <>
                  <ShieldCheck className="h-4 w-4 text-emerald-600" aria-hidden="true" />
                  Deep AI Cross-Check
                </>
              )}
            </button>
          </div>

          <fieldset>
            <legend className="text-xs font-medium text-slate-600 mb-2">
              Select internet data sources
            </legend>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2">
              {SOURCE_OPTIONS.map((src) => {
                const checked = selectedSources.includes(src.id);
                return (
                  <label
                    key={src.id}
                    className={`flex items-start gap-2.5 rounded-lg border px-3 py-2 cursor-pointer transition-colors ${
                      checked
                        ? 'border-blue-500 bg-blue-50/50 text-slate-900'
                        : 'border-slate-200 bg-white text-slate-600 hover:border-slate-300'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleSource(src.id)}
                      className="mt-0.5 accent-blue-600"
                    />
                    <span className="min-w-0">
                      <span className="block text-xs font-semibold">{src.label}</span>
                      <span className="block text-[11px] text-slate-500 truncate">{src.desc}</span>
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>
        </form>

        {errorMessage && (
          <div
            role="alert"
            className="mt-4 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800 flex items-center gap-2"
          >
            <AlertTriangle className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{errorMessage}</span>
          </div>
        )}

        {lastStatuses.length > 0 && (
          <div className="mt-5 pt-4 border-t border-slate-200">
            <p className="text-xs font-medium text-slate-500 mb-2">Latest API response summary</p>
            <div className="flex flex-wrap gap-x-5 gap-y-2 text-xs">
              {lastStatuses.map((s) => (
                <div key={s.id} className="flex items-center gap-1.5 tabular-nums">
                  {s.ok ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 shrink-0" aria-hidden="true" />
                  ) : (
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-600 shrink-0" aria-hidden="true" />
                  )}
                  <span className="font-semibold text-slate-800">{s.label}</span>
                  <span className="text-slate-500">
                    {s.ok ? `${s.count} docs · ${s.latencyMs}ms` : s.error || 'Unavailable'}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Verified Corpus Table */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h3 className="text-lg font-semibold text-slate-900">
              Verified Training Corpus
            </h3>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              {approvedCount} facts approved for training · {facts.length} total stored
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="inline-flex items-center gap-1.5 rounded-lg border border-blue-200 bg-blue-50/70 px-3 py-1.5 text-xs font-semibold text-blue-800 hover:bg-blue-50 cursor-pointer whitespace-nowrap">
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              Upload Dataset (TXT/CSV/JSONL)
              <input
                type="file"
                accept=".txt,.md,.csv,.jsonl,.ndjson,.json,text/plain,text/csv,application/json"
                className="sr-only"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (!file) return;
                  setUploadError(null);
                  setUploadStatus(null);
                  try {
                    const text = await file.text();
                    const parsed = parseUploadedDataset(
                      file.name,
                      text,
                      topic.trim() || 'Uploaded Dataset'
                    );
                    if (parsed.facts.length === 0) {
                      setUploadError('No valid sentences found (minimum 16 characters per line).');
                    } else {
                      onImportBulkFacts(parsed.facts, file.name);
                      setUploadStatus(
                        `Imported ${parsed.facts.length} rows (${parsed.wordCount.toLocaleString()} words) from "${file.name}".`
                      );
                    }
                  } catch (err) {
                    setUploadError(err instanceof Error ? err.message : 'Failed reading dataset file.');
                  } finally {
                    e.target.value = '';
                  }
                }}
              />
            </label>
            <button
              type="button"
              onClick={() => setShowCustomForm((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              Add Custom Fact
            </button>
            <button
              type="button"
              onClick={() =>
                downloadTextFile(
                  'verified-training-corpus.jsonl',
                  exportJsonlCorpus(facts, true),
                  'application/x-ndjson'
                )
              }
              disabled={approvedCount === 0}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50 whitespace-nowrap"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Export JSONL
            </button>
            <button
              type="button"
              onClick={onGoToTrain}
              disabled={approvedCount === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50 whitespace-nowrap"
            >
              Train With Dataset
            </button>
          </div>
        </div>

        {uploadStatus && (
          <p role="status" className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 rounded-lg px-3.5 py-2">
            {uploadStatus}
          </p>
        )}
        {uploadError && (
          <p role="alert" className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3.5 py-2">
            {uploadError}
          </p>
        )}

        {showCustomForm && (
          <form
            onSubmit={handleAddCustom}
            className="rounded-lg border border-slate-200 bg-slate-50 p-4 space-y-2.5"
          >
            <label htmlFor="custom-fact-text" className="block text-xs font-semibold text-slate-800">
              Add your own verified sentence or domain knowledge
            </label>
            <textarea
              id="custom-fact-text"
              rows={2}
              value={customText}
              onChange={(e) => setCustomText(e.target.value)}
              placeholder="Write a clear factual sentence (at least 20 characters)..."
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
            />
            <div className="flex items-center gap-2">
              <button
                type="submit"
                disabled={customText.trim().length < 20}
                className="rounded-lg bg-blue-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
              >
                Save to Corpus
              </button>
              <button
                type="button"
                onClick={() => setShowCustomForm(false)}
                className="rounded-lg px-3 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-200"
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        {/* Filter Bar */}
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 pt-1">
          <div className="inline-flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-lg">
            {(['all', 'verified', 'partial', 'single', 'conflict'] as const).map((tab) => {
              const active = statusFilter === tab;
              const label = tab === 'all' ? 'All' : STATUS_META[tab].label;
              return (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setStatusFilter(tab)}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap tabular-nums ${
                    active
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {label} ({counts[tab]})
                </button>
              );
            })}
          </div>

          <div className="relative w-full md:w-64">
            <Search
              className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label="Filter verified facts"
              placeholder="Search facts or topic..."
              className="w-full rounded-lg border border-slate-200 bg-white pl-8 pr-3 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-blue-600"
            />
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="py-10 text-center text-sm text-slate-500 border border-dashed border-slate-200 rounded-lg">
            No facts match this filter yet. Try collecting from internet APIs above or clearing your
            search filter.
          </div>
        ) : (
          <div className="divide-y divide-slate-200 border-t border-slate-200">
            {filtered.map((fact) => {
              const meta = STATUS_META[fact.status];
              return (
                <article key={fact.id} className="py-4 flex items-start gap-3">
                  <input
                    type="checkbox"
                    checked={fact.approved}
                    onChange={() => onToggleApprove(fact.id)}
                    aria-label={`Include fact in training dataset: ${fact.statement.slice(0, 40)}`}
                    className="mt-1 h-4 w-4 accent-blue-600 shrink-0"
                  />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm text-slate-900 leading-relaxed">{fact.statement}</p>

                    <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-500 tabular-nums">
                      <span className={`font-semibold ${meta.textClass}`}>{meta.label}</span>
                      <span aria-hidden="true">·</span>
                      <span>Confidence {fact.confidence}%</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        {fact.distinctSources} source{fact.distinctSources === 1 ? '' : 's'}
                      </span>
                      <span aria-hidden="true">·</span>
                      <span>{fact.topic}</span>
                    </div>

                    {fact.conflictNote && (
                      <p className="mt-1.5 text-xs text-red-700 font-medium">
                        Conflict note: {fact.conflictNote}
                      </p>
                    )}
                    {fact.aiNote && (
                      <p className="mt-1 text-xs text-slate-600">
                        Verification note: {fact.aiNote}
                      </p>
                    )}

                    {fact.citations.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-xs">
                        {fact.citations.map((c, idx) => (
                          <a
                            key={`${fact.id}_c_${idx}`}
                            href={c.url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 text-blue-700 hover:underline max-w-[260px] truncate"
                          >
                            <span className="truncate">{c.sourceLabel}: {c.title}</span>
                            <ExternalLink className="h-3 w-3 shrink-0" aria-hidden="true" />
                          </a>
                        ))}
                      </div>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => onDeleteFact(fact.id)}
                    aria-label={`Delete fact: ${fact.statement.slice(0, 32)}`}
                    className="p-1.5 rounded-lg text-slate-400 hover:bg-red-50 hover:text-red-600 shrink-0"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
