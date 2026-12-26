import { AlertTriangle, ExternalLink, FileText, Layers, X } from 'lucide-react';
import { formatBytes, type HfDatasetDetail } from '../lib/metadataNormalizer';

interface HfDatasetInspectorProps {
  detail: HfDatasetDetail;
  onClose?: () => void;
}

export function HfDatasetInspector({ detail, onClose }: HfDatasetInspectorProps) {
  const formatSummary = (() => {
    const counts = new Map<string, number>();
    for (const f of detail.files) {
      const key = f.format || 'unknown';
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6)
      .map(([fmt, n]) => `${fmt} (${n})`)
      .join(', ');
  })();

  const fieldLabel = (state: string) =>
    state === 'missing' ? 'Missing' : state === 'unknown' ? 'Unknown' : state === 'invalid' ? 'Invalid' : 'Present';

  return (
    <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-3 text-xs">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <a
              href={detail.sourceUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="font-bold text-slate-900 hover:text-blue-700 hover:underline inline-flex items-center gap-1 break-all"
            >
              {detail.id}
              <ExternalLink className="h-3 w-3 shrink-0" />
            </a>
            <span className="text-[11px] font-mono text-slate-600">
              Metadata: {detail.metadataStatus}
            </span>
            <span className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-1.5 py-0.5">
              Metadata only (not downloaded)
            </span>
          </div>
          <p className="text-[11px] text-slate-500">
            Retrieved {new Date(detail.retrievedAt).toLocaleString()} · Author: {detail.author}
            {detail.gated ? ' · Gated access required' : ''}
          </p>
        </div>
        {onClose && (
          <button
            type="button"
            aria-label={`Close details for ${detail.id}`}
            onClick={onClose}
            className="text-slate-400 hover:text-slate-700 p-0.5"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Dataset Card Summary */}
      {(detail.cardSummary || detail.description) ? (
        <div className="rounded border border-slate-200 bg-white p-2.5 text-[11px] text-slate-700 leading-relaxed">
          <p className="font-semibold text-slate-900 mb-1">Dataset Card Summary</p>
          <p>{detail.cardSummary || detail.description}</p>
        </div>
      ) : (
        <p className="text-[11px] text-slate-500">Dataset card summary: Missing</p>
      )}

      {/* Structured Facets Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2 text-[11px]">
        <div className="rounded border border-slate-200 bg-white p-2">
          <p className="text-slate-500">License</p>
          <p className="font-semibold text-slate-900 mt-0.5 break-words">
            {detail.license ?? fieldLabel(detail.licenseStatus)}
          </p>
        </div>
        <div className="rounded border border-slate-200 bg-white p-2">
          <p className="text-slate-500">Languages</p>
          <p className="font-semibold text-slate-900 mt-0.5 break-words">
            {detail.languages.length > 0 ? detail.languages.join(', ') : fieldLabel(detail.fieldStates.languages)}
          </p>
        </div>
        <div className="rounded border border-slate-200 bg-white p-2">
          <p className="text-slate-500">Modalities</p>
          <p className="font-semibold text-slate-900 mt-0.5 break-words">
            {detail.modalities.length > 0 ? detail.modalities.join(', ') : fieldLabel(detail.fieldStates.modalities)}
          </p>
        </div>
        <div className="rounded border border-slate-200 bg-white p-2">
          <p className="text-slate-500">Tasks</p>
          <p className="font-semibold text-slate-900 mt-0.5 break-words">
            {detail.taskCategories.length > 0
              ? detail.taskCategories.join(', ')
              : detail.pipelineTag || fieldLabel(detail.fieldStates.tasks)}
          </p>
        </div>
      </div>

      {detail.tags.length > 0 && (
        <p className="text-[11px] text-slate-600 break-words">
          <span className="font-semibold text-slate-800">Tags:</span> {detail.tags.slice(0, 14).join(', ')}
        </p>
      )}

      {/* Available Splits */}
      <div className="space-y-1">
        <p className="text-[11px] font-semibold text-slate-800 inline-flex items-center gap-1">
          <Layers className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
          Available Splits ({detail.splits.length})
        </p>
        {detail.splits.length === 0 ? (
          <p className="text-[11px] text-slate-500">No verified splits reported.</p>
        ) : (
          <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
            {detail.splits.slice(0, 16).map((s, idx) => (
              <span
                key={`${s.config}_${s.split}_${idx}`}
                className="rounded border border-slate-200 bg-white px-2 py-0.5 text-slate-700"
              >
                {s.config}/{s.split}
                {typeof s.numExamples === 'number' ? ` (${s.numExamples.toLocaleString()})` : ''}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Real File Listing */}
      <div className="space-y-1">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <p className="font-semibold text-slate-800 inline-flex items-center gap-1">
            <FileText className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
            Files ({detail.fileCount}) · Total known: {formatBytes(detail.totalFileBytes)}
          </p>
          {formatSummary && <span className="text-slate-500 font-mono">Formats: {formatSummary}</span>}
        </div>
        {detail.files.length === 0 ? (
          <p className="text-[11px] text-slate-500">No files returned for main branch.</p>
        ) : (
          <div className="max-h-48 overflow-y-auto rounded border border-slate-200 bg-white divide-y divide-slate-100">
            {detail.files.slice(0, 30).map((f) => (
              <div key={f.path} className="px-2.5 py-1.5 flex items-center justify-between gap-2 text-[11px]">
                <a
                  href={f.downloadUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="font-mono text-blue-700 hover:underline truncate min-w-0"
                  title={f.path}
                >
                  {f.path}
                </a>
                <span className="font-mono text-slate-500 tabular-nums shrink-0">
                  {f.format || 'no-ext'} · {formatBytes(f.sizeBytes)}
                </span>
              </div>
            ))}
            {detail.files.length > 30 && (
              <p className="px-2.5 py-1.5 text-[11px] text-slate-500">
                Showing first 30 of {detail.files.length} files.
              </p>
            )}
          </div>
        )}
      </div>

      {/* Partial Warnings */}
      {detail.warnings.length > 0 && (
        <div className="rounded border border-amber-200 bg-amber-50 p-2.5 space-y-1 text-[11px] text-amber-900">
          <p className="font-semibold inline-flex items-center gap-1">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            Partial metadata notes ({detail.warnings.length})
          </p>
          <ul className="list-disc pl-4 space-y-0.5">
            {detail.warnings.slice(0, 6).map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
