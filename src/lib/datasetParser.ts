import type { VerifiedFact } from '../types';

export interface ParsedDatasetResult {
  facts: VerifiedFact[];
  skippedCount: number;
  wordCount: number;
  detectedFormat: 'jsonl' | 'json' | 'csv' | 'text';
}

function cleanLine(raw: string): string {
  return raw
    .replace(/\r?\n/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function extractSentencesFromText(raw: string): string[] {
  const lines = raw.split(/\r?\n+/);
  const out: string[] = [];
  for (const line of lines) {
    const trimmed = cleanLine(line);
    if (!trimmed) continue;
    if (trimmed.length <= 420) {
      out.push(trimmed);
    } else {
      const parts = trimmed.split(/(?<=[.!?।])\s+/);
      for (const p of parts) {
        const s = p.trim();
        if (s.length >= 16) out.push(s.slice(0, 420));
      }
    }
  }
  return out;
}

function parseCsvRow(line: string): string[] {
  const cells: string[] = [];
  let cur = '';
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      cells.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

/**
 * Parses uploaded .txt, .md, .csv, .jsonl, or .json files into clean VerifiedFact
 * records ready for immediate training (Unicode/Hindi safe, deduplicated).
 */
export function parseUploadedDataset(
  filename: string,
  content: string,
  fallbackTopic = 'Uploaded Dataset',
  maxItems = 2000
): ParsedDatasetResult {
  const lower = filename.toLowerCase();
  const candidates: Array<{ topic: string; text: string; confidence?: number }> = [];
  let detectedFormat: ParsedDatasetResult['detectedFormat'] = 'text';

  if (lower.endsWith('.jsonl') || lower.endsWith('.ndjson')) {
    detectedFormat = 'jsonl';
    for (const line of content.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const obj = JSON.parse(trimmed) as Record<string, unknown>;
        const text = String(
          obj.statement ?? obj.text ?? obj.content ?? obj.output ?? obj.prompt ?? ''
        ).trim();
        const topic = String(obj.topic ?? obj.category ?? fallbackTopic).trim() || fallbackTopic;
        const conf = Number(obj.confidence);
        if (text) candidates.push({ topic, text, confidence: Number.isFinite(conf) ? conf : 85 });
      } catch {
        // Fallback to plain line if malformed JSONL row
        candidates.push({ topic: fallbackTopic, text: trimmed, confidence: 75 });
      }
    }
  } else if (lower.endsWith('.json')) {
    detectedFormat = 'json';
    try {
      const parsed = JSON.parse(content) as unknown;
      const arr = Array.isArray(parsed)
        ? parsed
        : parsed && typeof parsed === 'object' && Array.isArray((parsed as { data?: unknown[] }).data)
          ? (parsed as { data: unknown[] }).data
          : [];
      for (const item of arr) {
        if (typeof item === 'string') {
          candidates.push({ topic: fallbackTopic, text: item, confidence: 80 });
        } else if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          const text = String(
            obj.statement ?? obj.text ?? obj.content ?? obj.output ?? obj.answer ?? ''
          ).trim();
          const topic = String(obj.topic ?? obj.category ?? fallbackTopic).trim() || fallbackTopic;
          if (text) candidates.push({ topic, text, confidence: 85 });
        }
      }
    } catch {
      throw new Error('Could not parse JSON file. Make sure it contains valid JSON array or JSONL.');
    }
  } else if (lower.endsWith('.csv')) {
    detectedFormat = 'csv';
    const lines = content.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length > 0) {
      const header = parseCsvRow(lines[0]).map((h) => h.toLowerCase());
      const textIdx = header.findIndex((h) =>
        /statement|text|content|sentence|fact|output|answer/.test(h)
      );
      const topicIdx = header.findIndex((h) => /topic|category|label/.test(h));
      const startRow = textIdx >= 0 ? 1 : 0;
      for (let i = startRow; i < lines.length; i++) {
        const row = parseCsvRow(lines[i]);
        const text = textIdx >= 0 ? row[textIdx] : row.join(' ');
        const topic = topicIdx >= 0 && row[topicIdx] ? row[topicIdx] : fallbackTopic;
        if (text && text.trim()) {
          candidates.push({ topic, text: text.trim(), confidence: 82 });
        }
      }
    }
  } else {
    detectedFormat = 'text';
    for (const s of extractSentencesFromText(content)) {
      candidates.push({ topic: fallbackTopic, text: s, confidence: 80 });
    }
  }

  const seen = new Set<string>();
  const now = new Date().toISOString();
  const facts: VerifiedFact[] = [];
  let skippedCount = 0;
  let wordCount = 0;

  for (let i = 0; i < candidates.length && facts.length < maxItems; i++) {
    const cleaned = cleanLine(candidates[i].text);
    const key = cleaned.toLowerCase();
    if (cleaned.length < 16 || seen.has(key)) {
      skippedCount++;
      continue;
    }
    seen.add(key);
    const words = cleaned.split(/\s+/).filter(Boolean).length;
    wordCount += words;
    const confidence = Math.max(50, Math.min(99, Math.round(candidates[i].confidence ?? 82)));
    facts.push({
      id: `upload_${Date.now()}_${i}`,
      topic: candidates[i].topic.slice(0, 60),
      statement: cleaned,
      status: 'single',
      confidence: Math.min(confidence, 75),
      corroborationCount: 1,
      distinctSources: 1,
      citations: [],
      approved: true,
      addedAt: now,
      aiNote: `Uploaded from ${filename} (not yet cross-verified against external sources)`,
    });
  }

  return { facts, skippedCount, wordCount, detectedFormat };
}
