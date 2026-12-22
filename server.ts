import 'dotenv/config';
import express from 'express';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { GoogleGenAI } from '@google/genai';
import type {
  RawSourceDocument,
  SourceId,
  SourceStatus,
  VerifiedFact,
} from './src/types.ts';
import { crossVerifyDocuments } from './src/lib/verifier.ts';
import { MemoryRateLimiter } from './src/lib/security.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const MAX_UPSTREAM_BYTES = 2 * 1024 * 1024; // 2 MB cap per upstream response
const ALLOWED_SOURCES = new Set<SourceId>([
  'wikipedia',
  'openalex',
  'arxiv',
  'hackernews',
  'websearch',
]);

const collectLimiter = new MemoryRateLimiter(12, 60_000);
const verifyLimiter = new MemoryRateLimiter(6, 60_000);

function getClientKey(req: express.Request): string {
  const fwd = req.headers['x-forwarded-for'];
  const raw = Array.isArray(fwd) ? fwd[0] : fwd;
  return (raw ? raw.split(',')[0].trim() : req.socket.remoteAddress || 'unknown').slice(0, 64);
}

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function isSafeHttpUrl(raw: string): boolean {
  try {
    const parsed = new URL(raw);
    if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') return false;
    const host = parsed.hostname.toLowerCase();
    if (
      host === 'localhost' ||
      host === '127.0.0.1' ||
      host === '0.0.0.0' ||
      host === '::1' ||
      host.startsWith('169.254.') ||
      host.startsWith('10.') ||
      host.startsWith('192.168.') ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host)
    ) {
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

async function fetchWithTimeout(url: string, timeoutMs = 8000): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: {
        'User-Agent': 'ModelFoundryApp/1.0 (contact: local-studio@example.org)',
        Accept: 'application/json, application/xml, text/xml, text/plain',
      },
    });
    const contentLen = Number(res.headers.get('content-length') || 0);
    if (contentLen > MAX_UPSTREAM_BYTES) {
      throw new Error(`Upstream response exceeded ${MAX_UPSTREAM_BYTES} byte safety cap.`);
    }
    return res;
  } finally {
    clearTimeout(timer);
  }
}

function decodeXmlEntities(text: string): string {
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/\s+/g, ' ')
    .trim();
}

function stripHtml(text: string): string {
  return text.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
}

function reconstructAbstract(inverted: Record<string, number[]> | null | undefined): string {
  if (!inverted || typeof inverted !== 'object') return '';
  const words: string[] = [];
  for (const [word, positions] of Object.entries(inverted)) {
    if (!Array.isArray(positions)) continue;
    for (const pos of positions) {
      if (Number.isInteger(pos) && pos >= 0 && pos < 150) {
        words[pos] = word;
      }
    }
  }
  return words.filter(Boolean).join(' ').replace(/\s+/g, ' ').trim();
}

async function fetchWikipedia(topic: string): Promise<RawSourceDocument[]> {
  const searchUrl =
    `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(topic)}` +
    '&srlimit=6&format=json&origin=*';
  const res = await fetchWithTimeout(searchUrl);
  if (!res.ok) throw new Error(`Wikipedia search HTTP ${res.status}`);
  const data = (await res.json()) as {
    query?: { search?: Array<{ title: string; snippet?: string }> };
  };
  const titles = (data.query?.search ?? []).map((item) => item.title).slice(0, 6);
  const docs: RawSourceDocument[] = [];
  const fetchedAt = new Date().toISOString();

  await Promise.all(
    titles.map(async (title, idx) => {
      try {
        const sumRes = await fetchWithTimeout(
          `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`
        );
        if (!sumRes.ok) return;
        const summary = (await sumRes.json()) as {
          title?: string;
          extract?: string;
          content_urls?: { desktop?: { page?: string } };
        };
        const url = summary.content_urls?.desktop?.page ?? `https://en.wikipedia.org/wiki/${encodeURIComponent(title)}`;
        if (summary.extract && isSafeHttpUrl(url)) {
          docs.push({
            id: `wiki_${idx}_${Date.now()}`,
            source: 'wikipedia',
            sourceLabel: 'Wikipedia',
            title: summary.title || title,
            url,
            snippet: summary.extract.slice(0, 1800),
            fetchedAt,
          });
        }
      } catch {
        // Skip individual page timeout
      }
    })
  );

  return docs;
}

async function fetchOpenAlex(topic: string): Promise<RawSourceDocument[]> {
  const url = `https://api.openalex.org/works?search=${encodeURIComponent(topic)}&per-page=8`;
  const res = await fetchWithTimeout(url);
  if (!res.ok) throw new Error(`OpenAlex HTTP ${res.status}`);
  const data = (await res.json()) as {
    results?: Array<{
      id?: string;
      title?: string;
      doi?: string;
      publication_year?: number;
      abstract_inverted_index?: Record<string, number[]> | null;
    }>;
  };
  const fetchedAt = new Date().toISOString();
  const docs: RawSourceDocument[] = [];

  for (let i = 0; i < (data.results ?? []).length; i++) {
    const work = data.results![i];
    const abstract = reconstructAbstract(work.abstract_inverted_index);
    const link = work.doi && isSafeHttpUrl(work.doi) ? work.doi : work.id ?? '';
    if (!abstract || abstract.length < 40 || !isSafeHttpUrl(link)) continue;
    docs.push({
      id: `oa_${i}_${Date.now()}`,
      source: 'openalex',
      sourceLabel: 'OpenAlex',
      title: work.title || 'Academic Publication',
      url: link,
      snippet: abstract.slice(0, 1600),
      publishedAt: work.publication_year ? String(work.publication_year) : undefined,
      fetchedAt,
    });
  }
  return docs;
}

async function fetchArxiv(topic: string): Promise<RawSourceDocument[]> {
  const url = `https://export.arxiv.org/api/query?search_query=all:${encodeURIComponent(topic)}&start=0&max_results=6`;
  const res = await fetchWithTimeout(url, 9000);
  if (!res.ok) throw new Error(`arXiv HTTP ${res.status}`);
  const xml = await res.text();
  const entries = xml.match(/<entry>[\s\S]*?<\/entry>/g) ?? [];
  const fetchedAt = new Date().toISOString();
  const docs: RawSourceDocument[] = [];

  entries.slice(0, 6).forEach((entry, i) => {
    const titleMatch = entry.match(/<title>([\s\S]*?)<\/title>/);
    const sumMatch = entry.match(/<summary>([\s\S]*?)<\/summary>/);
    const idMatch = entry.match(/<id>([\s\S]*?)<\/id>/);
    const pubMatch = entry.match(/<published>([\s\S]*?)<\/published>/);
    const title = titleMatch ? decodeXmlEntities(titleMatch[1]) : 'arXiv Preprint';
    const snippet = sumMatch ? decodeXmlEntities(sumMatch[1]) : '';
    const link = idMatch ? decodeXmlEntities(idMatch[1]) : '';
    if (snippet.length >= 40 && isSafeHttpUrl(link)) {
      docs.push({
        id: `arxiv_${i}_${Date.now()}`,
        source: 'arxiv',
        sourceLabel: 'arXiv',
        title,
        url: link,
        snippet: snippet.slice(0, 1600),
        publishedAt: pubMatch ? pubMatch[1].slice(0, 10) : undefined,
        fetchedAt,
      });
    }
  });
  return docs;
}

async function fetchHackerNews(topic: string): Promise<RawSourceDocument[]> {
  const url = `https://hn.algolia.com/api/v1/search?query=${encodeURIComponent(topic)}&hitsPerPage=4&tags=story`;
  const res = await fetchWithTimeout(url);
  if (!res.ok) throw new Error(`Hacker News HTTP ${res.status}`);
  const data = (await res.json()) as {
    hits?: Array<{
      objectID?: string;
      title?: string;
      url?: string;
      story_text?: string;
      created_at?: string;
    }>;
  };
  const fetchedAt = new Date().toISOString();
  const docs: RawSourceDocument[] = [];
  for (let i = 0; i < (data.hits ?? []).length; i++) {
    const hit = data.hits![i];
    const cleanText = stripHtml(hit.story_text || hit.title || '');
    const link =
      hit.url && isSafeHttpUrl(hit.url)
        ? hit.url
        : `https://news.ycombinator.com/item?id=${hit.objectID ?? ''}`;
    if (cleanText.length < 30 || !isSafeHttpUrl(link)) continue;
    docs.push({
      id: `hn_${i}_${Date.now()}`,
      source: 'hackernews',
      sourceLabel: 'Hacker News',
      title: hit.title || 'Community Report',
      url: link,
      snippet: cleanText.slice(0, 600),
      publishedAt: hit.created_at ? hit.created_at.slice(0, 10) : undefined,
      fetchedAt,
    });
  }
  return docs;
}

async function fetchGeminiWebSearch(topic: string): Promise<RawSourceDocument[]> {
  const ai = getGeminiClient();
  if (!ai) {
    throw new Error('Web Search API key is not configured in Settings > Secrets.');
  }

  const interaction = await ai.interactions.create({
    model: 'gemini-helium',
    input:
      `Write 5 concise, neutral, strictly factual sentences summarizing well-established information about: "${topic}". ` +
      'Each sentence should be self-contained and easy to verify against independent sources. Do not use bullet points or headings.',
    tools: [{ type: 'google_search' }],
    store: false,
  });

  const text = interaction.output_text?.trim() ?? '';
  const urls: Array<{ url: string; title?: string }> = [];
  for (const step of interaction.steps ?? []) {
    if (step.type === 'model_output') {
      for (const block of step.content ?? []) {
        if (block.type === 'text') {
          for (const ann of block.annotations ?? []) {
            if (ann.type === 'url_citation' && ann.url && isSafeHttpUrl(ann.url)) {
              urls.push({ url: ann.url, title: ann.title });
            }
          }
        }
      }
    }
  }

  if (!text) return [];
  const fetchedAt = new Date().toISOString();
  const primary = urls[0];
  const docs: RawSourceDocument[] = [
    {
      id: `web_0_${Date.now()}`,
      source: 'websearch',
      sourceLabel: 'Web Search',
      title: primary?.title || `Live Web Briefing: ${topic}`,
      url: primary?.url || 'https://www.google.com/',
      snippet: text.slice(0, 1100),
      fetchedAt,
    },
  ];

  // Include an additional unique grounded source if returned so citations stay transparent
  const second = urls.find((u) => u.url !== primary?.url);
  if (second) {
    docs.push({
      id: `web_1_${Date.now()}`,
      source: 'websearch',
      sourceLabel: 'Web Search',
      title: second.title || `Cross-Reference: ${topic}`,
      url: second.url,
      snippet: text.slice(0, 700),
      fetchedAt,
    });
  }

  return docs;
}

const SOURCE_LABELS: Record<SourceId, string> = {
  wikipedia: 'Wikipedia',
  openalex: 'OpenAlex',
  arxiv: 'arXiv',
  hackernews: 'Hacker News',
  websearch: 'Web Search',
};

async function startServer() {
  const app = express();
  const httpServer = http.createServer(app);
  app.use(express.json({ limit: '2mb' }));

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });

  app.get('/api/health', (_req, res) => {
    res.json({
      ok: true,
      webSearchConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
    });
  });

  app.get('/api/diagnostics', (_req, res) => {
    res.json({
      ok: true,
      nodeVersion: process.version,
      uptimeSec: Math.floor(process.uptime()),
      webSearchConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      rateLimits: {
        collectPerMin: 12,
        crossVerifyPerMin: 6,
        maxBodyBytes: '2mb',
        maxUpstreamBytes: MAX_UPSTREAM_BYTES,
      },
      persistenceMode: 'client-indexeddb-plus-google-drive',
      cloudDbConfigured: false,
    });
  });

  app.post('/api/collect', async (req, res) => {
    const rl = collectLimiter.check(getClientKey(req));
    if (!rl.allowed) {
      res.setHeader('Retry-After', String(rl.retryAfterSec));
      res.status(429).json({ error: `Rate limit exceeded. Retry in ${rl.retryAfterSec}s.` });
      return;
    }
    const rawTopic = typeof req.body?.topic === 'string' ? req.body.topic.trim() : '';
    const requestedSources: SourceId[] = Array.isArray(req.body?.sources)
      ? req.body.sources.filter((s: unknown): s is SourceId => ALLOWED_SOURCES.has(s as SourceId))
      : ['wikipedia', 'openalex', 'arxiv', 'websearch'];

    if (!rawTopic || rawTopic.length < 2) {
      res.status(400).json({ error: 'Please enter a topic with at least 2 characters.' });
      return;
    }
    const topic = rawTopic.slice(0, 120);
    const sources = requestedSources.length > 0 ? requestedSources : (['wikipedia', 'openalex'] as SourceId[]);

    const docs: RawSourceDocument[] = [];
    const sourceStatuses: SourceStatus[] = [];

    await Promise.all(
      sources.map(async (sourceId) => {
        const start = Date.now();
        try {
          let fetched: RawSourceDocument[] = [];
          if (sourceId === 'wikipedia') fetched = await fetchWikipedia(topic);
          else if (sourceId === 'openalex') fetched = await fetchOpenAlex(topic);
          else if (sourceId === 'arxiv') fetched = await fetchArxiv(topic);
          else if (sourceId === 'hackernews') fetched = await fetchHackerNews(topic);
          else if (sourceId === 'websearch') fetched = await fetchGeminiWebSearch(topic);

          docs.push(...fetched);
          sourceStatuses.push({
            id: sourceId,
            label: SOURCE_LABELS[sourceId],
            ok: fetched.length > 0,
            count: fetched.length,
            latencyMs: Date.now() - start,
            error: fetched.length === 0 ? 'No matching articles returned.' : undefined,
          });
        } catch (err) {
          sourceStatuses.push({
            id: sourceId,
            label: SOURCE_LABELS[sourceId],
            ok: false,
            count: 0,
            latencyMs: Date.now() - start,
            error: err instanceof Error ? err.message : 'Upstream API request failed.',
          });
        }
      })
    );

    const facts = crossVerifyDocuments(docs, { topic, maxFacts: 80 });
    res.json({
      topic,
      documents: docs,
      sourceStatuses,
      facts,
    });
  });

  app.post('/api/cross-verify', async (req, res) => {
    const rl = verifyLimiter.check(getClientKey(req));
    if (!rl.allowed) {
      res.setHeader('Retry-After', String(rl.retryAfterSec));
      res.status(429).json({ error: `Rate limit exceeded. Retry in ${rl.retryAfterSec}s.` });
      return;
    }
    const rawTopic = typeof req.body?.topic === 'string' ? req.body.topic.trim() : '';
    const documents: RawSourceDocument[] = Array.isArray(req.body?.documents)
      ? req.body.documents.slice(0, 14)
      : [];

    if (!rawTopic || documents.length === 0) {
      res.status(400).json({ error: 'Provide a topic and fetched source documents to verify.' });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Deep AI cross-verification requires a Gemini API key in Settings > Secrets.',
      });
      return;
    }

    const digest = documents
      .map(
        (d, i) =>
          `[${i}] Source: ${d.sourceLabel} | Title: ${d.title}\nText: ${d.snippet.slice(0, 450)}`
      )
      .join('\n\n');

    try {
      const interaction = await ai.interactions.create({
        model: 'gemini-helium',
        system_instruction:
          'You are a careful fact-checker building a clean, accurate AI training corpus. ' +
          'Extract strictly factual claims supported by the provided sources, mark status as "verified" only when 2+ sources agree, ' +
          '"conflict" if sources disagree, "partial" if strongly implied, or "single" if only one source states it.',
        input:
          `Topic: "${rawTopic}"\n\nCross-check the following retrieved excerpts and produce 6 to 10 clean, self-contained training sentences with exact supporting source indices:\n\n${digest}`,
        store: false,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                statement: { type: 'string' },
                status: {
                  type: 'string',
                  enum: ['verified', 'partial', 'single', 'conflict'],
                },
                confidence: { type: 'integer' },
                sourceIndices: {
                  type: 'array',
                  items: { type: 'integer' },
                },
                aiNote: { type: 'string' },
              },
              required: ['statement', 'status', 'confidence', 'sourceIndices', 'aiNote'],
            },
          },
        },
      });

      const parsed = JSON.parse(interaction.output_text?.trim() || '[]') as Array<{
        statement: string;
        status: 'verified' | 'partial' | 'single' | 'conflict';
        confidence: number;
        sourceIndices: number[];
        aiNote: string;
      }>;

      const now = new Date().toISOString();
      const verifiedFacts: VerifiedFact[] = parsed
        .filter((item) => typeof item.statement === 'string' && item.statement.trim().length > 20)
        .map((item, idx) => {
          const validCitations = (item.sourceIndices ?? [])
            .filter((i) => Number.isInteger(i) && i >= 0 && i < documents.length)
            .map((i) => {
              const d = documents[i];
              return {
                source: d.source,
                sourceLabel: d.sourceLabel,
                title: d.title,
                url: d.url,
                excerpt: d.snippet.slice(0, 220),
              };
            });

          const distinctSources = new Set(validCitations.map((c) => c.source)).size;
          const clampedConfidence = Math.max(10, Math.min(99, Number(item.confidence) || 60));

          return {
            id: `ai_fact_${Date.now()}_${idx}`,
            topic: rawTopic,
            statement: item.statement.trim(),
            status: item.status,
            confidence: clampedConfidence,
            corroborationCount: validCitations.length,
            distinctSources,
            citations: validCitations,
            approved: item.status === 'verified' || (item.status === 'partial' && clampedConfidence >= 65),
            addedAt: now,
            aiNote: item.aiNote?.trim(),
          };
        });

      res.json({ facts: verifiedFacts });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Cross-verification request failed.';
      res.status(502).json({ error: msg });
    }
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
        allowedHosts: ['.run.app'],
        ws: { server: httpServer },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`ModelFoundry server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
