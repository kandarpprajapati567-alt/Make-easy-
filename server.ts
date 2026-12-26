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
import {
  buildDeterministicParallelPlan,
  normalizeMediaLabel,
  type CollectedMediaItem,
  type MediaModality,
} from './src/lib/parallelAgentWorkflow.ts';
import {
  classifyLicenseValue,
  cleanPlainText,
  cleanWikimediaMetadata,
  extractHfTagFacets,
  extractReadmeSummary,
  inferFormatFromPath,
  isValidHfRepoId,
  normalizeHfDatasetSummary,
  normalizeMimeType,
  selectBestIaMediaFile,
  validateMediaMetadata,
  type HfDatasetDetail,
  type HfDatasetFile,
  type HfDatasetSplit,
  type HfDatasetSummary,
  type HfFieldKey,
  type IaFileEntry,
  type MetadataFieldState,
} from './src/lib/metadataNormalizer.ts';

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

async function fetchWithTimeout(
  url: string,
  timeoutMs = 8000,
  extraHeaders?: Record<string, string>,
  maxBytes = MAX_UPSTREAM_BYTES
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: {
        'User-Agent': 'ModelFoundryApp/1.0 (contact: local-studio@example.org)',
        Accept: 'application/json, application/xml, text/xml, text/plain',
        ...extraHeaders,
      },
    });
    const contentLen = Number(res.headers.get('content-length') || 0);
    if (contentLen > maxBytes) {
      throw new Error(`Upstream response exceeded ${maxBytes} byte safety cap.`);
    }
    return res;
  } finally {
    clearTimeout(timer);
  }
}

function getHfAuthHeaders(): Record<string, string> {
  const token = process.env.HF_TOKEN?.trim();
  return token ? { Authorization: `Bearer ${token}` } : {};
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

  // Read-only Hugging Face Hub search proxy (models & datasets with validated metadata)
  const hfLimiter = new MemoryRateLimiter(15, 60_000);
  app.get('/api/hf/search', async (req, res) => {
    const key = getClientKey(req);
    if (!hfLimiter.check(key).allowed) {
      res.status(429).json({ error: 'Too many Hugging Face Hub search requests. Please wait a moment.' });
      return;
    }
    const kind = req.query.kind === 'datasets' ? 'datasets' : 'models';
    const rawQuery = typeof req.query.q === 'string' ? req.query.q.trim().slice(0, 80) : '';
    const rawTask = typeof req.query.task === 'string' ? req.query.task.trim().slice(0, 48) : '';
    const allowedTasks = new Set([
      '',
      'text-generation',
      'text-classification',
      'image-classification',
      'object-detection',
      'image-segmentation',
      'text-to-image',
      'audio-classification',
      'automatic-speech-recognition',
      'text-to-speech',
      'video-classification',
      'zero-shot-image-classification',
      'image-text-to-text',
    ]);
    if (!allowedTasks.has(rawTask)) {
      res.status(400).json({ error: 'Unsupported Hugging Face pipeline filter.' });
      return;
    }
    try {
      const params = new URLSearchParams({ sort: 'downloads', direction: '-1', limit: '10' });
      if (rawQuery) params.set('search', rawQuery);
      if (kind === 'models' && rawTask) params.set('filter', rawTask);
      if (kind === 'datasets') params.set('full', 'true');
      const url = `https://huggingface.co/api/${kind}?${params.toString()}`;
      if (!isSafeHttpUrl(url)) {
        res.status(400).json({ error: 'Invalid upstream URL.' });
        return;
      }
      const upstream = await fetchWithTimeout(url, 8000, getHfAuthHeaders());
      if (!upstream.ok) {
        res.status(502).json({ error: `Hugging Face Hub returned HTTP ${upstream.status}.` });
        return;
      }
      const rawItems = (await upstream.json()) as Array<Record<string, unknown>>;
      const retrievedAt = new Date().toISOString();
      if (kind === 'datasets') {
        const items: HfDatasetSummary[] = (Array.isArray(rawItems) ? rawItems : [])
          .slice(0, 10)
          .map((it) => normalizeHfDatasetSummary(it, retrievedAt))
          .filter((it): it is HfDatasetSummary => it !== null);
        res.json({
          kind,
          items,
          retrievedAt,
          downloadStatus: 'search-result-only',
        });
        return;
      }
      const items = (Array.isArray(rawItems) ? rawItems : []).slice(0, 10).map((it) => ({
        id: String(it.id || it.modelId || ''),
        author: String(it.author || '').slice(0, 60),
        downloads: Number(it.downloads || 0),
        likes: Number(it.likes || 0),
        pipelineTag: typeof it.pipeline_tag === 'string' ? it.pipeline_tag : undefined,
        gated: Boolean(it.gated),
        libraryName: typeof it.library_name === 'string' ? it.library_name : undefined,
        sourceUrl: `https://huggingface.co/${encodeURIComponent(String(it.id || it.modelId || ''))}`,
        retrievedAt,
      })).filter((it) => it.id.length > 0);
      res.json({ kind, items, retrievedAt });
    } catch (err) {
      res.status(502).json({ error: err instanceof Error ? err.message : 'Hugging Face Hub search failed.' });
    }
  });

  // Full read-only Hugging Face dataset metadata, card summary, file listing & splits inspector
  app.get('/api/hf/dataset', async (req, res) => {
    const key = getClientKey(req);
    if (!hfLimiter.check(key).allowed) {
      res.status(429).json({ error: 'Too many Hugging Face metadata requests. Please wait a moment.' });
      return;
    }
    const rawId = typeof req.query.id === 'string' ? req.query.id.trim() : '';
    if (!isValidHfRepoId(rawId)) {
      res.status(400).json({ error: 'Invalid Hugging Face dataset ID.' });
      return;
    }
    const encodedId = rawId
      .split('/')
      .map((seg) => encodeURIComponent(seg))
      .join('/');
    const sourceUrl = `https://huggingface.co/datasets/${encodedId}`;
    const retrievedAt = new Date().toISOString();
    const authHeaders = getHfAuthHeaders();
    const partialFailures: string[] = [];

    const [metaRes, treeRes, splitsRes, readmeRes] = await Promise.allSettled([
      fetchWithTimeout(`https://huggingface.co/api/datasets/${encodedId}`, 8000, authHeaders),
      fetchWithTimeout(`https://huggingface.co/api/datasets/${encodedId}/tree/main?recursive=true`, 8000, authHeaders),
      fetchWithTimeout(
        `https://datasets-server.huggingface.co/splits?dataset=${encodeURIComponent(rawId)}`,
        8000,
        authHeaders
      ),
      fetchWithTimeout(`https://huggingface.co/datasets/${encodedId}/raw/main/README.md`, 6000, authHeaders, 256 * 1024),
    ]);

    if (metaRes.status !== 'fulfilled' || !metaRes.value.ok) {
      const statusMsg =
        metaRes.status === 'fulfilled'
          ? `HTTP ${metaRes.value.status}`
          : metaRes.reason instanceof Error
            ? metaRes.reason.message
            : 'Request failed';
      res.status(metaRes.status === 'fulfilled' && metaRes.value.status === 404 ? 404 : 502).json({
        error: `Failed to retrieve Hugging Face dataset metadata for "${rawId}" (${statusMsg}).`,
      });
      return;
    }

    const meta = (await metaRes.value.json()) as Record<string, unknown>;
    const cardData =
      meta.cardData && typeof meta.cardData === 'object' ? (meta.cardData as Record<string, unknown>) : null;
    const facets = extractHfTagFacets(meta.tags, cardData);

    // Real file listing from /tree/main (includes exact byte sizes); fallback to siblings without inventing sizes
    const files: HfDatasetFile[] = [];
    if (treeRes.status === 'fulfilled' && treeRes.value.ok) {
      try {
        const treeData = (await treeRes.value.json()) as Array<{
          type?: string;
          path?: string;
          size?: number;
          lfs?: { size?: number; oid?: string };
        }>;
        for (const entry of Array.isArray(treeData) ? treeData : []) {
          if (entry.type && entry.type !== 'file') continue;
          const filePath = typeof entry.path === 'string' ? entry.path.trim() : '';
          if (!filePath || filePath.includes('..')) continue;
          const rawSize =
            typeof entry.lfs?.size === 'number' && entry.lfs.size > 0
              ? entry.lfs.size
              : typeof entry.size === 'number' && entry.size > 0
                ? entry.size
                : null;
          const encodedPath = filePath
            .split('/')
            .map((seg) => encodeURIComponent(seg))
            .join('/');
          files.push({
            path: filePath,
            sizeBytes: rawSize,
            format: inferFormatFromPath(filePath),
            downloadUrl: `https://huggingface.co/datasets/${encodedId}/resolve/main/${encodedPath}`,
            lfsSha256: typeof entry.lfs?.oid === 'string' ? entry.lfs.oid : null,
          });
        }
      } catch {
        partialFailures.push('File tree JSON could not be parsed.');
      }
    } else {
      const reason =
        treeRes.status === 'fulfilled' ? `HTTP ${treeRes.value.status}` : 'network/timeout';
      partialFailures.push(`File listing with sizes unavailable (${reason}); falling back to repo siblings without byte sizes.`);
      const siblings = Array.isArray(meta.siblings) ? (meta.siblings as Array<{ rfilename?: string; size?: number }>) : [];
      for (const s of siblings) {
        const rfilename = typeof s.rfilename === 'string' ? s.rfilename.trim() : '';
        if (!rfilename || rfilename.includes('..')) continue;
        const encodedPath = rfilename
          .split('/')
          .map((seg) => encodeURIComponent(seg))
          .join('/');
        files.push({
          path: rfilename,
          sizeBytes: typeof s.size === 'number' && s.size > 0 ? s.size : null,
          format: inferFormatFromPath(rfilename),
          downloadUrl: `https://huggingface.co/datasets/${encodedId}/resolve/main/${encodedPath}`,
          lfsSha256: null,
        });
      }
    }

    // Real splits from Hugging Face datasets-server
    const splits: HfDatasetSplit[] = [];
    if (splitsRes.status === 'fulfilled' && splitsRes.value.ok) {
      try {
        const splitData = (await splitsRes.value.json()) as {
          splits?: Array<{ config?: string; split?: string; num_examples?: number }>;
          error?: string;
        };
        if (splitData.error) {
          partialFailures.push(`Splits API reported: ${cleanPlainText(splitData.error, 140)}`);
        }
        for (const sp of Array.isArray(splitData.splits) ? splitData.splits : []) {
          if (typeof sp.split === 'string' && sp.split.trim()) {
            splits.push({
              config: typeof sp.config === 'string' && sp.config.trim() ? sp.config.trim() : 'default',
              split: sp.split.trim(),
              numExamples: typeof sp.num_examples === 'number' && sp.num_examples >= 0 ? sp.num_examples : null,
            });
          }
        }
      } catch {
        partialFailures.push('Splits response could not be parsed.');
      }
    } else {
      const reason =
        splitsRes.status === 'fulfilled' ? `HTTP ${splitsRes.value.status}` : 'network/timeout';
      partialFailures.push(`Available splits could not be retrieved (${reason}).`);
    }

    // Dataset card summary from README.md (plain text only, YAML frontmatter stripped)
    let cardSummary: string | null = null;
    if (readmeRes.status === 'fulfilled' && readmeRes.value.ok) {
      try {
        const md = await readmeRes.value.text();
        cardSummary = extractReadmeSummary(md, 480);
      } catch {
        partialFailures.push('Dataset card README could not be read.');
      }
    } else if (readmeRes.status === 'fulfilled' && readmeRes.value.status === 404) {
      partialFailures.push('Dataset card README.md is missing in this repository.');
    } else {
      const reason =
        readmeRes.status === 'fulfilled' ? `HTTP ${readmeRes.value.status}` : 'network/timeout';
      partialFailures.push(`Dataset card README could not be fetched (${reason}).`);
    }

    const description =
      typeof meta.description === 'string' && meta.description.trim()
        ? cleanPlainText(meta.description, 420)
        : null;

    const knownSizes = files.filter((f) => f.sizeBytes !== null).map((f) => f.sizeBytes as number);
    const totalFileBytes =
      knownSizes.length > 0 ? knownSizes.reduce((acc, n) => acc + n, 0) : null;

    const warnings: string[] = [...partialFailures];
    if (facets.licenseState !== 'present') warnings.push(`License metadata is ${facets.licenseState}.`);
    if (facets.languages.length === 0) warnings.push('Language metadata is missing.');
    if (facets.modalities.length === 0) warnings.push('Modality metadata is missing.');
    if (facets.taskCategories.length === 0) warnings.push('Task category metadata is missing.');
    if (files.length === 0) warnings.push('No files reported for main branch.');
    if (splits.length === 0) warnings.push('No verified splits reported by datasets-server.');

    const fieldStates: Record<HfFieldKey, MetadataFieldState> = {
      sourceUrl: 'present',
      license: facets.licenseState,
      cardSummary: cardSummary || description ? 'present' : 'missing',
      tags: facets.tags.length > 0 ? 'present' : 'missing',
      languages: facets.languages.length > 0 ? 'present' : 'missing',
      modalities: facets.modalities.length > 0 ? 'present' : 'missing',
      tasks: facets.taskCategories.length > 0 ? 'present' : 'missing',
      files: files.length > 0 ? 'present' : 'missing',
      splits: splits.length > 0 ? 'present' : 'missing',
      retrievedAt: 'present',
    };

    const detail: HfDatasetDetail = {
      id: rawId,
      author:
        typeof meta.author === 'string' && meta.author.trim()
          ? meta.author.trim().slice(0, 80)
          : rawId.includes('/')
            ? rawId.split('/')[0]
            : 'Unknown',
      downloads: Number.isFinite(Number(meta.downloads)) ? Math.max(0, Number(meta.downloads)) : 0,
      likes: Number.isFinite(Number(meta.likes)) ? Math.max(0, Number(meta.likes)) : 0,
      pipelineTag: typeof meta.pipeline_tag === 'string' ? meta.pipeline_tag : null,
      gated: Boolean(meta.gated),
      libraryName: typeof meta.library_name === 'string' ? meta.library_name : null,
      license: facets.license,
      licenseStatus: facets.licenseState,
      tags: facets.tags,
      languages: facets.languages,
      modalities: facets.modalities,
      taskCategories: facets.taskCategories,
      description,
      cardSummary,
      lastModified: typeof meta.lastModified === 'string' ? meta.lastModified : null,
      sizeCategory: facets.sizeCategory,
      totalFileBytes,
      fileCount: files.length,
      files: files.slice(0, 120),
      splits: splits.slice(0, 60),
      sourceUrl,
      retrievedAt,
      metadataStatus: warnings.length > 0 ? 'partial' : 'complete',
      downloadStatus: 'metadata-fetched',
      warnings,
      fieldStates,
      partialFailures,
    };

    res.json(detail);
  });

  // Free-tier server-side AI Provider Status (never exposes secret values)
  const agentPlanLimiter = new MemoryRateLimiter(12, 60_000);
  const mediaCollectLimiter = new MemoryRateLimiter(15, 60_000);
  const imgProxyLimiter = new MemoryRateLimiter(45, 60_000);
  const ALLOWED_IMAGE_PROXY_HOSTS = new Set([
    'upload.wikimedia.org',
    'commons.wikimedia.org',
    'live.staticflickr.com',
    'api.openverse.org',
    'archive.org',
    'images-assets.nasa.gov',
  ]);

  function getAgentProviderMeta() {
    const hasOpenRouter = Boolean(process.env.OPENROUTER_API_KEY?.trim());
    const hasGroq = Boolean(process.env.GROQ_API_KEY?.trim());
    const hasGemini = Boolean(process.env.GEMINI_API_KEY?.trim());
    const hasHfToken = Boolean(process.env.HF_TOKEN?.trim());
    const sourcesList = [
      'Openverse (CC Images & Audio)',
      'Wikimedia Commons (Images/Audio/Video)',
      'Internet Archive (Audio/Video)',
      'Wikipedia / OpenAlex / arXiv',
      'Hugging Face Hub',
    ];
    if (hasOpenRouter) {
      return {
        openrouter: true,
        groq: hasGroq,
        gemini: hasGemini,
        hfToken: hasHfToken,
        activeProvider: 'openrouter' as const,
        activeModel: 'meta-llama/llama-3.3-70b-instruct:free',
        freeMediaSources: sourcesList,
      };
    }
    if (hasGroq) {
      return {
        openrouter: false,
        groq: true,
        gemini: hasGemini,
        hfToken: hasHfToken,
        activeProvider: 'groq' as const,
        activeModel: 'llama-3.3-70b-versatile',
        freeMediaSources: sourcesList,
      };
    }
    if (hasGemini) {
      return {
        openrouter: false,
        groq: false,
        gemini: true,
        hfToken: hasHfToken,
        activeProvider: 'gemini' as const,
        activeModel: 'gemini-helium',
        freeMediaSources: sourcesList,
      };
    }
    return {
      openrouter: false,
      groq: false,
      gemini: false,
      hfToken: hasHfToken,
      activeProvider: 'local-deterministic' as const,
      activeModel: 'rule-based-parallel-planner',
      freeMediaSources: sourcesList,
    };
  }

  app.get('/api/agents/status', (_req, res) => {
    res.json(getAgentProviderMeta());
  });

  app.post('/api/agents/plan', async (req, res) => {
    const rl = agentPlanLimiter.check(getClientKey(req));
    if (!rl.allowed) {
      res.setHeader('Retry-After', String(rl.retryAfterSec));
      res.status(429).json({ error: `Rate limit exceeded. Retry in ${rl.retryAfterSec}s.` });
      return;
    }
    const rawTopic = typeof req.body?.topic === 'string' ? req.body.topic.trim().slice(0, 120) : '';
    if (!rawTopic || rawTopic.length < 2) {
      res.status(400).json({ error: 'Enter a topic or goal with at least 2 characters.' });
      return;
    }
    const validMods = new Set<MediaModality>(['image', 'audio', 'video', 'text', 'multimodal']);
    const modalities: MediaModality[] = Array.isArray(req.body?.modalities)
      ? req.body.modalities.filter((m: unknown): m is MediaModality => validMods.has(m as MediaModality))
      : ['image', 'audio', 'video', 'text'];
    const upgradeModelName =
      typeof req.body?.upgradeModelName === 'string' ? req.body.upgradeModelName.trim().slice(0, 80) : undefined;
    const preferredEpochs = Number.isFinite(Number(req.body?.preferredEpochs))
      ? Math.max(4, Math.min(40, Math.round(Number(req.body.preferredEpochs))))
      : 10;

    const fallback = buildDeterministicParallelPlan(rawTopic, modalities, {
      upgradeModelName,
      preferredEpochs,
    });
    const meta = getAgentProviderMeta();
    const prompt =
      `You are a dataset & AI training planner. Return ONLY valid JSON (no markdown) with keys: ` +
      `queries { image, audio, video, text, hf }, recommendedEpochs (integer 4..40), ` +
      `recommendedGpuModality ("image"|"audio"|"video"|"multimodal"|"text"), upgradeStrategy (1 concise sentence), rationale (1 concise sentence). ` +
      `IMPORTANT: Keep queries.image, queries.audio, queries.video, and queries.hf SHORT (1 to 2 core words ONLY, never long keyword lists) because public CC media APIs require every word to match. queries.text may be 2 to 4 words. ` +
      `Topic: "${rawTopic}". Target modalities: ${modalities.join(', ')}.` +
      (upgradeModelName ? ` Upgrading existing model: "${upgradeModelName}".` : '');

    const parsePlanJson = (rawText: string) => {
      const cleaned = rawText.replace(/```json\s*/gi, '').replace(/```/g, '').trim();
      const first = cleaned.indexOf('{');
      const last = cleaned.lastIndexOf('}');
      if (first === -1 || last <= first) return null;
      const obj = JSON.parse(cleaned.slice(first, last + 1)) as Record<string, unknown>;
      const q = (obj.queries ?? {}) as Record<string, unknown>;
      const recMod = String(obj.recommendedGpuModality || fallback.recommendedGpuModality);
      const safeMod = (['image', 'audio', 'video', 'multimodal', 'text'].includes(recMod)
        ? recMod
        : fallback.recommendedGpuModality) as typeof fallback.recommendedGpuModality;
      return {
        ...fallback,
        provider: meta.activeProvider,
        model: meta.activeModel,
        queries: {
          image: typeof q.image === 'string' && q.image.trim() ? q.image.trim().slice(0, 90) : fallback.queries.image,
          audio: typeof q.audio === 'string' && q.audio.trim() ? q.audio.trim().slice(0, 90) : fallback.queries.audio,
          video: typeof q.video === 'string' && q.video.trim() ? q.video.trim().slice(0, 90) : fallback.queries.video,
          text: typeof q.text === 'string' && q.text.trim() ? q.text.trim().slice(0, 90) : fallback.queries.text,
          hf: typeof q.hf === 'string' && q.hf.trim() ? q.hf.trim().slice(0, 60) : fallback.queries.hf,
        },
        recommendedEpochs: Number.isFinite(Number(obj.recommendedEpochs))
          ? Math.max(4, Math.min(40, Math.round(Number(obj.recommendedEpochs))))
          : fallback.recommendedEpochs,
        recommendedGpuModality: safeMod,
        upgradeStrategy:
          typeof obj.upgradeStrategy === 'string' && obj.upgradeStrategy.trim()
            ? obj.upgradeStrategy.trim().slice(0, 260)
            : fallback.upgradeStrategy,
        rationale:
          typeof obj.rationale === 'string' && obj.rationale.trim()
            ? obj.rationale.trim().slice(0, 220)
            : fallback.rationale,
      };
    };

    try {
      if (meta.activeProvider === 'openrouter') {
        const apiKey = process.env.OPENROUTER_API_KEY!.trim();
        const orRes = await fetch('https://openrouter.ai/api/v1/chat/completions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
            'HTTP-Referer': process.env.APP_URL || 'http://localhost:3000',
            'X-Title': 'ModelFoundry',
          },
          body: JSON.stringify({
            model: meta.activeModel,
            messages: [{ role: 'user', content: prompt }],
            temperature: 0.2,
            max_tokens: 450,
          }),
        });
        if (orRes.ok) {
          const data = (await orRes.json()) as { choices?: Array<{ message?: { content?: string } }> };
          const text = data.choices?.[0]?.message?.content || '';
          const parsed = parsePlanJson(text);
          if (parsed) {
            res.json(parsed);
            return;
          }
        }
      } else if (meta.activeProvider === 'groq') {
        const apiKey = process.env.GROQ_API_KEY!.trim();
        const gRes = await fetch('https://api.groq.com/openai/v1/chat/completions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${apiKey}`,
          },
          body: JSON.stringify({
            model: meta.activeModel,
            messages: [{ role: 'user', content: prompt }],
            temperature: 0.2,
            max_tokens: 450,
          }),
        });
        if (gRes.ok) {
          const data = (await gRes.json()) as { choices?: Array<{ message?: { content?: string } }> };
          const text = data.choices?.[0]?.message?.content || '';
          const parsed = parsePlanJson(text);
          if (parsed) {
            res.json(parsed);
            return;
          }
        }
      } else if (meta.activeProvider === 'gemini') {
        const ai = getGeminiClient();
        if (ai) {
          const interaction = await ai.interactions.create({
            model: 'gemini-helium',
            input: prompt,
            store: false,
          });
          const parsed = parsePlanJson(interaction.output_text || '');
          if (parsed) {
            res.json(parsed);
            return;
          }
        }
      }
    } catch {
      // Fall back honestly to deterministic planner if upstream free API errors/rate-limits
    }

    res.json({
      ...fallback,
      rationale:
        meta.activeProvider === 'local-deterministic'
          ? 'No server AI provider key configured — using local deterministic parallel planner (free).'
          : `Provider (${meta.activeProvider}) unavailable or rate-limited — fell back to local deterministic parallel planner.`,
    });
  });

  async function fetchWikimediaMedia(
    modality: 'image' | 'audio' | 'video',
    query: string,
    limit = 6
  ): Promise<{ items: CollectedMediaItem[]; warnings: string[] }> {
    const typeFilter =
      modality === 'image' ? 'filetype:bitmap' : modality === 'audio' ? 'filetype:audio' : 'filetype:video';
    const gsrsearch = `${query} ${typeFilter}`;
    const params = new URLSearchParams({
      action: 'query',
      generator: 'search',
      gsrnamespace: '6',
      gsrsearch,
      gsrlimit: String(Math.min(12, Math.max(2, limit))),
      prop: 'imageinfo',
      iiprop: 'url|mime|size|dimensions|extmetadata',
      iiextmetadatafilter: 'LicenseShortName|UsageTerms|LicenseUrl|Artist|Attribution|Credit',
      iiurlwidth: '256',
      format: 'json',
      origin: '*',
    });
    const url = `https://commons.wikimedia.org/w/api.php?${params.toString()}`;
    const res = await fetchWithTimeout(url, 8000);
    if (!res.ok) throw new Error(`Wikimedia Commons HTTP ${res.status}`);
    const data = (await res.json()) as {
      error?: { code?: string; info?: string };
      query?: {
        pages?: Record<
          string,
          {
            pageid?: number;
            title?: string;
            imageinfo?: Array<{
              url?: string;
              thumburl?: string;
              descriptionurl?: string;
              mime?: string;
              width?: number;
              height?: number;
              size?: number;
              duration?: number;
              extmetadata?: {
                LicenseShortName?: { value?: string };
                UsageTerms?: { value?: string };
                LicenseUrl?: { value?: string };
                Artist?: { value?: string };
                Attribution?: { value?: string };
                Credit?: { value?: string };
              };
            }>;
          }
        >;
      };
    };

    if (data.error) {
      throw new Error(`Wikimedia Commons: ${data.error.info || data.error.code || 'API busy'}`);
    }

    const pages = Object.values(data.query?.pages ?? {});
    const retrievedAt = new Date().toISOString();
    const label = normalizeMediaLabel(query);
    const items: CollectedMediaItem[] = [];
    const warnings: string[] = [];

    for (const p of pages) {
      const info = p.imageinfo?.[0];
      if (!info?.url || !isSafeHttpUrl(info.url)) continue;

      const mimeCheck = normalizeMimeType(info.mime, modality, info.url);
      if (!mimeCheck.mimeType || !mimeCheck.mimeType.startsWith(`${modality}/`)) continue;

      const cleanTitle = cleanPlainText(
        String(p.title || 'Media item').replace(/^File:/i, '').replace(/\.[a-z0-9]+$/i, ''),
        120
      );
      const wmMeta = cleanWikimediaMetadata(info.extmetadata ?? {});
      const sourceUrl = info.descriptionurl && isSafeHttpUrl(info.descriptionurl) ? info.descriptionurl : undefined;
      const width = typeof info.width === 'number' && info.width > 0 ? info.width : null;
      const height = typeof info.height === 'number' && info.height > 0 ? info.height : null;
      const durationSec =
        typeof info.duration === 'number' && info.duration > 0
          ? Math.round(info.duration * 10) / 10
          : null;
      const sizeBytes = typeof info.size === 'number' && info.size > 0 ? info.size : null;

      const validation = validateMediaMetadata({
        modality,
        url: info.url,
        sourceUrl: sourceUrl ?? null,
        mimeType: mimeCheck.mimeType,
        license: wmMeta.license,
        author: wmMeta.author,
        sizeBytes,
        width: width ?? undefined,
        height: height ?? undefined,
        durationSec,
        retrievedAt,
      });
      if (!validation.valid) {
        warnings.push(`Skipped Wikimedia item "${cleanTitle}": ${validation.errors.join('; ')}`);
        continue;
      }

      items.push({
        id: `wm_${modality}_${p.pageid ?? items.length}_${Date.now()}`,
        modality,
        source: 'wikimedia-commons',
        title: cleanTitle || 'Wikimedia media item',
        url: info.url,
        thumbnailUrl:
          info.thumburl && isSafeHttpUrl(info.thumburl)
            ? info.thumburl
            : modality === 'image'
              ? info.url
              : undefined,
        pageUrl: sourceUrl,
        sourceUrl,
        mimeType: mimeCheck.mimeType,
        license: wmMeta.license,
        licenseUrl: wmMeta.licenseUrl,
        author: wmMeta.author,
        attribution: wmMeta.attribution,
        width,
        height,
        durationSec,
        sizeBytes,
        label,
        fetchedAt: retrievedAt,
        retrievedAt,
        downloadStatus: 'metadata-fetched',
        metadataStatus: validation.metadataStatus,
        fieldStates: validation.fieldStates,
        metadataWarnings: validation.warnings,
      });
    }
    return { items: items.slice(0, limit), warnings };
  }

  async function fetchOpenverseMedia(
    modality: 'image' | 'audio',
    query: string,
    limit = 6
  ): Promise<{ items: CollectedMediaItem[]; warnings: string[] }> {
    const endpoint = modality === 'image' ? 'images' : 'audio';
    const params = new URLSearchParams({
      q: query,
      page_size: String(Math.min(12, Math.max(1, limit))),
    });
    const url = `https://api.openverse.org/v1/${endpoint}/?${params.toString()}`;
    const res = await fetchWithTimeout(url, 8000);
    if (!res.ok) throw new Error(`Openverse HTTP ${res.status}`);
    const data = (await res.json()) as {
      results?: Array<{
        id?: string;
        title?: string;
        url?: string;
        thumbnail?: string;
        foreign_landing_url?: string;
        creator?: string;
        license?: string;
        license_version?: string;
        license_url?: string;
        width?: number;
        height?: number;
        duration?: number;
        filetype?: string;
        filesize?: number;
      }>;
    };
    const retrievedAt = new Date().toISOString();
    const label = normalizeMediaLabel(query);
    const items: CollectedMediaItem[] = [];
    const warnings: string[] = [];

    for (const r of data.results ?? []) {
      if (!r.url || !isSafeHttpUrl(r.url)) continue;
      const thumb =
        r.thumbnail && isSafeHttpUrl(r.thumbnail) ? r.thumbnail : modality === 'image' ? r.url : undefined;
      const mimeResult = normalizeMimeType(r.filetype, modality, r.url);
      if (mimeResult.state === 'invalid') {
        warnings.push(`Skipped Openverse item "${cleanPlainText(r.title, 60)}": ${mimeResult.note}`);
        continue;
      }

      const rawLic = r.license
        ? `CC ${r.license.toUpperCase()}${r.license_version ? ` ${r.license_version}` : ''}`
        : null;
      const licClassified = classifyLicenseValue(rawLic);
      const licenseUrl = r.license_url && isSafeHttpUrl(r.license_url) ? r.license_url : null;
      const sourceUrl =
        r.foreign_landing_url && isSafeHttpUrl(r.foreign_landing_url) ? r.foreign_landing_url : undefined;
      const author = r.creator ? cleanPlainText(r.creator, 80) || null : null;
      const title = cleanPlainText(r.title, 120) || `${modality} sample`;
      const width = typeof r.width === 'number' && r.width > 0 ? r.width : null;
      const height = typeof r.height === 'number' && r.height > 0 ? r.height : null;
      const durationSec =
        typeof r.duration === 'number' && r.duration > 0
          ? Math.round(r.duration / 100) / 10
          : null;
      const sizeBytes =
        typeof r.filesize === 'number' && r.filesize > 0 ? Math.round(r.filesize) : null;
      const attribution =
        author && licClassified.license ? `${author} · ${licClassified.license}` : null;

      const validation = validateMediaMetadata({
        modality,
        url: r.url,
        sourceUrl: sourceUrl ?? null,
        mimeType: mimeResult.mimeType,
        license: licClassified.license,
        author,
        sizeBytes,
        width: width ?? undefined,
        height: height ?? undefined,
        durationSec,
        retrievedAt,
      });
      if (!validation.valid) {
        warnings.push(`Skipped Openverse item "${title}": ${validation.errors.join('; ')}`);
        continue;
      }

      items.push({
        id: `ov_${modality}_${r.id || items.length}`,
        modality,
        source: 'openverse',
        title,
        url: r.url,
        thumbnailUrl: thumb,
        pageUrl: sourceUrl,
        sourceUrl,
        mimeType: mimeResult.mimeType,
        license: licClassified.license,
        licenseUrl,
        author,
        attribution,
        width,
        height,
        durationSec,
        sizeBytes,
        label,
        fetchedAt: retrievedAt,
        retrievedAt,
        downloadStatus: 'metadata-fetched',
        metadataStatus: validation.metadataStatus,
        fieldStates: validation.fieldStates,
        metadataWarnings: validation.warnings,
      });
    }
    return { items: items.slice(0, limit), warnings };
  }

  async function fetchInternetArchiveMedia(
    modality: 'image' | 'audio' | 'video',
    query: string,
    limit = 4
  ): Promise<{ items: CollectedMediaItem[]; warnings: string[] }> {
    const mediaType = modality === 'audio' ? 'audio' : modality === 'image' ? 'image' : 'movies';
    const q = `(${query}) AND mediatype:(${mediaType})`;
    const params = new URLSearchParams({
      q,
      output: 'json',
      rows: String(Math.min(6, Math.max(1, limit))),
    });
    params.append('fl[]', 'identifier');
    params.append('fl[]', 'title');
    params.append('fl[]', 'creator');
    params.append('fl[]', 'licenseurl');
    const url = `https://archive.org/advancedsearch.php?${params.toString()}`;
    const res = await fetchWithTimeout(url, 8000);
    if (!res.ok) throw new Error(`Internet Archive HTTP ${res.status}`);
    const data = (await res.json()) as {
      response?: {
        docs?: Array<{
          identifier?: string;
          title?: string;
          creator?: string | string[];
          licenseurl?: string;
        }>;
      };
    };

    const docs = (data.response?.docs ?? []).slice(0, Math.min(6, Math.max(1, limit)));
    const retrievedAt = new Date().toISOString();
    const label = normalizeMediaLabel(query);
    const items: CollectedMediaItem[] = [];
    const warnings: string[] = [];

    // Resolve REAL file metadata from https://archive.org/metadata/{id} — NEVER guess URLs or MIME types!
    await Promise.allSettled(
      docs.map(async (d) => {
        const id = String(d.identifier || '').trim();
        if (!id || !/^[a-zA-Z0-9._-]+$/.test(id)) return;
        const pageUrl = `https://archive.org/details/${encodeURIComponent(id)}`;
        try {
          const metaRes = await fetchWithTimeout(
            `https://archive.org/metadata/${encodeURIComponent(id)}`,
            8000,
            undefined,
            4 * 1024 * 1024
          );
          if (!metaRes.ok) {
            warnings.push(`Internet Archive metadata lookup failed for "${id}" (HTTP ${metaRes.status}).`);
            return;
          }
          const metaJson = (await metaRes.json()) as {
            metadata?: {
              title?: string | string[];
              creator?: string | string[];
              licenseurl?: string | string[];
              rights?: string | string[];
            };
            files?: IaFileEntry[];
          };

          const selectedFile = selectBestIaMediaFile(id, metaJson.files, modality);
          if (!selectedFile || !isSafeHttpUrl(selectedFile.downloadUrl)) {
            warnings.push(`Internet Archive item "${id}" has no verified ${modality} file in metadata.`);
            return;
          }

          const pickFirstStr = (v: string | string[] | undefined): string | null =>
            typeof v === 'string' && v.trim()
              ? v.trim()
              : Array.isArray(v) && typeof v[0] === 'string' && v[0].trim()
                ? v[0].trim()
                : null;

          const rawTitle = pickFirstStr(metaJson.metadata?.title) || d.title || id;
          const title = cleanPlainText(rawTitle, 120) || id;
          const rawCreator = pickFirstStr(metaJson.metadata?.creator) || (Array.isArray(d.creator) ? d.creator[0] : d.creator);
          const author = rawCreator ? cleanPlainText(rawCreator, 80) || null : null;

          const rawLicenseUrl = pickFirstStr(metaJson.metadata?.licenseurl) || (typeof d.licenseurl === 'string' ? d.licenseurl.trim() : null);
          const licenseUrl = rawLicenseUrl && isSafeHttpUrl(rawLicenseUrl) ? rawLicenseUrl : null;
          const rawRights = pickFirstStr(metaJson.metadata?.rights);
          // Derive honest license label ONLY from actual rights field or CC license URL path — never invent!
          let rawLicense: string | null = rawRights;
          if (!rawLicense && licenseUrl) {
            if (/creativecommons\.org\/publicdomain\/zero/i.test(licenseUrl)) rawLicense = 'CC0';
            else if (/creativecommons\.org\/publicdomain\/mark/i.test(licenseUrl)) rawLicense = 'Public Domain Mark';
            else {
              const ccMatch = licenseUrl.match(/creativecommons\.org\/licenses\/([a-z-]+)\/([0-9.]+)/i);
              rawLicense = ccMatch ? `CC ${ccMatch[1].toUpperCase()} ${ccMatch[2]}` : null;
            }
          }
          const licClassified = classifyLicenseValue(rawLicense);
          const attribution =
            author && licClassified.license ? `${author} · ${licClassified.license}` : null;

          const validation = validateMediaMetadata({
            modality,
            url: selectedFile.downloadUrl,
            sourceUrl: pageUrl,
            mimeType: selectedFile.mimeType,
            license: licClassified.license,
            author,
            sizeBytes: selectedFile.sizeBytes,
            width: selectedFile.width ?? undefined,
            height: selectedFile.height ?? undefined,
            durationSec: selectedFile.durationSec,
            retrievedAt,
          });
          if (!validation.valid) {
            warnings.push(`Skipped Internet Archive item "${id}": ${validation.errors.join('; ')}`);
            return;
          }

          items.push({
            id: `ia_${modality}_${id}`,
            modality,
            source: 'internet-archive',
            title,
            url: selectedFile.downloadUrl,
            thumbnailUrl:
              modality === 'image'
                ? `https://archive.org/services/img/${encodeURIComponent(id)}`
                : undefined,
            pageUrl,
            sourceUrl: pageUrl,
            mimeType: selectedFile.mimeType,
            license: licClassified.license,
            licenseUrl,
            author,
            attribution,
            width: selectedFile.width,
            height: selectedFile.height,
            durationSec: selectedFile.durationSec,
            sizeBytes: selectedFile.sizeBytes,
            label,
            fetchedAt: retrievedAt,
            retrievedAt,
            downloadStatus: 'metadata-fetched',
            metadataStatus: validation.metadataStatus,
            fieldStates: validation.fieldStates,
            metadataWarnings: validation.warnings,
          });
        } catch (err) {
          warnings.push(
            `Internet Archive metadata lookup failed for "${id}": ${err instanceof Error ? err.message : 'timeout'}`
          );
        }
      })
    );

    return { items: items.slice(0, limit), warnings };
  }

  // Real public CC-licensed internet media collector (image / audio / video)
  // Returns validated metadata & verified file URLs — NEVER treats search results as downloaded training bytes.
  app.post('/api/media/collect', async (req, res) => {
    const rl = mediaCollectLimiter.check(getClientKey(req));
    if (!rl.allowed) {
      res.setHeader('Retry-After', String(rl.retryAfterSec));
      res.status(429).json({ error: `Rate limit exceeded. Retry in ${rl.retryAfterSec}s.` });
      return;
    }
    const modality = req.body?.modality;
    if (modality !== 'image' && modality !== 'audio' && modality !== 'video') {
      res.status(400).json({ error: 'modality must be "image", "audio", or "video".' });
      return;
    }
    const rawQuery = typeof req.body?.query === 'string' ? req.body.query.trim().slice(0, 90) : '';
    if (!rawQuery || rawQuery.length < 2) {
      res.status(400).json({ error: 'Provide a search query with at least 2 characters.' });
      return;
    }
    const fallbackQuery =
      typeof req.body?.fallbackQuery === 'string' ? req.body.fallbackQuery.trim().slice(0, 90) : '';
    const limit = Number.isFinite(Number(req.body?.limit))
      ? Math.max(1, Math.min(12, Math.round(Number(req.body.limit))))
      : 6;

    const buildQueryCandidates = (primary: string, fb: string): string[] => {
      const seen = new Set<string>();
      const out: string[] = [];
      const push = (q: string) => {
        const clean = q.replace(/\s+/g, ' ').trim();
        const key = clean.toLowerCase();
        if (clean.length >= 2 && !seen.has(key)) {
          seen.add(key);
          out.push(clean);
        }
      };
      push(primary);
      const pWords = primary.split(/\s+/).filter(Boolean);
      if (pWords.length > 2) push(pWords.slice(0, 2).join(' '));
      if (fb) {
        push(fb);
        const fWords = fb.split(/\s+/).filter(Boolean);
        if (fWords.length > 1) push(fWords[0]);
      } else if (pWords.length > 1) {
        push(pWords[0]);
      }
      return out.slice(0, 3);
    };

    try {
      const candidates = buildQueryCandidates(rawQuery, fallbackQuery);
      const results: CollectedMediaItem[] = [];
      const seenUrls = new Set<string>();
      const warnings: string[] = [];
      let usedQuery = rawQuery;

      const appendUnique = (batch: { items: CollectedMediaItem[]; warnings: string[] }) => {
        warnings.push(...batch.warnings);
        for (const it of batch.items) {
          if (!seenUrls.has(it.url)) {
            seenUrls.add(it.url);
            results.push(it);
          }
        }
      };

      for (const candidateQuery of candidates) {
        if (results.length >= limit) break;
        usedQuery = candidateQuery;
        const remaining = () => Math.max(2, limit - results.length);

        if (modality === 'image' || modality === 'audio') {
          const ov = await fetchOpenverseMedia(modality, candidateQuery, remaining()).catch((e) => {
            warnings.push(e instanceof Error ? e.message : 'Openverse failed');
            return { items: [] as CollectedMediaItem[], warnings: [] as string[] };
          });
          appendUnique(ov);
        }

        if (results.length < limit) {
          const wm = await fetchWikimediaMedia(modality, candidateQuery, remaining()).catch((e) => {
            warnings.push(e instanceof Error ? e.message : 'Wikimedia failed');
            return { items: [] as CollectedMediaItem[], warnings: [] as string[] };
          });
          appendUnique(wm);
        }

        if (results.length < limit) {
          const ia = await fetchInternetArchiveMedia(modality, candidateQuery, remaining()).catch((e) => {
            warnings.push(e instanceof Error ? e.message : 'Internet Archive failed');
            return { items: [] as CollectedMediaItem[], warnings: [] as string[] };
          });
          appendUnique(ia);
        }
      }

      if (results.length === 0 && warnings.length > 0) {
        res.status(502).json({
          error: warnings[0],
          modality,
          items: [],
          warnings: Array.from(new Set(warnings)).slice(0, 8),
        });
        return;
      }

      const finalItems = results.slice(0, limit);
      const partialMetadataCount = finalItems.filter((it) => it.metadataStatus === 'partial').length;
      res.json({
        modality,
        query: usedQuery,
        items: finalItems,
        warnings: Array.from(new Set(warnings)).slice(0, 8),
        partialMetadataCount,
        downloadStatus: 'metadata-fetched',
      });
    } catch (err) {
      res.status(502).json({ error: err instanceof Error ? err.message : 'Media collection failed.' });
    }
  });

  // Strict allowlisted image thumbnail proxy so browser Canvas can extract real RGB tensors without CORS errors
  app.get('/api/media/image-proxy', async (req, res) => {
    const rl = imgProxyLimiter.check(getClientKey(req));
    if (!rl.allowed) {
      res.status(429).json({ error: 'Image proxy rate limit exceeded.' });
      return;
    }
    const rawUrl = typeof req.query.url === 'string' ? req.query.url.trim() : '';
    let parsed: URL;
    try {
      parsed = new URL(rawUrl);
    } catch {
      res.status(400).json({ error: 'Invalid image URL.' });
      return;
    }
    if (parsed.protocol !== 'https:' || !ALLOWED_IMAGE_PROXY_HOSTS.has(parsed.hostname.toLowerCase())) {
      res.status(403).json({ error: 'Host not permitted by image proxy allowlist.' });
      return;
    }
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 7000);
      try {
        const upstream = await fetch(parsed.toString(), {
          signal: controller.signal,
          redirect: 'manual',
          headers: { 'User-Agent': 'ModelFoundryApp/1.0 (media-tensor-loader)' },
        });
        if (upstream.status >= 300 && upstream.status < 400) {
          res.status(403).json({ error: 'Redirects are not followed by the image proxy.' });
          return;
        }
        if (!upstream.ok) {
          res.status(502).json({ error: `Image host returned HTTP ${upstream.status}.` });
          return;
        }
        const mime = upstream.headers.get('content-type') || '';
        if (!mime.startsWith('image/')) {
          res.status(415).json({ error: 'Upstream resource is not an image.' });
          return;
        }
        const len = Number(upstream.headers.get('content-length') || 0);
        if (len > MAX_UPSTREAM_BYTES) {
          res.status(413).json({ error: 'Image exceeds 2 MB safety limit.' });
          return;
        }
        const buf = Buffer.from(await upstream.arrayBuffer());
        if (buf.byteLength > MAX_UPSTREAM_BYTES) {
          res.status(413).json({ error: 'Image exceeds 2 MB safety limit.' });
          return;
        }
        res.setHeader('Content-Type', mime);
        res.setHeader('Cache-Control', 'public, max-age=3600');
        res.send(buf);
      } finally {
        clearTimeout(timer);
      }
    } catch (err) {
      res.status(502).json({ error: err instanceof Error ? err.message : 'Image proxy request failed.' });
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
    // Prevent vite-plugin-pwa dev entry script from calling import.meta.hot.send() when HMR is disabled.
    app.get('/@vite-plugin-pwa/pwa-entry-point-loaded', (_req, res) => {
      res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
      res.setHeader('Cache-Control', 'no-store');
      res.send('export default function registerDevSW() {}\n');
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
