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

  // Read-only Hugging Face Hub search proxy (models & datasets across Text, Image, Audio, Video, Multimodal)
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
      const url = `https://huggingface.co/api/${kind}?${params.toString()}`;
      if (!isSafeHttpUrl(url)) {
        res.status(400).json({ error: 'Invalid upstream URL.' });
        return;
      }
      const upstream = await fetchWithTimeout(url, 7000);
      if (!upstream.ok) {
        res.status(502).json({ error: `Hugging Face Hub returned HTTP ${upstream.status}.` });
        return;
      }
      const rawItems = (await upstream.json()) as Array<Record<string, unknown>>;
      const items = (Array.isArray(rawItems) ? rawItems : []).slice(0, 10).map((it) => ({
        id: String(it.id || it.modelId || ''),
        author: String(it.author || '').slice(0, 60),
        downloads: Number(it.downloads || 0),
        likes: Number(it.likes || 0),
        pipelineTag: typeof it.pipeline_tag === 'string' ? it.pipeline_tag : undefined,
        gated: Boolean(it.gated),
        libraryName: typeof it.library_name === 'string' ? it.library_name : undefined,
      })).filter((it) => it.id.length > 0);
      res.json({ kind, items });
    } catch (err) {
      res.status(502).json({ error: err instanceof Error ? err.message : 'Hugging Face Hub search failed.' });
    }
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
  ): Promise<CollectedMediaItem[]> {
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
                Artist?: { value?: string };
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
    const fetchedAt = new Date().toISOString();
    const label = normalizeMediaLabel(query);
    const items: CollectedMediaItem[] = [];
    for (const p of pages) {
      const info = p.imageinfo?.[0];
      if (!info?.url || !isSafeHttpUrl(info.url)) continue;
      const mime = String(info.mime || '');
      if (modality === 'image' && !mime.startsWith('image/')) continue;
      if (modality === 'audio' && !mime.startsWith('audio/')) continue;
      if (modality === 'video' && !mime.startsWith('video/')) continue;
      const rawTitle = String(p.title || 'Media item').replace(/^File:/i, '').replace(/\.[a-z0-9]+$/i, '').slice(0, 100);
      const license = stripHtml(String(info.extmetadata?.LicenseShortName?.value || 'CC / Open Wikimedia')).slice(0, 48);
      const author = stripHtml(String(info.extmetadata?.Artist?.value || '')).slice(0, 60) || undefined;
      items.push({
        id: `wm_${modality}_${p.pageid ?? items.length}_${Date.now()}`,
        modality,
        source: 'wikimedia-commons',
        title: rawTitle,
        url: info.url,
        thumbnailUrl: info.thumburl && isSafeHttpUrl(info.thumburl) ? info.thumburl : modality === 'image' ? info.url : undefined,
        pageUrl: info.descriptionurl && isSafeHttpUrl(info.descriptionurl) ? info.descriptionurl : undefined,
        mimeType: mime,
        license,
        author,
        width: typeof info.width === 'number' ? info.width : undefined,
        height: typeof info.height === 'number' ? info.height : undefined,
        durationSec: typeof info.duration === 'number' ? Math.round(info.duration * 10) / 10 : undefined,
        sizeBytes: typeof info.size === 'number' ? info.size : undefined,
        label,
        fetchedAt,
      });
    }
    return items.slice(0, limit);
  }

  async function fetchOpenverseMedia(
    modality: 'image' | 'audio',
    query: string,
    limit = 6
  ): Promise<CollectedMediaItem[]> {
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
        width?: number;
        height?: number;
        duration?: number;
        filetype?: string;
      }>;
    };
    const fetchedAt = new Date().toISOString();
    const label = normalizeMediaLabel(query);
    const items: CollectedMediaItem[] = [];
    for (const r of data.results ?? []) {
      if (!r.url || !isSafeHttpUrl(r.url)) continue;
      const thumb = r.thumbnail && isSafeHttpUrl(r.thumbnail) ? r.thumbnail : modality === 'image' ? r.url : undefined;
      const mime =
        modality === 'image'
          ? r.filetype
            ? `image/${r.filetype}`
            : 'image/jpeg'
          : r.filetype
            ? `audio/${r.filetype}`
            : 'audio/mpeg';
      const lic = r.license
        ? `CC ${r.license.toUpperCase()}${r.license_version ? ` ${r.license_version}` : ''}`
        : 'Creative Commons';
      items.push({
        id: `ov_${modality}_${r.id || items.length}`,
        modality,
        source: 'openverse',
        title: String(r.title || `${modality} sample`).slice(0, 100),
        url: r.url,
        thumbnailUrl: thumb,
        pageUrl: r.foreign_landing_url && isSafeHttpUrl(r.foreign_landing_url) ? r.foreign_landing_url : undefined,
        mimeType: mime,
        license: lic,
        author: r.creator ? String(r.creator).slice(0, 60) : undefined,
        width: typeof r.width === 'number' ? r.width : undefined,
        height: typeof r.height === 'number' ? r.height : undefined,
        durationSec: typeof r.duration === 'number' ? Math.round(r.duration / 100) / 10 : undefined,
        label,
        fetchedAt,
      });
    }
    return items.slice(0, limit);
  }

  async function fetchInternetArchiveMedia(
    modality: 'image' | 'audio' | 'video',
    query: string,
    limit = 4
  ): Promise<CollectedMediaItem[]> {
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
    const res = await fetchWithTimeout(url, 7000);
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
    const fetchedAt = new Date().toISOString();
    const label = normalizeMediaLabel(query);
    const items: CollectedMediaItem[] = [];
    for (const d of data.response?.docs ?? []) {
      const id = String(d.identifier || '').trim();
      if (!id || !/^[a-zA-Z0-9._-]+$/.test(id)) continue;
      const pageUrl = `https://archive.org/details/${encodeURIComponent(id)}`;
      const downloadUrl =
        modality === 'image'
          ? `https://archive.org/services/img/${encodeURIComponent(id)}`
          : `https://archive.org/download/${encodeURIComponent(id)}`;
      const creatorRaw = Array.isArray(d.creator) ? d.creator[0] : d.creator;
      items.push({
        id: `ia_${modality}_${id}`,
        modality,
        source: 'internet-archive',
        title: String(d.title || id).slice(0, 100),
        url: downloadUrl,
        thumbnailUrl: modality === 'image' ? downloadUrl : undefined,
        pageUrl,
        mimeType: modality === 'audio' ? 'audio/mpeg' : modality === 'image' ? 'image/jpeg' : 'video/mp4',
        license: d.licenseurl ? 'Open / Creative Commons' : 'Public Archive (Verify license)',
        author: creatorRaw ? String(creatorRaw).slice(0, 60) : undefined,
        label,
        fetchedAt,
      });
    }
    return items.slice(0, limit);
  }

  // Real public CC-licensed internet media collector (image / audio / video)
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
      const errors: string[] = [];
      let usedQuery = rawQuery;

      const appendUnique = (items: CollectedMediaItem[]) => {
        for (const it of items) {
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

        // Images & Audio prioritize Openverse CC API (fast, reliable, real Creative Commons licenses)
        if (modality === 'image' || modality === 'audio') {
          const ov = await fetchOpenverseMedia(modality, candidateQuery, remaining()).catch((e) => {
            errors.push(e instanceof Error ? e.message : 'Openverse failed');
            return [] as CollectedMediaItem[];
          });
          appendUnique(ov);
        }

        if (results.length < limit) {
          const wm = await fetchWikimediaMedia(modality, candidateQuery, remaining()).catch((e) => {
            errors.push(e instanceof Error ? e.message : 'Wikimedia failed');
            return [] as CollectedMediaItem[];
          });
          appendUnique(wm);
        }

        if (results.length < limit) {
          const ia = await fetchInternetArchiveMedia(modality, candidateQuery, remaining()).catch((e) => {
            errors.push(e instanceof Error ? e.message : 'Internet Archive failed');
            return [] as CollectedMediaItem[];
          });
          appendUnique(ia);
        }
      }

      if (results.length === 0 && errors.length > 0) {
        res.status(502).json({ error: errors[0], modality, items: [], warnings: errors });
        return;
      }

      res.json({
        modality,
        query: usedQuery,
        items: results.slice(0, limit),
        warnings: errors.slice(0, 3),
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
