export interface RateLimitEntry {
  count: number;
  resetAt: number;
}

/**
 * Lightweight in-memory sliding-window rate limiter keyed by client IP + route group.
 * Note: For multi-instance deployments, swap behind a shared store adapter.
 */
export class MemoryRateLimiter {
  private buckets = new Map<string, RateLimitEntry>();
  private readonly maxRequests: number;
  private readonly windowMs: number;
  private readonly maxKeys: number;

  constructor(maxRequests: number, windowMs: number, maxKeys = 5000) {
    this.maxRequests = maxRequests;
    this.windowMs = windowMs;
    this.maxKeys = maxKeys;
  }

  public check(key: string, now = Date.now()): {
    allowed: boolean;
    remaining: number;
    retryAfterSec: number;
  } {
    this.prune(now);
    const existing = this.buckets.get(key);
    if (!existing || now >= existing.resetAt) {
      this.buckets.set(key, { count: 1, resetAt: now + this.windowMs });
      return { allowed: true, remaining: Math.max(0, this.maxRequests - 1), retryAfterSec: 0 };
    }
    if (existing.count >= this.maxRequests) {
      const retryAfterSec = Math.max(1, Math.ceil((existing.resetAt - now) / 1000));
      return { allowed: false, remaining: 0, retryAfterSec };
    }
    existing.count += 1;
    return {
      allowed: true,
      remaining: Math.max(0, this.maxRequests - existing.count),
      retryAfterSec: 0,
    };
  }

  private prune(now: number): void {
    if (this.buckets.size < this.maxKeys) return;
    for (const [k, v] of this.buckets.entries()) {
      if (now >= v.resetAt) this.buckets.delete(k);
    }
    if (this.buckets.size >= this.maxKeys) {
      const oldest = this.buckets.keys().next().value;
      if (oldest !== undefined) this.buckets.delete(oldest);
    }
  }
}

/**
 * Curated allowlist of well-known open-weight base models permitted for LoRA fine-tuning
 * on the Colab worker without opening arbitrary remote repository execution.
 */
export const ALLOWED_HF_BASE_MODELS: ReadonlyArray<{
  id: string;
  label: string;
  approxParamsB: number;
  recommendedVramGb: number;
  licenseNote: string;
}> = [
  {
    id: 'Qwen/Qwen2.5-0.5B',
    label: 'Qwen 2.5 0.5B',
    approxParamsB: 0.49,
    recommendedVramGb: 6,
    licenseNote: 'Apache-2.0 (third-party base)',
  },
  {
    id: 'Qwen/Qwen2.5-0.5B-Instruct',
    label: 'Qwen 2.5 0.5B Instruct',
    approxParamsB: 0.49,
    recommendedVramGb: 6,
    licenseNote: 'Apache-2.0 (third-party base)',
  },
  {
    id: 'Qwen/Qwen2.5-1.5B',
    label: 'Qwen 2.5 1.5B',
    approxParamsB: 1.54,
    recommendedVramGb: 12,
    licenseNote: 'Apache-2.0 (third-party base)',
  },
  {
    id: 'Qwen/Qwen2.5-3B-Instruct',
    label: 'Qwen 2.5 3B Instruct (QLoRA)',
    approxParamsB: 3.09,
    recommendedVramGb: 14,
    licenseNote: 'Qwen Research (check license)',
  },
  {
    id: 'TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    label: 'TinyLlama 1.1B Chat',
    approxParamsB: 1.1,
    recommendedVramGb: 8,
    licenseNote: 'Apache-2.0 (third-party base)',
  },
  {
    id: 'google/gemma-2-2b-it',
    label: 'Gemma 2 2B Instruct (HF Token)',
    approxParamsB: 2.6,
    recommendedVramGb: 14,
    licenseNote: 'Gemma Terms (gated)',
  },
  {
    id: 'microsoft/Phi-3.5-mini-instruct',
    label: 'Phi-3.5 Mini 3.8B (QLoRA)',
    approxParamsB: 3.8,
    recommendedVramGb: 15,
    licenseNote: 'MIT (third-party base)',
  },
];

const ALLOWED_HF_SET = new Set(ALLOWED_HF_BASE_MODELS.map((m) => m.id));

export function isAllowedHfBaseModel(modelId: string): boolean {
  const cleaned = modelId.trim();
  if (!cleaned || cleaned.length > 120) return false;
  return ALLOWED_HF_SET.has(cleaned);
}

/**
 * Generates a cryptographically strong URL-safe bearer token for securing a Colab GPU worker.
 */
export function generateWorkerAccessToken(byteLength = 24): string {
  const bytes = new Uint8Array(byteLength);
  if (typeof globalThis.crypto !== 'undefined' && typeof globalThis.crypto.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    throw new Error('Secure cryptographic RNG unavailable in this runtime.');
  }
  let out = '';
  for (const b of bytes) {
    out += b.toString(16).padStart(2, '0');
  }
  return `mf_${out}`;
}

export function isValidWorkerToken(token: string): boolean {
  const trimmed = token.trim();
  return /^mf_[a-f0-9]{32,128}$/.test(trimmed);
}

export function sanitizeHeaderValue(value: string): string {
  return value.replace(/[\r\n]/g, '').trim();
}

/**
 * Computes a real SHA-256 hex digest using Web Crypto (works in modern browsers and Node 20+).
 */
export async function computeSha256Hex(input: ArrayBuffer | Uint8Array | string): Promise<string> {
  const bytes =
    typeof input === 'string'
      ? new TextEncoder().encode(input)
      : input instanceof Uint8Array
        ? input
        : new Uint8Array(input);
  // Copy into a plain ArrayBuffer slice so TS/WebCrypto BufferSource stays strict
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', copy);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

/**
 * Full HTML text escaper safe for inserting untrusted strings inside HTML elements/attributes.
 */
export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  severity: 'info' | 'warn' | 'critical';
  category: 'auth' | 'storage' | 'gpu' | 'data' | 'agent' | 'security' | 'system';
  message: string;
}

export function createAuditEntry(
  category: AuditLogEntry['category'],
  severity: AuditLogEntry['severity'],
  message: string
): AuditLogEntry {
  return {
    id: `aud_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    timestamp: new Date().toISOString(),
    severity,
    category,
    message: message.slice(0, 300),
  };
}
