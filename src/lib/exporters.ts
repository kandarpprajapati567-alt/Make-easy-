import type { DatasetShard, SavedModel, StorageAccount, VerifiedFact } from '../types';

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function slugify(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 48) || 'custom-ai-model'
  );
}

export function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportJsonWeights(model: SavedModel): string {
  return JSON.stringify(
    {
      format: 'modelfoundry-weights-v1',
      name: model.name,
      topic: model.topic,
      architecture: model.architecture,
      parameterCount: model.parameterCount,
      vocabSize: model.vocabSize,
      contextLen: model.contextLen,
      embedDim: model.embedDim,
      hiddenDim: model.hiddenDim,
      finalLoss: model.finalLoss,
      finalPerplexity: model.finalPerplexity,
      trainingSteps: model.trainingSteps,
      epochsCompleted: model.epochsCompleted,
      createdAt: model.createdAt,
      tokenizer: model.tokenizer,
      weights: model.weights,
      citations: model.citations,
    },
    null,
    2
  );
}

export function exportJsonlCorpus(facts: VerifiedFact[], onlyApproved = true): string {
  const filtered = onlyApproved ? facts.filter((f) => f.approved && f.status !== 'conflict') : facts;
  return filtered
    .map((f) =>
      JSON.stringify({
        text: f.statement,
        topic: f.topic,
        status: f.status,
        confidence: f.confidence,
        sources: f.citations.map((c) => ({ source: c.sourceLabel, title: c.title, url: c.url })),
      })
    )
    .join('\n');
}

export function exportStorageManifest(
  accounts: StorageAccount[],
  shards: DatasetShard[],
  models: SavedModel[]
): string {
  const totalGb = accounts.reduce((sum, a) => sum + a.capacityGb, 0);
  return JSON.stringify(
    {
      format: 'modelfoundry-storage-manifest-v1',
      exportedAt: new Date().toISOString(),
      totalPooledCapacityGb: totalGb,
      accountCount: accounts.length,
      accounts: accounts.map((a) => ({
        id: a.id,
        name: a.name,
        provider: a.provider,
        role: a.role,
        capacityGb: a.capacityGb,
        usedGb: a.usedGb,
        region: a.region,
      })),
      shards,
      models: models.map((m) => ({
        id: m.id,
        name: m.name,
        architecture: m.architecture,
        assignedAccountId: m.assignedAccountId,
        parameterCount: m.parameterCount,
        sizeBytes: m.sizeBytes,
        finalLoss: m.finalLoss,
      })),
    },
    null,
    2
  );
}

// Safely escape JSON inside an HTML <script> block to prevent </script> termination
function safeInlineJson(value: unknown): string {
  return JSON.stringify(value)
    .replace(/</g, '\\u003c')
    .replace(/>/g, '\\u003e')
    .replace(/&/g, '\\u0026')
    .replace(/\u2028/g, '\\u2028')
    .replace(/\u2029/g, '\\u2029');
}

export function exportOfflineHtmlRunner(model: SavedModel): string {
  const payload = safeInlineJson({
    name: model.name,
    topic: model.topic,
    architecture: model.architecture,
    vocabSize: model.vocabSize,
    contextLen: model.contextLen,
    embedDim: model.embedDim,
    hiddenDim: model.hiddenDim,
    parameterCount: model.parameterCount,
    finalLoss: model.finalLoss,
    tokenizer: model.tokenizer,
    weights: model.weights,
  });

  const safeTitle = model.name.replace(/[<>&"']/g, '');

  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>${safeTitle} — Local Offline AI Runner</title>
  <style>
    :root { color-scheme: light; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #f7f8fa; color: #0f172a; padding: 32px 16px; }
    main { max-width: 720px; margin: 0 auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 28px; }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .meta { color: #64748b; font-size: 13px; margin-bottom: 24px; }
    label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; }
    textarea, input[type="range"] { width: 100%; box-sizing: border-box; }
    textarea { padding: 12px; border: 1px solid #cbd5e1; border-radius: 8px; font: inherit; min-height: 76px; }
    .row { display: flex; gap: 16px; margin-top: 14px; align-items: center; flex-wrap: wrap; }
    button { background: #2563eb; color: #fff; border: none; border-radius: 8px; padding: 10px 20px; font-weight: 600; cursor: pointer; font-size: 14px; }
    button:hover { background: #1d4ed8; }
    #output { margin-top: 20px; padding: 16px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; min-height: 60px; white-space: pre-wrap; line-height: 1.6; }
  </style>
</head>
<body>
  <main>
    <h1>${safeTitle}</h1>
    <div class="meta">Architecture: ${model.architecture.toUpperCase()} · ${model.parameterCount.toLocaleString()} params · Final loss: ${model.finalLoss.toFixed(3)} · Runs 100% offline in your browser</div>
    <label for="prompt">Starting prompt</label>
    <textarea id="prompt" placeholder="Type a starting word or phrase from your dataset..."></textarea>
    <div class="row">
      <div style="flex:1;min-width:160px">
        <label for="temp">Creativity (Temperature): <span id="tempVal">0.70</span></label>
        <input id="temp" type="range" min="0.1" max="1.5" step="0.05" value="0.7" />
      </div>
      <div style="flex:1;min-width:160px">
        <label for="len">Max Words: <span id="lenVal">28</span></label>
        <input id="len" type="range" min="5" max="60" step="1" value="28" />
      </div>
      <button id="runBtn">Generate Text</button>
    </div>
    <div id="output" aria-live="polite">Click "Generate Text" to run your model locally.</div>
  </main>
  <script>
    const MODEL = ${payload};
    const tokToId = new Map(MODEL.tokenizer.vocab.map((t, i) => [t, i]));
    const BOS = tokToId.get(MODEL.tokenizer.bosToken) ?? 0;
    const EOS = tokToId.get(MODEL.tokenizer.eosToken) ?? 1;
    const UNK = tokToId.get(MODEL.tokenizer.unkToken) ?? 2;

    function tokenize(s) {
      return (s.normalize('NFC').toLowerCase().match(/[\\p{L}\\p{M}\\p{N}]+(?:'[\\p{L}]+)?|[.,!?;:%।-]/gu) || []);
    }
    function detokenize(tokens) {
      let out = '';
      for (const tok of tokens) {
        if (tok === '<BOS>' || tok === '<EOS>' || tok === '<UNK>') continue;
        if (!out) out = tok.charAt(0).toUpperCase() + tok.slice(1);
        else if (/^[.,!?;:%]$/.test(tok)) out += tok;
        else if (/[.!?]$/.test(out)) out += ' ' + tok.charAt(0).toUpperCase() + tok.slice(1);
        else out += ' ' + tok;
      }
      return out.trim();
    }
    function softmax(arr) {
      let m = -Infinity;
      for (let i = 0; i < arr.length; i++) if (arr[i] > m) m = arr[i];
      let s = 0;
      const out = new Array(arr.length);
      for (let i = 0; i < arr.length; i++) { out[i] = Math.exp(arr[i] - m); s += out[i]; }
      for (let i = 0; i < arr.length; i++) out[i] /= s;
      return out;
    }
    function sigmoid(x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)); }

    function forward(context) {
      const { vocabSize: V, contextLen: C, embedDim: E, hiddenDim: H, architecture } = MODEL;
      const A = MODEL.weights.arrays;
      if (architecture === 'mlp') {
        const inDim = C * E;
        const x = new Array(inDim);
        for (let c = 0; c < C; c++) for (let e = 0; e < E; e++) x[c * E + e] = A.emb[(context[c] || 0) * E + e];
        const h = new Array(H);
        for (let i = 0; i < H; i++) {
          let s = A.b1[i];
          for (let j = 0; j < inDim; j++) s += A.w1[i * inDim + j] * x[j];
          h[i] = Math.tanh(s);
        }
        const logits = new Array(V);
        for (let v = 0; v < V; v++) {
          let s = A.b2[v];
          for (let i = 0; i < H; i++) s += A.w2[v * H + i] * h[i];
          logits[v] = s;
        }
        return softmax(logits);
      }
      if (architecture === 'gru') {
        const gateIn = E + H;
        let h = new Array(H).fill(0);
        for (let t = 0; t < C; t++) {
          const xh = new Array(gateIn);
          for (let e = 0; e < E; e++) xh[e] = A.emb[(context[t] || 0) * E + e];
          for (let i = 0; i < H; i++) xh[E + i] = h[i];
          const z = new Array(H), r = new Array(H);
          for (let i = 0; i < H; i++) {
            let sz = A.bz[i], sr = A.br[i];
            for (let j = 0; j < gateIn; j++) { sz += A.wz[i * gateIn + j] * xh[j]; sr += A.wr[i * gateIn + j] * xh[j]; }
            z[i] = sigmoid(sz); r[i] = sigmoid(sr);
          }
          const xrh = xh.slice();
          for (let i = 0; i < H; i++) xrh[E + i] = r[i] * h[i];
          const next = new Array(H);
          for (let i = 0; i < H; i++) {
            let sh = A.bh[i];
            for (let j = 0; j < gateIn; j++) sh += A.wh[i * gateIn + j] * xrh[j];
            next[i] = (1 - z[i]) * h[i] + z[i] * Math.tanh(sh);
          }
          h = next;
        }
        const logits = new Array(V);
        for (let v = 0; v < V; v++) {
          let s = A.bo[v];
          for (let i = 0; i < H; i++) s += A.wo[v * H + i] * h[i];
          logits[v] = s;
        }
        return softmax(logits);
      }
      // transformer
      const invSqrtE = 1 / Math.sqrt(E);
      const x = new Array(C * E);
      for (let t = 0; t < C; t++) for (let e = 0; e < E; e++) x[t * E + e] = A.emb[(context[t] || 0) * E + e] + A.pos[t * E + e];
      const lastT = C - 1;
      const q = new Array(E).fill(0);
      for (let i = 0; i < E; i++) for (let j = 0; j < E; j++) q[i] += A.wq[i * E + j] * x[lastT * E + j];
      const K = new Array(C * E).fill(0), Vm = new Array(C * E).fill(0);
      for (let t = 0; t < C; t++) for (let i = 0; i < E; i++) for (let j = 0; j < E; j++) {
        K[t * E + i] += A.wk[i * E + j] * x[t * E + j];
        Vm[t * E + i] += A.wv[i * E + j] * x[t * E + j];
      }
      const scores = new Array(C);
      for (let t = 0; t < C; t++) {
        let d = 0;
        for (let i = 0; i < E; i++) d += q[i] * K[t * E + i];
        scores[t] = d * invSqrtE;
      }
      const attn = softmax(scores);
      const ctx = new Array(E).fill(0);
      for (let t = 0; t < C; t++) for (let i = 0; i < E; i++) ctx[i] += attn[t] * Vm[t * E + i];
      const r1 = new Array(E);
      for (let i = 0; i < E; i++) {
        let s = 0;
        for (let j = 0; j < E; j++) s += A.wo_attn[i * E + j] * ctx[j];
        r1[i] = x[lastT * E + i] + s;
      }
      const fh = new Array(H);
      for (let i = 0; i < H; i++) {
        let s = A.bf1[i];
        for (let j = 0; j < E; j++) s += A.wf1[i * E + j] * r1[j];
        fh[i] = Math.tanh(s);
      }
      const r2 = new Array(E);
      for (let i = 0; i < E; i++) {
        let s = A.bf2[i];
        for (let j = 0; j < H; j++) s += A.wf2[i * H + j] * fh[j];
        r2[i] = r1[i] + s;
      }
      const logits = new Array(V);
      for (let v = 0; v < V; v++) {
        let s = A.bhead[v];
        for (let i = 0; i < E; i++) s += A.whead[v * E + i] * r2[i];
        logits[v] = s;
      }
      return softmax(logits);
    }

    function generate(prompt, maxTokens, temp) {
      const ids = tokenize(prompt).map((t) => tokToId.get(t) ?? UNK);
      const ctx = new Array(MODEL.contextLen).fill(BOS);
      const tail = ids.slice(-MODEL.contextLen);
      for (let i = 0; i < tail.length; i++) ctx[MODEL.contextLen - tail.length + i] = tail[i];
      const out = ids.slice();
      for (let step = 0; step < maxTokens; step++) {
        const probs = forward(ctx);
        let sum = 0;
        const scaled = probs.map((p, i) => {
          if (i === BOS || i === UNK) return 0;
          const v = Math.pow(Math.max(1e-8, p), 1 / Math.max(0.05, temp));
          sum += v;
          return v;
        });
        let r = Math.random() * sum, pick = EOS;
        for (let i = 0; i < scaled.length; i++) { r -= scaled[i]; if (r <= 0) { pick = i; break; } }
        if (pick === EOS) break;
        out.push(pick); ctx.shift(); ctx.push(pick);
      }
      return detokenize(out.map((id) => MODEL.tokenizer.vocab[id] || '<UNK>'));
    }

    const tempEl = document.getElementById('temp');
    const lenEl = document.getElementById('len');
    tempEl.addEventListener('input', () => { document.getElementById('tempVal').textContent = Number(tempEl.value).toFixed(2); });
    lenEl.addEventListener('input', () => { document.getElementById('lenVal').textContent = lenEl.value; });
    document.getElementById('runBtn').addEventListener('click', () => {
      const txt = generate(document.getElementById('prompt').value, Number(lenEl.value), Number(tempEl.value));
      document.getElementById('output').textContent = txt || '(Try a starting word from your training data.)';
    });
  </script>
</body>
</html>`;
}

export function exportPythonRunner(model: SavedModel): string {
  const filename = `${slugify(model.name)}-weights.json`;
  return `#!/usr/bin/env python3
"""
Local zero-dependency Python 3 runner for "${model.name.replace(/["\\\r\n]/g, '')}".
Usage:
  1. Download "${filename}" from ModelFoundry into the same folder as this script.
  2. Run: python3 run_${slugify(model.name).replace(/-/g, '_')}.py "your starting prompt"
"""
import json, math, random, re, sys

WEIGHTS_FILE = "${filename}"

def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [x / s for x in exps]

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))

def tokenize(text):
    return re.findall(r"[\\w\\u0900-\\u097F]+(?:'[\\w]+)?|[.,!?;:%।-]", text.lower(), flags=re.UNICODE)

def detokenize(tokens):
    out = ""
    for tok in tokens:
        if tok in ("<BOS>", "<EOS>", "<UNK>"):
            continue
        if not out:
            out = tok.capitalize()
        elif re.fullmatch(r"[.,!?;:%]", tok):
            out += tok
        elif re.search(r"[.!?]$", out):
            out += " " + tok.capitalize()
        else:
            out += " " + tok
    return out.strip()

def forward(model, ctx):
    V, C, E, H = model["vocabSize"], model["contextLen"], model["embedDim"], model["hiddenDim"]
    arch = model["architecture"]
    A = model["weights"]["arrays"]

    if arch == "mlp":
        in_dim = C * E
        x = [A["emb"][(ctx[c] or 0) * E + e] for c in range(C) for e in range(E)]
        h = [math.tanh(A["b1"][i] + sum(A["w1"][i * in_dim + j] * x[j] for j in range(in_dim))) for i in range(H)]
        logits = [A["b2"][v] + sum(A["w2"][v * H + i] * h[i] for i in range(H)) for v in range(V)]
        return softmax(logits)

    if arch == "gru":
        gate_in = E + H
        h = [0.0] * H
        for t in range(C):
            xh = [A["emb"][(ctx[t] or 0) * E + e] for e in range(E)] + h
            z = [sigmoid(A["bz"][i] + sum(A["wz"][i * gate_in + j] * xh[j] for j in range(gate_in))) for i in range(H)]
            r = [sigmoid(A["br"][i] + sum(A["wr"][i * gate_in + j] * xh[j] for j in range(gate_in))) for i in range(H)]
            xrh = xh[:E] + [r[i] * h[i] for i in range(H)]
            ht = [math.tanh(A["bh"][i] + sum(A["wh"][i * gate_in + j] * xrh[j] for j in range(gate_in))) for i in range(H)]
            h = [(1.0 - z[i]) * h[i] + z[i] * ht[i] for i in range(H)]
        logits = [A["bo"][v] + sum(A["wo"][v * H + i] * h[i] for i in range(H)) for v in range(V)]
        return softmax(logits)

    # causal transformer
    inv_sqrt = 1.0 / math.sqrt(E)
    x = [A["emb"][(ctx[t] or 0) * E + e] + A["pos"][t * E + e] for t in range(C) for e in range(E)]
    last_t = C - 1
    q = [sum(A["wq"][i * E + j] * x[last_t * E + j] for j in range(E)) for i in range(E)]
    K = [[sum(A["wk"][i * E + j] * x[t * E + j] for j in range(E)) for i in range(E)] for t in range(C)]
    Vm = [[sum(A["wv"][i * E + j] * x[t * E + j] for j in range(E)) for i in range(E)] for t in range(C)]
    attn = softmax([sum(q[i] * K[t][i] for i in range(E)) * inv_sqrt for t in range(C)])
    ctx_v = [sum(attn[t] * Vm[t][i] for t in range(C)) for i in range(E)]
    r1 = [x[last_t * E + i] + sum(A["wo_attn"][i * E + j] * ctx_v[j] for j in range(E)) for i in range(E)]
    fh = [math.tanh(A["bf1"][i] + sum(A["wf1"][i * E + j] * r1[j] for j in range(E))) for i in range(H)]
    r2 = [r1[i] + A["bf2"][i] + sum(A["wf2"][i * H + j] * fh[j] for j in range(H)) for i in range(E)]
    logits = [A["bhead"][v] + sum(A["whead"][v * E + i] * r2[i] for i in range(E)) for v in range(V)]
    return softmax(logits)

def generate(model, prompt, max_tokens=28, temperature=0.7):
    vocab = model["tokenizer"]["vocab"]
    t2i = {t: i for i, t in enumerate(vocab)}
    bos, eos, unk = t2i.get("<BOS>", 0), t2i.get("<EOS>", 1), t2i.get("<UNK>", 2)
    ids = [t2i.get(t, unk) for t in tokenize(prompt)]
    ctx = [bos] * model["contextLen"]
    tail = ids[-model["contextLen"]:]
    for i, tid in enumerate(tail):
        ctx[model["contextLen"] - len(tail) + i] = tid
    out = list(ids)
    for _ in range(max_tokens):
        probs = forward(model, ctx)
        scaled = [0.0 if i in (bos, unk) else (max(1e-8, p) ** (1.0 / max(0.05, temperature))) for i, p in enumerate(probs)]
        total = sum(scaled) or 1.0
        r, pick = random.random() * total, eos
        for i, v in enumerate(scaled):
            r -= v
            if r <= 0:
                pick = i
                break
        if pick == eos:
            break
        out.append(pick)
        ctx = ctx[1:] + [pick]
    return detokenize([vocab[i] for i in out])

if __name__ == "__main__":
    with open(WEIGHTS_FILE, "r", encoding="utf-8") as f:
        model = json.load(f)
    prompt = " ".join(sys.argv[1:]).strip()
    if not prompt:
        prompt = input("Enter prompt: ").strip()
    print("\\n" + generate(model, prompt) + "\\n")
`;
}

export function exportNodeRunner(model: SavedModel): string {
  const filename = `${slugify(model.name)}-weights.json`;
  return `// Local zero-dependency Node.js runner for "${model.name}"
// 1. Place "${filename}" in the same directory as this file.
// 2. Run: node run-${slugify(model.name)}.mjs "your starting prompt"
import fs from 'node:fs';

const model = JSON.parse(fs.readFileSync('${filename}', 'utf8'));
const t2i = new Map(model.tokenizer.vocab.map((t, i) => [t, i]));
const BOS = t2i.get('<BOS>') ?? 0, EOS = t2i.get('<EOS>') ?? 1, UNK = t2i.get('<UNK>') ?? 2;

const tokenize = (s) => s.normalize('NFC').toLowerCase().match(/[\\p{L}\\p{M}\\p{N}]+(?:'[\\p{L}]+)?|[.,!?;:%।-]/gu) || [];
const sigmoid = (x) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));
const softmax = (logits) => {
  const m = Math.max(...logits);
  const ex = logits.map((v) => Math.exp(v - m));
  const s = ex.reduce((a, b) => a + b, 0) || 1;
  return ex.map((v) => v / s);
};

function forward(ctx) {
  const { vocabSize: V, contextLen: C, embedDim: E, hiddenDim: H, architecture } = model;
  const A = model.weights.arrays;
  if (architecture === 'mlp') {
    const inDim = C * E;
    const x = Array.from({ length: inDim }, (_, k) => A.emb[(ctx[Math.floor(k / E)] || 0) * E + (k % E)]);
    const h = Array.from({ length: H }, (_, i) => Math.tanh(A.b1[i] + x.reduce((s, xv, j) => s + A.w1[i * inDim + j] * xv, 0)));
    return softmax(Array.from({ length: V }, (_, v) => A.b2[v] + h.reduce((s, hv, i) => s + A.w2[v * H + i] * hv, 0)));
  }
  if (architecture === 'gru') {
    const gateIn = E + H;
    let h = new Array(H).fill(0);
    for (let t = 0; t < C; t++) {
      const xh = [...Array.from({ length: E }, (_, e) => A.emb[(ctx[t] || 0) * E + e]), ...h];
      const z = Array.from({ length: H }, (_, i) => sigmoid(A.bz[i] + xh.reduce((s, v, j) => s + A.wz[i * gateIn + j] * v, 0)));
      const r = Array.from({ length: H }, (_, i) => sigmoid(A.br[i] + xh.reduce((s, v, j) => s + A.wr[i * gateIn + j] * v, 0)));
      const xrh = [...xh.slice(0, E), ...h.map((hv, i) => r[i] * hv)];
      const ht = Array.from({ length: H }, (_, i) => Math.tanh(A.bh[i] + xrh.reduce((s, v, j) => s + A.wh[i * gateIn + j] * v, 0)));
      h = h.map((hv, i) => (1 - z[i]) * hv + z[i] * ht[i]);
    }
    return softmax(Array.from({ length: V }, (_, v) => A.bo[v] + h.reduce((s, hv, i) => s + A.wo[v * H + i] * hv, 0)));
  }
  const invSqrt = 1 / Math.sqrt(E);
  const x = Array.from({ length: C * E }, (_, k) => {
    const t = Math.floor(k / E), e = k % E;
    return A.emb[(ctx[t] || 0) * E + e] + A.pos[k];
  });
  const last = C - 1;
  const q = Array.from({ length: E }, (_, i) => Array.from({ length: E }, (_, j) => A.wq[i * E + j] * x[last * E + j]).reduce((a, b) => a + b, 0));
  const K = Array.from({ length: C }, (_, t) => Array.from({ length: E }, (_, i) => Array.from({ length: E }, (_, j) => A.wk[i * E + j] * x[t * E + j]).reduce((a, b) => a + b, 0)));
  const Vm = Array.from({ length: C }, (_, t) => Array.from({ length: E }, (_, i) => Array.from({ length: E }, (_, j) => A.wv[i * E + j] * x[t * E + j]).reduce((a, b) => a + b, 0)));
  const attn = softmax(K.map((kt) => kt.reduce((s, v, i) => s + v * q[i], 0) * invSqrt));
  const cv = Array.from({ length: E }, (_, i) => attn.reduce((s, w, t) => s + w * Vm[t][i], 0));
  const r1 = Array.from({ length: E }, (_, i) => x[last * E + i] + cv.reduce((s, v, j) => s + A.wo_attn[i * E + j] * v, 0));
  const fh = Array.from({ length: H }, (_, i) => Math.tanh(A.bf1[i] + r1.reduce((s, v, j) => s + A.wf1[i * E + j] * v, 0)));
  const r2 = Array.from({ length: E }, (_, i) => r1[i] + A.bf2[i] + fh.reduce((s, v, j) => s + A.wf2[i * H + j] * v, 0));
  return softmax(Array.from({ length: V }, (_, v) => A.bhead[v] + r2.reduce((s, rv, i) => s + A.whead[v * E + i] * rv, 0)));
}

const prompt = process.argv.slice(2).join(' ').trim();
const ids = tokenize(prompt).map((t) => t2i.get(t) ?? UNK);
const ctx = new Array(model.contextLen).fill(BOS);
ids.slice(-model.contextLen).forEach((id, i, arr) => { ctx[model.contextLen - arr.length + i] = id; });
const out = [...ids];
for (let step = 0; step < 28; step++) {
  const probs = forward(ctx);
  const scaled = probs.map((p, i) => (i === BOS || i === UNK ? 0 : Math.pow(Math.max(1e-8, p), 1 / 0.7)));
  let r = Math.random() * (scaled.reduce((a, b) => a + b, 0) || 1), pick = EOS;
  for (let i = 0; i < scaled.length; i++) { r -= scaled[i]; if (r <= 0) { pick = i; break; } }
  if (pick === EOS) break;
  out.push(pick); ctx.shift(); ctx.push(pick);
}
console.log(out.map((id) => model.tokenizer.vocab[id]).filter((t) => !['<BOS>','<EOS>','<UNK>'].includes(t)).join(' ').replace(/\\s+([.,!?;:%])/g, '$1'));
`;
}
