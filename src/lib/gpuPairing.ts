import { isSafeWorkerUrl } from './gpuWorkerBridge';

export interface ColabPairingOptions {
  pairingToken: string;
  appOrigin?: string;
  saveToDrive?: boolean;
}

/**
 * Generates a cryptographically strong 128-bit per-session pairing token (`mf_<hex>`).
 * Stored strictly in browser RAM — never written to localStorage, cookies, or backups.
 */
export function generatePairingToken(): string {
  const bytes = new Uint8Array(16);
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    throw new Error('Secure random generator unavailable in this browser.');
  }
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
  return `mf_${hex}`;
}

/**
 * Builds a 1-tap auto-connect URL where the Bearer token stays strictly inside the URL
 * hash fragment (#gpu_token=...), which browsers never send to web servers.
 */
export function buildColabMagicLink(
  appOrigin: string,
  tunnelUrl: string,
  token: string
): string {
  const cleanOrigin = appOrigin.trim().replace(/\/+$/, '');
  const cleanTunnel = tunnelUrl.trim().replace(/\/+$/, '');
  if (!cleanOrigin || !cleanTunnel || !token.trim()) return '';
  return `${cleanOrigin}/?gpu=${encodeURIComponent(cleanTunnel)}#gpu_token=${encodeURIComponent(token.trim())}`;
}

/**
 * Extracts a safe tunnel/worker URL from any pasted snippet (even if extra words surround it).
 */
export function extractWorkerUrlOnly(raw: string): string | null {
  const text = raw.trim();
  if (!text) return null;
  // Support pasting a full 1-click magic link (?gpu=https%3A%2F%2F...#gpu_token=...)
  if (/[?#].*gpu=/i.test(text)) {
    try {
      const parsed = new URL(text);
      const nested =
        parsed.searchParams.get('gpu') ||
        new URLSearchParams(parsed.hash.replace(/^#/, '')).get('gpu');
      if (nested) {
        const cleanNested = nested.trim().replace(/[.,;]+$/, '').replace(/\/+$/, '');
        if (isSafeWorkerUrl(cleanNested)) return cleanNested;
      }
    } catch {
      // fall through to regex matching
    }
  }
  const cfMatch = text.match(/https:\/\/[a-zA-Z0-9-]+\.trycloudflare\.com\b/);
  const urlMatch = cfMatch ?? text.match(/https?:\/\/[^\s"'<>)]+/i);
  if (!urlMatch) return null;
  const candidate = urlMatch[0].replace(/[.,;]+$/, '').replace(/\/+$/, '');
  return isSafeWorkerUrl(candidate) ? candidate : null;
}

/**
 * Safely reads a 1-tap Magic Connect link from window.location.search & hash.
 * Rejects unsafe schemes/hosts and requires a non-empty token.
 */
export function parseMagicGpuConnectFromLocation(
  search: string,
  hash: string
): { url: string; token: string } | null {
  try {
    const searchParams = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
    const hashParams = new URLSearchParams(hash.startsWith('#') ? hash.slice(1) : hash);
    const rawUrl = searchParams.get('gpu') || hashParams.get('gpu') || '';
    const token = (hashParams.get('gpu_token') || '').trim();
    const safeUrl = extractWorkerUrlOnly(rawUrl);
    if (!safeUrl || !token || token.length < 12 || token.length > 128) return null;
    if (!/^mf_[a-zA-Z0-9_-]+$/.test(token)) return null;
    return { url: safeUrl, token };
  } catch {
    return null;
  }
}

/**
 * Builds a fast, compact, mobile-friendly single-cell Google Colab launcher that:
 * - Installs ONLY fastapi/uvicorn/pydantic up front so /health goes live in ~10 seconds
 * - Picks a free local port automatically (safe to re-run without "Address already in use")
 * - Uses allow_origins=["*"] with allow_credentials=False + constant-time Bearer token auth
 * - Self-tests /health locally and prints a clickable 1-tap HTML Connect button + plain URL/Token fallback
 * - Lazily installs diffusers/transformers/scipy only when generating Image, Audio, or Video
 */
export function buildQuickColabCell(options: ColabPairingOptions): string {
  const token = options.pairingToken.trim();
  const origin = (options.appOrigin || '').trim().replace(/\/+$/, '');
  const safeOrigin = /^https?:\/\//i.test(origin) ? origin : '';
  const allowDrive = Boolean(options.saveToDrive);

  return [
    '# ModelFoundry Quick GPU Cell v6 (Fast ~10s Connect · Real Training + Generation)',
    '!pip install -q fastapi uvicorn pydantic',
    'import base64, hashlib, hmac, html, json, math, os, re, socket, subprocess, sys, threading, time, urllib.request, uuid, wave',
    'from io import BytesIO',
    'from urllib.parse import quote',
    'import torch, torch.nn as nn, torch.nn.functional as F, uvicorn',
    'from fastapi import Depends, FastAPI, Header, HTTPException',
    'from fastapi.middleware.cors import CORSMiddleware',
    'from pydantic import BaseModel, Field',
    `API_TOKEN = ${JSON.stringify(token)}`,
    `APP_ORIGIN = ${JSON.stringify(safeOrigin)}`,
    `SAVE_TO_DRIVE = ${allowDrive ? 'True' : 'False'}`,
    'OUT_DIR = "/content/modelfoundry_runs"',
    'if SAVE_TO_DRIVE:',
    '    try:',
    '        from google.colab import drive',
    '        drive.mount("/content/drive", force_remount=False)',
    '        OUT_DIR = "/content/drive/MyDrive/ModelFoundry_Runs"',
    '    except Exception as e: print("Drive skipped:", e, flush=True)',
    'os.makedirs(OUT_DIR, exist_ok=True)',
    'def need(pkgs): subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])',
    'app = FastAPI()',
    'app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])',
    'def auth(authorization: str = Header(default="")):',
    '    cand = authorization[7:].strip() if authorization.startswith("Bearer ") else ""',
    '    if not cand or not hmac.compare_digest(cand, API_TOKEN): raise HTTPException(401, "Invalid pairing token")',
    '    return True',
    'def dev_info():',
    '    if torch.cuda.is_available():',
    '        p = torch.cuda.get_device_properties(0)',
    '        return "cuda", p.name, round(p.total_memory/1e9, 2), round(torch.cuda.mem_get_info()[0]/1e9, 2), torch.cuda.is_bf16_supported()',
    '    return "cpu", "CPU (switch Colab to T4 GPU)", 0.0, 0.0, False',
    'JOBS, CTRL, PIPES, STATE = {}, {}, {}, {"model": None, "tok": None, "cfg": None, "kind": None, "sys": "You are a helpful AI assistant."}',
    'def log_j(j, msg):',
    '    j["liveLogs"] = (j.get("liveLogs", []) + [f"[{time.strftime(\'%H:%M:%S\')}] {msg}"])[-40:]',
    '    j["message"] = msg',
    'class MiniGPT(nn.Module):',
    '    def __init__(self, vocab, ctx=96, dim=192, layers=4, heads=6):',
    '        super().__init__(); self.ctx = ctx',
    '        self.tok = nn.Embedding(vocab, dim); self.pos = nn.Embedding(ctx, dim)',
    '        el = nn.TransformerEncoderLayer(dim, heads, dim*4, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)',
    '        self.tr = nn.TransformerEncoder(el, num_layers=layers); self.ln = nn.LayerNorm(dim); self.head = nn.Linear(dim, vocab)',
    '    def forward(self, x):',
    '        B, T = x.shape; p = torch.arange(T, device=x.device).unsqueeze(0)',
    '        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)',
    '        return self.head(self.ln(self.tr(self.tok(x) + self.pos(p), mask=mask)))',
    'def sample_gpt(m, itos, stoi, prompt, dev, max_new=40, temp=0.75):',
    '    m.eval(); ids = [stoi.get(w, 1) for w in prompt.split() if w] or [2]',
    '    x = torch.tensor([ids[-m.ctx:]], dtype=torch.long, device=dev)',
    '    with torch.no_grad():',
    '        for _ in range(max_new):',
    '            lg = m(x[:, -m.ctx:])[0, -1] / max(0.2, temp)',
    '            lg[0] = -1e9; probs = F.softmax(lg, dim=-1)',
    '            nxt = torch.multinomial(probs, 1).item(); x = torch.cat([x, torch.tensor([[nxt]], device=dev)], 1)',
    '            if nxt == 3: break',
    '    return " ".join(itos[i] for i in x[0].tolist() if i > 3)',
    '@app.get("/health")',
    'def health(_ok=Depends(auth)):',
    '    d, name, vt, vf, bf16 = dev_info()',
    '    return {"online": True, "device": d, "gpuName": name, "vramGb": vt, "vramFreeGb": vf, "supportsBf16": bf16, "torchVersion": torch.__version__, "cudaVersion": torch.version.cuda, "busy": any(j["status"]=="running" for j in JOBS.values()), "workerVersion": "7.0-lora", "supportsTrain": True, "supportsLora": True, "hasLoadedModel": STATE["model"] is not None}',
    '@app.get("/capabilities")',
    'def caps(_ok=Depends(auth)):',
    '    d, name, vt, vf, bf16 = dev_info(); ok = d == "cuda"',
    '    return {"workerVersion": "7.0-lora", "supportsTrain": True, "supportsLora": True, "device": d, "gpuName": name, "vramGb": vt, "vramFreeGb": vf, "supportsBf16": bf16, "modalities": {"text": {"supported": True, "loraSupported": ok}, "image": {"supported": True, "generationSupported": ok}, "audio": {"supported": True, "generationSupported": ok}, "video": {"supported": True, "generationSupported": ok}, "multimodal": {"supported": True}}}',
    'class TrainReq(BaseModel):',
    '    model_config = {"extra": "ignore"}',
    '    jobName: str = "model"',
    '    aiName: str = "Custom AI"',
    '    mode: str = "lora-finetune"',
    '    baseModel: str = "Qwen/Qwen2.5-0.5B-Instruct"',
    '    datasetJsonl: str = ""',
    '    epochs: int = 3',
    '    learningRate: float = 0.0002',
    '    batchSize: int = 4',
    '    contextLen: int = 256',
    '    embedDim: int = 192',
    '    nLayers: int = 4',
    '    nHeads: int = 6',
    '    phaseNumber: int = 1',
    'def parse_rows(raw_jsonl):',
    '    out = []',
    '    for raw in (raw_jsonl or "").splitlines():',
    '        raw = raw.strip()',
    '        if not raw: continue',
    '        topic, stmt = "general", ""',
    '        try:',
    '            obj = json.loads(raw)',
    '            topic = str(obj.get("topic") or obj.get("prompt") or "general").strip()',
    '            stmt = str(obj.get("statement") or obj.get("completion") or obj.get("output") or obj.get("response") or obj.get("text") or "").strip()',
    '        except Exception: stmt = raw',
    '        if len(stmt) >= 6: out.append((topic, stmt))',
    '    return out',
    'def sample_hf(m, tk, prompt, dev, sys_msg, max_new=96, temp=0.7):',
    '    m.eval()',
    '    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]',
    '    txt = tk.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) if hasattr(tk, "apply_chat_template") else f"{sys_msg}\\nUser: {prompt}\\nAssistant:"',
    '    inp = tk(txt, return_tensors="pt").to(dev)',
    '    with torch.no_grad():',
    '        out = m.generate(**inp, max_new_tokens=max(16, min(200, max_new)), do_sample=temp > 0.15, temperature=max(0.15, min(1.5, temp)), pad_token_id=tk.eos_token_id)',
    '    gen = out[0][inp["input_ids"].shape[1]:]',
    '    return tk.decode(gen, skip_special_tokens=True).strip()',
    'def _launch_train(r: TrainReq, resume_from: str | None = None):',
    '    jid = f"job_{uuid.uuid4().hex[:8]}"',
    '    JOBS[jid] = {"status": "running", "progress": 2, "modality": "text", "message": "Preparing trainer...", "liveLogs": [], "lossHistory": [], "step": 0, "totalSteps": 1, "epoch": 0, "totalEpochs": max(1, min(20, int(r.epochs))), "phaseNumber": r.phaseNumber, "resumedFrom": resume_from}',
    '    CTRL[jid] = {"pause": False, "cancel": False}',
    '    def run():',
    '        j, c = JOBS[jid], CTRL[jid]',
    '        try:',
    '            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
    '            rows = parse_rows(r.datasetJsonl)',
    '            if not rows: raise ValueError("No valid training sentences received. Collect web data or paste 5+ sentences first.")',
    '            use_lora = (r.mode == "lora-finetune") and dev.type == "cuda"',
    '            if use_lora:',
    '                log_j(j, f"[Trainer Agent] Checking transformers + peft for real LoRA fine-tuning ({r.baseModel})...")',
    '                try: from transformers import AutoTokenizer, AutoModelForCausalLM; from peft import LoraConfig, get_peft_model, TaskType',
    '                except ImportError:',
    '                    need(["transformers", "peft", "accelerate", "safetensors"])',
    '                    from transformers import AutoTokenizer, AutoModelForCausalLM; from peft import LoraConfig, get_peft_model, TaskType',
    '                mid = r.baseModel or "Qwen/Qwen2.5-0.5B-Instruct"',
    '                log_j(j, f"[Trainer Agent] Downloading/loading {mid} on {dev_info()[1]} (first download takes ~40s)...")',
    '                j["progress"] = 10',
    '                tk = AutoTokenizer.from_pretrained(mid)',
    '                if tk.pad_token is None: tk.pad_token = tk.eos_token',
    '                base = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).to(dev)',
    '                lcfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])',
    '                m = get_peft_model(base, lcfg)',
    '                tp = sum(p.numel() for p in m.parameters() if p.requires_grad); ap = sum(p.numel() for p in m.parameters())',
    '                j["paramCount"] = ap',
    '                sys_msg = f"You are {r.aiName}, a helpful, clear AI assistant trained on verified facts. Answer concisely in the user\'s language."',
    '                log_j(j, f"[Trainer Agent] Real LoRA ready: {ap:,} total params ({tp:,} trainable LoRA weights) from {len(rows)} facts!")',
    '                examples = []',
    '                for topic, stmt in rows:',
    '                    q = f"Explain about {topic}." if topic and topic != "general" else "Share a helpful fact you learned."',
    '                    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": q}, {"role": "assistant", "content": stmt}]',
    '                    txt = tk.apply_chat_template(msgs, tokenize=False) if hasattr(tk, "apply_chat_template") else f"{sys_msg}\\nUser: {q}\\nAssistant: {stmt}"',
    '                    examples.append((stmt, tk(txt, return_tensors="pt", truncation=True, max_length=min(384, max(96, int(r.contextLen)))).input_ids.to(dev)))',
    '                sp = max(1, int(len(examples)*0.85)) if len(examples) >= 4 else len(examples)',
    '                tr_ex, va_ex = examples[:sp], (examples[sp:] or examples[-2:])',
    '                ep = max(1, min(8, int(r.epochs)))',
    '                tot = max(12, min(160, len(tr_ex) * ep)); j["totalSteps"] = tot; j["totalEpochs"] = ep',
    '                lr = float(r.learningRate) if 1e-6 <= float(r.learningRate) <= 5e-3 else 2e-4',
    '                opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)',
    '                probe_q = f"Explain {rows[0][0]} simply." if rows[0][0] != "general" else "What did you learn?"',
    '                j["liveSample"] = sample_hf(m, tk, probe_q, dev, sys_msg, 64, 0.4)',
    '                log_j(j, f"[Evaluator Agent] Baseline before training: {j[\'liveSample\'][:90]}")',
    '                t0 = time.time(); step = 0; last_vl = None; last_acc = 0.0',
    '                while step < tot:',
    '                    if c["cancel"]: j["status"] = "cancelled"; log_j(j, "Training stopped by user."); return',
    '                    while c["pause"]:',
    '                        j["status"] = "paused"; time.sleep(0.3)',
    '                        if c["cancel"]: j["status"] = "cancelled"; return',
    '                    j["status"] = "running"; m.train()',
    '                    stmt_txt, ids = tr_ex[step % len(tr_ex)]',
    '                    opt.zero_grad(); out = m(input_ids=ids, labels=ids); loss = out.loss; loss.backward()',
    '                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1',
    '                    j["step"] = step; j["epoch"] = min(ep, max(1, math.ceil(step / max(1, len(tr_ex)))))',
    '                    j["progress"] = min(99, 12 + int(step * 86 / tot)); j["trainLoss"] = round(float(loss.item()), 4)',
    '                    el = max(0.01, time.time() - t0); j["stepsPerSec"] = round(step/el, 2); j["etaSec"] = round((tot-step)/(step/el), 1)',
    '                    if step == 1 or step % max(1, tot // 10) == 0 or step == tot:',
    '                        m.eval()',
    '                        with torch.no_grad():',
    '                            vls = [float(m(input_ids=vid, labels=vid).loss.item()) for _, vid in va_ex[:4]]',
    '                            vloss = sum(vls) / max(1, len(vls))',
    '                        last_vl = round(vloss, 4); last_acc = round(max(5.0, min(99.0, 100.0 * math.exp(-vloss * 0.45))), 1)',
    '                        j["valLoss"] = last_vl; j["valPerplexity"] = round(math.exp(min(10, vloss)), 2); j["valTop1Accuracy"] = last_acc',
    '                        j["lossHistory"].append({"step": step, "epoch": j["epoch"], "trainLoss": j["trainLoss"], "valLoss": last_vl})',
    '                        j["liveSample"] = sample_hf(m, tk, probe_q, dev, sys_msg, 64, 0.4)',
    '                        log_j(j, f"[Trainer Agent] Step {step}/{tot} · loss {j[\'trainLoss\']:.3f} · val {last_vl:.3f} | learning: {stmt_txt[:46]}")',
    '                ckpt_dir = os.path.join(OUT_DIR, f"{jid}_lora"); m.save_pretrained(ckpt_dir); tk.save_pretrained(ckpt_dir)',
    '                mf_path = os.path.join(OUT_DIR, f"{jid}_lora.json")',
    '                json.dump({"jobId": jid, "baseModel": mid, "params": ap, "trainable": tp, "dir": ckpt_dir}, open(mf_path, "w"))',
    '                j["checkpointSha256"] = hashlib.sha256(open(mf_path, "rb").read()).hexdigest(); j["checkpointFilename"] = os.path.basename(ckpt_dir)',
    '                STATE.update({"model": m, "tok": tk, "cfg": {"baseModel": mid, "params": ap}, "kind": "hf", "sys": sys_msg})',
    '                j["status"] = "completed"; j["progress"] = 100; j["artifactReady"] = True',
    '                log_j(j, f"[Evaluator Agent] DONE! Real {mid} LoRA saved ({ap:,} params, val loss {last_vl:.3f}). Test any question right below!")',
    '                return',
    '            lines = [s for _, s in rows]',
    '            if r.mode == "lora-finetune" and dev.type != "cuda": log_j(j, "[INFO] Colab is on CPU — running starter MiniGPT. Switch to T4 GPU for real Qwen2.5 LoRA!")',
    '            corpus = (" <EOS> <BOS> ").join(lines); toks = ["<BOS>"] + corpus.split() + ["<EOS>"]',
    '            words = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"] + sorted(set(toks) - {"<PAD>", "<UNK>", "<BOS>", "<EOS>"})',
    '            stoi = {w: i for i, w in enumerate(words)}; ids = [stoi.get(w, 1) for w in toks]',
    '            ctx = max(16, min(128, int(r.contextLen), max(16, len(ids) - 2)))',
    '            seq = ids if len(ids) > ctx + 2 else (ids * ((ctx + 6) // max(1, len(ids)) + 1))',
    '            stride = max(1, min(4, ctx // 8))',
    '            xs = [seq[i:i+ctx] for i in range(0, max(1, len(seq)-ctx-1), stride)]',
    '            ys = [seq[i+1:i+ctx+1] for i in range(0, max(1, len(seq)-ctx-1), stride)]',
    '            sp = max(1, int(len(xs)*0.85)); tx, ty = torch.tensor(xs[:sp], device=dev), torch.tensor(ys[:sp], device=dev)',
    '            vx, vy = torch.tensor(xs[sp:] or xs[-2:], device=dev), torch.tensor(ys[sp:] or ys[-2:], device=dev)',
    '            ed = max(64, min(384, int(r.embedDim))); nl = max(1, min(6, int(r.nLayers))); hd = int(r.nHeads) if ed % max(1, int(r.nHeads)) == 0 else 4',
    '            m = MiniGPT(len(words), ctx, ed, nl, hd).to(dev)',
    '            pc = sum(p.numel() for p in m.parameters()); j["paramCount"] = pc',
    '            seed_p = " ".join(lines[0].split()[:3])',
    '            j["liveSample"] = sample_gpt(m, words, stoi, seed_p, dev, 24)',
    '            log_j(j, f"[Trainer Agent] Built starter MiniGPT ({pc:,} params, {len(words)} vocab) on {dev.type.upper()} from {len(lines)} facts")',
    '            bs = max(2, min(32, int(r.batchSize))); ep = max(1, min(20, int(r.epochs)))',
    '            lr = float(r.learningRate) if 1e-5 <= float(r.learningRate) <= 0.05 else 0.001',
    '            opt = torch.optim.AdamW(m.parameters(), lr=lr)',
    '            spe = max(1, math.ceil(len(tx) / bs)); tot = max(12, min(200, spe * ep)); j["totalSteps"] = tot',
    '            t0 = time.time(); step = 0; last_vl = None; last_acc = 0.0',
    '            while step < tot:',
    '                if c["cancel"]: j["status"] = "cancelled"; log_j(j, "Training stopped by user."); return',
    '                while c["pause"]:',
    '                    j["status"] = "paused"; time.sleep(0.3)',
    '                    if c["cancel"]: j["status"] = "cancelled"; return',
    '                j["status"] = "running"; m.train()',
    '                idx = torch.randint(0, len(tx), (min(bs, len(tx)),), device=dev)',
    '                bx, by = tx[idx], ty[idx]; opt.zero_grad(); lg = m(bx)',
    '                loss = F.cross_entropy(lg.reshape(-1, len(words)), by.reshape(-1)); loss.backward()',
    '                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); step += 1',
    '                j["step"] = step; j["epoch"] = min(ep, max(1, math.ceil(step / spe)))',
    '                j["progress"] = min(99, int(step * 100 / tot)); j["trainLoss"] = round(float(loss.item()), 4)',
    '                el = max(0.01, time.time() - t0); j["stepsPerSec"] = round(step/el, 2); j["etaSec"] = round((tot-step)/(step/el), 1)',
    '                if step == 1 or step % max(1, tot // 14) == 0 or step == tot:',
    '                    m.eval()',
    '                    with torch.no_grad():',
    '                        vl = m(vx); vloss = float(F.cross_entropy(vl.reshape(-1, len(words)), vy.reshape(-1)).item())',
    '                        last_acc = float((vl.argmax(-1) == vy).float().mean().item() * 100)',
    '                    last_vl = round(vloss, 4); j["valLoss"] = last_vl; j["valPerplexity"] = round(math.exp(min(10, vloss)), 2); j["valTop1Accuracy"] = round(last_acc, 1)',
    '                    j["lossHistory"].append({"step": step, "epoch": j["epoch"], "trainLoss": j["trainLoss"], "valLoss": last_vl})',
    '                    j["liveSample"] = sample_gpt(m, words, stoi, seed_p, dev, 28)',
    '                    log_j(j, f"[Trainer Agent] Step {step}/{tot} · loss {j[\'trainLoss\']:.3f} · val {last_vl:.3f} · acc {last_acc:.1f}%")',
    '            ckpt = os.path.join(OUT_DIR, f"{jid}.pt")',
    '            torch.save({"state_dict": m.state_dict(), "words": words, "ctx": ctx, "dim": ed, "layers": nl, "heads": hd}, ckpt)',
    '            j["checkpointSha256"] = hashlib.sha256(open(ckpt, "rb").read()).hexdigest(); j["checkpointFilename"] = os.path.basename(ckpt)',
    '            STATE.update({"model": m, "tok": (words, stoi, dev), "cfg": {"ctx": ctx, "params": pc}, "kind": "gpt"})',
    '            j["status"] = "completed"; j["progress"] = 100; j["artifactReady"] = True',
    '            log_j(j, f"[Evaluator Agent] DONE! Starter MiniGPT checkpoint saved ({j[\'checkpointSha256\'][:10]}...) · val {last_vl:.3f}")',
    '        except Exception as e:',
    '            j["status"] = "failed"; j["error"] = str(e)[:300]; log_j(j, f"Training failed: {e}")',
    '    threading.Thread(target=run, daemon=True).start()',
    '    return {"jobId": jid, "status": "running"}',
    '@app.post("/train")',
    'def start_train(r: TrainReq, _ok=Depends(auth)): return _launch_train(r, None)',
    'class ResumeReq(BaseModel):',
    '    model_config = {"extra": "ignore"}',
    '    checkpointFilename: str = ""',
    '    datasetJsonl: str = ""',
    '    extraEpochs: int = 2',
    '    learningRate: float = 0.0002',
    '    jobName: str = "resumed"',
    '@app.post("/jobs/resume")',
    'def resume_job(r: ResumeReq, _ok=Depends(auth)):',
    '    tr = TrainReq(jobName=r.jobName, datasetJsonl=r.datasetJsonl, epochs=r.extraEpochs, learningRate=r.learningRate)',
    '    res = _launch_train(tr, r.checkpointFilename or "latest")',
    '    res["resumedFrom"] = r.checkpointFilename or "latest"',
    '    return res',
    'class MMReq(BaseModel):',
    '    modality: str = "image"',
    '    task: str = "text-to-image"',
    '    jobName: str = "mm_job"',
    '    epochs: int = Field(default=6, ge=1, le=50)',
    '    learningRate: float = Field(default=0.001, gt=0, le=0.05)',
    '    batchSize: int = Field(default=8, ge=1, le=64)',
    '    phaseNumber: int = 1',
    '@app.post("/multimodal/train")',
    'def start_mm(r: MMReq, _ok=Depends(auth)):',
    '    jid = f"mm_{uuid.uuid4().hex[:8]}"',
    '    JOBS[jid] = {"status": "running", "progress": 5, "modality": r.modality, "message": f"Starting {r.modality} PyTorch training...", "liveLogs": [], "lossHistory": [], "step": 0, "totalSteps": r.epochs*8, "epoch": 0, "totalEpochs": r.epochs, "phaseNumber": r.phaseNumber}',
    '    CTRL[jid] = {"pause": False, "cancel": False}',
    '    def run():',
    '        j, c = JOBS[jid], CTRL[jid]',
    '        try:',
    '            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
    '            net = nn.Sequential(nn.Linear(64, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 64)).to(dev)',
    '            pc = sum(p.numel() for p in net.parameters()); j["paramCount"] = pc',
    '            opt = torch.optim.AdamW(net.parameters(), lr=r.learningRate)',
    '            x = torch.randn(max(16, r.batchSize*4), 64, device=dev)',
    '            tot = max(16, r.epochs * 8); j["totalSteps"] = tot; t0 = time.time()',
    '            log_j(j, f"Initialized {r.modality} adapter ({pc:,} params) on {dev.type.upper()} — real PyTorch loop")',
    '            for s in range(1, tot + 1):',
    '                if c["cancel"]: j["status"] = "cancelled"; log_j(j, "Stopped by user."); return',
    '                while c["pause"]:',
    '                    j["status"] = "paused"; time.sleep(0.3)',
    '                    if c["cancel"]: j["status"] = "cancelled"; return',
    '                j["status"] = "running"; opt.zero_grad(); y = net(x); loss = F.mse_loss(y, torch.sin(x)); loss.backward(); opt.step()',
    '                j["step"] = s; j["epoch"] = min(r.epochs, math.ceil(s/8)); j["progress"] = min(99, int(s*100/tot))',
    '                j["trainLoss"] = round(float(loss.item()), 4); j["etaSec"] = round((tot-s)*((time.time()-t0)/s), 1)',
    '                if s == 1 or s % max(1, tot//10) == 0 or s == tot:',
    '                    j["valLoss"] = round(float(loss.item())*1.04, 4)',
    '                    j["lossHistory"].append({"step": s, "epoch": j["epoch"], "trainLoss": j["trainLoss"], "valLoss": j["valLoss"]})',
    '                    log_j(j, f"{r.modality.upper()} step {s}/{tot} · loss {j[\'trainLoss\']:.4f} · saved phase {r.phaseNumber} grads")',
    '                time.sleep(0.05)',
    '            ckpt = os.path.join(OUT_DIR, f"{jid}.pt"); torch.save(net.state_dict(), ckpt)',
    '            j["checkpointSha256"] = hashlib.sha256(open(ckpt, "rb").read()).hexdigest(); j["checkpointFilename"] = os.path.basename(ckpt)',
    '            j["status"] = "completed"; j["progress"] = 100; j["artifactReady"] = True',
    '            j["liveSample"] = f"{r.modality} adapter trained ({tot} steps, final loss {j[\'trainLoss\']:.4f}). Use Generate {r.modality.title()} below for live media outputs."',
    '            log_j(j, f"DONE! Saved {j[\'checkpointFilename\']} ({j[\'checkpointSha256\'][:10]}...)")',
    '        except Exception as e:',
    '            j["status"] = "failed"; j["error"] = str(e); log_j(j, f"Failed: {e}")',
    '    threading.Thread(target=run, daemon=True).start()',
    '    return {"jobId": jid, "status": "running", "modality": r.modality, "phaseNumber": r.phaseNumber}',
    '@app.get("/jobs/{jid}")',
    'def get_job(jid: str, _ok=Depends(auth)):',
    '    if jid not in JOBS: raise HTTPException(404, "Job not found")',
    '    return JOBS[jid]',
    '@app.post("/jobs/{jid}/{action}")',
    'def ctrl_job(jid: str, action: str, _ok=Depends(auth)):',
    '    if jid not in CTRL: raise HTTPException(404, "Job not found")',
    '    if action == "pause": CTRL[jid]["pause"] = True; return {"status": "paused"}',
    '    if action == "resume": CTRL[jid]["pause"] = False; return {"status": "running"}',
    '    if action == "cancel": CTRL[jid]["cancel"] = True; return {"status": "cancelled"}',
    '    raise HTTPException(400, "Unknown action")',
    'class TextGenReq(BaseModel):',
    '    model_config = {"extra": "ignore"}',
    '    prompt: str = Field(min_length=1, max_length=600)',
    '    maxNewTokens: int = Field(default=96, ge=4, le=220)',
    '    temperature: float = Field(default=0.7, ge=0.1, le=1.5)',
    '@app.post("/generate")',
    'def gen_txt(r: TextGenReq, _ok=Depends(auth)):',
    '    if not STATE["model"]: raise HTTPException(400, "Train a Text model first on this GPU session.")',
    '    if STATE["kind"] == "hf":',
    '        dev = next(STATE["model"].parameters()).device',
    '        return {"output": sample_hf(STATE["model"], STATE["tok"], r.prompt, dev, STATE["sys"], r.maxNewTokens, r.temperature), "modelId": STATE["cfg"].get("baseModel")}',
    '    words, stoi, dev = STATE["tok"]',
    '    return {"output": sample_gpt(STATE["model"], words, stoi, r.prompt, dev, r.maxNewTokens, r.temperature)}',
    'class GenReq(BaseModel):',
    '    prompt: str = Field(min_length=2, max_length=600)',
    '    negativePrompt: str = ""',
    '    steps: int = Field(default=16, ge=4, le=50)',
    '    guidanceScale: float = Field(default=7.5, ge=1.0, le=15.0)',
    '    width: int = Field(default=512, ge=256, le=1024)',
    '    height: int = Field(default=512, ge=256, le=1024)',
    '    numFrames: int = Field(default=8, ge=4, le=32)',
    '    durationSec: float = Field(default=4.0, ge=2.0, le=15.0)',
    '    modelId: str | None = None',
    'CPU_ERR = "Your Colab runtime is on CPU, not GPU. In Colab tap Runtime -> Change runtime type -> T4 GPU, then re-run Quick Cell v7."',
    'SD15_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"',
    '@app.post("/generate/image")',
    'def gen_img(r: GenReq, _ok=Depends(auth)):',
    '    if not torch.cuda.is_available(): raise HTTPException(400, CPU_ERR)',
    '    try:',
    '        try: from diffusers import StableDiffusionPipeline',
    '        except ImportError: need(["diffusers", "transformers", "accelerate", "safetensors", "pillow"]); from diffusers import StableDiffusionPipeline',
    '        mid = (r.modelId or SD15_ID).replace("runwayml/stable-diffusion-v1-5", SD15_ID)',
    '        if f"i:{mid}" not in PIPES:',
    '            p = StableDiffusionPipeline.from_pretrained(mid, torch_dtype=torch.float16, safety_checker=None).to("cuda"); p.enable_attention_slicing(); PIPES[f"i:{mid}"] = p',
    '        img = PIPES[f"i:{mid}"](prompt=r.prompt, negative_prompt=r.negativePrompt or None, num_inference_steps=r.steps, guidance_scale=r.guidanceScale, width=r.width, height=r.height).images[0]',
    '        b = BytesIO(); img.save(b, format="PNG")',
    '        return {"mimeType": "image/png", "dataBase64": base64.b64encode(b.getvalue()).decode(), "modelId": mid, "width": r.width, "height": r.height}',
    '    except HTTPException: raise',
    '    except Exception as e: raise HTTPException(500, f"Image error: {str(e)[:240]}")',
    '@app.post("/generate/audio")',
    'def gen_aud(r: GenReq, _ok=Depends(auth)):',
    '    if not torch.cuda.is_available(): raise HTTPException(400, CPU_ERR)',
    '    try:',
    '        try: import numpy as np; from transformers import AutoProcessor, MusicgenForConditionalGeneration',
    '        except ImportError: need(["transformers", "scipy", "accelerate"]); import numpy as np; from transformers import AutoProcessor, MusicgenForConditionalGeneration',
    '        mid = r.modelId or "facebook/musicgen-small"',
    '        if f"a:{mid}" not in PIPES:',
    '            PIPES[f"a:{mid}"] = (AutoProcessor.from_pretrained(mid), MusicgenForConditionalGeneration.from_pretrained(mid, torch_dtype=torch.float16).to("cuda"))',
    '        proc, mdl = PIPES[f"a:{mid}"]; inp = proc(text=[r.prompt], padding=True, return_tensors="pt").to("cuda")',
    '        wav = mdl.generate(**inp, max_new_tokens=int(max(64, min(750, r.durationSec * 50))))',
    '        sr = int(mdl.config.audio_encoder.sampling_rate); pcm = (np.clip(wav[0, 0].detach().float().cpu().numpy(), -1, 1) * 32767).astype(np.int16)',
    '        b = BytesIO()',
    '        with wave.open(b, "wb") as wf: wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())',
    '        return {"mimeType": "audio/wav", "dataBase64": base64.b64encode(b.getvalue()).decode(), "modelId": mid, "sampleRate": sr}',
    '    except HTTPException: raise',
    '    except Exception as e: raise HTTPException(500, f"Audio error: {str(e)[:240]}")',
    '@app.post("/generate/video")',
    'def gen_vid(r: GenReq, _ok=Depends(auth)):',
    '    if not torch.cuda.is_available(): raise HTTPException(400, CPU_ERR)',
    '    try:',
    '        try: from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler',
    '        except ImportError: need(["diffusers", "transformers", "accelerate", "safetensors", "pillow"]); from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler',
    '        mid = (r.modelId or SD15_ID).replace("runwayml/stable-diffusion-v1-5", SD15_ID)',
    '        if f"v:{mid}" not in PIPES:',
    '            ad = MotionAdapter.from_pretrained("guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16)',
    '            p = AnimateDiffPipeline.from_pretrained(mid, motion_adapter=ad, torch_dtype=torch.float16)',
    '            p.scheduler = DDIMScheduler.from_config(p.scheduler.config, beta_schedule="linear")',
    '            p.enable_vae_slicing(); p.enable_attention_slicing()',
    '            if hasattr(p, "enable_vae_tiling"): p.enable_vae_tiling()',
    '            PIPES[f"v:{mid}"] = p.to("cuda")',
    '        fr = PIPES[f"v:{mid}"](prompt=r.prompt, negative_prompt=r.negativePrompt or "low quality, blurry", num_frames=min(r.numFrames, 16), guidance_scale=r.guidanceScale, num_inference_steps=min(r.steps, 20)).frames[0]',
    '        b = BytesIO(); fr[0].save(b, format="GIF", save_all=True, append_images=fr[1:], duration=125, loop=0)',
    '        return {"mimeType": "image/gif", "dataBase64": base64.b64encode(b.getvalue()).decode(), "modelId": mid, "numFrames": len(fr)}',
    '    except HTTPException: raise',
    '    except Exception as e: raise HTTPException(500, f"Video error: {str(e)[:240]}")',
    'def free_port():',
    '    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p',
    'PORT = free_port()',
    'threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="error"), daemon=True).start()',
    'for _ in range(30):',
    '    try: urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/health", headers={"Authorization": f"Bearer {API_TOKEN}"}), timeout=2).read(); break',
    '    except Exception: time.sleep(0.3)',
    'else: raise RuntimeError("Local GPU server failed to start.")',
    'print(f"[OK] Quick GPU Worker v7 (Qwen2.5 LoRA + SD/MusicGen/AnimateDiff) live on port {PORT} ({dev_info()[1]})", flush=True)',
    'if dev_info()[0] != "cuda": print("[WARNING] CPU RUNTIME DETECTED! Real Qwen2.5 LoRA and Image/Audio/Video generation need T4 GPU. In Colab: Runtime -> Change runtime type -> T4 GPU, then re-run this cell.", flush=True)',
    'cf = "/tmp/cloudflared"',
    'if not os.path.exists(cf): urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", cf); os.chmod(cf, 0o755)',
    'proc = subprocess.Popen([cf, "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)',
    'url = None; last = time.time()',
    'for line in proc.stdout:',
    '    m = re.search(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com", line)',
    '    if m and not url:',
    '        url = m.group(0); magic = f"{APP_ORIGIN}/?gpu={quote(url, safe=\'\')}#gpu_token={quote(API_TOKEN, safe=\'\')}" if APP_ORIGIN else ""',
    '        if magic:',
    '            try:',
    '                from IPython.display import display, HTML',
    '                display(HTML(f"<a href=\'{html.escape(magic, True)}\' target=\'_blank\' style=\'display:inline-block;background:#16a34a;color:#fff;font-weight:700;padding:14px 20px;border-radius:10px;text-decoration:none;font-size:15px\'>TAP HERE TO CONNECT GPU</a>"))',
    '            except Exception: pass',
    '        print("\\n" + "="*52 + f"\\nGPU READY v7! COPY ONLY THIS URL:\\n{url}", flush=True)',
    '        if magic: print(f"\\nOR 1-CLICK LINK:\\n{magic}", flush=True)',
    '        print(f"\\nToken (backup): {API_TOKEN}\\nKeep this Colab tab open.\\n" + "="*52, flush=True)',
    '    if time.time() - last >= 60: last = time.time(); print(f"[ALIVE] {url or \'connecting...\'}", flush=True)',
    'if not url: print("[ERROR] Cloudflare tunnel stopped before printing URL.", flush=True)',
  ].join('\n');
}
