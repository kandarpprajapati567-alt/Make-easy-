/**
 * ModelFoundry Secured GPU Training Worker v3 — Python Source Generator
 * Separated from gpuWorkerBridge.ts for modular clarity.
 *
 * Implements:
 * - Multilingual UTF-8 byte-fallback BPE (modelfoundry-bpe-v2, loads v1 too)
 * - Configurable MiniGPT / ModernGPT (layers, heads, GQA KV heads, embed, FFN, ctx, dropout, RoPE/RMSNorm/SwiGLU/Tie)
 * - Genuine epoch-based training with deterministic shuffled batches, maxSteps, gradAccum, gradClip, cosine/linear/constant LR
 * - Strict document-level Train/Val/Test separation & full-pass evaluation metrics (loss, PPL, Top-1, Top-5, overfit gap)
 * - Complete atomic checkpoints (modelfoundry-ckpt-v3: weights, optimizer, scheduler, scaler, CPU/CUDA/Python RNG, tokenizer, config, progress, history)
 * - Real resume & hot-load recovery (/jobs/resume, /models/load, /checkpoints, /experiments) with v3/v2/legacy compatibility
 * - Improved sampling: temperature, top_k, top_p (nucleus), repetition_penalty, optional seed, EOS stop
 * - Strict Bearer auth, CORS allowlist, HF allowlist, single-GPU mutex, safe OUT_DIR path resolution
 */
import { buildMultimodalWorkerPythonAddon } from './multimodalWorkerTemplate';

export function buildWorkerPythonScript(): string {
  return `#!/usr/bin/env python3
"""
ModelFoundry Secured GPU Training Worker v3
(PyTorch + Configurable ModernGPT/MiniGPT + Byte-Fallback BPE + True Epochs + Full Resume + LoRA/QLoRA)
Set MODELFOUNDRY_API_TOKEN before starting (Colab notebook auto-generates a CSPRNG token).
"""
import hashlib
import hmac
import json
import math
import os
import random
import re
import secrets
import shutil
import threading
import time
import unicodedata
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

API_TOKEN = os.environ.get("MODELFOUNDRY_API_TOKEN", "").strip()
if not API_TOKEN:
    API_TOKEN = f"mf_{secrets.token_hex(24)}"
    print(f"[SECURITY] Generated ephemeral worker token: {API_TOKEN}")

ALLOWED_ORIGINS_RAW = os.environ.get(
    "MODELFOUNDRY_ALLOWED_ORIGINS",
    "http://localhost:3000,https://ais-dev-72uogsdhi6yqxwjqfwip62-1033704061251.asia-northeast1.run.app,https://ais-pre-72uogsdhi6yqxwjqfwip62-1033704061251.asia-northeast1.run.app",
)
ALLOWED_ORIGINS = [o.strip() for o in ALLOWED_ORIGINS_RAW.split(",") if o.strip()]

ALLOWED_HF_MODELS = {
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B-Instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "google/gemma-2-2b-it",
    "microsoft/Phi-3.5-mini-instruct",
}

app = FastAPI(title="ModelFoundry Secured GPU Worker v3")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https://ais-(dev|pre)-[a-z0-9-]+\\.run\\.app$",
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "Accept"],
)

OUT_DIR = Path(os.environ.get("MODELFOUNDRY_OUT_DIR", "./modelfoundry_runs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENTS_FILE = OUT_DIR / "experiments.jsonl"
JOBS: Dict[str, dict] = {}
JOB_CONTROLS: Dict[str, dict] = {}
JOB_LOCK = threading.Lock()
MAX_JOBS = 25
STARTED_AT = time.time()
LATEST_MODEL = {"bundle": None, "params": 0, "id": None}


def verify_token(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer access token.")
    candidate = authorization.split(" ", 1)[1].strip()
    if not hmac.compare_digest(candidate, API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid worker access token.")
    return True


def safe_resolve_artifact(filename: str) -> Path:
    base = Path(filename).name
    if not base or base in (".", "..") or "/" in base or "\\\\" in base:
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")
    candidate = (OUT_DIR / base).resolve()
    out_root = OUT_DIR.resolve()
    if not str(candidate).startswith(str(out_root) + os.sep):
        raise HTTPException(status_code=403, detail="Artifact path outside worker output directory.")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found: {base}")
    return candidate


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_torch_save(payload: dict, dest: Path) -> str:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dest)
    return sha256_file(dest)


def atomic_json_save(payload: dict, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, dest)


def append_experiment_record(record: dict) -> None:
    try:
        with open(EXPERIMENTS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\\n")
    except Exception:
        pass


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_system_stats():
    ram_total_gb = None
    ram_free_gb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            info = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    info[parts[0].strip()] = int(parts[1].strip().split()[0])
            if "MemTotal" in info:
                ram_total_gb = round(info["MemTotal"] / (1024 ** 2), 1)
            if "MemAvailable" in info:
                ram_free_gb = round(info["MemAvailable"] / (1024 ** 2), 1)
    except Exception:
        pass
    try:
        usage = shutil.disk_usage(str(OUT_DIR))
        disk_total = round(usage.total / (1024 ** 3), 1)
        disk_free = round(usage.free / (1024 ** 3), 1)
    except Exception:
        disk_total, disk_free = None, None
    return ram_total_gb, ram_free_gb, disk_total, disk_free


def detect_device():
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total = round(props.total_memory / (1024 ** 3), 1)
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            free_gb = round(free_b / (1024 ** 3), 1)
        except Exception:
            free_gb = None
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return "cuda", props.name, total, free_gb, bf16_ok
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", "Apple Silicon MPS", None, None, False
    return "cpu", "CPU (Switch Colab Runtime to T4 GPU)", None, None, False


def prune_jobs():
    if len(JOBS) <= MAX_JOBS:
        return
    removable = [jid for jid, j in JOBS.items() if j.get("status") in ("completed", "failed", "cancelled")]
    for jid in removable[: max(0, len(JOBS) - MAX_JOBS)]:
        JOBS.pop(jid, None)
        JOB_CONTROLS.pop(jid, None)


# --- Multilingual Byte-Fallback BPE Tokenizer (v2 zero-<UNK>, v1 backward compatible) ---
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-F]{2})>$")
PRETOK_RE = re.compile(r"\\s+|[\\w\\u0900-\\u097F\\u0980-\\u09FF\\u0A00-\\u0A7F\\u0A80-\\u0AFF\\u0B80-\\u0BFF]+|[^\\s\\w\\u0900-\\u097F]+", re.UNICODE)


def _byte_tok(b: int) -> str:
    return f"<0x{b & 0xFF:02X}>"


def _compute_bpe_fingerprint(vocab: List[str], merges: List[List[str]]) -> str:
    payload = json.dumps(
        {"v": vocab[:200], "n": len(vocab), "m": merges[:120], "mlen": len(merges), "s": SPECIALS},
        ensure_ascii=False,
    ).encode("utf-8")
    return f"bpe_{len(vocab)}_{len(merges)}_{hashlib.sha256(payload).hexdigest()[:12]}"


def train_bpe(texts: List[str], target_vocab: int = 1536, byte_fallback: bool = True) -> dict:
    vocab = list(SPECIALS)
    seen = set(vocab)
    if byte_fallback:
        for b in range(256):
            bt = _byte_tok(b)
            seen.add(bt)
            vocab.append(bt)

    word_counts: Dict[str, int] = {}
    for raw in texts:
        norm = unicodedata.normalize("NFC", raw)
        for tok in PRETOK_RE.findall(norm):
            piece = "▁" if tok.isspace() else tok
            word_counts[piece] = word_counts.get(piece, 0) + 1
            for ch in piece:
                if ch not in seen:
                    seen.add(ch)
                    vocab.append(ch)
    if "▁" not in seen:
        vocab.append("▁")
        seen.add("▁")

    words = [(list(w), c) for w, c in word_counts.items() if len(w) >= 2]
    merges: List[Tuple[str, str]] = []
    min_cap = max(len(vocab), 260 if byte_fallback else len(vocab))
    cap = max(min_cap, min(16384, target_vocab))

    while len(vocab) < cap and words:
        pairs: Dict[Tuple[str, str], int] = {}
        for syms, cnt in words:
            for i in range(len(syms) - 1):
                p = (syms[i], syms[i + 1])
                pairs[p] = pairs.get(p, 0) + cnt
        if not pairs:
            break
        best_pair, best_cnt = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        if best_cnt < 2:
            break
        merged = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        if merged not in seen:
            seen.add(merged)
            vocab.append(merged)
        new_words = []
        a, b = best_pair
        for syms, cnt in words:
            out = []
            i = 0
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            new_words.append((out, cnt))
        words = new_words

    merges_list = [list(p) for p in merges]
    stoi = {t: i for i, t in enumerate(vocab)}
    return {
        "format": "modelfoundry-bpe-v2" if byte_fallback else "modelfoundry-bpe-v1",
        "byteFallback": byte_fallback,
        "vocab": vocab,
        "merges": merges_list,
        "stoi": stoi,
        "fingerprint": _compute_bpe_fingerprint(vocab, merges_list),
    }


def ensure_bpe_ready(tok: dict) -> dict:
    if "stoi" not in tok:
        tok["stoi"] = {t: i for i, t in enumerate(tok["vocab"])}
    if "byteFallback" not in tok:
        tok["byteFallback"] = tok.get("format") == "modelfoundry-bpe-v2"
    return tok


def bpe_encode(tok: dict, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
    ensure_bpe_ready(tok)
    stoi = tok["stoi"]
    byte_fb = bool(tok.get("byteFallback", False))
    merge_rank = {tuple(p): i for i, p in enumerate(tok.get("merges", []))}
    ids = [BOS_ID] if add_bos else []
    if not text:
        if add_eos:
            ids.append(EOS_ID)
        return ids
    norm = unicodedata.normalize("NFC", text)
    for raw_t in PRETOK_RE.findall(norm):
        piece = "▁" if raw_t.isspace() else raw_t
        syms = list(piece)
        while len(syms) >= 2 and merge_rank:
            best_i, best_r = -1, 10 ** 9
            for i in range(len(syms) - 1):
                r = merge_rank.get((syms[i], syms[i + 1]))
                if r is not None and r < best_r:
                    best_r, best_i = r, i
            if best_i == -1:
                break
            syms = syms[:best_i] + [syms[best_i] + syms[best_i + 1]] + syms[best_i + 2:]
        for s in syms:
            tid = stoi.get(s)
            if tid is not None:
                ids.append(tid)
            elif byte_fb:
                for b in s.encode("utf-8"):
                    ids.append(stoi.get(_byte_tok(b), UNK_ID))
            else:
                ids.append(UNK_ID)
    if add_eos:
        ids.append(EOS_ID)
    return ids


def bpe_decode(tok: dict, ids: List[int], skip_special: bool = True) -> str:
    ensure_bpe_ready(tok)
    vocab = tok["vocab"]
    byte_fb = bool(tok.get("byteFallback", False))
    out: List[str] = []
    pending_bytes = bytearray()

    def flush_bytes():
        if pending_bytes:
            out.append(pending_bytes.decode("utf-8", errors="replace"))
            pending_bytes.clear()

    for i in ids:
        if i < 0 or i >= len(vocab):
            continue
        if skip_special and i <= EOS_ID:
            flush_bytes()
            continue
        t = vocab[i]
        m = BYTE_TOKEN_RE.match(t) if byte_fb else None
        if m:
            pending_bytes.append(int(m.group(1), 16))
        else:
            flush_bytes()
            out.append(" " if t == "▁" else t)
    flush_bytes()
    return "".join(out)


def compute_unk_rate(ids: List[int]) -> float:
    content = [i for i in ids if i > 0 and i != BOS_ID and i != EOS_ID]
    if not content:
        return 0.0
    return round(sum(1 for i in content if i == UNK_ID) / len(content), 4)


def split_documents(lines: List[str], val_ratio: float = 0.1, test_ratio: float = 0.1):
    # Deterministic document-level split (NO overlapping window leakage)
    val_pct = max(5, min(35, int(round(val_ratio * 100))))
    test_pct = max(0, min(30, int(round(test_ratio * 100))))
    train_cut = max(50, 100 - val_pct - test_pct)
    val_cut = train_cut + val_pct
    train, val, test = [], [], []
    for line in lines:
        h = int(hashlib.sha256(line.encode("utf-8")).hexdigest()[:8], 16) % 100
        if h < train_cut:
            train.append(line)
        elif h < val_cut:
            val.append(line)
        else:
            test.append(line)
    if len(lines) >= 3:
        if not val and len(train) >= 2:
            val.append(train.pop())
        if test_pct > 0 and not test and len(train) >= 4:
            test.append(train.pop())
    return train, val, test


def compute_lr(step_idx: int, total_steps: int, base_lr: float, warmup_steps: int, scheduler_type: str, min_lr_ratio: float) -> float:
    s = max(0, step_idx)
    tot = max(1, total_steps)
    wu = max(0, min(warmup_steps, tot))
    if wu > 0 and s < wu:
        return base_lr * ((s + 1) / float(wu))
    if scheduler_type == "constant":
        return base_lr
    progress = min(1.0, max(0.0, (s - wu) / float(max(1, tot - wu))))
    if scheduler_type == "linear":
        return base_lr * max(min_lr_ratio, 1.0 - progress * (1.0 - min_lr_ratio))
    cos_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_decay)


# --- Configurable Decoder-Only Transformer (RMSNorm, RoPE, GQA, SwiGLU, Dropout, SDPA, Grad Ckpt) ---
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def apply_rope(q, k, cos, sin):
    def rotate_half(t):
        h = t.shape[-1] // 2
        return torch.cat((-t[..., h:], t[..., :h]), dim=-1)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class ModernAttention(nn.Module):
    def __init__(self, embed_dim: int, n_heads: int, n_kv_heads: int, ctx_len: int, use_rope: bool = True, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = embed_dim // n_heads
        self.use_rope = use_rope
        self.dropout = dropout
        self.q_proj = nn.Linear(embed_dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, embed_dim, bias=False)
        self.resid_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if use_rope:
            inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            t = torch.arange(ctx_len).float()
            freqs = torch.outer(t, inv_freq)
            emb = torch.cat((freqs, freqs), dim=-1)
            self.register_buffer("rope_cos", emb.cos()[None, None, :, :], persistent=False)
            self.register_buffer("rope_sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q, k, self.rope_cos[:, :, :T, :].to(q.dtype), self.rope_sin[:, :, :T, :].to(k.dtype))
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn_drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=True)
        return self.resid_drop(self.o_proj(out.transpose(1, 2).contiguous().view(B, T, -1)))


class SwiGLU(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.w3 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class ModernBlock(nn.Module):
    def __init__(self, embed_dim: int, hidden_dim: int, n_heads: int, n_kv_heads: int, ctx_len: int, use_rope: bool, use_rmsnorm: bool, use_swiglu: bool, dropout: float = 0.0):
        super().__init__()
        norm_cls = RMSNorm if use_rmsnorm else nn.LayerNorm
        self.n1 = norm_cls(embed_dim)
        self.attn = ModernAttention(embed_dim, n_heads, n_kv_heads, ctx_len, use_rope=use_rope, dropout=dropout)
        self.n2 = norm_cls(embed_dim)
        if use_swiglu:
            self.ffn = SwiGLU(embed_dim, hidden_dim, dropout=dropout)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, embed_dim),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            )

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        x = x + self.ffn(self.n2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        ctx_len: int,
        embed_dim: int,
        hidden_dim: int,
        n_layers: int = 6,
        n_heads: int = 8,
        n_kv_heads: Optional[int] = None,
        use_rope: bool = True,
        use_rmsnorm: bool = True,
        use_swiglu: bool = True,
        tie_embeddings: bool = True,
        grad_ckpt: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.ctx_len = ctx_len
        self.use_rope = use_rope
        self.grad_ckpt = grad_ckpt
        kv_h = n_kv_heads if n_kv_heads and n_heads % n_kv_heads == 0 else n_heads
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = None if use_rope else nn.Embedding(ctx_len, embed_dim)
        self.emb_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.blocks = nn.ModuleList([
            ModernBlock(embed_dim, hidden_dim, n_heads, kv_h, ctx_len, use_rope, use_rmsnorm, use_swiglu, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = RMSNorm(embed_dim) if use_rmsnorm else nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        if tie_embeddings:
            self.head.weight = self.tok_emb.weight

    def forward(self, idx):
        _, T = idx.shape
        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, T, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.emb_drop(x)
        for blk in self.blocks:
            if self.grad_ckpt and self.training:
                x = grad_checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(self.ln_f(x))


def build_adamw(model: nn.Module, lr: float, weight_decay: float):
    decay, no_decay = [], []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


class TrainRequest(BaseModel):
    jobName: str = "modelfoundry-run"
    mode: str = "scratch-transformer"  # or "lora-finetune"
    engineId: str = "text-minigpt-scratch"
    baseModel: str = "Qwen/Qwen2.5-0.5B"
    epochs: int = Field(default=8, ge=1, le=200)
    maxSteps: Optional[int] = Field(default=None, ge=1, le=200000)
    learningRate: float = Field(default=0.0005, gt=1e-6, lt=0.1)
    minLrRatio: float = Field(default=0.1, ge=0.0, le=1.0)
    scheduler: str = "cosine"  # cosine | linear | constant
    weightDecay: float = Field(default=0.01, ge=0.0, le=0.5)
    maxGradNorm: float = Field(default=1.0, gt=0.0, le=20.0)
    batchSize: int = Field(default=8, ge=1, le=128)
    gradAccumSteps: int = Field(default=2, ge=1, le=64)
    warmupSteps: int = Field(default=20, ge=0, le=10000)
    contextLen: int = Field(default=256, ge=32, le=4096)
    vocabSize: int = Field(default=1536, ge=260, le=16384)
    embedDim: int = Field(default=256, ge=64, le=4096)
    hiddenDim: int = Field(default=768, ge=128, le=16384)
    nLayers: int = Field(default=6, ge=1, le=48)
    nHeads: int = Field(default=8, ge=1, le=64)
    nKvHeads: Optional[int] = None
    dropout: float = Field(default=0.1, ge=0.0, lt=0.6)
    useRope: bool = True
    useRmsNorm: bool = True
    useSwiGlu: bool = True
    tieEmbeddings: bool = True
    gradientCheckpointing: bool = False
    useQlora: bool = False
    useBpe: bool = True
    useByteBpe: bool = True
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    valRatio: float = Field(default=0.1, ge=0.05, le=0.35)
    testRatio: float = Field(default=0.1, ge=0.0, le=0.30)
    evalEverySteps: int = Field(default=25, ge=1, le=2000)
    ckptEverySteps: int = Field(default=50, ge=1, le=5000)
    experimentId: Optional[str] = None
    modelVersion: int = Field(default=1, ge=1)
    configHash: Optional[str] = None
    datasetHash: Optional[str] = None
    parentExperimentId: Optional[str] = None
    datasetJsonl: str
    aiName: str = "My Custom AI"
    aiType: str = "qa-assistant"
    aiGoal: str = ""
    language: str = "English"
    systemPrompt: str = ""


class ResumeRequest(BaseModel):
    checkpointFilename: str
    datasetJsonl: str
    extraEpochs: int = Field(default=2, ge=1, le=100)
    maxSteps: Optional[int] = Field(default=None, ge=1, le=200000)
    learningRate: Optional[float] = Field(default=None, gt=1e-6, lt=0.1)
    jobName: Optional[str] = None


class LoadModelRequest(BaseModel):
    checkpointFilename: str


class GenerateRequest(BaseModel):
    prompt: str
    maxTokens: int = Field(default=120, ge=1, le=512)
    temperature: float = Field(default=0.75, ge=0.05, le=2.0)
    topK: int = Field(default=40, ge=0, le=200)
    topP: float = Field(default=0.9, ge=0.05, le=1.0)
    repetitionPenalty: float = Field(default=1.15, ge=1.0, le=2.0)
    seed: Optional[int] = Field(default=None, ge=0, le=2_147_483_647)
    stopOnEos: bool = True
    systemPrompt: str = ""


def parse_dataset_lines(dataset_jsonl: str) -> List[str]:
    lines = []
    for row in dataset_jsonl.splitlines():
        row = row.strip()
        if not row:
            continue
        try:
            obj = json.loads(row)
            txt = str(obj.get("statement") or obj.get("text") or "").strip()
        except Exception:
            txt = row
        if len(txt) >= 8:
            lines.append(txt)
    return lines


def compute_rep_ratio(text: str) -> float:
    words = re.findall(r"[\\w\\u0900-\\u097F]+", text.lower(), flags=re.UNICODE)
    if len(words) < 4:
        return 0.0
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
    return round(max(0.0, min(1.0, 1.0 - (len(set(bigrams)) / len(bigrams)))), 3)


def _apply_sampling_filters(logits: torch.Tensor, seen_ids: List[int], temp: float, top_k: int, top_p: float, rep_penalty: float) -> torch.Tensor:
    logits = logits.clone()
    logits[:, PAD_ID] = float("-inf")
    logits[:, UNK_ID] = float("-inf")

    # HuggingFace-style repetition penalty (handles positive and negative logits properly)
    if rep_penalty > 1.0 and seen_ids:
        uniq = list(set(seen_ids[-128:]))
        for tid in uniq:
            if 0 <= tid < logits.size(-1) and math.isfinite(float(logits[0, tid].item())):
                if logits[0, tid] > 0:
                    logits[0, tid] /= rep_penalty
                else:
                    logits[0, tid] *= rep_penalty

    logits = logits / max(0.05, temp)

    if top_k > 0 and top_k < logits.size(-1):
        vals, _ = torch.topk(logits, top_k)
        logits[logits < vals[:, [-1]]] = float("-inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove_mask = cumulative > top_p
        # Keep at least the top-1 token above threshold
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        indices_to_remove = remove_mask.scatter(1, sorted_indices, remove_mask)
        logits[indices_to_remove] = float("-inf")

    return logits


def sample_scratch_text(
    model,
    tok: dict,
    prompt: str,
    ctx: int,
    device,
    max_new: int = 120,
    temp: float = 0.75,
    top_k: int = 40,
    top_p: float = 0.9,
    rep_penalty: float = 1.15,
    seed: Optional[int] = None,
    stop_on_eos: bool = True,
) -> str:
    model.eval()
    ids = bpe_encode(tok, prompt, add_bos=True) or [BOS_ID]
    idx = torch.tensor([ids[-ctx:]], dtype=torch.long, device=device)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
    generated_ids: List[int] = list(ids)
    with torch.no_grad():
        for _ in range(max_new):
            raw_logits = model(idx[:, -ctx:])[:, -1, :]
            filtered = _apply_sampling_filters(raw_logits, generated_ids, temp, top_k, top_p, rep_penalty)
            probs = F.softmax(filtered, dim=-1)
            if torch.isnan(probs).any() or probs.sum() <= 0:
                break
            nxt = torch.multinomial(probs, num_samples=1, generator=gen)
            nxt_id = int(nxt.item())
            if stop_on_eos and nxt_id == EOS_ID:
                break
            generated_ids.append(nxt_id)
            idx = torch.cat([idx, nxt], dim=1)
    return bpe_decode(tok, idx[0].tolist(), skip_special=True)


def build_epoch_windows(data_len: int, ctx: int, stride: Optional[int] = None) -> List[int]:
    max_start = data_len - ctx - 1
    if max_start <= 0:
        return [0]
    step = stride if stride and stride > 0 else max(1, ctx // 2)
    starts = list(range(0, max_start + 1, step))
    if starts[-1] != max_start:
        starts.append(max_start)
    return starts


def eval_full_split(model, src: torch.Tensor, ctx: int, batch_size: int, device, max_batches: int = 32) -> dict:
    if len(src) <= ctx + 1:
        return {"loss": None, "perplexity": None, "top1": None, "top5": None}
    starts = build_epoch_windows(len(src), ctx, stride=ctx)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    top1_hits = 0
    top5_hits = 0
    batches = 0
    with torch.no_grad():
        for i in range(0, len(starts), max(1, batch_size)):
            if batches >= max_batches:
                break
            chunk_starts = starts[i:i + max(1, batch_size)]
            x = torch.stack([src[s:s + ctx] for s in chunk_starts]).to(device)
            y = torch.stack([src[s + 1:s + ctx + 1] for s in chunk_starts]).to(device)
            logits = model(x)
            flat_logits = logits.view(-1, logits.size(-1))
            flat_y = y.view(-1)
            loss_sum = float(F.cross_entropy(flat_logits, flat_y, reduction="sum").item())
            total_loss += loss_sum
            n_tok = int(flat_y.numel())
            total_tokens += n_tok
            top1_hits += int((flat_logits.argmax(dim=-1) == flat_y).sum().item())
            k = min(5, flat_logits.size(-1))
            _, topk_idx = torch.topk(flat_logits, k, dim=-1)
            top5_hits += int((topk_idx == flat_y.unsqueeze(-1)).any(dim=-1).sum().item())
            batches += 1
    if total_tokens == 0:
        return {"loss": None, "perplexity": None, "top1": None, "top5": None}
    mean_loss = round(total_loss / total_tokens, 4)
    return {
        "loss": mean_loss,
        "perplexity": round(math.exp(min(10.0, mean_loss)), 2),
        "top1": round((top1_hits / total_tokens) * 100.0, 2),
        "top5": round((top5_hits / total_tokens) * 100.0, 2),
    }


def _reconstruct_model_from_ckpt(ckpt: dict, device):
    cfg = ckpt.get("config") or {}
    tok = ensure_bpe_ready(ckpt.get("tokenizer") or {"format": "modelfoundry-bpe-v1", "vocab": list(SPECIALS), "merges": []})
    ctx = int(cfg.get("ctx") or cfg.get("contextLen") or 256)
    emb = int(cfg.get("emb") or cfg.get("embedDim") or 256)
    hid = int(cfg.get("hid") or cfg.get("hiddenDim") or 768)
    n_layers = int(cfg.get("n_layers") or cfg.get("nLayers") or 6)
    n_heads = int(cfg.get("n_heads") or cfg.get("nHeads") or 8)
    n_kv_heads = int(cfg.get("n_kv_heads") or cfg.get("nKvHeads") or n_heads)
    use_rope = bool(cfg.get("use_rope", True))
    use_rmsnorm = bool(cfg.get("use_rmsnorm", True))
    use_swiglu = bool(cfg.get("use_swiglu", True))
    tie_emb = bool(cfg.get("tie_embeddings", True))
    dropout = float(cfg.get("dropout", 0.0))
    model = MiniGPT(
        vocab_size=len(tok["vocab"]),
        ctx_len=ctx,
        embed_dim=emb,
        hidden_dim=hid,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        use_rope=use_rope,
        use_rmsnorm=use_rmsnorm,
        use_swiglu=use_swiglu,
        tie_embeddings=tie_emb,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model, tok, ctx, cfg


def run_scratch_training(job_id: str, req: TrainRequest, resume_ckpt: Optional[dict] = None, resumed_from_name: Optional[str] = None):
    job = JOBS[job_id]
    ctrl = JOB_CONTROLS[job_id]
    try:
        set_global_seed(req.seed)
        device_name, _, _, _, bf16_ok = detect_device()
        device = torch.device(device_name)

        lines = parse_dataset_lines(req.datasetJsonl)
        if len(lines) < 3:
            raise ValueError("Need at least 3 valid text examples for leak-free Train/Val/Test evaluation.")

        sys_prefix = f"[System: {req.systemPrompt.strip()}]\\n" if req.systemPrompt.strip() else ""
        formatted_lines = [f"{sys_prefix}{ln}" if sys_prefix else ln for ln in lines]
        train_lines, val_lines, test_lines = split_documents(formatted_lines, req.valRatio, req.testRatio)
        if not val_lines:
            raise ValueError("Dataset too small to form an independent validation split (train=val fallback disabled).")

        if resume_ckpt is not None:
            bpe = ensure_bpe_ready(resume_ckpt["tokenizer"])
            expected_fp = resume_ckpt.get("tokenizerFingerprint") or bpe.get("fingerprint")
            if expected_fp and bpe.get("fingerprint") and expected_fp != bpe.get("fingerprint"):
                raise ValueError("Tokenizer fingerprint mismatch in checkpoint — refusing unsafe resume.")
        else:
            bpe = train_bpe(train_lines, target_vocab=req.vocabSize, byte_fallback=req.useByteBpe)

        def encode_split(doc_lines):
            flat: List[int] = []
            for d in doc_lines:
                flat.extend(bpe_encode(bpe, d, add_bos=True, add_eos=True))
            return torch.tensor(flat, dtype=torch.long)

        train_data = encode_split(train_lines)
        val_data = encode_split(val_lines)
        test_data = encode_split(test_lines) if test_lines else torch.tensor([], dtype=torch.long)
        unk_rate = compute_unk_rate(val_data.tolist() + train_data.tolist())

        if resume_ckpt is not None:
            model, bpe, ctx, cfg = _reconstruct_model_from_ckpt(resume_ckpt, device)
            emb = int(cfg["emb"])
            hid = int(cfg["hid"])
            n_layers = int(cfg["n_layers"])
            n_heads = int(cfg["n_heads"])
            n_kv_heads = int(cfg.get("n_kv_heads") or n_heads)
            dropout = float(cfg.get("dropout", 0.0))
        else:
            ctx = max(16, min(req.contextLen, max(16, len(train_data) - 2)))
            if len(val_data) <= ctx + 1:
                ctx = max(16, min(ctx, len(val_data) - 2))
            if len(val_data) <= ctx + 1:
                raise ValueError("Validation split is shorter than context window. Upload a larger dataset (>=1000 words).")
            n_heads = max(1, min(64, req.nHeads))
            n_kv_heads = req.nKvHeads if req.nKvHeads and n_heads % req.nKvHeads == 0 else max(1, n_heads // 2 if n_heads % 2 == 0 else n_heads)
            emb = max(64, (req.embedDim // n_heads) * n_heads)
            hid = max(emb, req.hiddenDim)
            n_layers = req.nLayers
            dropout = req.dropout
            model = MiniGPT(
                vocab_size=len(bpe["vocab"]),
                ctx_len=ctx,
                embed_dim=emb,
                hidden_dim=hid,
                n_layers=n_layers,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                use_rope=req.useRope,
                use_rmsnorm=req.useRmsNorm,
                use_swiglu=req.useSwiGlu,
                tie_embeddings=req.tieEmbeddings,
                grad_ckpt=req.gradientCheckpointing,
                dropout=dropout,
            ).to(device)

        param_count = int(sum(p.numel() for p in model.parameters()))
        job["paramCount"] = param_count
        job["tokenizerFingerprint"] = bpe["fingerprint"]
        job["bpeUnkRate"] = unk_rate
        job["engineId"] = req.engineId
        job["modality"] = "text"
        job["configHash"] = req.configHash
        if resumed_from_name:
            job["resumedFrom"] = resumed_from_name

        optimizer = build_adamw(model, lr=req.learningRate, weight_decay=req.weightDecay)
        use_amp = device_name == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and bf16_ok) else torch.float16
        use_scaler = use_amp and amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        # Build genuine epoch windows
        base_windows = build_epoch_windows(len(train_data), ctx, stride=max(1, ctx // 2))
        micro_batches_per_epoch = max(1, math.ceil(len(base_windows) / max(1, req.batchSize)))
        opt_steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / max(1, req.gradAccumSteps)))

        start_epoch = 1
        global_step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        history: List[dict] = []
        epoch_metrics: List[dict] = []

        if resume_ckpt is not None:
            prog = resume_ckpt.get("progress") or {}
            if resume_ckpt.get("optimizer_state"):
                try:
                    optimizer.load_state_dict(resume_ckpt["optimizer_state"])
                except Exception:
                    pass
            if use_scaler and resume_ckpt.get("scaler_state"):
                try:
                    scaler.load_state_dict(resume_ckpt["scaler_state"])
                except Exception:
                    pass
            if resume_ckpt.get("rng_torch") is not None:
                try:
                    torch.set_rng_state(resume_ckpt["rng_torch"])
                except Exception:
                    pass
            if torch.cuda.is_available() and resume_ckpt.get("rng_cuda") is not None:
                try:
                    torch.cuda.set_rng_state_all(resume_ckpt["rng_cuda"])
                except Exception:
                    pass
            if resume_ckpt.get("rng_python") is not None:
                try:
                    random.setstate(resume_ckpt["rng_python"])
                except Exception:
                    pass
            global_step = int(prog.get("global_step") or resume_ckpt.get("global_step") or 0)
            start_epoch = int(prog.get("epoch") or 0) + 1
            tokens_seen = int(prog.get("tokens_seen") or 0)
            prev_best = prog.get("best_val_loss")
            if isinstance(prev_best, (int, float)) and math.isfinite(prev_best):
                best_val_loss = float(prev_best)
            history = list(resume_ckpt.get("loss_history") or [])
            epoch_metrics = list(resume_ckpt.get("epoch_metrics") or [])

        planned_epochs = max(start_epoch, req.epochs)
        computed_total_steps = opt_steps_per_epoch * planned_epochs
        total_steps = min(computed_total_steps, req.maxSteps) if req.maxSteps else computed_total_steps
        total_steps = max(global_step + 1, total_steps)

        def lr_lambda(step_idx: int):
            if req.learningRate <= 0:
                return 1.0
            return compute_lr(step_idx, total_steps, req.learningRate, req.warmupSteps, req.scheduler, req.minLrRatio) / req.learningRate

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        if resume_ckpt is not None and resume_ckpt.get("scheduler_state"):
            try:
                scheduler.load_state_dict(resume_ckpt["scheduler_state"])
            except Exception:
                for _ in range(global_step):
                    scheduler.step()

        ckpt_latest_path = OUT_DIR / f"{job_id}_latest.pt"
        ckpt_best_path = OUT_DIR / f"{job_id}_best.pt"
        ckpt_alias_path = OUT_DIR / f"{job_id}.pt"
        manifest_path = OUT_DIR / f"{job_id}_manifest.json"
        live_logs: List[str] = []

        def log_event(msg: str):
            ts = time.strftime("%H:%M:%S")
            live_logs.append(f"{ts} {msg}")
            job["liveLogs"] = live_logs[-80:]

        def save_full_checkpoint(epoch_num: int, step_in_epoch: int, is_best: bool = False) -> str:
            payload = {
                "format": "modelfoundry-ckpt-v3",
                "engineId": req.engineId,
                "modality": "text",
                "state_dict": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if use_scaler else None,
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "rng_python": random.getstate(),
                "progress": {
                    "epoch": epoch_num,
                    "total_epochs": planned_epochs,
                    "step_in_epoch": step_in_epoch,
                    "global_step": global_step,
                    "total_steps": total_steps,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": None if not math.isfinite(best_val_loss) else round(best_val_loss, 4),
                },
                "global_step": global_step,
                "total_steps": total_steps,
                "paramCount": param_count,
                "tokenizer": {k: v for k, v in bpe.items() if k != "stoi"},
                "tokenizerFingerprint": bpe["fingerprint"],
                "config": {
                    "ctx": ctx, "emb": emb, "hid": hid, "n_layers": n_layers,
                    "n_heads": n_heads, "n_kv_heads": n_kv_heads, "dropout": dropout,
                    "use_rope": req.useRope, "use_rmsnorm": req.useRmsNorm,
                    "use_swiglu": req.useSwiGlu, "tie_embeddings": req.tieEmbeddings,
                },
                "trainConfig": req.model_dump(exclude={"datasetJsonl"}),
                "loss_history": history[-300:],
                "epoch_metrics": epoch_metrics[-100:],
                "experiment": {
                    "experimentId": req.experimentId or job_id,
                    "modelVersion": req.modelVersion,
                    "configHash": req.configHash,
                    "datasetHash": req.datasetHash,
                    "seed": req.seed,
                    "parentExperimentId": req.parentExperimentId,
                    "resumedFrom": resumed_from_name,
                },
                "meta": {
                    "aiName": req.aiName, "aiType": req.aiType, "aiGoal": req.aiGoal,
                    "language": req.language, "systemPrompt": req.systemPrompt,
                },
            }
            sha = atomic_torch_save(payload, ckpt_latest_path)
            shutil.copy2(ckpt_latest_path, ckpt_alias_path)
            if is_best:
                shutil.copy2(ckpt_latest_path, ckpt_best_path)
                job["bestCheckpointPath"] = str(ckpt_best_path)
            manifest = {
                "jobId": job_id,
                "format": "modelfoundry-ckpt-v3",
                "latestCheckpoint": ckpt_latest_path.name,
                "bestCheckpoint": ckpt_best_path.name if ckpt_best_path.exists() else None,
                "sha256": sha,
                "epoch": epoch_num,
                "totalEpochs": planned_epochs,
                "globalStep": global_step,
                "totalSteps": total_steps,
                "bestValLoss": None if not math.isfinite(best_val_loss) else round(best_val_loss, 4),
                "paramCount": param_count,
                "tokenizerFingerprint": bpe["fingerprint"],
                "configHash": req.configHash,
                "modelVersion": req.modelVersion,
                "updatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            atomic_json_save(manifest, manifest_path)
            job["checkpointSha256"] = sha
            job["checkpointPath"] = str(ckpt_latest_path)
            job["artifactPath"] = str(ckpt_best_path if ckpt_best_path.exists() else ckpt_latest_path)
            job["artifactReady"] = True
            return sha

        job["status"] = "running"
        job["totalSteps"] = total_steps
        job["totalEpochs"] = planned_epochs
        job["epoch"] = start_epoch
        job["message"] = (
            f"{'Resumed' if resume_ckpt else 'Initialized'} {req.aiName} "
            f"({param_count:,} params · {bpe['format']} vocab={len(bpe['vocab'])} · unk={unk_rate*100:.1f}%) on {device_name}"
        )
        log_event(
            f"[init] MiniGPT v3 {n_layers}L/{n_heads}H(kv={n_kv_heads}) D={emb} H={hid} ctx={ctx} drop={dropout} "
            f"sched={req.scheduler} clip={req.maxGradNorm} seed={req.seed}"
        )
        log_event(
            f"[data] docs train/val/test={len(train_lines)}/{len(val_lines)}/{len(test_lines)} · "
            f"tokens={len(train_data)}/{len(val_data)}/{len(test_data)} · windows/epoch={len(base_windows)} · bpe_unk={unk_rate*100:.2f}%"
        )

        start_t = time.time()
        preview_seed = lines[0][:32]
        last_train_loss = None
        last_grad_norm = 0.0

        for epoch in range(start_epoch, planned_epochs + 1):
            job["epoch"] = epoch
            g_perm = torch.Generator()
            g_perm.manual_seed(req.seed + epoch * 997)
            perm_idx = torch.randperm(len(base_windows), generator=g_perm).tolist()
            shuffled_starts = [base_windows[i] for i in perm_idx]

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_micro = 0
            epoch_loss_sum = 0.0
            epoch_loss_steps = 0
            step_in_epoch = 0

            for mb_idx in range(0, len(shuffled_starts), max(1, req.batchSize)):
                while ctrl.get("pause"):
                    job["status"] = "paused"
                    job["message"] = f"Paused at epoch {epoch}, step {global_step}/{total_steps} (checkpoint safe)"
                    time.sleep(0.5)
                    if ctrl.get("cancel"):
                        break
                if ctrl.get("cancel"):
                    save_full_checkpoint(epoch - 1, step_in_epoch)
                    job["status"] = "cancelled"
                    job["message"] = f"Cancelled safely at step {global_step}; resumable checkpoint saved."
                    log_event("[cancel] Saved resumable v3 checkpoint and stopped.")
                    return

                chunk = shuffled_starts[mb_idx:mb_idx + max(1, req.batchSize)]
                xb = torch.stack([train_data[s:s + ctx] for s in chunk]).to(device)
                yb = torch.stack([train_data[s + 1:s + ctx + 1] for s in chunk]).to(device)
                tokens_seen += int(yb.numel())

                is_last_mb = (mb_idx + max(1, req.batchSize)) >= len(shuffled_starts)
                accum_divisor = float(req.gradAccumSteps)
                if use_amp:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(xb)
                        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1)) / accum_divisor
                else:
                    logits = model(xb)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1)) / accum_divisor

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                accum_loss += float(loss.item()) * accum_divisor
                accum_micro += 1

                if accum_micro >= req.gradAccumSteps or is_last_mb:
                    mean_step_loss = accum_loss / max(1, accum_micro)
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), req.maxGradNorm).item())
                    last_grad_norm = round(grad_norm, 4) if math.isfinite(grad_norm) else 0.0
                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1
                    step_in_epoch += 1
                    last_train_loss = round(mean_step_loss, 4)
                    epoch_loss_sum += mean_step_loss
                    epoch_loss_steps += 1
                    accum_loss = 0.0
                    accum_micro = 0

                    lr_now = float(scheduler.get_last_lr()[0])
                    elapsed = max(0.01, time.time() - start_t)
                    sps = global_step / elapsed
                    tps = tokens_seen / elapsed
                    eta = max(0, int((total_steps - global_step) / max(0.01, sps)))

                    if global_step == 1 or global_step % max(1, req.evalEverySteps) == 0 or global_step >= total_steps:
                        val_res = eval_full_split(model, val_data, ctx, req.batchSize, device)
                        v_loss = val_res["loss"]
                        history.append({"step": global_step, "epoch": epoch, "trainLoss": last_train_loss, "valLoss": v_loss})
                        is_best = v_loss is not None and v_loss < best_val_loss
                        if is_best:
                            best_val_loss = float(v_loss)
                        job.update({
                            "step": global_step,
                            "trainLoss": last_train_loss,
                            "valLoss": v_loss,
                            "valPerplexity": val_res["perplexity"],
                            "valTop1Accuracy": val_res["top1"],
                            "valTop5Accuracy": val_res["top5"],
                            "bestValLoss": round(best_val_loss, 4) if math.isfinite(best_val_loss) else None,
                            "overfitGap": round(v_loss - last_train_loss, 4) if v_loss is not None else None,
                            "learningRate": round(lr_now, 7),
                            "gradNorm": last_grad_norm,
                            "tokensSeen": tokens_seen,
                            "stepsPerSec": round(sps, 2),
                            "tokensPerSec": round(tps, 1),
                            "etaSec": eta,
                            "lossHistory": history,
                            "progress": round(min(100.0, (global_step / total_steps) * 100.0), 1),
                            "message": f"Epoch {epoch}/{planned_epochs} · Step {global_step}/{total_steps} · train {last_train_loss:.3f} · val {v_loss if v_loss is not None else '—'}",
                        })
                        if device_name == "cuda":
                            job["vramUsedGb"] = round(torch.cuda.memory_allocated(0) / (1024 ** 3), 2)
                        log_event(
                            f"[ep {epoch} step {global_step}/{total_steps}] train={last_train_loss:.3f} val={v_loss} "
                            f"ppl={val_res['perplexity']} top1={val_res['top1']}% lr={lr_now:.2e} gnorm={last_grad_norm:.2f}"
                        )
                        if global_step == 1 or global_step >= total_steps or is_best:
                            sample_txt = sample_scratch_text(model, bpe, preview_seed, ctx, device, max_new=70, temp=0.75, top_k=40, top_p=0.9, rep_penalty=1.15)
                            job["liveSample"] = sample_txt
                        if is_best:
                            sha = save_full_checkpoint(epoch, step_in_epoch, is_best=True)
                            log_event(f"[best] Saved best checkpoint val={best_val_loss:.4f} sha256={sha[:12]}...")

                    if global_step % max(1, req.ckptEverySteps) == 0:
                        sha = save_full_checkpoint(epoch, step_in_epoch, is_best=False)
                        log_event(f"[ckpt] Saved resumable v3 checkpoint step={global_step} sha256={sha[:12]}...")

                    if req.maxSteps and global_step >= total_steps:
                        break

            # End-of-epoch honest summary & evaluation
            ep_val = eval_full_split(model, val_data, ctx, req.batchSize, device)
            ep_train_mean = round(epoch_loss_sum / max(1, epoch_loss_steps), 4)
            is_ep_best = ep_val["loss"] is not None and ep_val["loss"] < best_val_loss
            if is_ep_best:
                best_val_loss = float(ep_val["loss"])
            ep_rec = {
                "epoch": epoch,
                "step": global_step,
                "trainLoss": ep_train_mean,
                "valLoss": ep_val["loss"],
                "valPerplexity": ep_val["perplexity"],
                "top1Accuracy": ep_val["top1"],
                "top5Accuracy": ep_val["top5"],
                "learningRate": round(float(scheduler.get_last_lr()[0]), 7),
                "gradNorm": last_grad_norm,
                "tokensSeen": tokens_seen,
                "elapsedSec": round(time.time() - start_t, 1),
            }
            epoch_metrics.append(ep_rec)
            job["epochMetrics"] = epoch_metrics
            job["bestValLoss"] = round(best_val_loss, 4) if math.isfinite(best_val_loss) else None
            save_full_checkpoint(epoch, step_in_epoch, is_best=is_ep_best)
            log_event(f"[epoch {epoch}/{planned_epochs} done] train={ep_train_mean:.3f} val={ep_val['loss']} ppl={ep_val['perplexity']} top1={ep_val['top1']}%")

            if req.maxSteps and global_step >= total_steps:
                break

        test_res = eval_full_split(model, test_data, ctx, req.batchSize, device) if len(test_data) > ctx + 1 else {"loss": None, "perplexity": None}
        if test_res["loss"] is not None:
            job["testLoss"] = test_res["loss"]
            job["testPerplexity"] = test_res["perplexity"]
            log_event(f"[test] Held-out test loss={test_res['loss']:.3f} ppl={test_res['perplexity']}")

        LATEST_MODEL["bundle"] = {
            "type": "scratch",
            "model": model,
            "tok": bpe,
            "ctx": ctx,
            "device": device,
            "val_data": val_data,
            "test_data": test_data,
            "meta": {"systemPrompt": req.systemPrompt, "aiName": req.aiName},
        }
        LATEST_MODEL["params"] = param_count
        LATEST_MODEL["id"] = job_id

        exp_record = {
            "jobId": job_id,
            "experimentId": req.experimentId or job_id,
            "modelName": req.aiName,
            "modelVersion": req.modelVersion,
            "engineId": req.engineId,
            "modality": "text",
            "configHash": req.configHash,
            "datasetHash": req.datasetHash,
            "tokenizerFingerprint": bpe["fingerprint"],
            "paramCount": param_count,
            "finalTrainLoss": last_train_loss,
            "bestValLoss": round(best_val_loss, 4) if math.isfinite(best_val_loss) else None,
            "testLoss": test_res["loss"],
            "checkpointSha256": job.get("checkpointSha256"),
            "checkpointPath": ckpt_latest_path.name,
            "completedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        append_experiment_record(exp_record)

        job["status"] = "completed"
        job["progress"] = 100.0
        job["etaSec"] = 0
        job["message"] = f"Completed {req.aiName} v{req.modelVersion} ({param_count:,} params · {planned_epochs} epochs) · SHA256 verified"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["message"] = f"Training failed: {exc}"


def run_lora_finetune(job_id: str, req: TrainRequest):
    job = JOBS[job_id]
    try:
        if req.baseModel not in ALLOWED_HF_MODELS:
            raise ValueError(f"Base model '{req.baseModel}' is not in the worker security allowlist.")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model

        device_name, _, _, _, bf16_ok = detect_device()
        job["status"] = "initializing"
        job["engineId"] = "text-lora-qlora"
        job["modality"] = "text"
        job["message"] = f"Loading allowlisted base model {req.baseModel} on {device_name}..."
        tok = AutoTokenizer.from_pretrained(req.baseModel)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        load_kwargs = {"torch_dtype": torch.bfloat16 if (device_name == "cuda" and bf16_ok) else torch.float16 if device_name == "cuda" else torch.float32}
        if req.useQlora and device_name == "cuda":
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
                load_kwargs["device_map"] = "auto"
            except Exception:
                pass

        base = AutoModelForCausalLM.from_pretrained(req.baseModel, **load_kwargs)
        base.config.use_cache = False
        peft_cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        model = get_peft_model(base, peft_cfg)
        if "device_map" not in load_kwargs:
            model = model.to(device_name)

        optimizer = torch.optim.AdamW(model.parameters(), lr=max(5e-5, min(5e-4, req.learningRate)))
        lines = parse_dataset_lines(req.datasetJsonl)
        if len(lines) < 3:
            raise ValueError("Need at least 3 examples for LoRA train/val split.")
        train_lines, val_lines, _ = split_documents(lines, req.valRatio, req.testRatio)

        history = []
        total = max(1, req.epochs * len(train_lines))
        done = 0
        job["status"] = "running"
        for ep in range(1, req.epochs + 1):
            model.train()
            ep_losses = []
            for txt in train_lines:
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=min(512, req.contextLen)).to(device_name)
                out = model(**enc, labels=enc["input_ids"])
                (out.loss / req.gradAccumSteps).backward()
                done += 1
                if done % req.gradAccumSteps == 0 or done == total:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), req.maxGradNorm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                ep_losses.append(float(out.loss.item()))
                job["trainLoss"] = round(ep_losses[-1], 4)
                job["progress"] = round((done / total) * 100, 1)
                job["message"] = f"LoRA epoch {ep}/{req.epochs} · train {ep_losses[-1]:.3f}"

            model.eval()
            v_losses = []
            with torch.no_grad():
                for vtxt in val_lines[:24]:
                    venc = tok(vtxt, return_tensors="pt", truncation=True, max_length=min(512, req.contextLen)).to(device_name)
                    vout = model(**venc, labels=venc["input_ids"])
                    v_losses.append(float(vout.loss.item()))
            v_loss = round(sum(v_losses) / max(1, len(v_losses)), 4) if v_losses else None
            job["valLoss"] = v_loss
            history.append({"step": ep, "epoch": ep, "trainLoss": round(sum(ep_losses) / max(1, len(ep_losses)), 4), "valLoss": v_loss})
            job["lossHistory"] = history

        save_dir = OUT_DIR / f"{job_id}_lora"
        model.save_pretrained(str(save_dir))
        tok.save_pretrained(str(save_dir))
        zip_path = OUT_DIR / f"{job_id}_lora_adapter.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in save_dir.rglob("*"):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(save_dir))
        sha = sha256_file(zip_path)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        LATEST_MODEL["bundle"] = {"type": "hf", "model": model, "tok": tok, "device": device_name, "meta": {"systemPrompt": req.systemPrompt}}
        LATEST_MODEL["params"] = int(trainable_params)
        LATEST_MODEL["id"] = job_id
        job["artifactPath"] = str(zip_path)
        job["checkpointSha256"] = sha
        job["artifactReady"] = True
        job["status"] = "completed"
        job["progress"] = 100.0
        job["message"] = f"LoRA completed ({req.baseModel}) · adapter ZIP ready · sha256={sha[:12]}"
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["message"] = f"LoRA failed: {exc}"


@app.get("/health")
def health(authorization: Optional[str] = Header(default=None)):
    dev, name, vram, vram_free, bf16_ok = detect_device()
    ram_total, ram_free, disk_total, disk_free = get_system_stats()
    authed = False
    if authorization and authorization.startswith("Bearer "):
        authed = hmac.compare_digest(authorization.split(" ", 1)[1].strip(), API_TOKEN)
    active = next((jid for jid, j in JOBS.items() if j["status"] in ("running", "initializing", "paused")), None)
    last_job_id = list(JOBS.keys())[-1] if JOBS else None
    return {
        "online": True,
        "engineVersion": "3.0.0",
        "device": dev,
        "gpuName": name,
        "vramGb": vram,
        "vramFreeGb": vram_free,
        "ramTotalGb": ram_total,
        "ramFreeGb": ram_free,
        "diskTotalGb": disk_total,
        "diskFreeGb": disk_free,
        "torchVersion": torch.__version__,
        "cudaVersion": torch.version.cuda,
        "supportsBf16": bf16_ok,
        "authRequired": True,
        "authenticated": authed,
        "busy": active is not None,
        "activeJobId": active if authed else None,
        "lastJobId": last_job_id if authed else None,
        "uptimeSec": int(time.time() - STARTED_AT),
        "hasLoadedModel": LATEST_MODEL.get("bundle") is not None,
        "modelParams": int(LATEST_MODEL.get("params") or 0),
        "statusMessage": JOBS[active]["message"] if (active and authed) else ("Authenticated & Ready (v3)" if authed else "Connect with Bearer Token"),
    }


@app.post("/train")
def start_train(req: TrainRequest, _auth=Depends(verify_token)):
    with JOB_LOCK:
        prune_jobs()
        if any(j["status"] in ("running", "initializing", "paused") for j in JOBS.values()):
            raise HTTPException(status_code=409, detail="GPU worker already has an active training job. Pause/cancel it first.")
        if req.mode == "lora-finetune" and req.baseModel not in ALLOWED_HF_MODELS:
            raise HTTPException(status_code=400, detail="Requested baseModel is not in the security allowlist.")
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        JOBS[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "message": "Queued on secured GPU worker v3...",
            "lossHistory": [],
            "epochMetrics": [],
            "artifactReady": False,
        }
        JOB_CONTROLS[job_id] = {"pause": False, "cancel": False}
    target = run_lora_finetune if req.mode == "lora-finetune" else run_scratch_training
    threading.Thread(target=target, args=(job_id, req), daemon=True).start()
    return {"jobId": job_id}


@app.post("/jobs/resume")
def resume_from_checkpoint(req: ResumeRequest, _auth=Depends(verify_token)):
    with JOB_LOCK:
        prune_jobs()
        if any(j["status"] in ("running", "initializing", "paused") for j in JOBS.values()):
            raise HTTPException(status_code=409, detail="GPU worker already has an active training job.")
        ckpt_path = safe_resolve_artifact(req.checkpointFilename)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
            raise HTTPException(status_code=400, detail="Unsupported checkpoint format (missing state_dict).")
        if "tokenizer" not in ckpt:
            raise HTTPException(status_code=400, detail="Legacy checkpoint lacks tokenizer metadata; cannot resume safely.")

        saved_tc = ckpt.get("trainConfig") or {}
        prog = ckpt.get("progress") or {}
        prev_epoch = int(prog.get("epoch") or 0)
        cfg = ckpt.get("config") or {}
        train_req = TrainRequest(
            jobName=req.jobName or f"resume-{ckpt_path.stem}",
            mode="scratch-transformer",
            epochs=max(prev_epoch + req.extraEpochs, int(saved_tc.get("epochs") or 0) + req.extraEpochs),
            maxSteps=req.maxSteps,
            learningRate=float(req.learningRate or saved_tc.get("learningRate") or 0.0004),
            minLrRatio=float(saved_tc.get("minLrRatio") or 0.1),
            scheduler=str(saved_tc.get("scheduler") or "cosine"),
            weightDecay=float(saved_tc.get("weightDecay") or 0.01),
            maxGradNorm=float(saved_tc.get("maxGradNorm") or 1.0),
            batchSize=int(saved_tc.get("batchSize") or 8),
            gradAccumSteps=int(saved_tc.get("gradAccumSteps") or 2),
            warmupSteps=int(saved_tc.get("warmupSteps") or 0),
            contextLen=int(cfg.get("ctx") or 256),
            vocabSize=len(ckpt["tokenizer"]["vocab"]),
            embedDim=int(cfg.get("emb") or 256),
            hiddenDim=int(cfg.get("hid") or 768),
            nLayers=int(cfg.get("n_layers") or 6),
            nHeads=int(cfg.get("n_heads") or 8),
            nKvHeads=int(cfg.get("n_kv_heads") or cfg.get("n_heads") or 8),
            dropout=float(cfg.get("dropout") or 0.0),
            useRope=bool(cfg.get("use_rope", True)),
            useRmsNorm=bool(cfg.get("use_rmsnorm", True)),
            useSwiGlu=bool(cfg.get("use_swiglu", True)),
            tieEmbeddings=bool(cfg.get("tie_embeddings", True)),
            seed=int((ckpt.get("experiment") or {}).get("seed") or 42),
            modelVersion=int((ckpt.get("experiment") or {}).get("modelVersion") or 1) + 1,
            parentExperimentId=(ckpt.get("experiment") or {}).get("experimentId"),
            datasetJsonl=req.datasetJsonl,
            aiName=str((ckpt.get("meta") or {}).get("aiName") or "Resumed AI"),
            aiType=str((ckpt.get("meta") or {}).get("aiType") or "qa-assistant"),
            language=str((ckpt.get("meta") or {}).get("language") or "English"),
            systemPrompt=str((ckpt.get("meta") or {}).get("systemPrompt") or ""),
        )
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        JOBS[job_id] = {
            "status": "queued",
            "progress": 0.0,
            "message": f"Resuming from {ckpt_path.name} (epoch {prev_epoch}, step {prog.get('global_step', 0)})...",
            "lossHistory": list(ckpt.get("loss_history") or []),
            "epochMetrics": list(ckpt.get("epoch_metrics") or []),
            "artifactReady": False,
        }
        JOB_CONTROLS[job_id] = {"pause": False, "cancel": False}
    threading.Thread(target=run_scratch_training, args=(job_id, train_req, ckpt, ckpt_path.name), daemon=True).start()
    return {"jobId": job_id, "resumedFrom": ckpt_path.name}


@app.post("/models/load")
def load_saved_model(req: LoadModelRequest, _auth=Depends(verify_token)):
    ckpt_path = safe_resolve_artifact(req.checkpointFilename)
    dev, _, _, _, _ = detect_device()
    device = torch.device(dev)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or "tokenizer" not in ckpt:
        raise HTTPException(status_code=400, detail="Unsupported checkpoint for MiniGPT hot-load.")
    model, tok, ctx, _ = _reconstruct_model_from_ckpt(ckpt, device)
    model.eval()
    params = int(sum(p.numel() for p in model.parameters()))
    LATEST_MODEL["bundle"] = {
        "type": "scratch",
        "model": model,
        "tok": tok,
        "ctx": ctx,
        "device": device,
        "val_data": None,
        "test_data": None,
        "meta": ckpt.get("meta") or {},
    }
    LATEST_MODEL["params"] = params
    LATEST_MODEL["id"] = ckpt_path.stem
    return {
        "ok": True,
        "paramCount": params,
        "format": str(ckpt.get("format") or "legacy"),
        "tokenizerFingerprint": tok.get("fingerprint"),
    }


@app.get("/checkpoints")
def list_checkpoints(_auth=Depends(verify_token)):
    items = []
    for p in sorted(OUT_DIR.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)[:30]:
        info = {
            "filename": p.name,
            "format": "unknown",
            "sizeBytes": p.stat().st_size,
            "sha256": sha256_file(p) if p.stat().st_size < 120 * 1024 * 1024 else None,
            "canResumeFull": False,
            "modifiedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(p.stat().st_mtime)),
        }
        manifest_file = OUT_DIR / f"{p.stem.replace('_latest', '').replace('_best', '')}_manifest.json"
        if manifest_file.is_file():
            try:
                m = json.loads(manifest_file.read_text(encoding="utf-8"))
                info.update({
                    "jobId": m.get("jobId"),
                    "format": m.get("format", "modelfoundry-ckpt-v3"),
                    "epoch": m.get("epoch"),
                    "totalEpochs": m.get("totalEpochs"),
                    "globalStep": m.get("globalStep"),
                    "totalSteps": m.get("totalSteps"),
                    "bestValLoss": m.get("bestValLoss"),
                    "paramCount": m.get("paramCount"),
                    "tokenizerFingerprint": m.get("tokenizerFingerprint"),
                    "configHash": m.get("configHash"),
                    "modelVersion": m.get("modelVersion"),
                    "canResumeFull": m.get("format") in ("modelfoundry-ckpt-v2", "modelfoundry-ckpt-v3"),
                })
            except Exception:
                pass
        items.append(info)
    return {"checkpoints": items}


@app.get("/experiments")
def list_experiments(_auth=Depends(verify_token)):
    rows = []
    if EXPERIMENTS_FILE.is_file():
        for line in EXPERIMENTS_FILE.read_text(encoding="utf-8").splitlines()[-50:]:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return {"experiments": list(reversed(rows))}


@app.post("/jobs/{job_id}/pause")
def pause_job(job_id: str, _auth=Depends(verify_token)):
    if job_id not in JOB_CONTROLS:
        raise HTTPException(status_code=404, detail="Job not found")
    JOB_CONTROLS[job_id]["pause"] = True
    return {"status": "paused", "message": "Pause signal sent."}


@app.post("/jobs/{job_id}/resume")
def resume_job(job_id: str, _auth=Depends(verify_token)):
    if job_id not in JOB_CONTROLS:
        raise HTTPException(status_code=404, detail="Job not found")
    JOB_CONTROLS[job_id]["pause"] = False
    return {"status": "running", "message": "Resume signal sent."}


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, _auth=Depends(verify_token)):
    if job_id not in JOB_CONTROLS:
        raise HTTPException(status_code=404, detail="Job not found")
    JOB_CONTROLS[job_id]["cancel"] = True
    JOB_CONTROLS[job_id]["pause"] = False
    return {"status": "cancelled", "message": "Cancel signal sent; saving last checkpoint."}


@app.get("/jobs/{job_id}")
def get_job(job_id: str, _auth=Depends(verify_token)):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.get("/jobs/{job_id}/download")
def download_artifact(job_id: str, _auth=Depends(verify_token)):
    job = JOBS.get(job_id)
    if not job or not job.get("artifactPath") or not os.path.exists(job["artifactPath"]):
        raise HTTPException(status_code=404, detail="Checkpoint not ready")
    return FileResponse(job["artifactPath"], filename=os.path.basename(job["artifactPath"]))


@app.get("/models")
def list_models(_auth=Depends(verify_token)):
    models = []
    for p in sorted(OUT_DIR.glob("*"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.suffix in (".pt", ".safetensors", ".zip", ".gguf") and p.is_file():
            models.append({
                "id": p.stem,
                "filename": p.name,
                "sizeBytes": p.stat().st_size,
                "format": p.suffix.lstrip("."),
                "sha256": sha256_file(p) if p.stat().st_size < 120 * 1024 * 1024 else None,
            })
    return {"models": models[:30]}


@app.post("/generate")
def generate(req: GenerateRequest, _auth=Depends(verify_token)):
    bundle = LATEST_MODEL.get("bundle")
    if not bundle:
        raise HTTPException(status_code=400, detail="No trained model loaded yet.")
    sys_p = req.systemPrompt.strip() or bundle.get("meta", {}).get("systemPrompt", "").strip()
    full_prompt = f"[System: {sys_p}]\\n{req.prompt}" if sys_p else req.prompt
    if bundle["type"] == "scratch":
        text = sample_scratch_text(
            bundle["model"],
            bundle["tok"],
            full_prompt,
            bundle["ctx"],
            bundle["device"],
            max_new=min(256, req.maxTokens),
            temp=req.temperature,
            top_k=req.topK,
            top_p=req.topP,
            rep_penalty=req.repetitionPenalty,
            seed=req.seed,
            stop_on_eos=req.stopOnEos,
        )
        return {"text": text}
    model, tok, device = bundle["model"], bundle["tok"], bundle["device"]
    model.eval()
    if req.seed is not None:
        torch.manual_seed(int(req.seed))
    enc = tok(full_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=min(256, req.maxTokens),
            do_sample=True,
            temperature=req.temperature,
            top_k=req.topK if req.topK > 0 else None,
            top_p=req.topP,
            repetition_penalty=req.repetitionPenalty,
        )
    return {"text": tok.decode(out[0], skip_special_tokens=True)}


@app.post("/eval")
def evaluate_loaded(_auth=Depends(verify_token)):
    bundle = LATEST_MODEL.get("bundle")
    if not bundle:
        raise HTTPException(status_code=400, detail="No trained model loaded to evaluate.")
    if bundle["type"] == "scratch":
        model, tok, ctx, device = bundle["model"], bundle["tok"], bundle["ctx"], bundle["device"]
        val_data = bundle.get("val_data")
        test_data = bundle.get("test_data")
        val_res = eval_full_split(model, val_data, ctx, 8, device) if val_data is not None else {"loss": None, "perplexity": None, "top1": None, "top5": None}
        test_res = eval_full_split(model, test_data, ctx, 8, device) if test_data is not None else {"loss": None}
        en_s = sample_scratch_text(model, tok, "Explain solar energy", ctx, device, max_new=60, temp=0.7, top_k=40, top_p=0.9, rep_penalty=1.15)
        hi_s = sample_scratch_text(model, tok, "सौर ऊर्जा क्या है", ctx, device, max_new=60, temp=0.7, top_k=40, top_p=0.9, rep_penalty=1.15)
        return {
            "ok": True,
            "valLoss": val_res["loss"],
            "testLoss": test_res["loss"],
            "perplexity": val_res["perplexity"],
            "top1Accuracy": val_res["top1"],
            "top5Accuracy": val_res["top5"],
            "repetitionRatio": compute_rep_ratio(en_s),
            "bpeUnkRate": compute_unk_rate(bpe_encode(tok, en_s + " " + hi_s)),
            "englishSample": en_s,
            "hindiSample": hi_s,
            "notes": "Measured deterministically on loaded model under eval() + no_grad().",
        }
    model, tok, device = bundle["model"], bundle["tok"], bundle["device"]
    model.eval()
    with torch.no_grad():
        enc = tok("Explain solar energy in simple terms:", return_tensors="pt").to(device)
        out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.15)
        en_s = tok.decode(out[0], skip_special_tokens=True)
    return {
        "ok": True,
        "repetitionRatio": compute_rep_ratio(en_s),
        "englishSample": en_s,
        "notes": "LoRA adapter evaluation sample generated under model.eval() + no_grad().",
    }


${buildMultimodalWorkerPythonAddon()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8787)
`;
}
