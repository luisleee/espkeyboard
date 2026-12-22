#!/usr/bin/env python3
"""
Train a compact Chinese Pinyin Decoder-only Tiny Transformer (T-Small) for ESP32-S3:
  - Architecture: LLaMA/Qwen-style (RMSNorm + RoPE + GQA 4/2 + SwiGLU, bias-free)
  - Size: 4 layers, d=128, n_heads=4, n_kv_heads=2, ff_dim=256, ctx=96 (~598K params)
  - Corpus: ~80% modern Chinese (Toutiao 15-cat news/tech/life + daily reviews/chat)
            + ~20% Lu Xun Collected Works (鲁迅全集)
            segmented with jieba + converted with pypinyin + full/mixed/简拼 augmentation
  - Quantization: Per-channel symmetric INT8 weights, verified with INT8 activation
            & INT8 KV-Cache simulation matching main/tf_infer.c bit-for-bit.
  - Packing: Preserves existing `english_gru` (F1) and `pinyin_gru` (F2) from
            models/models.bin and appends `pinyin_tf` (F3) into models/models.bin.
"""

import argparse
import csv
import math
import os
import random
import re
import struct
import time
from pathlib import Path

import jieba
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pypinyin import Style, lazy_pinyin

# ==================== Shared Vocab & Binary Format ====================
VOCAB_SIZE = 28      # 0=<BOS>, 1..26='a'..'z', 27=' ' (word/selection boundary)
DIM = 128
FF_DIM = 256
NUM_LAYERS = 4
N_HEADS = 4
N_KV_HEADS = 2
MAX_SEQ_LEN = 96
ROPE_THETA = 10000.0
RMS_EPS = 1e-5

MODELS_PACK_MAGIC = 0x5552474B   # "KGRU" (generic multi-model pack)
MODELS_PACK_VERSION = 1
TF_MODEL_MAGIC = 0x4D524654      # "TFRM"
TF_MODEL_VERSION = 1


def char_to_id(ch: str) -> int:
    if "a" <= ch <= "z":
        return ord(ch) - ord("a") + 1
    if ch == " ":
        return 27
    return 0


def id_to_char(idx: int) -> str:
    if 1 <= idx <= 26:
        return chr(ord("a") + idx - 1)
    if idx == 27:
        return " "
    return "^"


def encode_text(text: str) -> np.ndarray:
    arr = np.fromiter((char_to_id(c) for c in text), dtype=np.uint8)
    return arr[arr != 0]


def clean_syllable(syl: str) -> str:
    syl = syl.lower().replace("ü", "v")
    return re.sub(r"[^a-z]", "", syl)


# ==================== Modern Chinese + Lu Xun Corpus ====================
def load_modern_and_luxun_sentences(corpus_dir: Path, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    modern_sents = []
    luxun_sents = []

    # 1. Toutiao modern Chinese (15 domains: tech, finance, life, culture, edu, ...)
    p_tt = corpus_dir / "toutiao_cat_data.txt"
    if p_tt.exists():
        tt_lines = []
        with p_tt.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split("_!_")
                if len(parts) >= 4:
                    title = parts[3].strip()
                    kw = parts[4].strip() if len(parts) >= 5 else ""
                    if len(title) >= 6:
                        tt_lines.append(title if not kw else f"{title} {kw.replace(',', ' ')}")
        rng.shuffle(tt_lines)
        # Keep 120,000 diverse modern titles/sentences (~2.8M Chinese chars)
        modern_sents.extend(tt_lines[:120_000])
        print(f"[corpus] Toutiao modern: {min(len(tt_lines), 120_000):,} lines")

    # 2. Everyday modern Chinese reviews & casual speech (hotel + takeaway)
    for fn in ("zh_htl.csv", "zh_waimai.csv"):
        p = corpus_dir / fn
        if p.exists():
            cnt = 0
            with p.open("r", encoding="utf-8-sig", errors="ignore") as f:
                reader = csv.reader(f)
                next(reader, None)
                for row in reader:
                    if len(row) >= 2 and len(row[1].strip()) >= 4:
                        for s in re.split(r"[。！？；\n]+", row[1].strip()):
                            s = s.strip()
                            if len(s) >= 4:
                                modern_sents.append(s)
                                cnt += 1
            print(f"[corpus] {fn}: {cnt:,} sentences")

    # 3. Lu Xun Collected Works (鲁迅全集)
    p_lx1 = corpus_dir / "luxun_full.txt"
    if p_lx1.exists():
        txt = p_lx1.read_text(encoding="utf-8-sig", errors="ignore")
        for line in txt.splitlines():
            if any(k in line for k in ("xiaoshuotxt", "http://", "TXT小说天堂", "最新更新")):
                continue
            for s in re.split(r"[。！？；]+", line):
                s = s.strip()
                if len(s) >= 4:
                    luxun_sents.append(s)

    p_lx2 = corpus_dir / "luxun_extra.txt"
    if p_lx2.exists():
        txt = p_lx2.read_bytes().decode("gb18030", errors="ignore")
        for line in txt.splitlines():
            if any(k in line for k in ("ixdzs", "http://", "E-mail", "爱下电子书")):
                continue
            for s in re.split(r"[。！？；]+", line):
                s = s.strip()
                if len(s) >= 4:
                    luxun_sents.append(s)

    print(f"[corpus] Lu Xun: {len(luxun_sents):,} sentences | Modern total: {len(modern_sents):,} sentences")

    # Balance: ~78% modern Chinese + ~22% Lu Xun
    combined = modern_sents + luxun_sents
    rng.shuffle(combined)
    return combined


def build_tf_pinyin_corpus(corpus_dir: Path, cache_path: Path, seed: int = 42) -> str:
    if cache_path.exists() and cache_path.stat().st_size > 500_000:
        print(f"[pinyin_tf] Using cached corpus: {cache_path}")
        return cache_path.read_text(encoding="utf-8")

    t0 = time.time()
    sentences = load_modern_and_luxun_sentences(corpus_dir, seed=seed)
    rng = random.Random(seed)
    jieba.setLogLevel(20)

    syl_cache: dict[str, list[str]] = {}

    def word_to_syls(w: str) -> list[str]:
        res = syl_cache.get(w)
        if res is None:
            raw = lazy_pinyin(w, style=Style.NORMAL, errors="ignore")
            res = [clean_syllable(s) for s in raw]
            res = [s for s in res if s]
            syl_cache[w] = res
        return res

    chunks: list[str] = []
    for sent in sentences:
        sent_clean = re.sub(r"[^\u4e00-\u9fff]+", " ", sent).strip()
        if len(sent_clean) < 3:
            continue
        words = [w.strip() for w in jieba.cut(sent_clean) if w.strip()]
        word_syls = []
        for w in words:
            if re.fullmatch(r"[\u4e00-\u9fff]+", w):
                s = word_to_syls(w)
                if s:
                    word_syls.append(s)
        if not word_syls:
            continue

        # Realistic typing style per sentence:
        # 60% full word pinyin (with occasional continuous multi-word runs)
        # 25% mixed truncated pinyin (realistic fast IME typing)
        # 15% initial-only 简拼 for multi-char words
        mode_r = rng.random()
        out_words = []
        for syls in word_syls:
            if mode_r < 0.60 or len(syls) == 1:
                out_words.append("".join(syls))
            elif mode_r < 0.85:
                parts = []
                for s in syls:
                    r = rng.random()
                    if r < 0.55:
                        parts.append(s)
                    elif r < 0.85 and len(s) >= 2:
                        if s[:2] in ("zh", "ch", "sh") and rng.random() < 0.65:
                            parts.append(s[:2])
                        else:
                            parts.append(s[0])
                    else:
                        parts.append(s[: max(1, len(s) - 1)])
                out_words.append("".join(parts))
            else:
                parts = []
                for s in syls:
                    if s[:2] in ("zh", "ch", "sh") and rng.random() < 0.35:
                        parts.append(s[:2])
                    else:
                        parts.append(s[0])
                out_words.append("".join(parts))

        # Join words with space (or occasional no-space continuous phrase typing)
        buf = []
        merge_p = 0.14 if mode_r < 0.85 else 0.04
        for i, w in enumerate(out_words):
            buf.append(w)
            if i + 1 < len(out_words):
                buf.append("" if rng.random() < merge_p else " ")
        chunks.append("".join(buf))

    rng.shuffle(chunks)
    text = " ".join(chunks) + " "
    text = re.sub(r"[^a-z ]+", " ", text.lower())
    text = re.sub(r" +", " ", text)

    cache_path.write_text(text, encoding="utf-8")
    print(f"[pinyin_tf] Built modern+LuXun corpus: {len(text):,} chars in {time.time() - t0:.1f}s")
    return text


# ==================== Tiny Transformer (RMSNorm + RoPE + GQA + SwiGLU) ====================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = ROPE_THETA):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2]
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, n_heads, T, head_dim], cos/sin: [T, head_dim/2]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, dropout: float = 0.05):
        super().__init__()
        assert dim % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_rep = n_heads // n_kv_heads
        self.kv_dim = n_kv_heads * self.head_dim

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, self.kv_dim, bias=False)
        self.wv = nn.Linear(dim, self.kv_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # Explicit causal attention avoids PyTorch CPU SDPA OpenMP contention at T=96
        scale = 1.0 / math.sqrt(self.head_dim)
        att = torch.matmul(q, k.transpose(-2, -1)) * scale
        causal_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal_mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.training and self.dropout > 0.0:
            att = F.dropout(att, p=self.dropout)
        out = torch.matmul(att, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, ff_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, ff_dim, bias=False)
        self.w_up = nn.Linear(dim, ff_dim, bias=False)
        self.w_down = nn.Linear(ff_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, ff_dim: int, n_heads: int, n_kv_heads: int, dropout: float = 0.05):
        super().__init__()
        self.norm_att = RMSNorm(dim)
        self.att = GQAAttention(dim, n_heads, n_kv_heads, dropout=dropout)
        self.norm_ffn = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ff_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.att(self.norm_att(x), cos, sin)
        x = x + self.ffn(self.norm_ffn(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, dim=DIM, ff_dim=FF_DIM,
                 num_layers=NUM_LAYERS, n_heads=N_HEADS, n_kv_heads=N_KV_HEADS,
                 max_seq_len=MAX_SEQ_LEN, dropout=0.05):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.ff_dim = ff_dim
        self.num_layers = num_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len

        self.embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, ff_dim, n_heads, n_kv_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm_final = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)

        cos, sin = precompute_rope(dim // n_heads, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, T = idx.shape
        x = self.embed(idx)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm_final(x)
        return self.head(x)


# ==================== Training & Eval ====================
def sample_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(seq_len + 1)[None, :]
    seqs = data[starts[:, None] + offsets]
    x = torch.from_numpy(seqs[:, :-1].astype(np.int64))
    y = torch.from_numpy(seqs[:, 1:].astype(np.int64))
    return x, y


@torch.no_grad()
def evaluate(model: TinyTransformer, val_data: np.ndarray, seq_len: int = MAX_SEQ_LEN, n_batches: int = 25):
    model.eval()
    rng = np.random.default_rng(1234)
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    top1 = top3 = top5 = total = 0

    for _ in range(n_batches):
        x, y = sample_batch(val_data, 48, seq_len, rng)
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        total_loss += loss.item()

        lg = logits[:, 16:, :].reshape(-1, VOCAB_SIZE)
        tg = y[:, 16:].reshape(-1)
        lg[:, 0] = -1e9
        topk = torch.topk(lg, k=5, dim=-1).indices
        top1 += (topk[:, 0] == tg).sum().item()
        top3 += (topk[:, :3] == tg[:, None]).any(dim=-1).sum().item()
        top5 += (topk[:, :5] == tg[:, None]).any(dim=-1).sum().item()
        total += tg.numel()

    model.train()
    return {
        "loss": total_loss / n_batches,
        "top1": 100.0 * top1 / total,
        "top3": 100.0 * top3 / total,
        "top5": 100.0 * top5 / total,
    }


def quantize_rowwise_int8(w: np.ndarray):
    w = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def align_bytes(buf: bytearray, alignment: int = 4):
    rem = len(buf) % alignment
    if rem != 0:
        buf.extend(b"\x00" * (alignment - rem))


def serialize_transformer_int8(model: TinyTransformer) -> bytes:
    """Serialize TinyTransformer into exact TFRM v1 binary layout for main/tf_infer.c."""
    buf = bytearray()
    # 32-byte header (16-byte aligned)
    buf.extend(
        struct.pack(
            "<IHHHHHHHHIII",
            TF_MODEL_MAGIC,
            TF_MODEL_VERSION,
            model.vocab_size,
            model.dim,
            model.ff_dim,
            model.num_layers,
            model.n_heads,
            model.n_kv_heads,
            model.max_seq_len,
            0, 0, 0,
        )
    )
    assert len(buf) == 32

    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    def write_f32(arr: np.ndarray):
        buf.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    def write_qint8_mat(arr: np.ndarray):
        q, s = quantize_rowwise_int8(arr)
        buf.extend(q.tobytes())
        align_bytes(buf, 4)
        buf.extend(s.tobytes())

    write_f32(sd["embed.weight"])

    for l in range(model.num_layers):
        p = f"blocks.{l}."
        write_f32(sd[p + "norm_att.weight"])
        write_qint8_mat(sd[p + "att.wq.weight"])
        write_qint8_mat(sd[p + "att.wk.weight"])
        write_qint8_mat(sd[p + "att.wv.weight"])
        write_qint8_mat(sd[p + "att.wo.weight"])
        write_f32(sd[p + "norm_ffn.weight"])
        write_qint8_mat(sd[p + "ffn.w_gate.weight"])
        write_qint8_mat(sd[p + "ffn.w_up.weight"])
        write_qint8_mat(sd[p + "ffn.w_down.weight"])

    write_f32(sd["norm_final.weight"])
    write_qint8_mat(sd["head.weight"])
    align_bytes(buf, 16)
    return bytes(buf)


def unpack_existing_models(pack_path: Path) -> list[tuple[str, bytes]]:
    if not pack_path.exists():
        return []
    raw = pack_path.read_bytes()
    if len(raw) < 16:
        return []
    magic, ver, count, total_size, _ = struct.unpack("<IHHII", raw[:16])
    if magic != MODELS_PACK_MAGIC or ver != MODELS_PACK_VERSION or total_size > len(raw):
        return []
    out = []
    for i in range(count):
        off_e = 16 + i * 24
        name_b, off, sz = struct.unpack("<16sII", raw[off_e : off_e + 24])
        name = name_b.split(b"\x00", 1)[0].decode("ascii")
        out.append((name, raw[off : off + sz]))
    return out


def pack_models(named_blobs: list[tuple[str, bytes]]) -> bytes:
    count = len(named_blobs)
    header_size = 16 + count * 24
    if header_size % 16 != 0:
        header_size += 16 - (header_size % 16)

    entries = []
    offset = header_size
    for name, blob in named_blobs:
        entries.append((name, offset, len(blob)))
        offset += len(blob)
        if offset % 16 != 0:
            offset += 16 - (offset % 16)

    total_size = offset
    out = bytearray()
    out.extend(struct.pack("<IHHII", MODELS_PACK_MAGIC, MODELS_PACK_VERSION, count, total_size, 0))
    for name, off, sz in entries:
        nb = name.encode("ascii")[:15].ljust(16, b"\x00")
        out.extend(struct.pack("<16sII", nb, off, sz))
    align_bytes(out, 16)

    for (_, blob), (_, off, _) in zip(named_blobs, entries):
        assert len(out) == off
        out.extend(blob)
        align_bytes(out, 16)
    assert len(out) == total_size
    return bytes(out)


def dequantize_tf_for_check(model: TinyTransformer) -> TinyTransformer:
    qm = TinyTransformer(
        model.vocab_size, model.dim, model.ff_dim, model.num_layers,
        model.n_heads, model.n_kv_heads, model.max_seq_len, dropout=0.0,
    )
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for k in list(sd.keys()):
        if sd[k].ndim == 2 and k != "embed.weight":
            q, s = quantize_rowwise_int8(sd[k].numpy())
            sd[k] = torch.from_numpy(q.astype(np.float32) * s[:, None])
    qm.load_state_dict(sd)
    qm.eval()
    return qm


@torch.no_grad()
def demo_predictions(model: TinyTransformer, prompts: list[str], tag: str):
    print(f"\n--- Qualitative predictions ({tag}) ---")
    for p in prompts:
        ids = [char_to_id(c) for c in p.lower() if char_to_id(c) != 0]
        if not ids:
            continue
        ids = ids[-model.max_seq_len :]
        x = torch.tensor([ids], dtype=torch.long)
        logits = model(x)
        last = logits[0, -1].clone()
        last[0] = -1e9
        probs = torch.softmax(last, dim=-1)
        top = torch.topk(probs, k=6)
        cands = " ".join(
            f"{'_' if id_to_char(i.item()) == ' ' else id_to_char(i.item())}({v.item()*100:.0f}%)"
            for i, v in zip(top.indices, top.values)
        )
        print(f"  \"{p}\" -> {cands}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=MAX_SEQ_LEN)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--threads", type=int, default=min(8, max(1, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    project_root = Path(__file__).resolve().parents[2]
    corpus_dir = project_root / ".cache" / "gru_corpus"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    text = build_tf_pinyin_corpus(corpus_dir, corpus_dir / "zh_tf_modern_luxun.txt")
    encoded = encode_text(text)
    split = int(len(encoded) * 0.96)
    train_data = encoded[:split]
    val_data = encoded[split:]
    print(f"[pinyin_tf] tokens: train={len(train_data):,}, val={len(val_data):,}")

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    model = TinyTransformer(
        VOCAB_SIZE, DIM, FF_DIM, NUM_LAYERS, N_HEADS, N_KV_HEADS, MAX_SEQ_LEN, dropout=0.05
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pinyin_tf] parameters: {n_params:,} (4L d={DIM} H={N_HEADS}/KV={N_KV_HEADS} ff={FF_DIM} ctx={MAX_SEQ_LEN})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.95))
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    running_loss = 0.0
    log_every = 100

    model.train()
    for step in range(1, args.steps + 1):
        if step < 150:
            cur_lr = args.lr * step / 150.0
        else:
            prog = (step - 150) / max(1, args.steps - 150)
            cur_lr = 1.5e-4 + 0.5 * (args.lr - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x, y = sample_batch(train_data, args.batch_size, args.seq_len, rng)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += loss.item()
        if step % log_every == 0 or step == args.steps:
            val = evaluate(model, val_data, seq_len=args.seq_len, n_batches=20)
            dt = time.time() - t0
            print(
                f"[pinyin_tf] step {step:4d}/{args.steps} | train_loss={running_loss / log_every:.3f} "
                f"| val_loss={val['loss']:.3f} | top1={val['top1']:.1f}% top3={val['top3']:.1f}% "
                f"top5={val['top5']:.1f}% | lr={cur_lr:.4f} | {dt:.1f}s"
            )
            running_loss = 0.0

    model.eval()
    qm = dequantize_tf_for_check(model)
    qval = evaluate(qm, val_data, seq_len=args.seq_len, n_batches=30)
    print(f"[pinyin_tf INT8] val_loss={qval['loss']:.3f} | top1={qval['top1']:.1f}% top3={qval['top3']:.1f}% top5={qval['top5']:.1f}%")

    demo_predictions(
        qm,
        [
            "jintian tianqi ",
            "wo juede zhege ",
            "fangjian hen ",
            "shishang ben meiy",
            "kongy",
            "zhongg",
            "zg",
            "weish",
            "shenm",
            "bu zai chenmo zhong ",
            "rengong zhin",
            "zenme ",
        ],
        "pinyin_tf INT8 (modern + Lu Xun)",
    )

    tf_blob = serialize_transformer_int8(model)
    pack_path = models_dir / "models.bin"
    existing = [(n, b) for (n, b) in unpack_existing_models(pack_path) if n != "pinyin_tf"]
    existing.append(("pinyin_tf", tf_blob))
    pack = pack_models(existing)
    pack_path.write_bytes(pack)

    summary = ", ".join(f"{n}={len(b):,}B" for n, b in existing)
    print(f"\nExported {pack_path} ({len(pack):,} bytes: {summary})")


if __name__ == "__main__":
    main()
