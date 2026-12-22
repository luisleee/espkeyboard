#!/usr/bin/env python3
"""
Train two compact character-level 2-layer GRU language models for ESP32-S3:
  1. english_gru: English prose + technical vocabulary
  2. pinyin_gru : Lu Xun Collected Works (鲁迅全集) + everyday Chinese,
                  converted with jieba + pypinyin and augmented for
                  full-pinyin (全拼), mixed-truncated (混拼), and initials (简拼).

Exports per-channel symmetric INT8 weights packed into a 16-byte-aligned
binary bundle (`models/models.bin`) ready for `esp_partition_mmap` on ESP32-S3.
"""

import argparse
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
from pypinyin import Style, lazy_pinyin

# ==================== Shared Vocab & Binary Format ====================
# 0: <BOS/PAD>, 1..26: 'a'..'z', 27: ' ' (word / IME selection boundary)
VOCAB_SIZE = 28
EMBED_DIM = 32
HIDDEN_DIM = 128
NUM_LAYERS = 2

MODELS_PACK_MAGIC = 0x5552474B  # "KGRU"
MODELS_PACK_VERSION = 1
GRU_MODEL_MAGIC = 0x4D555247    # "GRUM"
GRU_MODEL_VERSION = 1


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


# ==================== Corpus Preparation ====================
EVERYDAY_CN_LINES = [
    "你好 请问 今天 天气 怎么样 我们 一起 去 吃饭 吧",
    "我现在 正在 写代码 调试 键盘 固件 感觉 非常 不错",
    "这个 问题 应该 怎么 解决 我们可以 先 测试 一下",
    "什么时候 开始 开会 麻烦 发我 一份 详细 文档",
    "谢谢 你的 帮助 没关系 不用 客气 下次 再聊",
    "今天 工作 有点 忙 晚上 回去 休息 一下 明天 继续",
    "中国 北京 上海 深圳 杭州 广州 都是 很大的 城市",
    "人工智能 机器学习 神经网络 量化 模型 嵌入式 开发",
    "输入法 全拼 简拼 预测 键盘 背光 效果 很好看",
    "不知道 为什么 刚才 突然 断开 连接 重新 启动 就好了",
    "大家 辛苦了 周末 愉快 记得 注意 身体 多喝 热水",
    "我觉得 这个 方案 比较 合理 可以 直接 落地 实现",
    "需要 修改 配置文件 然后 重新 编译 烧录 测试 验证",
    "时间 过得 真快 一转眼 已经 到了 年底 总结 报告",
    "如果没有 什么 其他 问题 我们 就按照 这个 计划 执行",
]


def load_luxun_text(corpus_dir: Path) -> str:
    parts = []

    p_full = corpus_dir / "luxun_full.txt"
    if p_full.exists():
        text = p_full.read_text(encoding="utf-8-sig", errors="ignore")
        # Strip downloader website banner lines
        lines = []
        for line in text.splitlines():
            if any(k in line for k in ("xiaoshuotxt", "http://", "TXT小说天堂", "最新更新")):
                continue
            lines.append(line)
        parts.append("\n".join(lines))

    p_extra = corpus_dir / "luxun_extra.txt"
    if p_extra.exists():
        raw = p_extra.read_bytes()
        text = raw.decode("gb18030", errors="ignore")
        lines = []
        for line in text.splitlines():
            if any(k in line for k in ("ixdzs", "http://", "E-mail", "爱下电子书")):
                continue
            lines.append(line)
        parts.append("\n".join(lines))

    # Add modern everyday Chinese phrases (repeated lightly for balanced priors)
    parts.append("\n".join(EVERYDAY_CN_LINES * 40))

    combined = "\n".join(parts)
    # Keep only CJK unified ideographs and sentence punctuation as breaks
    combined = re.sub(r"[^\u4e00-\u9fff\n。！？；，、：]+", " ", combined)
    return combined


def clean_syllable(syl: str) -> str:
    syl = syl.lower().replace("ü", "v")
    syl = re.sub(r"[^a-z]", "", syl)
    return syl


def build_pinyin_corpus(corpus_dir: Path, cache_path: Path, seed: int = 42) -> str:
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        print(f"[pinyin] Using cached augmented corpus: {cache_path}")
        return cache_path.read_text(encoding="utf-8")

    t0 = time.time()
    cn_text = load_luxun_text(corpus_dir)
    print(f"[pinyin] Loaded Chinese text: {len(cn_text):,} chars. Segmenting with jieba...")

    rng = random.Random(seed)
    jieba.setLogLevel(20)

    # Split into chunks to segment cleanly
    sentences = re.split(r"[。！？；\n]+", cn_text)
    full_tokens = []
    mixed_tokens = []
    abbrev_tokens = []

    syl_cache = {}

    def word_to_syls(w: str):
        res = syl_cache.get(w)
        if res is None:
            raw_syls = lazy_pinyin(w, style=Style.NORMAL, errors="ignore")
            res = [clean_syllable(s) for s in raw_syls]
            res = [s for s in res if s]
            syl_cache[w] = res
        return res

    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 2:
            continue
        words = [w.strip() for w in jieba.cut(sent) if w.strip()]
        for w in words:
            if not re.fullmatch(r"[\u4e00-\u9fff]+", w):
                continue
            syls = word_to_syls(w)
            if not syls:
                continue

            # 1. Full pinyin word (standard IME typing)
            full_word = "".join(syls)
            full_tokens.append(full_word)

            # 2. Mixed / partially truncated pinyin for multi-syllable words
            if len(syls) >= 2:
                mix_parts = []
                for idx, s in enumerate(syls):
                    r = rng.random()
                    if r < 0.55:
                        mix_parts.append(s)
                    elif r < 0.85 and len(s) >= 2:
                        # Keep initial (zh/ch/sh or 1st char) or prefix
                        if s[:2] in ("zh", "ch", "sh") and rng.random() < 0.7:
                            mix_parts.append(s[:2])
                        else:
                            mix_parts.append(s[0])
                    else:
                        cut = max(1, len(s) - 1)
                        mix_parts.append(s[:cut])
                mixed_tokens.append("".join(mix_parts))

                # 3. Initial-only 简拼 (e.g., zhongguo -> zg or zhg)
                abbr_parts = []
                for s in syls:
                    if s[:2] in ("zh", "ch", "sh") and rng.random() < 0.35:
                        abbr_parts.append(s[:2])
                    else:
                        abbr_parts.append(s[0])
                abbrev_tokens.append("".join(abbr_parts))
            else:
                mixed_tokens.append(full_word)
                abbrev_tokens.append(full_word)

    # Interleave full / mixed / abbrev chunks evenly so train and val share the exact same mix
    def chunk_tokens(tokens, merge_prob: float, chunk_words: int = 24):
        chunks = []
        for start in range(0, len(tokens), chunk_words):
            seg = tokens[start : start + chunk_words]
            out = []
            for i, tok in enumerate(seg):
                out.append(tok)
                if i + 1 < len(seg):
                    out.append("" if rng.random() < merge_prob else " ")
            chunks.append("".join(out))
        return chunks

    all_chunks = []
    all_chunks.extend(chunk_tokens(full_tokens, 0.12))
    all_chunks.extend(chunk_tokens(full_tokens, 0.22))
    all_chunks.extend(chunk_tokens(mixed_tokens[: int(len(mixed_tokens) * 0.85)], 0.15))
    all_chunks.extend(chunk_tokens(abbrev_tokens[: int(len(abbrev_tokens) * 0.55)], 0.05))
    rng.shuffle(all_chunks)

    final_text = " ".join(all_chunks) + " "
    final_text = re.sub(r"[^a-z ]+", " ", final_text.lower())
    final_text = re.sub(r" +", " ", final_text)

    cache_path.write_text(final_text, encoding="utf-8")
    print(f"[pinyin] Built shuffled augmented corpus: {len(final_text):,} chars in {time.time() - t0:.1f}s")
    return final_text


def build_english_corpus(corpus_dir: Path, project_root: Path, cache_path: Path) -> str:
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        print(f"[english] Using cached corpus: {cache_path}")
        return cache_path.read_text(encoding="utf-8")

    rng = random.Random(42)
    raw_lines = []
    p_big = corpus_dir / "en_big.txt"
    if p_big.exists():
        # Clean Gutenberg prose (~3.2M chars) split into paragraph chunks
        raw = p_big.read_text(encoding="utf-8", errors="ignore")[:3_200_000]
        raw_lines.extend([p.strip() for p in re.split(r"\n\s*\n+", raw) if len(p.strip()) > 30])

    # Mix in local C/Markdown technical text so coding keywords are evenly represented
    for rel in ["README.md", "main/main.c", "main/btn_progress.c", "main/predict_engine.c",
                "main/settings.c", "main/tinyusb_hid.c", "main/Kconfig.projbuild"]:
        fp = project_root / rel
        if fp.exists():
            lines = [ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if len(ln.strip()) > 15]
            raw_lines.extend(lines * 4)

    rng.shuffle(raw_lines)
    text = " ".join(raw_lines).lower()
    text = re.sub(r"[^a-z]+", " ", text)
    text = re.sub(r" +", " ", text).strip() + " "

    cache_path.write_text(text, encoding="utf-8")
    print(f"[english] Built shuffled English corpus: {len(text):,} chars")
    return text


# ==================== Model Definition ====================
class CharGRU(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM,
                 hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, h=None):
        e = self.embed(x)
        out, h_next = self.gru(e, h)
        logits = self.head(out)
        return logits, h_next


# ==================== Training & Evaluation ====================
def sample_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    max_start = len(data) - seq_len - 1
    starts = rng.integers(0, max_start, size=batch_size)
    offsets = np.arange(seq_len + 1)[None, :]
    seqs = data[starts[:, None] + offsets]
    x = torch.from_numpy(seqs[:, :-1].astype(np.int64))
    y = torch.from_numpy(seqs[:, 1:].astype(np.int64))
    return x, y


@torch.no_grad()
def evaluate(model: CharGRU, val_data: np.ndarray, seq_len: int = 64, n_batches: int = 40):
    model.eval()
    rng = np.random.default_rng(1234)
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    top1 = top3 = top5 = total = 0

    for _ in range(n_batches):
        x, y = sample_batch(val_data, 64, seq_len, rng)
        logits, _ = model(x)
        loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        total_loss += loss.item()

        # Evaluate on positions >= 8 (when context has warmed up)
        lg = logits[:, 8:, :].reshape(-1, VOCAB_SIZE)
        tg = y[:, 8:].reshape(-1)
        # Mask out <BOS> (0)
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


def train_model(name: str, text: str, steps: int, batch_size: int, seq_len: int, lr: float):
    print(f"\n========== Training {name} (steps={steps}, bs={batch_size}, seq={seq_len}) ==========")
    encoded = encode_text(text)
    split = int(len(encoded) * 0.95)
    train_data = encoded[:split]
    val_data = encoded[split:]
    print(f"[{name}] tokens: train={len(train_data):,}, val={len(val_data):,}")

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    model = CharGRU(VOCAB_SIZE, EMBED_DIM, HIDDEN_DIM, NUM_LAYERS, dropout=0.1)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    running_loss = 0.0
    log_every = max(100, steps // 10)

    model.train()
    for step in range(1, steps + 1):
        # Cosine LR schedule with brief warmup
        if step < 100:
            cur_lr = lr * step / 100.0
        else:
            prog = (step - 100) / max(1, steps - 100)
            cur_lr = 2e-4 + 0.5 * (lr - 2e-4) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x, y = sample_batch(train_data, batch_size, seq_len, rng)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += loss.item()
        if step % log_every == 0 or step == steps:
            val = evaluate(model, val_data, seq_len=seq_len, n_batches=25)
            dt = time.time() - t0
            print(
                f"[{name}] step {step:4d}/{steps} | train_loss={running_loss / log_every:.3f} "
                f"| val_loss={val['loss']:.3f} | top1={val['top1']:.1f}% top3={val['top3']:.1f}% "
                f"top5={val['top5']:.1f}% | lr={cur_lr:.4f} | {dt:.1f}s"
            )
            running_loss = 0.0

    model.eval()
    return model, val_data


# ==================== Per-Channel INT8 Quantization & Serialization ====================
def quantize_rowwise_int8(w: np.ndarray):
    """Per-row symmetric INT8 quantization. Returns (int8_weights, float32_scales)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def align_bytes(buf: bytearray, alignment: int = 4):
    rem = len(buf) % alignment
    if rem != 0:
        buf.extend(b"\x00" * (alignment - rem))


def serialize_gru_int8(model: CharGRU) -> bytes:
    """Serialize CharGRU to the exact binary layout consumed by main/gru_infer.c."""
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<IHHHHHH",
            GRU_MODEL_MAGIC,
            GRU_MODEL_VERSION,
            model.vocab_size,
            model.embed_dim,
            model.hidden_dim,
            model.num_layers,
            0,
        )
    )

    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    # Embedding table in float32
    emb = np.ascontiguousarray(sd["embed.weight"], dtype=np.float32)
    buf.extend(emb.tobytes())

    # GRU layers (PyTorch gate order: r, z, n)
    for l in range(model.num_layers):
        for w_key, b_key in [(f"gru.weight_ih_l{l}", f"gru.bias_ih_l{l}"),
                             (f"gru.weight_hh_l{l}", f"gru.bias_hh_l{l}")]:
            q, scales = quantize_rowwise_int8(sd[w_key])
            bias = np.ascontiguousarray(sd[b_key], dtype=np.float32)
            buf.extend(q.tobytes())
            align_bytes(buf, 4)
            buf.extend(scales.tobytes())
            buf.extend(bias.tobytes())

    # Output linear head
    q_out, s_out = quantize_rowwise_int8(sd["head.weight"])
    b_out = np.ascontiguousarray(sd["head.bias"], dtype=np.float32)
    buf.extend(q_out.tobytes())
    align_bytes(buf, 4)
    buf.extend(s_out.tobytes())
    buf.extend(b_out.tobytes())
    align_bytes(buf, 16)
    return bytes(buf)


def pack_models(named_blobs: list[tuple[str, bytes]]) -> bytes:
    """Pack multiple serialized GRU models into a single 16-byte aligned KGRU bundle."""
    count = len(named_blobs)
    header_size = 16 + count * 24  # models_pack_header_t (16B) + N * models_pack_entry_t (24B)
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
    assert len(out) == header_size

    for (_, blob), (_, off, _) in zip(named_blobs, entries):
        assert len(out) == off
        out.extend(blob)
        align_bytes(out, 16)

    assert len(out) == total_size
    return bytes(out)


def dequantize_model_for_check(model: CharGRU) -> CharGRU:
    """Build a float copy of model using dequantized INT8 weights to verify quantization drop."""
    qmodel = CharGRU(model.vocab_size, model.embed_dim, model.hidden_dim, model.num_layers, dropout=0.0)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for k in list(sd.keys()):
        if "weight" in k and k != "embed.weight":
            q, s = quantize_rowwise_int8(sd[k].numpy())
            sd[k] = torch.from_numpy((q.astype(np.float32) * s[:, None]))
    qmodel.load_state_dict(sd)
    qmodel.eval()
    return qmodel


@torch.no_grad()
def demo_predictions(model: CharGRU, prompts: list[str], tag: str):
    print(f"\n--- Qualitative predictions ({tag}) ---")
    for p in prompts:
        ids = [char_to_id(c) for c in p.lower() if char_to_id(c) != 0]
        if not ids:
            continue
        x = torch.tensor([ids], dtype=torch.long)
        logits, _ = model(x)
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
    parser.add_argument("--steps-en", type=int, default=2000)
    parser.add_argument("--steps-zh", type=int, default=2400)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--threads", type=int, default=min(16, os.cpu_count() or 4))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    project_root = Path(__file__).resolve().parents[2]
    corpus_dir = project_root / ".cache" / "gru_corpus"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    en_text = build_english_corpus(corpus_dir, project_root, corpus_dir / "en_clean.txt")
    zh_text = build_pinyin_corpus(corpus_dir, corpus_dir / "zh_pinyin_aug.txt")

    en_model, en_val = train_model("english_gru", en_text, args.steps_en, args.batch_size, args.seq_len, args.lr)
    en_q = dequantize_model_for_check(en_model)
    en_q_val = evaluate(en_q, en_val)
    print(f"[english_gru INT8] val_loss={en_q_val['loss']:.3f} | top1={en_q_val['top1']:.1f}% top3={en_q_val['top3']:.1f}% top5={en_q_val['top5']:.1f}%")
    demo_predictions(en_q, ["th", "hello wor", "i would l", "the keyb", "in the m", "predict_"], "english INT8")

    zh_model, zh_val = train_model("pinyin_gru", zh_text, args.steps_zh, args.batch_size, args.seq_len, args.lr)
    zh_q = dequantize_model_for_check(zh_model)
    zh_q_val = evaluate(zh_q, zh_val)
    print(f"[pinyin_gru INT8]  val_loss={zh_q_val['loss']:.3f} | top1={zh_q_val['top1']:.1f}% top3={zh_q_val['top3']:.1f}% top5={zh_q_val['top5']:.1f}%")
    demo_predictions(
        zh_q,
        ["shishang ben meiy", "kongy", "runtu ", "baicaoy", "lux", "zhon", "zhongg", "zg", "wo xiang ", "bu zai chenmo zhong "],
        "pinyin (Lu Xun + mixed) INT8",
    )

    en_blob = serialize_gru_int8(en_model)
    zh_blob = serialize_gru_int8(zh_model)
    pack = pack_models([("english_gru", en_blob), ("pinyin_gru", zh_blob)])

    out_bin = models_dir / "models.bin"
    out_bin.write_bytes(pack)
    print(f"\nExported {out_bin} ({len(pack):,} bytes: english={len(en_blob):,}B, pinyin={len(zh_blob):,}B)")


if __name__ == "__main__":
    main()
