#!/usr/bin/env python3
"""
Train Chinese and/or English T-Medium (6L d=160 GQA 4/2 SwiGLU ctx=96, ~1.39M params)
Decoder-only Tiny Transformers and pack them into models/models.bin alongside existing
F1 (english_gru), F2 (pinyin_gru), and F3 (pinyin_tf) models.
"""

import argparse
import math
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train_transformer import (
    VOCAB_SIZE,
    TinyTransformer,
    build_tf_pinyin_corpus,
    demo_predictions,
    dequantize_tf_for_check,
    encode_text,
    evaluate,
    pack_models,
    sample_batch,
    serialize_transformer_int8,
    unpack_existing_models,
)

# T-Medium architecture (6L, d=160, H=4, KV=2, head_dim=40, kv_dim=80, ff=320, ctx=96)
MED_DIM = 160
MED_FF_DIM = 320
MED_LAYERS = 6
MED_HEADS = 4
MED_KV_HEADS = 2
MED_SEQ_LEN = 96


def build_rich_english_corpus(corpus_dir: Path, project_root: Path, cache_path: Path) -> str:
    if cache_path.exists() and cache_path.stat().st_size > 1_000_000:
        print(f"[english_tf_med] Using cached corpus: {cache_path}")
        return cache_path.read_text(encoding="utf-8")

    rng = random.Random(42)
    paras = []

    # Full Norvig big.txt (~6.5MB) + Pride & Prejudice + Sherlock Holmes
    for fn in ("en_big.txt", "en_pride.txt", "en_sherlock.txt"):
        p = corpus_dir / fn
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="ignore")
            chunks = [c.strip() for c in re.split(r"\n\s*\n+", raw) if len(c.strip()) > 30]
            paras.extend(chunks)
            print(f"[english_tf_med] {fn}: {len(chunks):,} paragraphs")

    # Mix in clean local C/Markdown technical text so coding terms stay sharp
    for rel in [
        "README.md", "main/main.c", "main/btn_progress.c", "main/predict_engine.c",
        "main/settings.c", "main/tinyusb_hid.c", "main/gru_infer.c", "main/tf_infer.c",
        "main/predictors/predictor_gru.c", "main/predictors/predictor_tf.c",
    ]:
        fp = project_root / rel
        if fp.exists():
            lines = [ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if len(ln.strip()) > 15]
            paras.extend(lines * 6)

    rng.shuffle(paras)
    text = " ".join(paras).lower()
    text = re.sub(r"[^a-z]+", " ", text)
    text = re.sub(r" +", " ", text).strip() + " "

    cache_path.write_text(text, encoding="utf-8")
    print(f"[english_tf_med] Built rich English corpus: {len(text):,} chars")
    return text


def upsert_model_into_pack(pack_path: Path, model_name: str, blob: bytes):
    existing = [(n, b) for (n, b) in unpack_existing_models(pack_path) if n != model_name]
    existing.append((model_name, blob))
    # Keep deterministic slot ordering
    order = {"english_gru": 0, "pinyin_gru": 1, "pinyin_tf": 2, "pinyin_tf_med": 3, "english_tf_med": 4}
    existing.sort(key=lambda kv: order.get(kv[0], 99))
    pack = pack_models(existing)
    pack_path.write_bytes(pack)
    summary = ", ".join(f"{n}={len(b):,}B" for n, b in existing)
    print(f"[pack] Updated {pack_path} ({len(pack):,} bytes: {summary})")


def train_medium(name: str, text: str, steps: int, batch_size: int, lr: float, prompts: list[str], pack_path: Path):
    print(f"\n========== Training {name} (T-Medium: 6L d={MED_DIM} H={MED_HEADS}/{MED_KV_HEADS} ff={MED_FF_DIM} ctx={MED_SEQ_LEN}) ==========")
    encoded = encode_text(text)
    split = int(len(encoded) * 0.96)
    train_data = encoded[:split]
    val_data = encoded[split:]
    print(f"[{name}] tokens: train={len(train_data):,}, val={len(val_data):,}")

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    model = TinyTransformer(
        VOCAB_SIZE, MED_DIM, MED_FF_DIM, MED_LAYERS,
        MED_HEADS, MED_KV_HEADS, MED_SEQ_LEN, dropout=0.05,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] parameters: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.95))
    loss_fn = nn.CrossEntropyLoss()

    t0 = time.time()
    running_loss = 0.0
    log_every = 100

    model.train()
    for step in range(1, steps + 1):
        if step < 120:
            cur_lr = lr * step / 120.0
        else:
            prog = (step - 120) / max(1, steps - 120)
            cur_lr = 1.5e-4 + 0.5 * (lr - 1.5e-4) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        x, y = sample_batch(train_data, batch_size, MED_SEQ_LEN, rng)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        running_loss += loss.item()
        if step % log_every == 0 or step == steps:
            val = evaluate(model, val_data, seq_len=MED_SEQ_LEN, n_batches=16)
            dt = time.time() - t0
            print(
                f"[{name}] step {step:4d}/{steps} | train_loss={running_loss / log_every:.3f} "
                f"| val_loss={val['loss']:.3f} | top1={val['top1']:.1f}% top3={val['top3']:.1f}% "
                f"top5={val['top5']:.1f}% | lr={cur_lr:.4f} | {dt:.1f}s"
            )
            running_loss = 0.0

    model.eval()
    qm = dequantize_tf_for_check(model)
    qval = evaluate(qm, val_data, seq_len=MED_SEQ_LEN, n_batches=25)
    print(f"[{name} INT8] val_loss={qval['loss']:.3f} | top1={qval['top1']:.1f}% top3={qval['top3']:.1f}% top5={qval['top5']:.1f}%")
    demo_predictions(qm, prompts, f"{name} INT8")

    blob = serialize_transformer_int8(model)
    upsert_model_into_pack(pack_path, name, blob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps-zh", type=int, default=1500)
    parser.add_argument("--steps-en", type=int, default=1400)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--threads", type=int, default=min(8, max(1, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    project_root = Path(__file__).resolve().parents[2]
    corpus_dir = project_root / ".cache" / "gru_corpus"
    pack_path = project_root / "models" / "models.bin"

    zh_text = build_tf_pinyin_corpus(corpus_dir, corpus_dir / "zh_tf_modern_luxun.txt")
    train_medium(
        "pinyin_tf_med",
        zh_text,
        steps=args.steps_zh,
        batch_size=args.batch_size,
        lr=args.lr,
        prompts=[
            "shishang ben meiy",
            "kongy",
            "zhongg",
            "zg",
            "weish",
            "shenm",
            "rengong zhin",
            "wo juede zhege ",
            "jintian tianqi ",
            "zenme ",
        ],
        pack_path=pack_path,
    )

    en_text = build_rich_english_corpus(corpus_dir, project_root, corpus_dir / "en_tf_rich.txt")
    train_medium(
        "english_tf_med",
        en_text,
        steps=args.steps_en,
        batch_size=args.batch_size,
        lr=args.lr,
        prompts=[
            "th",
            "hello wor",
            "i would l",
            "the keyb",
            "in the m",
            "return ",
            "predict_",
            "there is no ",
        ],
        pack_path=pack_path,
    )


if __name__ == "__main__":
    main()
