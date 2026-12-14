# -*- coding: utf-8 -*-
"""分支训练公共工具：加载基座、分词、编码、评测指标。"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
if WS not in sys.path:
    sys.path.insert(0, WS)
if os.path.join(WS, "_pylibs", "sp") not in sys.path:
    sys.path.insert(0, os.path.join(WS, "_pylibs", "sp"))
import config as C  # noqa
from src.model import build_model, rope_cache  # noqa


def load_base(ckpt_path=None, dev="cuda"):
    ckpt_path = ckpt_path or os.path.join(WS, "ckpt", "latest.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", dict(vocab=C.VOCAB, d=C.D_MODEL, L=C.N_LAYERS, n_heads=C.N_HEADS,
                                n_kv=C.N_KV_HEADS, head_dim=C.HEAD_DIM, ffn=C.FFN))
    m = build_model(cfg["vocab"], cfg["d"], cfg["L"], cfg["n_heads"], cfg["n_kv"], cfg["head_dim"], cfg["ffn"])
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    m.to(dev)
    return m, ck


def load_sp():
    """sentencepiece C++ 层不认含中文的绝对路径；切到工作区用相对路径加载。"""
    import sentencepiece as spm
    old = os.getcwd()
    os.chdir(WS)
    try:
        return spm.SentencePieceProcessor(model_file="tokenizer/nik24k.model")
    finally:
        os.chdir(old)


def encode_texts(sp, texts, max_len):
    out = []
    for t in texts:
        ids = sp.encode(t)[:max_len]
        out.append(ids)
    T = max(1, max((len(x) for x in out), default=1))
    arr = np.zeros((len(out), T), dtype=np.int32)
    mask = np.zeros((len(out), T), dtype=np.float32)
    for i, ids in enumerate(out):
        n = len(ids)
        if n:
            arr[i, :n] = ids
            mask[i, :n] = 1.0
    return arr, mask


@torch.no_grad()
def encode_hidden(model, ids, mask, cos, sin, dev="cuda"):
    x = model.tok(ids)
    for blk in model.blocks:
        x = blk(x, cos, sin)
    x = model.nf(x)
    m = mask.unsqueeze(-1)
    emb = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
    return F.normalize(emb.float(), dim=-1)


def encode_hidden_train(model, ids, mask, cos, sin):
    x = model.tok(ids)
    for blk in model.blocks:
        x = checkpoint(blk, x, cos, sin, use_reentrant=False)
    x = model.nf(x)
    m = mask.unsqueeze(-1)
    emb = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
    return F.normalize(emb.float(), dim=-1)


def retrieval_metrics(sim, item_worlds, query_worlds, ks=(1, 5, 10)):
    """sim: [Q, I] cosine similarity numpy; 返回 Recall@k / MRR。"""
    order = np.argsort(-sim, axis=1)
    item_worlds = np.asarray(item_worlds)
    qw = np.asarray(query_worlds)
    res = {}
    for k in ks:
        hit = 0
        for i in range(len(qw)):
            top = order[i, :k]
            if np.any(item_worlds[top] == qw[i]):
                hit += 1
        res["recall@%d" % k] = round(hit / max(1, len(qw)), 4)
    ranks = []
    for i in range(len(qw)):
        pos = np.where(item_worlds[order[i]] == qw[i])[0]
        ranks.append(int(pos[0]) + 1 if len(pos) else 9999)
    res["mrr"] = round(float(np.mean([1.0 / r for r in ranks])), 4)
    return res
