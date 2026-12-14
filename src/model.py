# -*- coding: utf-8 -*-
"""Nik-60M 模型：d=512 / 15L / 8Q4KV GQA / FFN1536 / SwiGLU / RMSNorm / RoPE / tied embeddings."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


def rope_cache(seq_len, head_dim, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(seq_len, device=device).float()
    f = t[:, None] * inv[None, :]
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos[None, None, :x.shape[-2], :]
    s = sin[None, None, :x.shape[-2], :]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, n_heads, n_kv, head_dim):
        super().__init__()
        self.h, self.kvh, self.hd = n_heads, n_kv, head_dim
        self.q = nn.Linear(d, n_heads * head_dim, bias=False)
        self.k = nn.Linear(d, n_kv * head_dim, bias=False)
        self.v = nn.Linear(d, n_kv * head_dim, bias=False)
        self.o = nn.Linear(n_heads * head_dim, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.h, self.hd).transpose(1, 2)
        k = self.k(x).view(B, T, self.kvh, self.hd).transpose(1, 2)
        v = self.v(x).view(B, T, self.kvh, self.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.kvh != self.h:
            rep = self.h // self.kvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, self.h * self.hd)
        return self.o(out)


class SwiGLU(nn.Module):
    def __init__(self, d, ffn):
        super().__init__()
        self.g = nn.Linear(d, ffn, bias=False)
        self.u = nn.Linear(d, ffn, bias=False)
        self.d = nn.Linear(ffn, d, bias=False)

    def forward(self, x):
        return self.d(F.silu(self.g(x)) * self.u(x))


class Block(nn.Module):
    def __init__(self, d, n_heads, n_kv, head_dim, ffn):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attention(d, n_heads, n_kv, head_dim)
        self.n2 = RMSNorm(d)
        self.mlp = SwiGLU(d, ffn)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.n1(x), cos, sin)
        x = x + self.mlp(self.n2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab=24000, d=512, L=15, n_heads=8, n_kv=4, head_dim=64, ffn=1536):
        super().__init__()
        self.cfg = dict(vocab=vocab, d=d, L=L, n_heads=n_heads, n_kv=n_kv, head_dim=head_dim, ffn=ffn)
        self.tok = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, n_kv, head_dim, ffn) for _ in range(L)])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        # GPT-2 style residual scaling
        scale = 1.0 / math.sqrt(2 * L)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o.weight, std=0.02 * scale)
            nn.init.normal_(blk.mlp.d.weight, std=0.02 * scale)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids, cos, sin, use_ckpt=True, ce_chunk=2048, targets=None):
        x = self.tok(ids)
        for blk in self.blocks:
            if use_ckpt and self.training:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = self.nf(x)
        if targets is None:
            return x
        flat_x = x.reshape(-1, x.shape[-1])
        flat_t = targets.reshape(-1)
        loss = 0.0
        n = flat_t.numel()
        for i in range(0, n, ce_chunk):
            logits = self.head(flat_x[i:i + ce_chunk]).float()
            loss = loss + F.cross_entropy(logits, flat_t[i:i + ce_chunk], reduction="sum")
        return loss / n

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model(vocab=24000, d=512, L=15, n_heads=8, n_kv=4, head_dim=64, ffn=1536):
    return GPT(vocab=vocab, d=d, L=L, n_heads=n_heads, n_kv=n_kv, head_dim=head_dim, ffn=ffn)
