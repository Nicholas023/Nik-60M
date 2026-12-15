# -*- coding: utf-8 -*-
"""train_decision.py —— 决策分支：基座 + 多任务分类头（tone / hint / 关系 / 冲突 / 题材 / 时代 / 开场 / 视角 / 调性）。
数据：branches/data/decision_{train,val}.jsonl（弱标签，按世界划分 train/val）
用法：python branches/train_decision.py --batch 64 --epochs 1 --lr 6e-5 --maxlen 256
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
sys.path.insert(0, WS)
sys.path.insert(0, os.path.join(WS, "branches"))
from common_branch import load_base, load_sp, encode_texts  # noqa
import config as C  # noqa
from src.model import rope_cache  # noqa

OUT = os.path.join(WS, "branches", "decision")
TASKS = ["tone", "hint", "关系", "冲突", "题材", "时代", "开场", "视角", "调性"]


def macro_f1(y_true, y_pred, n_classes):
    tp = np.zeros(n_classes); fp = np.zeros(n_classes); fn = np.zeros(n_classes)
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1
    f1s = []
    for c in range(n_classes):
        denom = 2 * tp[c] + fp[c] + fn[c]
        if denom > 0:
            f1s.append(2 * tp[c] / denom)
    return float(np.mean(f1s)) if f1s else 0.0


class MultiHead(nn.Module):
    def __init__(self, d, sizes, dropout=0.1):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({k: nn.Linear(d, n) for k, n in sizes.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--maxlen", type=int, default=256)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    os.chdir(WS)
    out_dir = args.out or OUT
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = args.dev
    data_dir = os.path.join(WS, "branches", "data")
    meta = json.load(open(os.path.join(data_dir, "meta.json"), encoding="utf-8"))
    sizes = {"tone": len(meta["tone"]), "hint": len(meta["hint"]), "调性": len(meta["tone"])}
    for k in meta["seed_fields"]:
        sizes[k] = len(meta["seed_vals"][k])
    train = [json.loads(l) for l in open(os.path.join(data_dir, "decision_train.jsonl"), encoding="utf-8")]
    val = [json.loads(l) for l in open(os.path.join(data_dir, "decision_val.jsonl"), encoding="utf-8")]
    if args.max_train:
        train = train[:args.max_train]
    if args.max_val:
        val = val[:args.max_val]
    print("[DATA] train=%d val=%d tasks=%s" % (len(train), len(val), {k: sizes[k] for k in TASKS}), flush=True)
    sp = load_sp()
    tr_arr, tr_mask = encode_texts(sp, [r["text"] for r in train], args.maxlen)
    va_arr, va_mask = encode_texts(sp, [r["text"] for r in val], args.maxlen)
    Ytr = {k: np.array([r["labels"].get(k, -1) for r in train], dtype=np.int64) for k in TASKS}
    Yva = {k: np.array([r["labels"].get(k, -1) for r in val], dtype=np.int64) for k in TASKS}

    m, ck = load_base(args.ckpt or None, dev)
    theta = float(ck.get("rope_theta", C.ROPE_THETA))
    cos, sin = rope_cache(args.maxlen, C.HEAD_DIM, dev, theta)
    heads = MultiHead(C.D_MODEL, {k: sizes[k] for k in TASKS}).to(dev)
    opt = torch.optim.AdamW(list(m.parameters()) + list(heads.parameters()), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = max(1, len(train) // args.batch)
    total_steps = args.steps if args.steps > 0 else steps_per_epoch * args.epochs

    def pool_hidden(ids, mask, training=True):
        x = m.tok(ids)
        for blk in m.blocks:
            if training:
                x = checkpoint(blk, x, cos, sin, use_reentrant=False)
            else:
                x = blk(x, cos, sin)
        x = m.nf(x)
        mm = mask.unsqueeze(-1)
        return (x * mm).sum(1) / mm.sum(1).clamp(min=1.0)

    @torch.no_grad()
    def eval_val():
        m.eval(); heads.eval()
        preds = {k: [] for k in TASKS}
        B = 128
        for i in range(0, len(val), B):
            ids = torch.from_numpy(va_arr[i:i + B]).long().to(dev)
            mask = torch.from_numpy(va_mask[i:i + B]).to(dev)
            h = pool_hidden(ids, mask, training=False)
            h = heads.drop(h)
            for k in TASKS:
                logits = heads.heads[k](h).float()
                preds[k].append(logits.argmax(-1).cpu().numpy())
        res = {}
        for k in TASKS:
            p = np.concatenate(preds[k])
            y = Yva[k]
            msk = y >= 0
            acc = float((p[msk] == y[msk]).mean()) if msk.any() else 0.0
            f1 = macro_f1(y[msk], p[msk], sizes[k])
            res[k] = {"acc": round(acc, 4), "macro_f1": round(f1, 4), "n": int(msk.sum())}
        m.train(); heads.train()
        return res

    res = {"train": len(train), "val": len(val), "tasks": {k: sizes[k] for k in TASKS},
           "lr": args.lr, "maxlen": args.maxlen, "history": []}
    m.train(); heads.train()
    step = 0
    t0 = time.time()
    loss_acc, nacc = 0.0, 0
    idx = np.arange(len(train))
    for ep in range(args.epochs):
        np.random.shuffle(idx)
        for bi in range(steps_per_epoch):
            if step >= total_steps:
                break
            sel = idx[bi * args.batch:(bi + 1) * args.batch]
            if len(sel) < args.batch:
                break
            ids = torch.from_numpy(tr_arr[sel]).long().to(dev)
            mask = torch.from_numpy(tr_mask[sel]).to(dev)
            lr = args.lr * min(1.0, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, total_steps))))
            for g in opt.param_groups:
                g["lr"] = lr
            ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
            with ac:
                h = pool_hidden(ids, mask, training=True)
                h = heads.drop(h)
                loss = 0.0
                for k in TASKS:
                    y = torch.from_numpy(Ytr[k][sel]).to(dev)
                    if (y >= 0).any():
                        loss = loss + F.cross_entropy(heads.heads[k](h).float(), y, ignore_index=-1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.parameters()) + list(heads.parameters()), 1.0)
            opt.step()
            loss_acc += loss.item(); nacc += 1; step += 1
            if step % 50 == 0:
                print("[step %d/%d] loss=%.4f lr=%.2e elapsed=%.1fmin" % (step, total_steps, loss_acc / nacc, lr, (time.time() - t0) / 60), flush=True)
                loss_acc, nacc = 0.0, 0
            if step % args.eval_every == 0:
                ev = eval_val()
                print("[EVAL step %d] " % step + " ".join("%s=%.3f" % (k, ev[k]["acc"]) for k in TASKS), flush=True)
                res["history"].append({"step": step, **ev})
    final = eval_val()
    res["final"] = final
    res["steps"] = step
    torch.save({"model": m.state_dict(), "heads": heads.state_dict(), "sizes": sizes, "tasks": TASKS},
               os.path.join(out_dir, "decision_model.pt"))
    json.dump(res, open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[DONE] steps=%d" % step, flush=True)
    for k in TASKS:
        print("   %-6s acc=%.4f f1=%.4f (n=%d)" % (k, final[k]["acc"], final[k]["macro_f1"], final[k]["n"]), flush=True)


if __name__ == "__main__":
    main()
