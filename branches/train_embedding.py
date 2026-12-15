# -*- coding: utf-8 -*-
"""train_embedding.py —— Embedding 分支：基座 + 对比学习（InfoNCE，in-batch negatives）。
数据：branches/data/embed_train.jsonl / embed_val.json
用法：python branches/train_embedding.py --steps 1875 --batch 64
"""
import argparse
import contextlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
sys.path.insert(0, WS)
sys.path.insert(0, os.path.join(WS, "branches"))
from common_branch import (load_base, load_sp, encode_texts, encode_hidden, encode_hidden_train,  # noqa
                           retrieval_metrics)
import config as C  # noqa
from src.model import rope_cache  # noqa

OUT = os.path.join(WS, "branches", "embedding")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0, help="0=按 epochs 算")
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--temp", type=float, default=0.06)
    ap.add_argument("--qlen", type=int, default=128)
    ap.add_argument("--dlen", type=int, default=96)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val-items", type=int, default=0)
    ap.add_argument("--max-val-queries", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    os.chdir(WS)
    out_dir = args.out or OUT
    os.makedirs(out_dir, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = args.dev
    data_dir = os.path.join(WS, "branches", "data")
    train = [json.loads(l) for l in open(os.path.join(data_dir, "embed_train.jsonl"), encoding="utf-8")]
    val = json.load(open(os.path.join(data_dir, "embed_val.json"), encoding="utf-8"))
    if args.max_train:
        train = train[:args.max_train]
    if args.max_val_items:
        val["items"] = val["items"][:args.max_val_items]
    if args.max_val_queries:
        val["queries"] = val["queries"][:args.max_val_queries]
    sp = load_sp()
    print("[DATA] train pairs=%d val items=%d val queries=%d" % (len(train), len(val["items"]), len(val["queries"])), flush=True)

    # 预 tokenize
    q_arr, q_mask = encode_texts(sp, [r["query"] for r in train], args.qlen)
    d_arr, d_mask = encode_texts(sp, [r["doc"] for r in train], args.dlen)
    vq_arr, vq_mask = encode_texts(sp, [r["query"] for r in val["queries"]], args.qlen)
    vi_arr, vi_mask = encode_texts(sp, [it["text"] for it in val["items"]], args.dlen)
    item_worlds = [it["world"] for it in val["items"]]
    query_worlds = [q["world"] for q in val["queries"]]

    m, ck = load_base(args.ckpt or None, dev)
    theta = float(ck.get("rope_theta", C.ROPE_THETA))
    cos, sin = rope_cache(args.seq, C.HEAD_DIM, dev, theta)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = max(1, len(train) // args.batch)
    total_steps = args.steps if args.steps > 0 else steps_per_epoch * args.epochs

    def _enc_chunked(arr, mask, chunk=256):
        outs = []
        for i in range(0, len(arr), chunk):
            ids = torch.from_numpy(arr[i:i + chunk]).long().to(dev)
            msk = torch.from_numpy(mask[i:i + chunk]).to(dev)
            outs.append(encode_hidden(m, ids, msk, cos, sin).cpu())
        return torch.cat(outs, 0)

    def eval_val(tag):
        m.eval()
        qe = _enc_chunked(vq_arr, vq_mask)
        ie = _enc_chunked(vi_arr, vi_mask)
        sim = (qe @ ie.T).float().numpy()
        met = retrieval_metrics(sim, item_worlds, query_worlds)
        print("[EVAL %s] %s" % (tag, met), flush=True)
        m.train()
        return met

    base_met = eval_val("base")
    res = {"base": base_met, "train_pairs": len(train), "val_items": len(val["items"]), "val_queries": len(val["queries"]),
           "lr": args.lr, "temp": args.temp, "batch": args.batch, "history": []}
    m.train()
    t0 = time.time()
    step = 0
    idx = np.arange(len(train))
    loss_acc, nacc = 0.0, 0
    for ep in range(args.epochs):
        np.random.shuffle(idx)
        for bi in range(steps_per_epoch):
            if step >= total_steps:
                break
            sel = idx[bi * args.batch:(bi + 1) * args.batch]
            if len(sel) < args.batch:
                break
            qi = torch.from_numpy(q_arr[sel]).long().to(dev)
            qm = torch.from_numpy(q_mask[sel]).to(dev)
            di = torch.from_numpy(d_arr[sel]).long().to(dev)
            dm = torch.from_numpy(d_mask[sel]).to(dev)
            lr = args.lr * min(1.0, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / max(1, total_steps))))
            for g in opt.param_groups:
                g["lr"] = lr
            ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
            with ac:
                qe = encode_hidden_train(m, qi, qm, cos, sin)
                de = encode_hidden_train(m, di, dm, cos, sin)
                sim = qe @ de.T / args.temp
                labels = torch.arange(len(sel), device=dev)
                loss = F.cross_entropy(sim, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            loss_acc += loss.item(); nacc += 1; step += 1
            if step % 50 == 0:
                print("[step %d/%d] loss=%.4f lr=%.2e tok/s~%.0f elapsed=%.1fmin" % (
                    step, total_steps, loss_acc / nacc, lr,
                    (args.batch * (args.qlen + args.dlen)) * 50 / max(1e-6, time.time() - t0),
                    (time.time() - t0) / 60), flush=True)
                loss_acc, nacc = 0.0, 0; t0 = time.time()
            if step % args.eval_every == 0:
                met = eval_val("step%d" % step)
                res["history"].append({"step": step, **met})
    final = eval_val("final")
    res["final"] = final
    res["steps"] = step
    torch.save({"model": m.state_dict(), "config": m.cfg}, os.path.join(out_dir, "emb_model.pt"))
    json.dump(res, open(os.path.join(out_dir, "eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[DONE] steps=%d base=%s final=%s" % (step, base_met, final), flush=True)


if __name__ == "__main__":
    main()
