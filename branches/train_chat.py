# -*- coding: utf-8 -*-
"""train_chat.py —— 对话 SFT 分支：在 Nik-60M 基座上做 ChatML 格式的有监督微调。

模板：<|im_start|>user\n{user}<|im_end|><|im_start|>assistant\n{reply}<|im_end|>
损失：只在最后一条 assistant 回复（含 <|im_end|>）上计 CE；历史 / user 侧为 -100。
tavern 多轮按 assistant 轮展开（2,412 段 → 约 2 万条样本）；
sft_pilot / sft5k 单轮。超出 1024 上下文时先丢最旧的历史消息，再对最后的
上下文做头 30% / 尾 70% 截断；回复最多 640 token。
用法：python branches/train_chat.py --epochs 1 --batch 16 --lr 1e-4
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
sys.path.insert(0, os.path.join(WS, "branches"))
import config as C  # noqa: E402
from src.model import rope_cache  # noqa: E402
from common_branch import load_base, load_sp  # noqa: E402

IGN = -100
PAD = 2
IM_START, IM_END = 9, 10


class Builder:
    def __init__(self, sp, maxlen=1024, max_reply=640):
        self.sp = sp
        self.maxlen = maxlen
        self.max_reply = max_reply
        self.pref = {r: [IM_START] + sp.encode(r + "\n") for r in ("user", "assistant")}

    @staticmethod
    def _trim_ends(ids, budget):
        if len(ids) <= budget:
            return ids
        if budget <= 0:
            return []
        head = int(budget * 0.3)
        tail = budget - head
        if tail <= 0:
            return ids[-budget:]
        return ids[:head] + ids[-tail:]

    def make(self, rec):
        """把一条记录展开成若干 (ids, labels)，每条只监督最后一条 assistant 回复。"""
        ms = rec["messages"]
        tok = [self.sp.encode(m["content"]) for m in ms]
        outs = []
        for i, m in enumerate(ms):
            if m["role"] != "assistant":
                continue
            reply = tok[i]
            if not reply:
                continue
            reply = reply[:]
            if len(reply) > self.max_reply:
                reply = reply[:self.max_reply]
            rep = self.pref["assistant"] + reply + [IM_END]
            budget = self.maxlen - len(rep)
            if budget < 16:
                cut = self.maxlen - 16 - len(self.pref["assistant"]) - 1
                reply = reply[:max(1, cut)]
                rep = self.pref["assistant"] + reply + [IM_END]
                budget = self.maxlen - len(rep)
            rep_lab = [IGN] * len(self.pref["assistant"]) + reply + [IM_END]

            ctx = [(ms[j]["role"], tok[j]) for j in range(i)]
            while len(ctx) > 1 and sum(len(self.pref[r]) + len(x) + 1 for r, x in ctx) > budget:
                ctx.pop(0)
            if ctx:
                total = sum(len(self.pref[r]) + len(x) + 1 for r, x in ctx)
                if total > budget:
                    r, x = ctx[-1]
                    avail = budget - (len(self.pref[r]) + 1)
                    ctx = [(r, self._trim_ends(x, max(0, avail)))]

            seq = []
            for r, x in ctx:
                seq += self.pref[r] + x + [IM_END]
            ctx_len = len(seq)
            seq += rep
            if len(seq) > self.maxlen:  # 保险，正常不会发生
                seq = seq[-self.maxlen:]
                ctx_len = max(0, len(seq) - len(rep))
            labels = [IGN] * min(ctx_len, len(seq)) + rep_lab[-(len(seq) - min(ctx_len, len(seq))):]
            labels = (labels + [IGN] * len(seq))[:len(seq)]
            outs.append((np.asarray(seq, dtype=np.int32), np.asarray(labels, dtype=np.int32)))
        return outs


def build_examples(path, b, max_records=0):
    exs = []
    src_ct = {}
    with open(path, encoding="utf-8") as f:
        for j, ln in enumerate(f):
            if max_records and j >= max_records:
                break
            rec = json.loads(ln)
            got = b.make(rec)
            exs.extend(got)
            src_ct[rec["src"]] = src_ct.get(rec["src"], 0) + len(got)
    return exs, src_ct


def collate(exs, idxs):
    L = max(len(exs[i][0]) for i in idxs)
    B = len(idxs)
    ids = np.full((B, L), PAD, dtype=np.int64)
    lab = np.full((B, L), IGN, dtype=np.int64)
    for k, i in enumerate(idxs):
        a, y = exs[i]
        n = len(a)
        ids[k, :n] = a
        lab[k, :n] = y
    return torch.from_numpy(ids), torch.from_numpy(lab)


def masked_loss(m, ids, lab, cos, sin):
    x = m.tok(ids)
    for blk in m.blocks:
        if m.training:
            x = checkpoint(blk, x, cos, sin, use_reentrant=False)
        else:
            x = blk(x, cos, sin)
    x = m.nf(x)
    hid = x[:, :-1, :].reshape(-1, x.shape[-1])
    tgt = lab[:, 1:].reshape(-1)
    valid = tgt != IGN
    n = int(valid.sum().item())
    if n == 0:
        return hid.sum() * 0.0, 0
    hv = hid[valid]
    tv = tgt[valid]
    tot = 0.0
    CH = 2048
    for s in range(0, n, CH):
        logits = m.head(hv[s:s + CH]).float()
        tot = tot + F.cross_entropy(logits, tv[s:s + CH], reduction="sum")
    return tot / n, n


def group_by_token_budget(exs, order, max_batch, max_tokens):
    """order 已按长度升序；贪心分批，限制 padded tokens (B*max_len) <= max_tokens。"""
    if max_tokens <= 0:
        return [order[k:k + max_batch] for k in range(0, len(order), max_batch)]
    groups, cur, cur_max = [], [], 0
    for i in order:
        li = len(exs[i][0])
        nm = max(cur_max, li)
        if cur and ((len(cur) + 1) > max_batch or (len(cur) + 1) * nm > max_tokens):
            groups.append(cur)
            cur, cur_max = [], 0
            nm = li
        cur.append(i)
        cur_max = nm
    if cur:
        groups.append(cur)
    return groups


def evaluate(m, exs, cos, sin, dev, batch, ac, max_tokens=0):
    m.eval()
    tot, n = 0.0, 0
    order = sorted(range(len(exs)), key=lambda i: len(exs[i][0]))
    groups = group_by_token_budget(exs, order, batch, max_tokens)
    with torch.no_grad():
        for idx in groups:
            ids, lab = collate(exs, idx)
            ids, lab = ids.to(dev), lab.to(dev)
            with ac:
                loss, nn = masked_loss(m, ids, lab, cos, sin)
            tot += float(loss.item()) * nn
            n += nn
            del ids, lab
    m.train()
    return tot / max(1, n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/latest.pt")
    ap.add_argument("--train", default="branches/data/chat_train.jsonl")
    ap.add_argument("--val", default="branches/data/chat_val.jsonl")
    ap.add_argument("--out", default="branches/chat")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=0, help=">0: 按 padded tokens (B*maxlen) 上限分批，适配 maxlen=4096")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--maxlen", type=int, default=1024)
    ap.add_argument("--max-reply", type=int, default=640)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    os.chdir(WS)
    os.makedirs(args.out, exist_ok=True)
    dev = args.dev
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if dev == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", dtype=torch.bfloat16)

    sp = load_sp()
    b = Builder(sp, args.maxlen, args.max_reply)
    t0 = time.time()
    print("[DATA] building examples ...", flush=True)
    tr, tr_src = build_examples(args.train, b, args.max_train)
    va, va_src = build_examples(args.val, b, args.max_val)
    n_sup = sum(int((y >= 0).sum()) for _, y in tr)
    print("[DATA] train=%d val=%d src_train=%s src_val=%s sup_tokens=%d (%.1fM)  %.1fs" % (
        len(tr), len(va), tr_src, va_src, n_sup, n_sup / 1e6, time.time() - t0), flush=True)
    if not tr or not va:
        raise SystemExit("empty data")

    m, ck = load_base(args.ckpt, dev)
    theta = float(ck.get("rope_theta", C.ROPE_THETA))
    del ck
    cos, sin = rope_cache(args.maxlen, C.HEAD_DIM, dev, theta)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    _ord = sorted(range(len(tr)), key=lambda i: len(tr[i][0]))
    steps_per_epoch = len(group_by_token_budget(tr, _ord, args.batch, args.max_batch_tokens))
    total_steps = steps_per_epoch * args.epochs

    def batches_for(exs, seed):
        rng = random.Random(seed)
        order = list(range(len(exs)))
        order.sort(key=lambda i: len(exs[i][0]))
        bs = group_by_token_budget(exs, order, args.batch, args.max_batch_tokens)
        for bb in bs:
            rng.shuffle(bb)
        rng.shuffle(bs)
        return bs

    hist = []
    step = 0
    loss_acc, loss_n = 0.0, 0
    t_start = time.time()
    last_eval_step = 0

    def do_eval():
        nonlocal last_eval_step
        vl, vn = evaluate(m, va, cos, sin, dev, max(8, args.batch), ac, args.max_batch_tokens)
        last_eval_step = step
        rec = {"step": step, "val_loss": round(vl, 5), "val_ppl": round(math.exp(min(20, vl)), 3)}
        hist.append(rec)
        print("[EVAL step %d] val_loss=%.4f ppl=%.2f (%.1fs)" % (
            step, vl, math.exp(min(20, vl)), time.time() - t_start), flush=True)
        return rec

    for ep in range(args.epochs):
        m.train()
        for bi in batches_for(tr, 20261215 + ep * 97):
            ids, lab = collate(tr, bi)
            ids, lab = ids.to(dev), lab.to(dev)
            lr = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
            lr *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total_steps))))
            for g in opt.param_groups:
                g["lr"] = lr
            with ac:
                loss, nn = masked_loss(m, ids, lab, cos, sin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            step += 1
            loss_acc += float(loss.item())
            loss_n += 1
            if step % args.log_every == 0 or step == total_steps:
                print("[step %d/%d] loss=%.4f lr=%.2e elapsed=%.1fmin" % (
                    step, total_steps, loss_acc / max(1, loss_n), lr, (time.time() - t_start) / 60), flush=True)
                loss_acc, loss_n = 0.0, 0
            if step % args.eval_every == 0:
                do_eval()
            del ids, lab, loss

    if last_eval_step != step or not hist:
        do_eval()
    final = hist[-1]

    cfg = {"vocab": C.VOCAB, "d": C.D_MODEL, "L": C.N_LAYERS, "n_heads": C.N_HEADS,
           "n_kv": C.N_KV_HEADS, "head_dim": C.HEAD_DIM, "ffn": C.FFN}
    res = {"base_ckpt": args.ckpt, "n_train_examples": len(tr), "n_val_examples": len(va),
           "src_train": tr_src, "src_val": va_src, "supervised_tokens": n_sup,
           "steps": step, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
           "warmup": args.warmup, "maxlen": args.maxlen, "max_reply": args.max_reply,
           "max_batch_tokens": args.max_batch_tokens,
           "wd": args.wd, "seed": args.seed, "elapsed_s": round(time.time() - t_start, 1),
           "final": final, "history": hist,
           "template": "<|im_start|>{role}\\n{content}<|im_end|>"}
    if not args.no_save:
        torch.save({"model": m.state_dict(), "config": cfg, "args": vars(args), "step": step,
                    "rope_theta": theta}, os.path.join(args.out, "chat_model.pt"))
        json.dump(res, open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print("[DONE] steps=%d final_val_loss=%.4f ppl=%.2f" % (
        step, final["val_loss"], final["val_ppl"]), flush=True)


if __name__ == "__main__":
    main()
