# -*- coding: utf-8 -*-
"""extend_context.py —— 后训练前的长上下文扩展（1024 -> 4096）。

从 1.2B 主训练最终 ckpt 出发，把 RoPE theta 从 10,000 调到 100,000，
用 data/mix/longctx4096.bin（24,414 条 4096-token 长文档块，≈100M token）
继续预训练（cosine LR，6e-5 -> 6e-6，warmup 100 步）。
输出：ckpt_ctx/latest.pt（每 250 步）、ckpt_ctx/step_XXXXX.pt（25/50/75/100%）、
      logs/train_ctx.out / train_ctx.jsonl / eval_ctx.jsonl。

用法：
  python src/extend_context.py --ckpt ckpt/step_24415.pt --out ckpt_ctx --tag ctx
  python src/extend_context.py --ckpt ckpt/step_24415.pt --resume
  python src/extend_context.py --bench 5 --mb 2
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
import config as C  # noqa: E402
from src.model import build_model, rope_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/step_24415.pt")
    ap.add_argument("--data", default=C.LONGCTX_FILE)
    ap.add_argument("--val", default=C.LONGCTX_VAL_FILE)
    ap.add_argument("--out", default="ckpt_ctx")
    ap.add_argument("--tag", default="ctx")
    ap.add_argument("--seq", type=int, default=C.LONGCTX_SEQ)
    ap.add_argument("--mb", type=int, default=2)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--theta", type=float, default=C.LONGCTX_THETA)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-mb", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    os.chdir(WS)
    dev = "cuda"
    seq, mb, accum = args.seq, args.mb, args.accum
    bps = mb * accum
    tps = seq * bps
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(WS, "logs"), exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    mm = np.memmap(os.path.join(WS, args.data), dtype=np.uint16, mode="r")
    nblocks = len(mm) // seq
    if args.steps <= 0:
        args.steps = nblocks // bps
    total_steps = args.steps
    needed = total_steps * bps
    if needed > nblocks:
        raise SystemExit("longctx data insufficient: need %d blocks have %d (steps=%d)" % (needed, nblocks, total_steps))
    print("[CTX] data blocks=%d steps=%d tokens=%d (%.1fM) mb=%d accum=%d seq=%d" % (
        nblocks, total_steps, total_steps * tps, total_steps * tps / 1e6, mb, accum, seq), flush=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", dict(vocab=C.VOCAB, d=C.D_MODEL, L=C.N_LAYERS, n_heads=C.N_HEADS,
                                n_kv=C.N_KV_HEADS, head_dim=C.HEAD_DIM, ffn=C.FFN))
    m = build_model(cfg["vocab"], cfg["d"], cfg["L"], cfg["n_heads"], cfg["n_kv"],
                    cfg["head_dim"], cfg["ffn"]).to(dev)
    m.load_state_dict(ck["model"])
    del ck
    nparams = m.count_params()
    theta = float(args.theta)
    cos, sin = rope_cache(seq, m.cfg["head_dim"], dev, theta)

    decay, no_decay = [], []
    for n, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "n1" in n or "n2" in n or n.endswith(".nf.w"):
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": C.WEIGHT_DECAY},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=C.BETAS, eps=1e-8, foreach=True,
    )

    start_step = 0
    latest = os.path.join(args.out, "latest.pt")
    if args.resume and os.path.exists(latest):
        rk = torch.load(latest, map_location="cpu", weights_only=False)
        m.load_state_dict(rk["model"])
        opt.load_state_dict(rk["opt"])
        start_step = rk["step"] + 1
        theta = float(rk.get("rope_theta", theta))
        cos, sin = rope_cache(seq, m.cfg["head_dim"], dev, theta)
        print("[CTX RESUME] step=%d tokens=%s theta=%g" % (start_step, rk.get("tokens"), theta), flush=True)
        del rk

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    order = torch.randperm(nblocks, generator=gen).numpy()
    if needed > nblocks:
        raise SystemExit("need more blocks than available")

    # validation blocks (41 x 4096 from held-out long documents)
    vmm = None
    vblocks = 0
    if os.path.exists(os.path.join(WS, args.val)):
        vmm = np.memmap(os.path.join(WS, args.val), dtype=np.uint16, mode="r")
        vblocks = len(vmm) // seq
    print("[CTX] longval blocks=%d" % vblocks, flush=True)

    def evaluate():
        m.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in range(0, vblocks, args.eval_mb):
                nb = min(args.eval_mb, vblocks - b)
                blk = np.array(vmm[b * seq:(b + nb) * seq]).reshape(nb, seq)
                ids = torch.from_numpy(blk).long().to(dev, non_blocking=True)
                tg = torch.roll(ids, -1, dims=1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(ids, cos, sin, use_ckpt=False, targets=tg)
                tot += loss.item() * tg.numel()
                n += tg.numel()
        m.train()
        return tot / max(1, n), n

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))

    def train_step(step):
        opt.zero_grad(set_to_none=True)
        bl = step * bps
        loss_s = 0.0
        for micro in range(accum):
            ix = order[bl + micro * mb: bl + (micro + 1) * mb]
            blk = np.array(mm[(ix[:, None] * seq + np.arange(seq)[None, :]).ravel()]).reshape(mb, seq)
            ids = torch.from_numpy(blk).long().to(dev, non_blocking=True)
            tg = torch.roll(ids, -1, dims=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(ids, cos, sin, use_ckpt=True, targets=tg) / accum
            loss.backward()
            loss_s += float(loss.item()) * accum
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), C.GRAD_CLIP)
        opt.step()
        return loss_s / accum, float(gn)

    if args.bench:
        m.train()
        for i in range(3):  # warm-up (allocator)
            for g in opt.param_groups:
                g["lr"] = args.lr
            train_step(i)
        torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        for i in range(args.bench):
            for g in opt.param_groups:
                g["lr"] = args.lr
            train_step(100 + i)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print("[BENCH] mb=%d accum=%d seq=%d steps=%d %.2fs tok/s=%.0f peak_mem=%.2fGB" % (
            mb, accum, seq, args.bench, dt, args.bench * tps / max(dt, 1e-9),
            torch.cuda.max_memory_allocated() / 1024 ** 3), flush=True)
        return

    cfg_out = dict(vars(args), theta=theta, params=nparams, tokens_per_step=tps, total_steps=total_steps,
                   start_step=start_step, init_ckpt=args.ckpt, arch=m.cfg,
                   started=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(cfg_out, open(os.path.join(WS, "logs", "train_config_%s.json" % args.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    metrics_p = os.path.join(WS, "logs", "train_%s.jsonl" % args.tag)
    eval_p = os.path.join(WS, "logs", "eval_%s.jsonl" % args.tag)

    def save(step, tokens, path):
        if args.no_save:
            return
        tmp = path + ".tmp"
        torch.save({"step": step, "tokens": tokens, "model": m.state_dict(), "opt": opt.state_dict(),
                    "config": m.cfg, "args": vars(args), "rope_theta": theta,
                    "phase": "longctx", "init_ckpt": args.ckpt}, tmp)
        os.replace(tmp, path)

    milestones = sorted(set(max(1, int(round(f * total_steps))) for f in (0.25, 0.5, 0.75, 1.0)))
    if start_step == 0:
        t0 = time.time()
        vl, vn = evaluate()
        print("[CTX eval step 0] val_loss=%.4f ppl=%.2f (%.1fs)" % (vl, math.exp(min(20, vl)), time.time() - t0), flush=True)
        json.dump({"step": 0, "val_loss": round(vl, 5), "ppl": round(math.exp(min(20, vl)), 3), "tokens": vn},
                  open(eval_p, "a", encoding="utf-8"), encoding="utf-8")
        open(eval_p, "a", encoding="utf-8").write(chr(10))

    if start_step >= total_steps:
        print("[CTX INFO] already at step %d >= total %d" % (start_step, total_steps), flush=True)
        return

    m.train()
    t_begin = time.time()
    t_last = time.time()
    loss_acc, loss_n, tok_acc = 0.0, 0, 0
    try:
        for step in range(start_step, total_steps):
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr
            loss_v, gn = train_step(step)
            tok_acc += tps
            if (step + 1) % args.log_every == 0 or step == start_step:
                now = time.time()
                dt = now - t_last
                tps_now = tok_acc / max(1e-6, dt)
                mem = torch.cuda.max_memory_allocated() / 1024 ** 3
                eta_h = (total_steps - step - 1) * tps / max(1.0, tps_now) / 3600
                print("[ctx step %5d/%d] loss=%.4f lr=%.2e gn=%.2f tok/s=%.0f mem=%.2fGB elapsed=%.1fmin eta=%.1fh" % (
                    step + 1, total_steps, loss_v, lr, gn, tps_now, mem, (now - t_begin) / 60, eta_h), flush=True)
                rec = {"step": step + 1, "loss": round(loss_v, 5), "lr": lr, "gn": round(gn, 3),
                       "tok_s": round(tps_now, 1), "mem_gb": round(mem, 3),
                       "tokens_seen": (step + 1) * tps, "elapsed_s": round(now - t_begin, 1)}
                with open(metrics_p, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                loss_acc, loss_n, tok_acc, t_last = 0.0, 0, 0, now
            if (step + 1) % args.eval_every == 0:
                tt = time.time()
                vl, vn = evaluate()
                print("[CTX eval step %d] val_loss=%.4f ppl=%.2f (%.1fs)" % (
                    step + 1, vl, math.exp(min(20, vl)), time.time() - tt), flush=True)
                with open(eval_p, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step + 1, "val_loss": round(vl, 5),
                                        "ppl": round(math.exp(min(20, vl)), 3),
                                        "tokens": (step + 1) * tps}) + "\n")
            do_save = ((step + 1) % args.save_every == 0) or ((step + 1) in milestones) or (step + 1 == total_steps)
            if do_save:
                save(step, (step + 1) * tps, latest)
                if (step + 1) in milestones or (step + 1) == total_steps:
                    save(step, (step + 1) * tps, os.path.join(args.out, "step_%05d.pt" % (step + 1)))
    except KeyboardInterrupt:
        print("[CTX INT] saving latest ...", flush=True)
        save(step, (step + 1) * tps, latest)
        raise
    print("[CTX DONE] steps=%d tokens=%d elapsed=%.1fmin" % (total_steps, total_steps * tps, (time.time() - t_begin) / 60), flush=True)


if __name__ == "__main__":
    main()
