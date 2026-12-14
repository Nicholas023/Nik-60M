# -*- coding: utf-8 -*-
"""Nik-60M 训练脚本：三阶段数据切换 + cosine LR + bf16 + 梯度检查点 + 断点续训。
用法：
  python src/train.py --resume                 # 从 ckpt/latest.pt 续训（默认全量 24,415 步）
  python src/train.py --total-steps 40 --out ckpt_smoke --tag smoke --eval-every 20 --save-every 20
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
import config as C  # noqa
from src.model import build_model, rope_cache  # noqa


def set_lr(opt, lr):
    for g in opt.param_groups:
        g["lr"] = lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--total-steps", type=int, default=C.TOTAL_STEPS)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--mb", type=int, default=C.MB)
    ap.add_argument("--accum", type=int, default=C.ACCUM)
    ap.add_argument("--seq", type=int, default=C.SEQ)
    ap.add_argument("--warmup", type=int, default=C.WARMUP_STEPS)
    ap.add_argument("--save-every", type=int, default=C.SAVE_EVERY)
    ap.add_argument("--eval-every", type=int, default=C.EVAL_EVERY)
    ap.add_argument("--log-every", type=int, default=C.LOG_EVERY)
    ap.add_argument("--out", default=os.path.join(WS, "ckpt"))
    ap.add_argument("--tag", default="main")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    os.chdir(WS)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(WS, "logs"), exist_ok=True)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    mb, accum, seq = args.mb, args.accum, args.seq
    blocks_per_step = mb * accum
    tokens_per_step = seq * blocks_per_step
    total_steps = args.total_steps
    if total_steps == C.TOTAL_STEPS and mb == C.MB and accum == C.ACCUM and seq == C.SEQ:
        stage_steps = list(C.STAGE_STEPS)
    else:
        c1 = round(total_steps * 0.75)
        c2 = round(total_steps * 0.90)
        stage_steps = [c1, c2 - c1, total_steps - c2]
    stage_starts = [0, stage_steps[0], stage_steps[0] + stage_steps[1]]
    cut1, cut2 = stage_starts[1], stage_starts[2]
    stage_ranges = [(0, cut1), (cut1, cut2), (cut2, total_steps)]

    files = [os.path.join(WS, f) for f in C.STAGE_FILES]
    val_path = os.path.join(WS, C.VAL_FILE)
    for f in files + [val_path]:
        if not os.path.exists(f):
            raise SystemExit("missing data file: " + f)
    stage_mm = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
    stage_blocks = [len(m) // seq for m in stage_mm]
    for si, (a, b) in enumerate(stage_ranges):
        need = (b - a) * blocks_per_step
        if need > stage_blocks[si]:
            raise SystemExit("stage%d needs %d blocks but file has %d" % (si + 1, need, stage_blocks[si]))
    val_mm = np.memmap(val_path, dtype=np.uint16, mode="r")
    val_avail = min(C.VAL_BLOCKS, len(val_mm) // seq)

    m = build_model(C.VOCAB, C.D_MODEL, C.N_LAYERS, C.N_HEADS, C.N_KV_HEADS, C.HEAD_DIM, C.FFN).to(dev)
    nparams = m.count_params()
    cos, sin = rope_cache(seq, C.HEAD_DIM, dev, C.ROPE_THETA)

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
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = ck["step"] + 1
        print("[RESUME] step=%d tokens_seen=%d from %s" % (start_step, ck.get("tokens", 0), latest), flush=True)
    print("[INIT] params=%.2fM steps=%d start=%d tokens/step=%d mb=%d accum=%d seq=%d lr=%g"
          % (nparams / 1e6, total_steps, start_step, tokens_per_step, mb, accum, seq, args.lr), flush=True)

    cfg_out = dict(vars(args), params=nparams, tokens_per_step=tokens_per_step,
                   stage_steps=[cut1, cut2 - cut1, total_steps - cut2], arch=m.cfg,
                   tokens_target=total_steps * tokens_per_step, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(cfg_out, open(os.path.join(WS, "logs", "train_config_%s.json" % args.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    metrics_p = os.path.join(WS, "logs", "train_%s.jsonl" % args.tag)
    eval_p = os.path.join(WS, "logs", "eval_%s.jsonl" % args.tag)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, total_steps - args.warmup)
        return args.lr * (C.MIN_LR_RATIO + (1 - C.MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * prog)))

    def evaluate():
        m.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in range(0, val_avail, mb):
                nb = min(mb, val_avail - b)
                blk = np.array(val_mm[b * seq:(b + nb) * seq]).reshape(nb, seq)
                ids = torch.from_numpy(blk).long().to(dev, non_blocking=True)
                tg = torch.roll(ids, -1, dims=1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(ids, cos, sin, use_ckpt=False, targets=tg)
                tot += loss.item() * tg.numel()
                n += tg.numel()
        m.train()
        return tot / max(1, n)

    def save(step, tokens, path):
        if args.no_save:
            return
        tmp = path + ".tmp"
        torch.save({"step": step, "tokens": tokens, "model": m.state_dict(), "opt": opt.state_dict(),
                    "config": m.cfg, "args": vars(args)}, tmp)
        os.replace(tmp, path)

    milestones = sorted(set(int(round(f * total_steps)) - 1 for f in C.MILESTONE_FRACS))
    if start_step >= total_steps:
        print("[INFO] already at step %d >= total %d" % (start_step, total_steps), flush=True)
        return

    m.train()
    t_begin = time.time()
    t_last = time.time()
    loss_acc, loss_n = 0.0, 0
    tok_acc = 0
    try:
        for step in range(start_step, total_steps):
            stage = 0 if step < cut1 else (1 if step < cut2 else 2)
            within = step - stage_starts[stage]
            base = within * blocks_per_step
            mm = stage_mm[stage]
            set_lr(opt, lr_at(step))
            opt.zero_grad(set_to_none=True)
            for micro in range(accum):
                b0 = base + micro * mb
                blk = np.array(mm[b0 * seq:(b0 + mb) * seq]).reshape(mb, seq)
                ids = torch.from_numpy(blk).long().to(dev, non_blocking=True)
                tg = torch.roll(ids, -1, dims=1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(ids, cos, sin, use_ckpt=True, targets=tg) / accum
                loss.backward()
                loss_acc += loss.item() * accum
                loss_n += 1
            gn = torch.nn.utils.clip_grad_norm_(m.parameters(), C.GRAD_CLIP)
            opt.step()
            tok_acc += tokens_per_step
            tokens_seen = (step + 1) * tokens_per_step
            if (step + 1) % args.log_every == 0 or step == start_step:
                now = time.time()
                dt = now - t_last
                tps = tok_acc / max(1e-6, dt)
                avg_loss = loss_acc / max(1, loss_n)
                mem = torch.cuda.max_memory_allocated() / 1024 ** 3
                eta_h = (total_steps - step - 1) * tokens_per_step / max(1.0, tps) / 3600
                print("[step %5d/%d] stg=%d loss=%.4f lr=%.2e gn=%.2f tok/s=%.0f mem=%.2fGB elapsed=%.1fmin eta=%.1fh"
                      % (step + 1, total_steps, stage + 1, avg_loss, lr_at(step), float(gn), tps, mem,
                         (now - t_begin) / 60, eta_h), flush=True)
                rec = {"step": step + 1, "stage": stage + 1, "loss": round(avg_loss, 5),
                       "lr": lr_at(step), "gn": round(float(gn), 3), "tok_s": round(tps, 1),
                       "mem_gb": round(mem, 3), "tokens_seen": tokens_seen,
                       "elapsed_s": round(now - t_begin, 1)}
                with open(metrics_p, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                loss_acc, loss_n, tok_acc, t_last = 0.0, 0, 0, now
            if (not args.no_eval) and (step + 1) % args.eval_every == 0:
                t0 = time.time()
                vl = evaluate()
                print("[eval step %d] val_loss=%.4f ppl=%.2f (%.1fs)" % (step + 1, vl, math.exp(min(20, vl)), time.time() - t0), flush=True)
                with open(eval_p, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step + 1, "val_loss": round(vl, 5),
                                        "ppl": round(math.exp(min(20, vl)), 3),
                                        "tokens_seen": tokens_seen}) + "\n")
            do_save = ((step + 1) % args.save_every == 0) or (step in milestones) or (step + 1 == total_steps)
            if do_save:
                save(step, tokens_seen, latest)
                if (step in milestones) or (step + 1 == total_steps) or ((step + 1) % 2000 == 0):
                    save(step, tokens_seen, os.path.join(args.out, "step_%05d.pt" % (step + 1)))
    except KeyboardInterrupt:
        print("[INT] saving latest...", flush=True)
        save(step, (step + 1) * tokens_per_step, latest)
        raise
    print("[DONE] train finished at step %d tokens=%d elapsed=%.1fmin" % (total_steps, total_steps * tokens_per_step, (time.time() - t_begin) / 60), flush=True)


if __name__ == "__main__":
    main()
