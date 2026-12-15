# -*- coding: utf-8 -*-
"""eval_longctx.py —— 4096 长上下文评测（长文档 held-out val）。

指标：
  val_loss_4096 / ppl         —— 4096 全上下文下的 teacher-forced loss（含 roll 最后一位，和训练 eval 同口径）
  by_pos                       —— 按位置 0..1023 / 1024..2047 / 2048..3071 / 3072..4095 分桶
  ctx_benefit                  —— 对最后 1024 个位置：给满 4096 上下文 vs 只给最后 1024 tok 的 loss 对比
                                  (full < only 才说明长上下文真的被用上)

用法：
  python src/eval_longctx.py --ckpt ckpt_ctx/latest.pt --tag ctx
  python src/eval_longctx.py --ckpt ckpt/latest.pt --tag main4096    # 扩展前，自动用 ckpt 里的 theta(缺省 10000)
"""
import argparse
import contextlib
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
import config as C  # noqa: E402
from src.model import build_model, rope_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_ctx/latest.pt")
    ap.add_argument("--tag", default="ctx")
    ap.add_argument("--val", default=C.LONGCTX_VAL_FILE)
    ap.add_argument("--theta", type=float, default=-1.0)
    ap.add_argument("--seq", type=int, default=C.LONGCTX_SEQ)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--out", default="eval")
    args = ap.parse_args()
    os.chdir(WS)
    dev = args.dev
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck.get("config", dict(vocab=C.VOCAB, d=C.D_MODEL, L=C.N_LAYERS, n_heads=C.N_HEADS,
                                n_kv=C.N_KV_HEADS, head_dim=C.HEAD_DIM, ffn=C.FFN))
    m = build_model(cfg["vocab"], cfg["d"], cfg["L"], cfg["n_heads"], cfg["n_kv"],
                    cfg["head_dim"], cfg["ffn"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    theta = float(args.theta) if args.theta > 0 else float(ck.get("rope_theta", C.ROPE_THETA))
    print("[EVAL] ckpt=%s step=%s tokens=%s theta=%g seq=%d" % (args.ckpt, ck.get("step"), ck.get("tokens"), theta, args.seq), flush=True)
    cos, sin = rope_cache(args.seq, m.cfg["head_dim"], dev, theta)
    mm = np.memmap(os.path.join(WS, args.val), dtype=np.uint16, mode="r")
    nb = len(mm) // args.seq
    if args.blocks > 0:
        nb = min(nb, args.blocks)
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    win = 1024
    bucket_sum = np.zeros(4, dtype=np.float64)
    bucket_n = np.zeros(4, dtype=np.int64)
    tail_full_sum = 0.0
    tail_win_sum = 0.0
    tail_n = 0
    all_sum = 0.0
    all_n = 0

    with torch.no_grad():
        for bi in range(nb):
            ids = torch.from_numpy(np.array(mm[bi * args.seq:(bi + 1) * args.seq])).long().to(dev).unsqueeze(0)
            tgt = torch.roll(ids, -1, dims=1)
            with ac:
                h = m(ids, cos, sin, use_ckpt=False, targets=None)
            for s in range(0, args.seq, 1024):
                e = min(args.seq, s + 1024)
                logits = m.head(h[0, s:e]).float()
                ce = F.cross_entropy(logits, tgt[0, s:e], reduction="none")
                cs = float(ce.sum().item())
                all_sum += cs
                all_n += (e - s)
                b = s // win
                bucket_sum[b] += cs
                bucket_n[b] += (e - s)
                if s == args.seq - win:  # this bucket is positions 3072..4095
                    # exclude the last (wrapped) position for the tail comparison
                    tail_full_sum += float(ce[:-1].sum().item())
                    tail_n += (e - s - 1)
            # last-1024-only context
            win_ids = ids[:, -win:]
            with ac:
                hw = m(win_ids, cos[:win], sin[:win], use_ckpt=False, targets=None)
            logits = m.head(hw[0, :win - 1]).float()
            ce = F.cross_entropy(logits, win_ids[0, 1:win], reduction="none")
            tail_win_sum += float(ce.sum().item())
            if (bi + 1) % 10 == 0:
                print("   block %d/%d" % (bi + 1, nb), flush=True)

    val_loss = all_sum / max(1, all_n)
    res = {
        "ckpt": args.ckpt, "step": ck.get("step"), "tokens": ck.get("tokens"), "theta": theta,
        "seq": args.seq, "blocks": int(nb), "tokens_eval": int(all_n),
        "val_loss_4096": round(val_loss, 5), "val_ppl_4096": round(math.exp(min(20, val_loss)), 3),
        "by_pos": [{"range": [i * win, (i + 1) * win - 1],
                    "loss": round(float(bucket_sum[i] / max(1, bucket_n[i])), 4),
                    "ppl": round(math.exp(min(20, float(bucket_sum[i] / max(1, bucket_n[i])))), 2),
                    "n": int(bucket_n[i])} for i in range(4)],
        "tail_last1024": {"full_context_loss": round(tail_full_sum / max(1, tail_n), 4),
                          "window_1024_only_loss": round(tail_win_sum / max(1, tail_n), 4),
                          "context_benefit": round((tail_win_sum - tail_full_sum) / max(1, tail_n), 4),
                          "n": int(tail_n)},
    }
    os.makedirs(os.path.join(WS, args.out), exist_ok=True)
    json.dump(res, open(os.path.join(WS, args.out, "longctx_%s.json" % args.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[EVAL] 4096 loss=%.5f ppl=%.2f" % (val_loss, math.exp(min(20, val_loss))), flush=True)
    print("[EVAL] by_pos:", [(b["range"], b["loss"]) for b in res["by_pos"]], flush=True)
    print("[EVAL] tail last1024: full=%.4f only=%.4f benefit=%.4f" % (
        res["tail_last1024"]["full_context_loss"], res["tail_last1024"]["window_1024_only_loss"],
        res["tail_last1024"]["context_benefit"]), flush=True)
    print("[DONE] saved eval/longctx_%s.json" % args.tag, flush=True)


if __name__ == "__main__":
    main()
