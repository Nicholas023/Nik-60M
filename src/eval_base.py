# -*- coding: utf-8 -*-
"""基座评测：val 总 loss/PPL + 分类别 PPL + 样例生成。
用法：python src/eval_base.py --ckpt ckpt/latest.pt --tag main
"""
import argparse
import contextlib
import json
import math
import os
import sys

import numpy as np
import torch

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
import config as C  # noqa
from src.model import build_model, rope_cache  # noqa


def load_model(ckpt_path, dev="cuda"):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", dict(vocab=C.VOCAB, d=C.D_MODEL, L=C.N_LAYERS, n_heads=C.N_HEADS,
                                n_kv=C.N_KV_HEADS, head_dim=C.HEAD_DIM, ffn=C.FFN))
    m = build_model(cfg["vocab"], cfg["d"], cfg["L"], cfg["n_heads"], cfg["n_kv"], cfg["head_dim"], cfg["ffn"]).to(dev)
    sd = ck["model"] if "model" in ck else ck
    m.load_state_dict(sd)
    m.eval()
    return m, ck


def eval_bin(m, cos, sin, path, max_blocks, mb=12, seq=C.SEQ, dev="cuda"):
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    nb = min(max_blocks, len(mm) // seq)
    tot, n = 0.0, 0
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    with torch.no_grad():
        for b in range(0, nb, mb):
            k = min(mb, nb - b)
            blk = np.array(mm[b * seq:(b + k) * seq]).reshape(k, seq)
            ids = torch.from_numpy(blk).long().to(dev)
            tg = torch.roll(ids, -1, dims=1)
            with ac:
                loss = m(ids, cos, sin, use_ckpt=False, targets=tg)
            tot += loss.item() * tg.numel()
            n += tg.numel()
    return tot / max(1, n), n


@torch.no_grad()
def generate(m, cos, sin, prompt, max_new=100, temperature=0.8, top_p=0.9, seed=0, dev="cuda"):
    torch.manual_seed(seed)
    ids = torch.tensor(prompt, dtype=torch.long, device=dev).unsqueeze(0)
    out = list(prompt)
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    for _ in range(max_new):
        T = ids.shape[1]
        c = cos[:T]
        s = sin[:T]
        with ac:
            h = m(ids, c, s, use_ckpt=False, targets=None)
            logits = m.head(h[:, -1, :]).float()[0]
        logits = logits / max(1e-5, temperature)
        probs = torch.softmax(logits, dim=-1)
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        keep = cum <= top_p
        keep[0] = True
        sp = sp[keep]
        si = si[keep]
        nxt = si[torch.multinomial(sp / sp.sum(), 1)].item()
        out.append(nxt)
        ids = torch.tensor(out, dtype=torch.long, device=dev).unsqueeze(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/latest.pt")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--val-blocks", type=int, default=512)
    ap.add_argument("--per-cat-blocks", type=int, default=48)
    ap.add_argument("--gen", type=int, default=5, help="生成的 prompt 数量（0=不生成）")
    ap.add_argument("--gen-new", type=int, default=80)
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--sp-dir", default="")
    args = ap.parse_args()
    os.chdir(WS)
    out_dir = os.path.join(WS, "eval")
    os.makedirs(out_dir, exist_ok=True)
    dev = args.dev
    m, ck = load_model(args.ckpt, dev)
    nparams = m.count_params()
    theta = float(ck.get("rope_theta", C.ROPE_THETA))
    cos, sin = rope_cache(C.SEQ, C.HEAD_DIM, dev, theta)
    res = {"ckpt": args.ckpt, "step": ck.get("step"), "tokens": ck.get("tokens"),
           "params": nparams, "arch": m.cfg}
    try:
        vl, vn = eval_bin(m, cos, sin, os.path.join(WS, C.VAL_FILE), args.val_blocks, dev=dev)
        res["val_loss"] = round(vl, 5)
        res["val_ppl"] = round(math.exp(min(20, vl)), 3)
        res["val_tokens"] = vn
        print("[VAL] loss=%.5f ppl=%.2f tokens=%d" % (vl, math.exp(min(20, vl)), vn), flush=True)
    except Exception as e:
        print("[VAL] failed:", e, flush=True)
    per = {}
    for cat in C.CATS:
        p = os.path.join(WS, "data", "tokens_val", cat + ".bin")
        if not os.path.exists(p):
            continue
        try:
            l, n = eval_bin(m, cos, sin, p, args.per_cat_blocks, dev=dev)
            per[cat] = {"loss": round(l, 4), "ppl": round(math.exp(min(20, l)), 2), "tokens": n}
            print("[CAT] %-13s loss=%.4f ppl=%.2f (%d tok)" % (cat, l, math.exp(min(20, l)), n), flush=True)
        except Exception as e:
            per[cat] = {"error": str(e)}
    res["per_cat"] = per
    json.dump(res, open(os.path.join(out_dir, "base_eval_%s.json" % args.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    if args.gen:
        sys.path.insert(0, os.path.join(WS, "_pylibs", "sp"))
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file="tokenizer/nik24k.model")
        prompts = [
            "用户：我今天心情很差，项目又被否了。\n助手：",
            "她端着茶杯走到窗边，雨还在下。",
            "【世界设定】\n· 急诊科的静音键：每晚三点自动启动。\n【场景】\n深夜的急诊室走廊。\n【正文】\n",
            "def quicksort(arr):\n",
            "The quick brown fox jumps over the lazy dog.",
        ]
        samples = []
        for i, pr in enumerate(prompts[:max(0, args.gen)]):
            ids = sp.encode(pr)
            ids = ids[-200:] if len(ids) > 200 else ids
            out = generate(m, cos, sin, ids, max_new=args.gen_new, seed=100 + i, dev=dev)
            txt = sp.decode(out)
            samples.append({"prompt": pr, "completion": txt})
            print("[GEN%d] %s" % (i, txt[:300].replace("\n", " / ")), flush=True)
        json.dump(samples, open(os.path.join(out_dir, "samples_%s.json" % args.tag), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
    print("[DONE] saved to eval/base_eval_%s.json" % args.tag, flush=True)


if __name__ == "__main__":
    main()
