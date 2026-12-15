# -*- coding: utf-8 -*-
"""eval_chat.py —— 对话 SFT 模型评测：held-out assistant-token loss/PPL + 生成样例。

用法：python branches/eval_chat.py --ckpt branches/chat/chat_model.pt --tag chat
输出：branches/chat/eval.json（指标 + 样例）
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

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
sys.path.insert(0, os.path.join(WS, "branches"))
import config as C  # noqa: E402
from src.model import build_model, rope_cache  # noqa: E402
from src.infer import generate  # noqa: E402
from common_branch import load_sp  # noqa: E402
from train_chat import Builder, build_examples, collate, masked_loss, IM_START, IM_END  # noqa: E402


def load_chat(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = build_model(cfg["vocab"], cfg["d"], cfg["L"], cfg["n_heads"], cfg["n_kv"],
                    cfg["head_dim"], cfg["ffn"]).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


def build_prompt(sp, msgs):
    """和 train_chat.Builder 完全一致的切分（直接拼 sp.encode(各段)）。"""
    ids = []
    for x in msgs:
        ids += [IM_START] + sp.encode(x["role"] + "\n") + sp.encode(x["content"]) + [IM_END]
    ids += [IM_START] + sp.encode("assistant\n")
    return ids


def val_eval(m, sp, path, dev, cos, sin, maxlen=1024, max_reply=640, batch=16, max_records=0):
    b = Builder(sp, maxlen, max_reply)
    exs, srcs = build_examples(path, b, max_records)
    order = sorted(range(len(exs)), key=lambda i: len(exs[i][0]))
    ac = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    tot, n = 0.0, 0
    with torch.no_grad():
        for k in range(0, len(order), batch):
            ids, lab = collate(exs, order[k:k + batch])
            ids, lab = ids.to(dev), lab.to(dev)
            with ac:
                loss, nn = masked_loss(m, ids, lab, cos, sin)
            tot += float(loss.item()) * nn
            n += nn
            del ids, lab
    return tot / max(1, n), n, len(exs), srcs


def pick_prompts(recs, sp, maxlen, max_new, per_src):
    out = []
    for src in ("tavern", "sft_pilot", "sft5k"):
        k = 0
        for r in recs:
            if r["src"] != src:
                continue
            msgs = [dict(x) for x in r["messages"]]
            if msgs and msgs[-1]["role"] == "assistant":
                msgs = msgs[:-1]
            while msgs and msgs[-1]["role"] != "user":
                msgs = msgs[:-1]
            if not msgs:
                continue
            ids = build_prompt(sp, msgs)
            if len(ids) > maxlen - max_new:
                continue
            txt = " / ".join("%s: %s" % (x["role"], x["content"][:120]) for x in msgs)
            out.append({"src": src, "prompt_ids": ids, "prompt_text": txt[:600], "n_turns": len(msgs)})
            k += 1
            if k >= per_src:
                break
    return out


def rep4(out):
    if len(out) < 5:
        return 0.0
    g = [tuple(out[i:i + 4]) for i in range(len(out) - 3)]
    return round(1.0 - len(set(g)) / max(1, len(g)), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="branches/chat/chat_model.pt")
    ap.add_argument("--val", default="branches/data/chat_val.jsonl")
    ap.add_argument("--out", default="branches/chat")
    ap.add_argument("--tag", default="chat")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--maxlen", type=int, default=1024)
    ap.add_argument("--max-reply", type=int, default=640)
    ap.add_argument("--gen", type=int, default=8, help="每个来源生成几条")
    ap.add_argument("--gen-new", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()
    os.chdir(WS)
    dev = args.dev
    sp = load_sp()
    m, ck = load_chat(args.ckpt, dev)
    theta = float(ck.get("rope_theta", C.ROPE_THETA))
    cos, sin = rope_cache(args.maxlen, C.HEAD_DIM, dev, theta)
    t0 = time.time()
    vl, vn, ne, srcs = val_eval(m, sp, args.val, dev, cos, sin, args.maxlen, args.max_reply)
    res = {"ckpt": args.ckpt, "step": ck.get("step"), "val_loss": round(vl, 5),
           "val_ppl": round(math.exp(min(20, vl)), 3), "val_supervised_tokens": vn,
           "val_examples": ne, "val_src": srcs,
           "gen_cfg": {"max_new": args.gen_new, "temperature": args.temperature,
                       "top_p": args.top_p, "rep_penalty": args.rep_penalty, "seed": args.seed}}
    print("[VAL] loss=%.5f ppl=%.2f tokens=%d examples=%d" % (vl, math.exp(min(20, vl)), vn, ne), flush=True)

    recs = [json.loads(x) for x in open(args.val, encoding="utf-8")]
    prompts = pick_prompts(recs, sp, args.maxlen, args.gen_new, args.gen) if args.gen > 0 else []
    samples = []
    for i, p in enumerate(prompts):
        out = generate(m, p["prompt_ids"], args.gen_new, cos, sin, dev=dev,
                       temperature=args.temperature, top_p=args.top_p, top_k=0,
                       rep_penalty=args.rep_penalty, eos_id=IM_END,
                       seed=args.seed + i, max_context=args.maxlen)
        txt = sp.decode(out)
        stopped = bool(out and out[-1] == IM_END)
        if stopped and txt.endswith("<|im_end|>"):
            txt = txt[:-len("<|im_end|>")]
        txt = txt.replace("<|im_end|>", "").strip()
        rec = {"src": p["src"], "prompt": p["prompt_text"], "n_prompt_tokens": len(p["prompt_ids"]),
               "completion": txt, "n_tokens": len(out), "stopped": stopped, "rep4": rep4(out)}
        samples.append(rec)
        print("[GEN %d %s] %s" % (i, p["src"], txt[:200].replace("\n", " / ")), flush=True)
    lengths = [s["n_tokens"] for s in samples]
    res["samples"] = samples
    res["gen_summary"] = {"n": len(samples),
                          "avg_tokens": round(float(np.mean(lengths)), 1) if lengths else 0,
                          "stop_rate": round(float(np.mean([s["stopped"] for s in samples])), 3) if samples else 0,
                          "avg_rep4": round(float(np.mean([s["rep4"] for s in samples])), 3) if samples else 0}
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, "eval_%s.json" % args.tag), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[DONE] gen_summary=%s elapsed=%.1fs" % (res["gen_summary"], time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
