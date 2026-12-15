# -*- coding: utf-8 -*-
r"""chat.py —— 对话 SFT 模型（branches/chat/chat_model.pt）的 ChatML 推理 CLI。

用法（cwd = 工作区根目录）：
  env\python\python.exe src\chat.py --ckpt branches\chat\chat_model.pt --prompt "你好，介绍下自己"
  env\python\python.exe src\chat.py --ckpt branches\chat\chat_model.pt --interactive
  env\python\python.exe src\chat.py --ckpt branches\chat\chat_model.pt --prompt "..." --device cpu

模板与 branches/train_chat.py 完全一致：
  <|im_start|>user\n{user}<|im_end|><|im_start|>assistant\n{reply}<|im_end|>
生成在 <|im_end|> (id=10) 处停止。
"""
import argparse
import os
import sys
import time

import torch

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if WS not in sys.path:
    sys.path.insert(0, WS)
import config as C  # noqa: E402
from src.infer import load_model, load_tokenizer, generate  # noqa: E402
from src.model import rope_cache  # noqa: E402

IM_START, IM_END = 9, 10


def build_prompt(sp, history):
    ids = []
    for m in history:
        ids += [IM_START] + sp.encode(m["role"] + "\n") + sp.encode(m["content"]) + [IM_END]
    ids += [IM_START] + sp.encode("assistant\n")
    return ids


def trim_history(sp, history, args):
    while len(history) > 1 and len(build_prompt(sp, history)) + args.max_new > args.max_context:
        history = history[1:]
    return history


def do_reply(m, sp, history, args, cos, sin, dev, seed):
    ids = build_prompt(sp, history)
    t0 = time.time()
    out = generate(m, ids, args.max_new, cos, sin, dev=dev, temperature=args.temperature,
                   top_p=args.top_p, top_k=args.top_k, rep_penalty=args.repetition_penalty,
                   eos_id=IM_END, seed=seed, max_context=args.max_context)
    txt = sp.decode(out)
    if txt.endswith("<|im_end|>"):
        txt = txt[:-len("<|im_end|>")]
    txt = txt.replace("<|im_end|>", "").strip()
    dt = time.time() - t0
    print(txt, flush=True)
    print("[len] prompt=%d new=%d  %.1fs  %.1f tok/s" % (
        len(ids), len(out), dt, len(out) / max(dt, 1e-6)), file=sys.stderr, flush=True)
    return txt


def main():
    ap = argparse.ArgumentParser(description="Nik-60M chat SFT inference (ChatML)")
    ap.add_argument("--ckpt", default="branches/chat/chat_model.pt")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--system", default="")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-context", type=int, default=1024)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    os.chdir(WS)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if args.device == "auto":
        dev = "cuda" if (torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1.5 * 1024 ** 3) else "cpu"
    else:
        dev = args.device
    sp = load_tokenizer()
    m, meta = load_model(args.ckpt, dev)
    theta = float(meta.get("rope_theta", C.ROPE_THETA))
    cos, sin = rope_cache(args.max_context, m.cfg["head_dim"], dev, theta)
    print("[load] %s step=%s params=%.2fM device=%s" % (
        args.ckpt, meta.get("step"), m.count_params() / 1e6, dev), file=sys.stderr, flush=True)

    if args.interactive:
        print("对话模式：输入消息回车发送；/reset 重开，/q 退出。", file=sys.stderr, flush=True)
        hist = []
        if args.system:
            hist.append({"role": "system", "content": args.system})
        i = 0
        while True:
            try:
                line = input("用户> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line in ("/q", "/quit", "/exit"):
                break
            if line == "/reset":
                hist = [{"role": "system", "content": args.system}] if args.system else []
                continue
            if not line:
                continue
            hist.append({"role": "user", "content": line})
            hist = trim_history(sp, hist, args)
            txt = do_reply(m, sp, hist, args, cos, sin, dev, args.seed + i)
            hist.append({"role": "assistant", "content": txt})
            i += 1
        return

    hist = []
    if args.system:
        hist.append({"role": "system", "content": args.system})
    hist.append({"role": "user", "content": args.prompt or "你好"})
    hist = trim_history(sp, hist, args)
    do_reply(m, sp, hist, args, cos, sin, dev, args.seed)


if __name__ == "__main__":
    main()
