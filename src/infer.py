# -*- coding: utf-8 -*-
r"""Nik-60M 基座推理（续写）：KV cache + 温度 / top-k / top-p / 重复惩罚。

基座只做续写：没有经过指令微调，也没有聊天模板；prompt 尽量贴近预训练文本
（例如「用户：……\n助手：」）。语料只在文档之间插 <|endoftext|>（id=1）。

用法（cwd = 工作区根目录，分词器模型用相对路径以规避 C++ 非 ASCII 路径问题）：
  env\python\python.exe src\infer.py --ckpt ckpt\latest.pt --prompt "用户：今天好累。\n助手：" --max-new 100
  env\python\python.exe src\infer.py --ckpt ckpt\latest.pt --interactive
  env\python\python.exe src\infer.py --ckpt ckpt\latest.pt --prompt "..." --device cpu   # 训练占用 GPU 时
"""
import argparse
import os
import sys
import time
from contextlib import nullcontext

import torch
import torch.nn.functional as F

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
import config as C  # noqa: E402
from src.model import apply_rope, build_model, rope_cache  # noqa: E402


def load_tokenizer():
    sys.path.insert(0, os.path.join(WS, '_pylibs', 'sp'))
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_file='tokenizer/nik24k.model')


def load_model(ckpt_path, dev='cpu'):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = ck['config']
    m = build_model(cfg['vocab'], cfg['d'], cfg['L'], cfg['n_heads'], cfg['n_kv'],
                    cfg['head_dim'], cfg['ffn'])
    m.load_state_dict(ck['model'])
    m.to(dev).eval()
    meta = {'step': ck.get('step'), 'tokens': ck.get('tokens'), 'config': cfg,
            'rope_theta': float(ck.get('rope_theta', C.ROPE_THETA))}
    return m, meta


def forward_cache(m, ids, cos_full, sin_full, pos0, past):
    """带 KV cache 的前向。T>1 只用于 prefill（past=None），之后每次喂 1 个 token。"""
    T = ids.shape[1]
    if past is not None and T > 1:
        raise ValueError('cache path only supports single-token steps after prefill')
    cos = cos_full[pos0:pos0 + T]
    sin = sin_full[pos0:pos0 + T]
    x = m.tok(ids)
    B = ids.shape[0]
    new_past = []
    for i, blk in enumerate(m.blocks):
        att = blk.attn
        h = blk.n1(x)
        q = att.q(h).view(B, T, att.h, att.hd).transpose(1, 2)
        k = att.k(h).view(B, T, att.kvh, att.hd).transpose(1, 2)
        v = att.v(h).view(B, T, att.kvh, att.hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if past is not None:
            k = torch.cat((past[i][0], k), dim=2)
            v = torch.cat((past[i][1], v), dim=2)
        new_past.append((k, v))
        if att.kvh != att.h:
            rep = att.h // att.kvh
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
        out = out.transpose(1, 2).contiguous().view(B, T, att.h * att.hd)
        x = x + att.o(out)
        x = x + blk.mlp(blk.n2(x))
    return m.nf(x), new_past


def sample_next(logits, history, temperature, top_p, top_k, rep_penalty, gen):
    logits = logits.detach().float().cpu()
    if rep_penalty != 1.0 and history:
        seen = torch.tensor(sorted(set(history)), dtype=torch.long)
        vals = logits[seen]
        logits[seen] = torch.where(vals < 0, vals * rep_penalty, vals / rep_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k and top_k > 0:
        k = min(top_k, logits.numel())
        cut = torch.topk(logits, k).values[-1]
        logits = torch.where(logits < cut, torch.full_like(logits, float('-inf')), logits)
    probs = torch.softmax(logits, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        keep = cum <= top_p
        keep[0] = True
        probs = torch.zeros_like(probs).scatter_(0, si[keep], sp[keep])
    probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen).item())


@torch.no_grad()
def generate(m, prompt_ids, max_new, cos_full, sin_full, dev='cpu', temperature=0.8,
             top_p=0.9, top_k=0, rep_penalty=1.0, eos_id=1, seed=42, max_context=1024):
    """返回新生成的 token id 列表（不包含 prompt）。"""
    ids = list(prompt_ids)
    if not ids:
        ids = [eos_id]
    if len(ids) > max_context:
        print('[warn] prompt 超长，仅保留最后 %d 个 token' % max_context, file=sys.stderr)
        ids = ids[-max_context:]
    max_new = min(max_new, max_context - len(ids))
    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)
    ac = torch.autocast('cuda', dtype=torch.bfloat16) if dev == 'cuda' else nullcontext()
    cur = torch.tensor([ids], dtype=torch.long, device=dev)
    with ac:
        h, past = forward_cache(m, cur, cos_full, sin_full, 0, None)
        logits = m.head(h[:, -1, :]).float()[0]
    pos = len(ids)
    out = []
    for step in range(max_new):
        nxt = sample_next(logits, ids + out, temperature, top_p, top_k, rep_penalty, gen)
        out.append(nxt)
        if nxt == eos_id or step == max_new - 1:
            break
        cur = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        with ac:
            h, past = forward_cache(m, cur, cos_full, sin_full, pos, past)
            logits = m.head(h[:, -1, :]).float()[0]
        pos += 1
    return out


def pick_device(arg):
    if arg != 'auto':
        return arg
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 1.5 * 1024 ** 3:
            return 'cuda'
    return 'cpu'


def run_once(m, sp, prompt, args, cos_full, sin_full, eos_id, dev):
    prompt_ids = sp.encode(prompt)
    t0 = time.time()
    out = generate(m, prompt_ids, args.max_new, cos_full, sin_full, dev=dev,
                   temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                   rep_penalty=args.repetition_penalty, eos_id=eos_id, seed=args.seed,
                   max_context=args.max_context)
    dt = time.time() - t0
    text = sp.decode(prompt_ids + out) if not prompt else prompt + sp.decode(out)
    print(text, flush=True)
    print('[len] prompt=%d new=%d  %.1fs  %.1f tok/s' % (len(prompt_ids), len(out), dt,
                                                         len(out) / max(dt, 1e-6)), file=sys.stderr, flush=True)


def main():
    ap = argparse.ArgumentParser(description='Nik-60M base-model inference (KV cache)')
    ap.add_argument('--ckpt', default='ckpt/latest.pt')
    ap.add_argument('--prompt', default=None, help='提示文本；省略则从 <|endoftext|> 开始随机续写')
    ap.add_argument('--prompt-file', default=None)
    ap.add_argument('--max-new', type=int, default=120)
    ap.add_argument('--temperature', type=float, default=0.8, help='0 = greedy')
    ap.add_argument('--top-p', type=float, default=0.9)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--repetition-penalty', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    ap.add_argument('--max-context', type=int, default=1024)
    ap.add_argument('--interactive', action='store_true')
    args = ap.parse_args()

    os.chdir(WS)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    if args.prompt_file:
        with open(args.prompt_file, encoding='utf-8') as f:
            args.prompt = f.read()
    dev = pick_device(args.device)
    sp = load_tokenizer()
    eos_id = sp.piece_to_id(C.EOS_PIECE)
    m, meta = load_model(args.ckpt, dev)
    cos_full, sin_full = rope_cache(args.max_context, m.cfg['head_dim'], dev, meta['rope_theta'])
    print('[load] %s  step=%s  tokens=%s  params=%.2fM  device=%s' % (
        args.ckpt, meta['step'], meta['tokens'], m.count_params() / 1e6, dev), file=sys.stderr, flush=True)
    print('[note] 这是预训练基座，只做续写；没有聊天模板、没有指令微调。', file=sys.stderr, flush=True)

    if args.interactive:
        print('交互续写（每行一次新对话；/q 退出）。输入提示文本：', file=sys.stderr, flush=True)
        while True:
            try:
                line = input('>>> ').strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line in ('/q', '/quit', '/exit'):
                break
            if not line:
                continue
            run_once(m, sp, line, args, cos_full, sin_full, eos_id, dev)
        return

    prompt = args.prompt if args.prompt is not None else ''
    run_once(m, sp, prompt, args, cos_full, sin_full, eos_id, dev)


if __name__ == '__main__':
    main()
