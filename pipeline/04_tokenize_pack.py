# -*- coding: utf-8 -*-
"""04_tokenize_pack.py —— 用 24K 分词器把 data/clean + data/val 编码成 uint16 bin，并构建三阶段混合数据。
输出：
  data/tokens/<cat>.bin        每类训练 token 流（文档间插 EOS）
  data/tokens_val/<cat>.bin    验证 token 流
  data/mix/stage{1,2,3}.bin    三阶段混合（每块 1024 token）
  data/mix/val.bin             验证混合
  data/mix/manifest.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
sys.path.insert(0, WS)
import config as C  # noqa

TOK_DIR = os.path.join(WS, "data", "tokens")
VAL_TOK_DIR = os.path.join(WS, "data", "tokens_val")
MIX_DIR = os.path.join(WS, "data", "mix")
CLEAN_DIR = os.path.join(WS, "data", "clean")
CLEAN_VAL = os.path.join(WS, "data", "val")
META_P = os.path.join(WS, "tokenizer", "nik24k_meta.json")
STATS_P = os.path.join(WS, "pipeline", "token_stats.json")

_SP = None
_EOS = 0


def _init_worker(ws, model_rel, eos):
    global _SP, _EOS
    os.chdir(ws)
    sys.path.insert(0, os.path.join(ws, "_pylibs", "sp"))
    import sentencepiece as spm
    _SP = spm.SentencePieceProcessor(model_file=model_rel)
    _EOS = eos


def _encode(batch):
    out = []
    for t in batch:
        out.extend(_SP.encode(t))
        out.append(_EOS)
    return np.asarray(out, dtype=np.uint16).tobytes()


def tokenize_file(pool, src, dst, batch_chars=1_000_000, batch_docs=1500, label=""):
    total_tok = 0
    total_chars = 0
    total_docs = 0
    pending = []
    out_f = open(dst, "wb")
    t0 = time.time()

    def drain(n):
        nonlocal total_tok
        while len(pending) > n:
            res = pending.pop(0).get()
            out_f.write(res)
            total_tok += len(res) // 2

    batch = []
    bchars = 0
    nb = 0
    with open(src, encoding="utf-8") as f:
        for ln in f:
            try:
                t = json.loads(ln).get("text", "")
            except Exception:
                continue
            if not t:
                continue
            batch.append(t)
            bchars += len(t)
            total_chars += len(t)
            total_docs += 1
            if bchars >= batch_chars or len(batch) >= batch_docs:
                nb += 1
                if pool is None:
                    res = _encode(batch)
                    out_f.write(res)
                    total_tok += len(res) // 2
                else:
                    pending.append(pool.apply_async(_encode, (batch,)))
                    drain(6)
                batch, bchars = [], 0
                if nb % 20 == 0:
                    print("   [%s] %.1fM chars %.1fM tok %.0fs" % (label, total_chars / 1e6, total_tok / 1e6, time.time() - t0), flush=True)
    if batch:
        if pool is None:
            res = _encode(batch)
            out_f.write(res)
            total_tok += len(res) // 2
        else:
            pending.append(pool.apply_async(_encode, (batch,)))
    drain(0)
    out_f.close()
    return total_tok, total_chars, total_docs


def pad_to_block(path, seq):
    n = os.path.getsize(path) // 2
    rem = n % seq
    if rem:
        with open(path, "ab") as f:
            f.write(np.full(seq - rem, _get_eos(), dtype=np.uint16).tobytes())
    return (n + (seq - rem if rem else 0)) // seq


_EOS_CONST = 0


def _get_eos():
    return _EOS_CONST


def alloc_blocks(avail, stage_blocks, shares_list):
    """按各阶段 share 分配块数，并在类别供给不足时按比例缩放+再分配。返回 need[stage][cat]。"""
    cats = C.CATS
    need = []
    for s, tot in enumerate(stage_blocks):
        raw = {c: tot * shares_list[s].get(c, 0.0) / 100.0 for c in cats}
        base = {c: int(math.floor(v)) for c, v in raw.items()}
        rem = tot - sum(base.values())
        for c in sorted(cats, key=lambda c: raw[c] - base[c], reverse=True)[:rem]:
            base[c] += 1
        need.append(base)
    total_need = {c: sum(need[s][c] for s in range(len(stage_blocks))) for c in cats}
    avail = {c: int(avail.get(c, 0)) for c in cats}
    spare = {c: avail[c] - total_need[c] for c in cats}
    deficit = sum(-v for v in spare.values() if v < 0)
    # 1) 供给不足的类别按比例缩减
    for c in cats:
        if spare[c] < 0 and total_need[c] > 0:
            f = avail[c] / total_need[c]
            for s in range(len(stage_blocks)):
                need[s][c] = int(need[s][c] * f)
            spare[c] = 0
    # 2) 缺口分配给有富余的类别（按富余量加权）
    for s, tot in enumerate(stage_blocks):
        diff = tot - sum(need[s].values())
        if diff <= 0:
            continue
        weights = {c: max(0, spare[c]) for c in cats if c in need[s]}
        tw = sum(weights.values())
        if tw <= 0:
            continue
        added = 0
        for c, w in weights.items():
            add = int(diff * w / tw)
            add = min(add, max(0, spare[c]))
            need[s][c] += add
            added += add
        rem = tot - sum(need[s].values())
        for c in sorted(weights, key=lambda c: -weights[c]):
            if rem <= 0:
                break
            if spare[c] > 0:
                need[s][c] += 1
                spare[c] -= 1
                rem -= 1
    for s, tot in enumerate(stage_blocks):
        assert sum(need[s].values()) == tot, (s, sum(need[s].values()), tot)
    return need


def write_mix(cat_mms, cat_blocks, need, stage_blocks, out_paths, shares, seed=7):
    rng = np.random.default_rng(seed)
    seq = C.SEQ
    cats = C.CATS
    # 每类打乱块索引，按阶段顺序切分
    perms = {c: rng.permutation(cat_blocks.get(c, 0)) for c in cats}
    cursors = {c: 0 for c in cats}
    manifest = {"stages": []}
    for s, tot in enumerate(stage_blocks):
        labels = np.empty(tot, dtype=np.int16)
        pos = 0
        for ci, c in enumerate(cats):
            n = need[s][c]
            if n > 0:
                labels[pos:pos + n] = ci
                pos += n
        rng.shuffle(labels)
        arr = np.memmap(out_paths[s], dtype=np.uint16, mode="w+", shape=(tot, seq))
        for ci, c in enumerate(cats):
            n = need[s][c]
            if n <= 0:
                continue
            pos_c = np.flatnonzero(labels == ci)
            if len(pos_c) != n:
                raise RuntimeError("label count mismatch %s %d %d" % (c, len(pos_c), n))
            blk_idx = perms[c][cursors[c]:cursors[c] + n]
            cursors[c] += n
            cat2d = cat_mms[c].reshape(-1, seq)
            for j in range(0, n, 2048):
                jj = min(n, j + 2048)
                arr[pos_c[j:jj]] = cat2d[blk_idx[j:jj]]
        arr.flush()
        del arr
        manifest["stages"].append({c: need[s][c] for c in cats})
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0, help="0=单进程；>1 需沙箱允许 multiprocessing 管道")
    ap.add_argument("--cats", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-tokenize", action="store_true")
    ap.add_argument("--only-tokenize", action="store_true")
    ap.add_argument("--only-pack", action="store_true")
    args = ap.parse_args()
    os.chdir(WS)
    os.makedirs(TOK_DIR, exist_ok=True)
    os.makedirs(VAL_TOK_DIR, exist_ok=True)
    os.makedirs(MIX_DIR, exist_ok=True)

    meta = json.load(open(META_P, encoding="utf-8"))
    global _EOS_CONST
    _EOS_CONST = int(meta["specials"][C.EOS_PIECE])
    print("[META] eos_id=%d" % _EOS_CONST, flush=True)

    stats = {}
    if os.path.exists(STATS_P):
        try:
            stats = json.load(open(STATS_P, encoding="utf-8"))
        except Exception:
            stats = {}

    cats = [c.strip() for c in args.cats.split(",") if c.strip()] or C.CATS
    if not args.skip_tokenize and not args.only_pack:
        _init_worker(WS, "tokenizer/nik24k.model", _EOS_CONST)
        pool = None
        if args.workers and args.workers > 1:
            from multiprocessing import Pool
            pool = Pool(processes=args.workers, initializer=_init_worker,
                        initargs=(WS, "tokenizer/nik24k.model", _EOS_CONST))
        try:
            for cat in cats:
                src = os.path.join(CLEAN_DIR, cat + ".jsonl")
                dst = os.path.join(TOK_DIR, cat + ".bin")
                if not os.path.exists(src):
                    print("[MISS] clean " + cat, flush=True)
                    continue
                if os.path.exists(dst + ".done") and not args.force:
                    print("[skip] tok " + cat, flush=True)
                    continue
                nt, nc, nd = tokenize_file(pool, src, dst, label=cat)
                nb = pad_to_block(dst, C.SEQ)
                stats[cat] = {"tokens": nt, "chars": nc, "docs": nd,
                              "tok_per_char": round(nt / max(1, nc), 4), "blocks": nb}
                json.dump(stats, open(STATS_P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                open(dst + ".done", "w").write("ok")
                print("[TOK] %-13s chars=%.1fM tokens=%.1fM tok/char=%.3f blocks=%d"
                      % (cat, nc / 1e6, nt / 1e6, nt / max(1, nc), nb), flush=True)
                # val
                vsrc = os.path.join(CLEAN_VAL, cat + ".jsonl")
                vdst = os.path.join(VAL_TOK_DIR, cat + ".bin")
                if os.path.exists(vsrc):
                    vt, vc, vd = tokenize_file(pool, vsrc, vdst, label=cat + ".val")
                    vnb = pad_to_block(vdst, C.SEQ)
                    stats[cat]["val_tokens"] = vt
                    stats[cat]["val_blocks"] = vnb
                    json.dump(stats, open(STATS_P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
                    print("[VAL] %-13s chars=%.2fM tokens=%.2fM blocks=%d" % (cat, vc / 1e6, vt / 1e6, vnb), flush=True)
        finally:
            if pool is not None:
                pool.close(); pool.join()
        print("[TOKENIZE] done cats=%s" % cats, flush=True)
        if args.only_tokenize:
            return

    if args.only_tokenize:
        return
    # ---------- 构建三阶段混合 ----------
    print("[PACK] building stage mixes ...", flush=True)
    stage_blocks = [s * C.BLOCKS_PER_STEP for s in C.STAGE_STEPS]
    cat_mms, cat_blocks = {}, {}
    for cat in C.CATS:
        p = os.path.join(TOK_DIR, cat + ".bin")
        if os.path.exists(p) and os.path.getsize(p) >= 2 * C.SEQ:
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            b = len(mm) // C.SEQ
            cat_mms[cat] = mm
            cat_blocks[cat] = b
        else:
            cat_blocks[cat] = 0
    print("[PACK] available blocks:", {k: v for k, v in cat_blocks.items()}, flush=True)
    need = alloc_blocks(cat_blocks, stage_blocks, C.STAGE_SHARES)
    out_paths = [os.path.join(MIX_DIR, "stage%d.bin" % (i + 1)) for i in range(3)]
    manifest = write_mix(cat_mms, cat_blocks, need, stage_blocks, out_paths, C.STAGE_SHARES)

    # ---------- 验证混合 ----------
    val_blocks_target = 1024
    val_avail = {}
    val_mms = {}
    for cat in C.CATS:
        p = os.path.join(VAL_TOK_DIR, cat + ".bin")
        if os.path.exists(p) and os.path.getsize(p) >= 2 * C.SEQ:
            mm = np.memmap(p, dtype=np.uint16, mode="r")
            b = len(mm) // C.SEQ
            if b > 0:
                val_mms[cat] = mm
                val_avail[cat] = b
    vneed = alloc_blocks(val_avail, [val_blocks_target], [C.STAGE_SHARES[0]])[0]
    # 写出 val.bin
    rng = np.random.default_rng(99)
    labels = np.empty(val_blocks_target, dtype=np.int16)
    pos = 0
    for ci, c in enumerate(C.CATS):
        n = vneed.get(c, 0)
        if n > 0:
            labels[pos:pos + n] = ci
            pos += n
    order = rng.permutation(val_blocks_target)
    labels = labels[order]
    arr = np.memmap(os.path.join(MIX_DIR, "val.bin"), dtype=np.uint16, mode="w+", shape=(val_blocks_target, C.SEQ))
    pos = 0
    for ci, c in enumerate(C.CATS):
        n = vneed.get(c, 0)
        if n <= 0:
            continue
        pos_c = np.flatnonzero(labels == ci)
        idx = rng.permutation(val_avail[c])[:n]
        cat2d = val_mms[c].reshape(-1, C.SEQ)
        # labels 已随机排列，按出现顺序取 n 个位置
        if len(pos_c) != n:
            raise RuntimeError("val label mismatch")
        arr[pos_c] = cat2d[idx]
        del pos_c
    arr.flush()
    del arr

    manifest.update({
        "seq": C.SEQ, "vocab": C.VOCAB, "total_steps": C.TOTAL_STEPS,
        "stage_steps": C.STAGE_STEPS, "stage_blocks": stage_blocks,
        "available_blocks": cat_blocks, "val_blocks": val_blocks_target,
        "val_need": vneed, "token_stats": stats,
    })
    json.dump(manifest, open(os.path.join(MIX_DIR, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[PACK] done. stage blocks=%s val_need=%s" % (stage_blocks, vneed), flush=True)


if __name__ == "__main__":
    main()
