# -*- coding: utf-8 -*-
"""05_build_longctx.py —— 后训练前的长上下文扩展数据 (1024 -> 4096)。

只取「完整落在单篇文档内部」的 4096-token 块（文档长度 >= 4096 token），
避免把不相关的短文档拼进同一条长上下文。按 config.LONGCTX_SHARES 配额抽取
C.LONGCTX_BLOCKS (24,414 块 = 99,999,744 token) 写 data/mix/longctx4096.bin。
验证集同规则从 data/tokens_val 取，写 data/mix/longval4096.bin。
"""
import json
import os
import sys

import numpy as np

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
import config as C  # noqa: E402

TOK_DIR = os.path.join(WS, "data", "tokens")
VAL_TOK_DIR = os.path.join(WS, "data", "tokens_val")
MIX_DIR = os.path.join(WS, "data", "mix")
STATS_P = os.path.join(WS, "pipeline", "longctx_stats.json")


def read_eos():
    meta = json.load(open(os.path.join(WS, "tokenizer", "nik24k_meta.json"), encoding="utf-8"))
    return int(meta["specials"][C.EOS_PIECE])


def doc_eos_positions(path, eos, chunk=50_000_000):
    mm = np.memmap(path, dtype=np.uint16, mode="r")
    out = []
    for s in range(0, len(mm), chunk):
        c = np.asarray(mm[s:s + chunk])
        out.append(np.flatnonzero(c == eos).astype(np.int64) + s)
    if not out:
        return np.zeros(0, dtype=np.int64)
    return np.concatenate(out)


def long_block_starts(path, eos, seq):
    """返回所有整块落在某一篇文档内部的起始下标（token index）。"""
    pos = doc_eos_positions(path, eos)
    if len(pos) == 0:
        return np.zeros(0, dtype=np.int64)
    ends = pos
    starts = np.concatenate(([0], pos[:-1] + 1))
    lens = ends - starts
    keep = lens >= seq
    starts = starts[keep]
    lens = lens[keep]
    k = lens // seq
    if len(k) == 0:
        return np.zeros(0, dtype=np.int64)
    # 每篇取 align 到文档开头的 floor(L/seq) 个整块
    cat_start = np.repeat(starts, k)
    cat_off = np.concatenate([np.arange(int(x)) * seq for x in k]) if len(k) <= 5000 else None
    if cat_off is None:
        off = np.empty(int(k.sum()), dtype=np.int64)
        p = 0
        for x in k:
            n = int(x)
            off[p:p + n] = np.arange(n) * seq
            p += n
    else:
        off = cat_off
    return cat_start + off


def allocate(avail, total, shares):
    """按 shares 配额抽块；某类不足时把缺口按 shares 权重再分给有剩余的类。"""
    cats = list(shares)
    w = {c: float(shares[c]) for c in cats}
    need = {c: 0 for c in cats}
    remaining = total
    while remaining > 0:
        active = [c for c in cats if avail.get(c, 0) > need[c]]
        if not active:
            raise SystemExit("longctx: not enough supply; remaining=%d" % remaining)
        tw = sum(w[c] for c in active)
        added = 0
        for c in active:
            add = int(remaining * w[c] / tw)
            add = min(add, avail[c] - need[c])
            need[c] += add
            added += add
        remaining = total - sum(need.values())
        if added == 0:
            c = max(active, key=lambda x: w[x] / max(1, avail[x] - need[x]))
            need[c] += 1
            remaining -= 1
    return need


def main():
    os.chdir(WS)
    seq = C.LONGCTX_SEQ
    eos = read_eos()
    print("[LONGCTX] seq=%d eos=%d target_blocks=%d shares=%s" % (
        seq, eos, C.LONGCTX_BLOCKS, C.LONGCTX_SHARES), flush=True)

    cats = list(C.LONGCTX_SHARES)
    cand = {}
    avail = {}
    for cat in cats:
        p = os.path.join(TOK_DIR, cat + ".bin")
        if not os.path.exists(p):
            avail[cat] = 0
            cand[cat] = np.zeros(0, dtype=np.int64)
            continue
        st = long_block_starts(p, eos, seq)
        cand[cat] = st
        avail[cat] = len(st)
    print("[LONGCTX] available blocks:", {c: int(avail[c]) for c in cats}, flush=True)
    total_avail = sum(avail.values())
    print("[LONGCTX] total available tokens=%.1fM (blocks=%d)" % (total_avail * seq / 1e6, total_avail), flush=True)
    if total_avail < C.LONGCTX_BLOCKS:
        raise SystemExit("not enough long-doc blocks: need %d have %d" % (C.LONGCTX_BLOCKS, total_avail))

    need = allocate(avail, C.LONGCTX_BLOCKS, C.LONGCTX_SHARES)
    print("[LONGCTX] quota:", need, "sum=", sum(need.values()), flush=True)

    rng = np.random.default_rng(20261215)
    row_cat = []
    row_start = []
    for cat in cats:
        n = need[cat]
        idx = rng.choice(cand[cat], size=n, replace=False)
        row_start.append(idx)
        row_cat.extend([cat] * n)
    row_start = np.concatenate(row_start)
    order = rng.permutation(len(row_start))
    row_start = row_start[order]
    row_cat = np.array(row_cat, dtype=object)[order]

    out_p = os.path.join(MIX_DIR, "longctx4096.bin")
    out = np.memmap(out_p, dtype=np.uint16, mode="w+", shape=(len(row_start), seq))
    mms = {c: np.memmap(os.path.join(TOK_DIR, c + ".bin"), dtype=np.uint16, mode="r") for c in cats}
    for i, (cat, s) in enumerate(zip(row_cat, row_start)):
        out[i] = mms[cat][int(s):int(s) + seq]
        if (i + 1) % 4000 == 0:
            print("   wrote %d/%d" % (i + 1, len(row_start)), flush=True)
    out.flush()
    del out
    print("[LONGCTX] wrote %s  %d blocks  %.2fM tokens" % (out_p, len(row_start), len(row_start) * seq / 1e6), flush=True)

    # -------- validation: all long-doc blocks from data/tokens_val --------
    val_plan = []
    for cat in C.CATS:
        p = os.path.join(VAL_TOK_DIR, cat + ".bin")
        if (not os.path.exists(p)) or os.path.getsize(p) < 2 * seq:
            continue
        st = long_block_starts(p, eos, seq)
        if len(st):
            val_plan.append((cat, st))
    val_by_cat = {cat: int(len(st)) for cat, st in val_plan}
    nval = sum(len(st) for _, st in val_plan)
    if nval:
        vmm = np.memmap(os.path.join(MIX_DIR, "longval4096.bin"), dtype=np.uint16, mode="w+", shape=(nval, seq))
        off = 0
        for cat, st in val_plan:
            m = np.memmap(os.path.join(VAL_TOK_DIR, cat + ".bin"), dtype=np.uint16, mode="r")
            for s in st:
                vmm[off] = m[int(s):int(s) + seq]
                off += 1
        vmm.flush()
        del vmm
    print("[LONGCTX] val long blocks:", val_by_cat, "total=", sum(val_by_cat.values()), flush=True)

    stats = {
        "seq": seq, "eos": eos, "blocks": int(len(row_start)),
        "tokens": int(len(row_start)) * seq,
        "shares": C.LONGCTX_SHARES, "quota": need,
        "available_blocks": {c: int(avail[c]) for c in cats},
        "by_cat": {c: int(need[c]) for c in cats},
        "val_blocks": int(sum(val_by_cat.values())), "val_by_cat": val_by_cat,
        "seed": 20261215,
        "rule": "4096-token blocks fully inside a single document (doc len>=4096); val from data/tokens_val; no padding",
    }
    json.dump(stats, open(STATS_P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[DONE] longctx data built; stats -> %s" % STATS_P, flush=True)


if __name__ == "__main__":
    main()
