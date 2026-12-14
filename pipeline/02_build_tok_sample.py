# -*- coding: utf-8 -*-
"""02_build_tok_sample.py —— 按分词器样本配比（中文80/英文12/代码8）构建 150M 字符训练样本。"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import WS, norm_text  # noqa

TOTAL_CHARS = 150_000_000
TOK_SHARES = {
    # 中文 80%
    "cn_web": 0.19, "cn_industry": 0.09, "wiki": 0.12, "lit": 0.14,
    "open_rp": 0.07, "final_train": 0.11, "webnovel": 0.03, "cn_intimate": 0.02,
    "logic_struct": 0.03,
    # 英文 12%
    "en_web": 0.06, "en_fiction": 0.03, "en_struct": 0.03,
    # 代码 8%
    "code_py": 0.03, "js_ts": 0.02, "config_shell": 0.03,
}
CLEAN = os.path.join(WS, "data", "clean")
OUT = os.path.join(WS, "tokenizer")
PARTS = os.path.join(OUT, "parts")


def main():
    os.makedirs(PARTS, exist_ok=True)
    rnd = random.Random(20261214)
    all_lines = []
    for cat, share in TOK_SHARES.items():
        need = TOTAL_CHARS * share
        p = os.path.join(CLEAN, cat + ".jsonl")
        if not os.path.exists(p):
            print("[MISS] %s" % cat, flush=True)
            continue
        got = 0
        n = 0
        tmp = []
        with open(p, encoding="utf-8") as f:
            for ln in f:
                if got >= need:
                    break
                try:
                    t = json.loads(ln).get("text", "")
                except Exception:
                    continue
                if not t:
                    continue
                t = t.replace("\n", " ").replace("\r", " ")
                t = " ".join(t.split())
                if len(t) < 20:
                    continue
                tmp.append(t)
                got += len(t)
                n += 1
        # 打乱本类行序
        rnd.shuffle(tmp)
        all_lines.extend(tmp)
        with open(os.path.join(PARTS, cat + ".txt"), "w", encoding="utf-8") as fo:
            fo.write("\n".join(tmp) + "\n")
        print("[%s] target=%.1fM chars got=%.1fM docs=%d" % (cat, need / 1e6, got / 1e6, n), flush=True)
    rnd.shuffle(all_lines)
    out_p = os.path.join(OUT, "nik24k_sample.txt")
    with open(out_p, "w", encoding="utf-8") as fo:
        fo.write("\n".join(all_lines) + "\n")
    # stats
    stats = {"total_chars": sum(len(x) for x in all_lines), "lines": len(all_lines), "shares": TOK_SHARES}
    json.dump(stats, open(os.path.join(OUT, "tok_sample_stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[DONE] sample chars=%.1fM lines=%d -> %s" % (stats["total_chars"] / 1e6, stats["lines"], out_p), flush=True)


if __name__ == "__main__":
    main()
