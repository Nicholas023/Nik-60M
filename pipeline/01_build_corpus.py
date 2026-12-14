# -*- coding: utf-8 -*-
"""01_build_corpus.py —— 按最终配比构建 15 个类别的清洗语料 + 验证集。
用法：
  python 01_build_corpus.py [--cats a,b] [--scale 0.05] [--force]
输出：
  data/clean/<cat>.jsonl   {"text":...,"src":...}
  data/val/<cat>.jsonl
  pipeline/build_stats.json
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

PIPE = os.path.dirname(os.path.abspath(__file__))
BROAD = [r"D:\DSH-Files-v2\02-DSH开发", r"D:\DSH-Files-v2\03-应用项目", r"D:\DSH-Files-v2\11-系统", r"D:\DSH-Files-v2\14-养鱼", r"D:\DSH-Files-v2\15-模型训练\Ling", r"D:\DSH-Files-v2\15-模型训练\RP-300M"]
PRUNE_ALL = list(EXCLUDE_DIRS)
CLEAN_DIR = os.path.join(WS, "data", "clean")
VAL_DIR = os.path.join(WS, "data", "val")
STATS_PATH = os.path.join(PIPE, "build_stats.json")

# ---------------------------------------------------------------- 类别定义
# target_chars 单位：百万字符（已含 ~10% 余量）
CATS = {
    "cn_web": {
        "target": 273, "dedup": "minhash", "filters": dict(min_len=200, max_len=12000, lang="zh", nsfw=False, repo=True, boiler=True, tags=True, max_urls=6),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "normalized", "cn_web.jsonl"), field="text", seed=11)],
    },
    "cn_industry": {
        "target": 128, "dedup": "minhash", "filters": dict(min_len=200, max_len=12000, lang="zh", nsfw=False, repo=True, boiler=True, tags=True, max_urls=6),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "normalized", "cn_industry.jsonl"), field="text", seed=12)],
    },
    "wiki": {
        "target": 144, "dedup": "minhash", "filters": dict(min_len=120, max_len=12000, lang="zh", nsfw=False, repo=True, boiler=False, tags=True, max_urls=4),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "cleaned", "wiki_clean.jsonl"), field="text", seed=13)],
    },
    "lit": {
        "target": 325, "dedup": "minhash", "filters": dict(min_len=300, max_len=30000, lang="zh", nsfw=True, repo=True, boiler=False, tags=True, max_urls=4),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "cleaned", "lit_clean.jsonl"), field="text", seed=14)],
    },
    "open_rp": {
        "target": 156, "dedup": "hash", "filters": dict(min_len=40, max_len=8000, lang="zh", nsfw=True, repo=False, boiler=False, tags=True, max_urls=4),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "cleaned", "open_rp_clean.jsonl"), field="text", seed=15)],
    },
    "final_train": {
        "target": 413, "dedup": "hash", "filters": dict(min_len=200, max_len=3000, lang="zh", nsfw=True, repo=False, boiler=False, tags=True, max_urls=2),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "dialogues", "final_train.jsonl"), field="dialogue", seed=16)],
    },
    "webnovel": {
        "target": 59, "dedup": "minhash", "filters": dict(min_len=200, max_len=12000, lang="zh", nsfw=True, repo=True, boiler=False, tags=True, max_urls=4),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "longdocs", "webnovel_0.jsonl"), field="text", seed=17)],
    },
    "cn_intimate": {
        "target": 65, "dedup": "minhash", "filters": dict(min_len=20000, max_len=900000, lang="zh", nsfw=True, repo=False, boiler=False, tags=True, max_urls=4),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "normalized", "cn_intimate.jsonl"), field="text", seed=18)],
    },
    "logic_struct": {
        "target": 120, "dedup": "hash", "filters": dict(min_len=80, max_len=12000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=20),
        "sources": [
            dict(type="jsonl", path=os.path.join(RP_DATA, "cleaned", "logic_clean.jsonl"), field="text", seed=19, filters=dict(min_len=80, max_len=12000, lang="zh", nsfw=False, repo=False, boiler=False, tags=False, max_urls=20)),
            dict(type="files", roots=[HM, SNOW] + BROAD, exts=[".md"], prune=PRUNE_ALL, exclude_name=r"(CHANGELOG|LICENSE)", max_file_bytes=300000, seed=20, filters=dict(min_len=150, max_len=100000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=20)),
        ],
    },
    "en_web": {
        "target": 284, "dedup": "minhash", "filters": dict(min_len=300, max_len=12000, lang="en", nsfw=False, repo=True, boiler=False, tags=True, max_urls=6),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "normalized", "en_web.jsonl"), field="text", seed=22)],
    },
    "en_fiction": {
        "target": 42, "dedup": "minhash", "filters": dict(min_len=300, max_len=1000000, lang="en", nsfw=False, repo=True, boiler=False, tags=True, max_urls=4),
        "sources": [dict(type="jsonl", path=os.path.join(RP_DATA, "normalized", "en_fiction.jsonl"), field="text", seed=23)],
    },
    "en_struct": {
        "target": 56, "dedup": "hash", "filters": dict(min_len=80, max_len=12000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=40),
        "sources": [dict(type="ling_json", seed=24)],
    },
    "code_py": {
        "target": 88, "dedup": "hash", "filters": dict(min_len=150, max_len=8000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=20),
        "sources": [
            dict(type="jsonl", path=os.path.join(RP_DATA, "cleaned", "code_clean.jsonl"), field="text", seed=25),
            dict(type="files", roots=[HM, os.path.join(RP_DATA, ".."), r"D:\DSH-Files-v2\02-DSH开发\DSH维护"] + BROAD, exts=[".py"], prune=PRUNE_ALL, exclude_name=r"(test_|conftest|setup\.py$)", max_file_bytes=300000, seed=26, filters=dict(min_len=150, max_len=80000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=20)),
        ],
    },
    "js_ts": {
        "target": 64, "dedup": "hash", "filters": dict(min_len=100, max_len=80000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=30),
        "sources": [
            dict(type="files", roots=[HM, SNOW], exts=[".ts", ".tsx", ".js", ".mjs", ".cjs"], prune=PRUNE_ALL, exclude_name=r"(\.d\.ts$|\.min\.|\.map$|CHANGELOG|LICENSE|\.test\.|\.spec\.)", max_file_bytes=350000, seed=27, filters=dict(min_len=100, max_len=120000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=30)),
            dict(type="files", roots=BROAD, exts=[".ts", ".tsx", ".js", ".mjs", ".cjs"], prune=PRUNE_ALL, exclude_name=r"(\.d\.ts$|\.min\.|\.map$|CHANGELOG|LICENSE|\.test\.|\.spec\.)", max_file_bytes=350000, seed=28, filters=dict(min_len=100, max_len=120000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=30)),
        ],
    },
    "config_shell": {
        "target": 69, "dedup": "hash", "filters": dict(min_len=60, max_len=60000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=30),
        "sources": [
            dict(type="files", roots=[HM, SNOW, RP, r"D:\DSH-Files-v2\02-DSH开发\DSH维护"] + BROAD, exts=[".json", ".yaml", ".yml", ".toml", ".ini", ".sh", ".ps1"], prune=PRUNE_ALL, exclude_name=r"(package-lock|tokenizer|\.map$|\.min\.|lock\.json|yarn\.lock|pnpm-lock|tsconfig|eslint|prettier)", max_file_bytes=300000, seed=29, filters=dict(min_len=60, max_len=100000, lang="any", nsfw=False, repo=False, boiler=False, tags=False, max_urls=30)),
        ],
    },
}


# ---------------------------------------------------------------- 源迭代器
def iter_jsonl(path, field, need_chars, filters, seed, chunk_mb=24, max_attempts=500):
    size = os.path.getsize(path)
    rnd = random.Random(seed)
    chunk = chunk_mb * 1024 * 1024
    got = 0
    if size <= 2 * chunk:
        # 小文件：整读后打乱行序，避免重复采样同一批文档
        with open(path, "rb") as f:
            lines = f.read().split(b"\n")
        rnd.shuffle(lines)
        chunk_list = [b"\n".join(lines)]
        for data in chunk_list:
            for ln in data.split(b"\n"):
                if got >= need_chars:
                    return
                try:
                    rec = json.loads(ln.decode("utf-8", "ignore"))
                except Exception:
                    continue
                t = rec.get(field)
                if not isinstance(t, str):
                    continue
                t = process_doc(t, filters)
                if not t:
                    continue
                yield t, {"src": os.path.basename(path)}
                got += len(t)
        return
    # 大文件：分成互不重叠的块随机取，按块惰性读取（够量即停，不预读整段）
    nseg = max(1, size // chunk)
    order = list(range(nseg))
    rnd.shuffle(order)
    with open(path, "rb") as f:
        for seg in order[:max_attempts]:
            if got >= need_chars:
                return
            f.seek(seg * chunk)
            data = f.read(chunk)
            a = data.find(b"\n")
            b = data.rfind(b"\n")
            if a < 0 or b <= a:
                continue
            for ln in data[a + 1:b].split(b"\n"):
                if got >= need_chars:
                    return
                try:
                    rec = json.loads(ln.decode("utf-8", "ignore"))
                except Exception:
                    continue
                t = rec.get(field)
                if not isinstance(t, str):
                    continue
                t = process_doc(t, filters)
                if not t:
                    continue
                yield t, {"src": os.path.basename(path)}
                got += len(t)


def list_files(roots, exts, prune, exclude_name, max_file_bytes, seed):
    rnd = random.Random(seed)
    files = []
    for root in roots:
        if not os.path.isdir(root) and os.path.isfile(root):
            files.append(root)
            continue
        for dp, dns, fns in os.walk(root):
            keep = []
            for d in dns:
                if d in prune or d in ("node_modules", ".pnpm"):
                    continue
                p = os.path.join(dp, d)
                try:
                    if os.path.islink(p) or os.path.isjunction(p):
                        continue
                except Exception:
                    pass
                keep.append(d)
            dns[:] = keep
            for fn in fns:
                ext = os.path.splitext(fn)[1].lower()
                if ext not in exts:
                    continue
                if exclude_name and re.search(exclude_name, fn, re.I):
                    continue
                p = os.path.join(dp, fn)
                try:
                    sz = os.path.getsize(p)
                except OSError:
                    continue
                if sz < 120 or sz > max_file_bytes:
                    continue
                files.append(p)
    rnd.shuffle(files)
    return files


def iter_files(roots, exts, prune, exclude_name, max_file_bytes, seed, need_chars, filters):
    files = list_files(roots, exts, prune, exclude_name, max_file_bytes, seed)
    got = 0
    for p in files:
        if got >= need_chars:
            break
        try:
            with open(p, "rb") as f:
                raw = f.read()
            text = raw.decode("utf-8", "ignore")
        except Exception:
            continue
        t = process_doc(text, filters)
        if not t:
            continue
        yield t, {"src": p}
        got += len(t)


def _json_items(obj):
    """把 JSON 展开成可当作文档的文本片段。"""
    if isinstance(obj, list):
        for it in obj:
            if isinstance(it, (dict, list)):
                yield json.dumps(it, ensure_ascii=False, indent=1)
            elif isinstance(it, str):
                yield it
    elif isinstance(obj, dict):
        yield json.dumps(obj, ensure_ascii=False, indent=1)
    elif isinstance(obj, str):
        yield obj


def iter_ling_json(need_chars, filters, seed=24):
    """Ling 英文工具调用/提示语料：toolace + 包 + BFCL + bfcl_stage。"""
    rnd = random.Random(seed)
    raw = os.path.join(LING, "题库", "_raw")
    got = 0
    # 1) toolace.json
    p = os.path.join(raw, "toolace.json")
    if os.path.exists(p):
        try:
            data = json.load(open(p, encoding="utf-8"))
            rnd.shuffle(data)
            for it in data:
                if got >= need_chars:
                    return
                t = process_doc(json.dumps(it, ensure_ascii=False, indent=1), filters)
                if t:
                    yield t, {"src": "toolace"}
                    got += len(t)
        except Exception as e:
            print("[warn] toolace:", e, flush=True)
    # 2) 包/*.json
    packs = sorted(glob.glob(os.path.join(LING, "包", "*.json")))
    rnd.shuffle(packs)
    for fp in packs:
        if got >= need_chars:
            return
        try:
            obj = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        for it in _json_items(obj):
            if got >= need_chars:
                return
            t = process_doc(it, filters)
            if t:
                yield t, {"src": "ling_pack"}
                got += len(t)
    # 3) BFCL json + bfcl_stage.jsonl
    bfs = sorted(glob.glob(os.path.join(raw, "BFCL_v3_*.json")))
    rnd.shuffle(bfs)
    for fp in bfs:
        if got >= need_chars:
            return
        try:
            obj = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        for it in _json_items(obj):
            if got >= need_chars:
                return
            t = process_doc(it, filters)
            if t:
                yield t, {"src": "bfcl"}
                got += len(t)
    pj = os.path.join(raw, "bfcl_stage.jsonl")
    if os.path.exists(pj):
        with open(pj, encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        rnd.shuffle(lines)
        for ln in lines:
            if got >= need_chars:
                return
            try:
                obj = json.loads(ln)
                t = process_doc(json.dumps(obj, ensure_ascii=False, indent=1), filters)
            except Exception:
                continue
            if t:
                yield t, {"src": "bfcl_stage"}
                got += len(t)


def source_iter(spec, need_chars, default_filters):
    f = spec.get("filters", default_filters)
    typ = spec["type"]
    if typ == "jsonl":
        return iter_jsonl(spec["path"], spec["field"], need_chars, f, spec.get("seed", 0))
    if typ == "files":
        return iter_files(spec["roots"], spec["exts"], set(spec.get("prune", list(EXCLUDE_DIRS))),
                          spec.get("exclude_name"), spec.get("max_file_bytes", 300000),
                          spec.get("seed", 0), need_chars, f)
    if typ == "ling_json":
        return iter_ling_json(need_chars, f, spec.get("seed", 24))
    raise ValueError("unknown source type " + typ)


# ---------------------------------------------------------------- 主构建
def load_stats():
    if os.path.exists(STATS_PATH):
        try:
            return json.load(open(STATS_PATH, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_stats(st):
    tmp = STATS_PATH + ".tmp"
    json.dump(st, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    os.replace(tmp, STATS_PATH)


def build_cat(name, spec, scale=1.0, force=False):
    clean_p = os.path.join(CLEAN_DIR, name + ".jsonl")
    val_p = os.path.join(VAL_DIR, name + ".jsonl")
    done_p = clean_p + ".done"
    if os.path.exists(done_p) and not force:
        print("[skip] %s (done)" % name, flush=True)
        return
    target = spec["target"] * 1e6 * scale
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    dedup = Deduper(minhash=(spec["dedup"] == "minhash"))
    t0 = time.time()
    stats = {"target_chars": target, "chars": 0, "docs": 0, "val_docs": 0, "val_chars": 0,
             "sources": {}, "dedup_dropped": 0, "filter_dropped": 0}
    fclean = open(clean_p, "w", encoding="utf-8")
    fval = open(val_p, "w", encoding="utf-8")
    total_kept = 0
    try:
        for si, sp in enumerate(spec["sources"]):
            cap = sp.get("cap")
            need = min(target - total_kept, cap * 1e6) if cap else (target - total_kept)
            if need <= 0:
                break
            sname = "s%d" % si
            s_kept = 0
            s_docs = 0
            s_dedup = 0
            for t, meta in source_iter(sp, need, spec["filters"]):
                if total_kept >= target:
                    break
                s_docs += 1
                if dedup.is_dup(t):
                    s_dedup += 1
                    continue
                rec = {"text": t, "src": meta["src"]}
                line = json.dumps(rec, ensure_ascii=False) + "\n"
                if is_val(t):
                    fval.write(line)
                    stats["val_docs"] += 1
                    stats["val_chars"] += len(t)
                else:
                    fclean.write(line)
                    total_kept += len(t)
                    s_kept += len(t)
            stats["sources"][sname] = {"chars": s_kept, "docs": s_docs, "dedup_dropped": s_dedup}
            stats["dedup_dropped"] += s_dedup
            print("[%s] source %s: docs=%d kept=%.1fM dedup_drop=%d elapsed=%.0fs"
                  % (name, sname, s_docs, s_kept / 1e6, s_dedup, time.time() - t0), flush=True)
    finally:
        fclean.close()
        fval.close()
    stats["chars"] = total_kept
    # count docs
    try:
        with open(clean_p, "rb") as f:
            stats["docs"] = sum(1 for _ in f)
    except Exception:
        pass
    stats["elapsed_s"] = round(time.time() - t0, 1)
    with open(done_p, "w") as f:
        json.dump(stats, f, ensure_ascii=False)
    st = load_stats()
    st[name] = stats
    save_stats(st)
    print("[DONE] %s chars=%.1fM docs=%d val_docs=%d val_chars=%.2fM elapsed=%.0fs"
          % (name, total_kept / 1e6, stats["docs"], stats["val_docs"], stats["val_chars"] / 1e6, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    names = [c.strip() for c in args.cats.split(",") if c.strip()] or list(CATS.keys())
    for name in names:
        if name not in CATS:
            print("unknown cat", name); continue
        build_cat(name, CATS[name], args.scale, args.force)


if __name__ == "__main__":
    main()
