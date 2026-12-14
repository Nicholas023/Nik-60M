# -*- coding: utf-8 -*-
"""00_prepare_data.py —— 从 RP-300M 派生 Embedding 分支（记忆检索）与决策分支（多任务分类）数据。
输出到 branches/data/：
  embed_train.jsonl   {"world":..., "query":..., "doc":...}
  embed_val.json      {"items":[{i, world, text}], "queries":[{world, query}]}
  decision_train.jsonl / decision_val.jsonl  {"text":..., "labels":{tone:..,hint:..,...}}
  meta.json
"""
import hashlib
import json
import os
import random
import sys

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
RP = r"D:\DSH-Files-v2\15-模型训练\RP-300M\rp_pretrain_pipeline\data"
OUT = os.path.join(WS, "branches", "data")
os.makedirs(OUT, exist_ok=True)

rnd = random.Random(20261214)


def wsplit(name):
    return int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16) % 10


def main():
    seeds = json.load(open(os.path.join(RP, "seeds", "seeds_6100.json"), encoding="utf-8"))
    wb_rows = []
    with open(os.path.join(RP, "worldbooks", "worldbooks_6100.jsonl"), encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            if o.get("world_name") and o.get("worldbook"):
                wb_rows.append(o)
    name_count = {}
    for o in wb_rows:
        name_count[o["world_name"]] = name_count.get(o["world_name"], 0) + 1
    unique_wb = {}
    for o in wb_rows:
        if name_count[o["world_name"]] == 1 and 0 <= o.get("idx", -1) < len(seeds):
            unique_wb[o["world_name"]] = o
    print("worldbooks=%d unique-names=%d" % (len(wb_rows), len(unique_wb)), flush=True)

    # ---------------- 扫描 final_train：收集标签词表 + 统计 ----------------
    tone_v, hint_v = [], []
    seen = {}
    with open(os.path.join(RP, "dialogues", "final_train.jsonl"), encoding="utf-8") as f:
        for i, ln in enumerate(f):
            if i >= 60000:
                break
            o = json.loads(ln)
            t, h = o.get("tone", ""), o.get("hint", "")
            if t not in seen:
                seen[t] = 1
                tone_v.append(t)
            if h not in seen:
                seen[h] = 1
                hint_v.append(h)
    tone_v = sorted(tone_v)
    hint_v = sorted(hint_v)
    print("tone=%d hint=%d" % (len(tone_v), len(hint_v)), flush=True)
    tone_id = {t: i for i, t in enumerate(tone_v)}
    hint_id = {h: i for i, h in enumerate(hint_v)}
    seed_fields = ["关系", "冲突", "题材", "时代", "开场", "视角"]
    sf_vals = {k: sorted(set(str(s.get(k, "")) for s in seeds)) for k in seed_fields}
    sf_id = {k: {v: i for i, v in enumerate(vals)} for k, vals in sf_vals.items()}
    print("seed label sizes:", {k: len(v) for k, v in sf_id.items()}, flush=True)

    # ---------------- Embedding 数据 ----------------
    # 记忆库：每个世界的 worldbook 条目 + 角色卡摘要 + 场景
    def memory_items(o):
        items = []
        for e in o.get("worldbook", [])[:20]:
            if isinstance(e, str) and len(e) > 8:
                items.append(e[:300])
        for c in (o.get("characters") or [])[:6]:
            if isinstance(c, dict):
                s = "；".join(str(c.get(k, "")) for k in ("name", "identity", "personality", "speech") if c.get(k))
                if len(s) > 8:
                    items.append(s[:300])
        if o.get("scene"):
            items.append(str(o["scene"])[:300])
        return items

    val_worlds = {n: o for n, o in unique_wb.items() if wsplit(n) == 0}
    items = []
    for n, o in val_worlds.items():
        for t in memory_items(o):
            items.append({"i": len(items), "world": n, "text": t})
    val_queries = []

    emb_train = []
    dec_train, dec_val = [], []
    world_seen_train = set()
    world_seen_val = set()
    n_train = n_val = 0
    NTRAIN_EMB, NVAL_Q, NTRAIN_DEC, NVAL_DEC = 120000, 1200, 120000, 12000
    with open(os.path.join(RP, "dialogues", "final_train.jsonl"), encoding="utf-8") as f:
        for ln in f:
            if (n_train >= NTRAIN_EMB and n_val >= NVAL_Q and len(dec_train) >= NTRAIN_DEC and len(dec_val) >= NVAL_DEC):
                break
            o = json.loads(ln)
            wn = o.get("world_name", "")
            dlg = o.get("dialogue", "")
            if not wn or not dlg:
                continue
            is_val = wsplit(wn) == 0
            # --- embedding pairs ---
            if is_val:
                if len(val_queries) < NVAL_Q and wn in val_worlds:
                    val_queries.append({"world": wn, "query": dlg[:200]})
            else:
                wbl = [e for e in (o.get("worldbook") or []) if isinstance(e, str) and len(e) > 8]
                if wbl and len(emb_train) < NTRAIN_EMB:
                    emb_train.append({"world": wn, "query": dlg[:200], "doc": rnd.choice(wbl)[:300]})
            # --- decision samples ---
            labels = {"tone": tone_id.get(o.get("tone", ""), -1), "hint": hint_id.get(o.get("hint", ""), -1)}
            if wn in unique_wb:
                idx = unique_wb[wn]["idx"]
                se = seeds[idx]
                for k in seed_fields:
                    labels[k] = sf_id[k].get(str(se.get(k, "")), -1)
                labels["调性"] = tone_id.get(str(se.get("调性", "")), -1)
            rec = {"text": dlg[:700], "labels": labels, "world": wn}
            if is_val:
                if len(dec_val) < NVAL_DEC:
                    dec_val.append(rec)
            else:
                if len(dec_train) < NTRAIN_DEC:
                    dec_train.append(rec)
    rnd.shuffle(emb_train)
    rnd.shuffle(dec_train)
    rnd.shuffle(dec_val)
    with open(os.path.join(OUT, "embed_train.jsonl"), "w", encoding="utf-8") as f:
        for r in emb_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({"items": items, "queries": val_queries}, open(os.path.join(OUT, "embed_val.json"), "w", encoding="utf-8"), ensure_ascii=False)
    for name, rows in [("decision_train.jsonl", dec_train), ("decision_val.jsonl", dec_val)]:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"tone": tone_v, "hint": hint_v, "seed_fields": seed_fields,
            "seed_vals": sf_vals, "n_embed_train": len(emb_train), "n_val_items": len(items),
            "n_val_queries": len(val_queries), "n_dec_train": len(dec_train), "n_dec_val": len(dec_val),
            "val_worlds": len(val_worlds)}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[DONE]", {k: meta[k] for k in ("n_embed_train", "n_val_items", "n_val_queries", "n_dec_train", "n_dec_val", "val_worlds")}, flush=True)


if __name__ == "__main__":
    main()
