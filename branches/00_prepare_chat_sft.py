# -*- coding: utf-8 -*-
"""00_prepare_chat_sft.py —— 从 RP-300M 派生对话 SFT（ChatML 风格）数据。

三个来源（只读）：
  tavern    2,412 段多轮 user/assistant 消息（已清洗）
  sft_pilot 2,500 条「人物小传 + 对话历史 → 角色回复」
  sft5k     5,000 条「世界设定/人物/场景 → 正文续写」(prompt→target)
按 world（tavern/sft5k）或 doc（sft_pilot）哈希划 10% 验证（同一 world 在两个
来源里分到同一侧），避免验证泄漏。
输出 branches/data/chat_{train,val}.jsonl 与 chat_meta.json。
每条记录：{"src": ..., "group": ..., "messages": [{"role": "user"|"assistant", "content": ...}]}
"""
import glob
import hashlib
import json
import os
import random

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
RP = r"D:\DSH-Files-v2\15-模型训练\RP-300M\rp_pretrain_pipeline\data"
OUT = os.path.join(WS, "branches", "data")


def wsplit(name):
    return int(hashlib.md5(name.encode("utf-8")).hexdigest()[:8], 16) % 10


def norm_roles(ms):
    """规范成 user/assistant 交替：合并相邻同 role，丢弃空内容与开头 assistant。"""
    out = []
    for m in ms:
        role = m.get("role")
        c = (m.get("content") or "").strip()
        if role not in ("user", "assistant") or not c:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + c
        else:
            out.append({"role": role, "content": c})
    while out and out[0]["role"] == "assistant":
        out.pop(0)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    train, val = [], []

    # ---------- tavern：多轮消息 ----------
    n_dlg = 0
    for p in sorted(glob.glob(os.path.join(RP, "tavern", "part-*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                ms = norm_roles(o.get("messages") or [])
                if len(ms) < 2 or not any(m["role"] == "assistant" for m in ms):
                    continue
                w = o.get("world") or ""
                rec = {"src": "tavern", "group": "world:" + w, "messages": ms}
                (val if wsplit(w) == 0 else train).append(rec)
                n_dlg += 1

    # ---------- sft_pilot：单轮（prompt/角色：→ target） ----------
    n_pilot = 0
    with open(os.path.join(RP, "sft_pilot", "samples.jsonl"), encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            pr = (o.get("prompt") or "").strip()
            tg = (o.get("target") or "").strip()
            if not pr or not tg:
                continue
            g = "pilotdoc:%s" % o.get("doc")
            rec = {"src": "sft_pilot", "group": g,
                   "messages": [{"role": "user", "content": pr},
                                {"role": "assistant", "content": tg}]}
            (val if wsplit(g) == 0 else train).append(rec)
            n_pilot += 1

    # ---------- sft5k：单轮（世界设定+场景 → 正文） ----------
    n_5k = 0
    with open(os.path.join(RP, "sft", "sft5k_train.jsonl"), encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            pr = (o.get("prompt") or "").strip()
            tg = (o.get("target") or "").strip()
            if not pr or not tg:
                continue
            w = (o.get("meta") or {}).get("world", "")
            rec = {"src": "sft5k", "group": "world:" + w,
                   "messages": [{"role": "user", "content": pr},
                                {"role": "assistant", "content": tg}]}
            (val if wsplit(w) == 0 else train).append(rec)
            n_5k += 1

    rnd = random.Random(20261215)
    rnd.shuffle(train)
    random.Random(20261216).shuffle(val)

    for fn, rows in (("chat_train.jsonl", train), ("chat_val.jsonl", val)):
        with open(os.path.join(OUT, fn), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    srcs = ("tavern", "sft_pilot", "sft5k")
    meta = {
        "sources": {"tavern_dialogs": n_dlg, "sft_pilot": n_pilot, "sft5k": n_5k},
        "n_train": len(train), "n_val": len(val),
        "n_train_by_src": {s: sum(1 for r in train if r["src"] == s) for s in srcs},
        "n_val_by_src": {s: sum(1 for r in val if r["src"] == s) for s in srcs},
        "split": "world md5%10==0 for tavern/sft5k; pilotdoc md5%10==0 for sft_pilot",
        "template": "ChatML: <|im_start|>{role}\\n{content}<|im_end|>",
        "note": "tavern 多轮在训练时按 assistant 轮展开；sft_pilot/sft5k 为单轮。sft5k/sft_pilot 与预训练语料同源（见 REPORT）。",
    }
    json.dump(meta, open(os.path.join(OUT, "chat_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[DONE]", json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
