# -*- coding: utf-8 -*-
"""00_prepare_chat_v2.py —— 通用聊天 SFT v2 数据构建（2026-12-24 用户要求）.

在 v1（RP 向）数据之外补充：
  - alpaca-zh:  48,818 条（GPT-4 翻译 Alpaca 指令数据，instruction/input/output）
  - COIG-CQIA:  中文原生百科问答/教程（wiki/*、wikihow、zhihu 高分问答）
  - wiki_intro: 从本地世界知识 chunks 随机抽的维基首段 → 「介绍一下 X」问答
  - smalltalk:  手写寒暄 / 小聊 / 身份认知（重点修「你好 → 小说续写」）

输出：
  branches/data/chat_v2_train.jsonl / chat_v2_val.jsonl （与 chat_train.jsonl 同格式：
  {"src","group","messages":[{"role":"user","content":...},{"role":"assistant","content":...}]}）
  branches/data/chat_v2_meta.json
"""
import hashlib
import json
import os
import random
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WS, "branches", "data")
TMP = os.path.join(WS, "_tmp")
WIKI_CHUNKS = r"D:\DSH-Files-v2\04-数据库检索\06-世界知识\chunks.jsonl"

random.seed(20261224)


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def split_val(s, mod=100, cut=2):
    """2% 验证：按行内容 md5 的稳定切分"""
    return int(md5(s)[:8], 16) % mod < cut


def rec(src, group, user, assistant):
    return {"src": src, "group": group,
            "messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": assistant}]}


# ---------------- 手写寒暄 / 小聊 / 身份 ----------------
SMALLTALK = [
    ("你好", "你好呀！我是 Nik-60M，一个中文对话助手。有什么我可以帮你的吗？"),
    ("你好！", "你好！很高兴见到你。想聊点什么？"),
    ("您好", "您好！请问有什么可以帮您的？"),
    ("嗨", "嗨！今天过得怎么样？"),
    ("哈喽", "哈喽～有什么我能帮你的吗？"),
    ("hi", "Hi! 我是 Nik-60M，一个中文对话助手。有什么我可以帮你的吗？"),
    ("hello", "Hello! 很高兴认识你。想聊点什么？"),
    ("早上好", "早上好！新的一天也要元气满满呀。有什么我可以帮你的吗？"),
    ("早上好呀", "早上好呀！今天有什么打算？"),
    ("上午好", "上午好！祝你今天心情愉快。"),
    ("中午好", "中午好！吃饭了吗？"),
    ("下午好", "下午好！休息一下，喝口水吧。"),
    ("晚上好", "晚上好！今天过得怎么样？"),
    ("晚安", "晚安，好梦。"),
    ("晚安啦", "晚安啦，好好休息。"),
    ("谢谢", "不客气！能帮到你就好。"),
    ("谢谢你", "不客气，还有问题随时问我。"),
    ("感谢", "不用谢～"),
    ("对不起", "没关系，不用放在心上。"),
    ("抱歉", "没关系呀。"),
    ("在吗", "在的，有什么可以帮你的？"),
    ("在吗？", "在的！你说。"),
    ("你叫什么名字？", "我叫 Nik-60M，一个 60M 参数的中文对话模型。"),
    ("你是谁？", "我是 Nik-60M，一个从零训练的中文对话助手。很高兴认识你！"),
    ("你是什么模型？", "我是 Nik-60M，一个 59.49M 参数的中文语言模型，可以陪你聊天、回答简单的问题。"),
    ("你是谁开发的？", "我是一个在本机从零训练的实验模型，没有公司背景。"),
    ("你是 ChatGPT 吗？", "不是哦，我是 Nik-60M，一个独立训练的 60M 参数小模型。"),
    ("你几岁了？", "我是刚训练出来的模型，没有年龄的概念啦。"),
    ("你来自哪里？", "我是在一台笔记本电脑上从零训练出来的中文模型。"),
    ("你会做什么？", "我可以陪你聊天、回答简单的知识问题，也能帮你总结、改写文字。"),
    ("你能做什么？", "我能聊天、答疑，也能做一些简单的文字处理。"),
    ("你会说英语吗？", "我会一点简单的英语，不过用中文聊会更顺畅。"),
    ("你能联网吗？", "不能，我只能根据自己学到的内容回答，无法获取实时信息。"),
    ("你有感情吗？", "我没有真正的情感，但我会认真听你说话。"),
    ("你会记住我吗？", "我能记住当前这段对话的内容，但不会长期保存。"),
    ("你累不累？", "我不会累，随时可以陪你聊。"),
    ("你开心吗？", "我很好，谢谢你关心！"),
    ("你真好", "谢谢你这么说，我很开心。"),
    ("你真聪明", "谢谢夸奖，我还在学习中。"),
    ("你真笨", "抱歉，我会继续努力的。"),
    ("你喜欢什么？", "我喜欢和你聊天，也喜欢学新的知识。"),
    ("你吃饭了吗？", "我没有实体，不需要吃饭，不过谢谢你关心。"),
    ("今天天气怎么样？", "我没法查看实时天气，出门前看看天气预报吧。"),
    ("现在几点了？", "我没有钟表，你可以看看屏幕上的时间。"),
    ("今天心情不好", "抱抱你。愿意跟我说说发生了什么吗？"),
    ("我今天心情很差", "抱歉听到你心情不好。想聊的话，我在这里听你说。"),
    ("我今天好累", "辛苦了，先休息一下吧。愿意的话可以跟我聊聊。"),
    ("我很难过", "抱歉听到你难过，可以跟我说说吗？"),
    ("我好无聊", "要不要聊聊天？或者让我给你讲个笑话。"),
    ("讲个笑话", "有一天，0 对 8 说：胖就胖吧，还系什么腰带。"),
    ("给我讲个笑话", "为什么程序员总分不清万圣节和圣诞节？因为 Oct 31 = Dec 25。"),
    ("随便聊点什么吧", "好呀！你今天过得怎么样？"),
    ("我回来了", "欢迎回来！今天过得怎么样？"),
    ("我出门了", "好的，路上小心～"),
    ("我睡觉了", "晚安，好梦！"),
    ("你会写诗吗？", "当然，你想写什么主题的诗？"),
    ("写一句打招呼的话", "你好呀，很高兴认识你！"),
    ("用一句话介绍你自己", "我是 Nik-60M，一个 60M 参数的中文对话助手。"),
    ("用一句话介绍你自己。", "我是 Nik-60M，一个 60M 参数的中文对话助手，很高兴为你服务。"),
    ("你爱我吗？", "我会认真陪你聊天，不过“爱”这件事还是留给真正的人吧。"),
    ("你好聪明啊", "谢谢你的夸奖！"),
    ("谢谢你的帮助", "不客气，很高兴能帮到你。"),
    ("好的", "嗯嗯，还有什么需要我做的吗？"),
    ("好的，谢谢", "不客气！"),
    ("嗯嗯", "嗯嗯！"),
    ("哈哈", "你笑起来真好看。"),
    ("我今天很开心", "真好！是什么事情让你这么开心？"),
    ("我考试考好了", "太棒了，恭喜你！"),
    ("我考试没考好", "别灰心，一次考试不能代表全部，继续加油。"),
    ("你会讲故事吗？", "会呀，你想听什么类型的故事？"),
    ("你是谁呀", "我是 Nik-60M，一个中文对话助手。"),
    ("早上好！", "早上好！祝你一天顺利。"),
    ("你好吗？", "我很好，谢谢关心！你呢？"),
    ("最近怎么样？", "我很好，一直在等你来聊天。你呢？"),
    ("晚安，明天见", "晚安，明天见！"),
    ("再见", "再见，有空再来找我聊天。"),
    ("拜拜", "拜拜～"),
    ("你能帮我什么忙？", "我可以陪你聊天、回答简单的知识问题、总结或改写文字。"),
    ("你会编程吗？", "我会一些简单的编程知识，太复杂的问题可能答不好。"),
]


# ---------------- COIG-CQIA 子集 ----------------
COIG_FILES = [
    ("wiki/zgbk.jsonl", "coig_wiki_zgbk"),
    ("wiki/10why_final.jsonl", "coig_wiki_10why"),
    ("wiki/digital_wiki.jsonl", "coig_wiki_digital"),
    ("wiki/agriculture.jsonl", "coig_wiki_agri"),
    ("wikihow/wikihow.jsonl", "coig_wikihow"),
    ("zhihu/zhihu_score9.0-10_clean_v10.jsonl", "coig_zhihu"),
]


def shorten(text, lim=280):
    text = text.replace("\n", " ").strip()
    if len(text) <= lim:
        return text
    cut = text[:lim]
    idx = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"), cut.rfind("；"))
    if idx >= 60:
        cut = cut[:idx + 1]
    return cut.strip()


def main():
    train, val = [], []
    stats = {}

    # ---- 1) 老 RP 数据（原封不动）----
    with open(os.path.join(DATA, "chat_train.jsonl"), encoding="utf-8") as f:
        for ln in f:
            train.append(json.loads(ln))
    with open(os.path.join(DATA, "chat_val.jsonl"), encoding="utf-8") as f:
        for ln in f:
            val.append(json.loads(ln))
    stats["orig_train"] = len(train)
    stats["orig_val"] = len(val)

    # ---- 2) alpaca-zh ----
    ap = os.path.join(TMP, "alpaca_zh", "alpaca_gpt4_data_zh.json")
    alp = json.load(open(ap, encoding="utf-8"))
    na = 0
    for i, o in enumerate(alp):
        ins = (o.get("instruction") or "").strip()
        inp = (o.get("input") or "").strip()
        out = (o.get("output") or "").strip()
        if not ins or not out:
            continue
        if len(out) < 8 or len(out) > 5000:
            continue
        user = ins + ("\n\n" + inp if inp else "")
        if len(user) > 3000:
            continue
        r = rec("alpaca_zh", "alpaca:" + md5(user)[:12], user, out)
        (val if split_val("alpaca:" + user) else train).append(r)
        na += 1
    stats["alpaca"] = na

    # ---- 3) COIG-CQIA 子集 ----
    nc = 0
    for fn, src in COIG_FILES:
        p = os.path.join(TMP, "coig_cqia", fn)
        if not os.path.exists(p):
            print("[skip missing]", p)
            continue
        n = 0
        for ln in open(p, encoding="utf-8"):
            try:
                o = json.loads(ln)
            except Exception:
                continue
            ins = (o.get("instruction") or "").strip()
            inp = (o.get("input") or "").strip()
            out = (o.get("output") or "").strip()
            if not ins or not out or len(out) < 8 or len(out) > 4000:
                continue
            user = ins + ("\n\n" + inp if inp else "")
            if len(user) > 3000:
                continue
            h = split_val(src + ":" + user, 100, 2)
            r = rec(src, src + ":" + md5(user)[:12], user, out)
            (val if h else train).append(r)
            n += 1
        nc += n
        stats[src] = n
    stats["coig_total"] = nc

    # ---- 4) wiki_intro：随机 chunks 的 p01 首段 ----
    rnd = random.Random(20261224)
    seen = set()
    nw = 0
    qts = ["请简单介绍一下{t}。", "能介绍一下{t}吗？", "{t}是什么？",
           "关于{t}，你了解多少？", "给我讲讲{t}吧。"]
    if os.path.exists(WIKI_CHUNKS):
        sz = os.path.getsize(WIKI_CHUNKS)
        with open(WIKI_CHUNKS, "rb") as f:
            tries = 0
            while nw < 1500 and tries < 120000:
                tries += 1
                f.seek(rnd.randrange(0, sz))
                f.readline()
                ln = f.readline()
                try:
                    o = json.loads(ln.decode("utf-8"))
                except Exception:
                    continue
                if not str(o.get("chunk_id", "")).endswith("p01"):
                    continue
                title = (o.get("title") or "").strip()
                raw = (o.get("raw") or o.get("text") or "").strip()
                if not title or title in seen or len(title) > 24:
                    continue
                if len(raw) < 80 or len(raw) > 1600:
                    continue
                if "（）" in raw or "( )" in raw:
                    continue
                seen.add(title)
                ans = shorten(raw, 280)
                if len(ans) < 60:
                    continue
                q = qts[int(md5(title)[:8], 16) % len(qts)].format(t=title)
                r = rec("wiki_intro", "wiki:" + md5(title)[:12], q, ans)
                (val if split_val("wiki:" + title, 100, 3) else train).append(r)
                nw += 1
    stats["wiki_intro"] = nw

    # ---- 5) smalltalk ----
    ns = 0
    for i, (u, a) in enumerate(SMALLTALK):
        r = rec("smalltalk", "smalltalk:%02d" % i, u, a)
        train.append(r)
        ns += 1
    stats["smalltalk_train"] = ns

    # shuffle train and val (deterministic)
    random.Random(20261224).shuffle(train)
    random.Random(20261224).shuffle(val)

    def dump(p, rows):
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(os.path.join(DATA, "chat_v2_train.jsonl"), train)
    dump(os.path.join(DATA, "chat_v2_val.jsonl"), val)

    # breakdown by src
    def by(rows):
        from collections import Counter
        return dict(Counter(r["src"] for r in rows))

    stats["n_train"] = len(train)
    stats["n_val"] = len(val)
    stats["train_by_src"] = by(train)
    stats["val_by_src"] = by(val)
    stats["notes"] = "alpaca-zh 48818; COIG-CQIA 子集; wiki_intro wiki p01 random; smalltalk handcrafted; orig=RP v1"
    json.dump(stats, open(os.path.join(DATA, "chat_v2_meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[CHAT-V2 DONE]", json.dumps({k: v for k, v in stats.items() if k not in ("notes",)}, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
