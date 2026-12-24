# -*- coding: utf-8 -*-
"""chat v2.1 targeted identity patch + refusal scrub.

User directive (2026-12-24): never teach the model to refuse / say it cannot answer —
for a 60M model refusal is a bad experience. Drop refusal-style assistant answers from
the instruction datasets and make identity answers confident. Keep RP data verbatim.
"""
import json, random, os, re
RND = random.Random(20261224)
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(WS, 'branches', 'data')
RP_SRCS = {'tavern', 'sft5k', 'sft_pilot'}

def is_refusal(a):
    s = a.strip()
    if re.search(r'我(?:无法|不能)(?:回答|提供|确定|判断|查看|访问|获取|描述|帮助|帮您|为您|完成|生成|看到|听到|知道|确认)', s): return True
    if re.search(r'(?:无法回答|无法提供|无法确定|无法判断|无法查看|无法访问|无法获取|无法描述|无法帮助|不能回答|不能提供|不能帮您|不能为您)', s): return True
    if re.search(r'我(?:不知道|不清楚|不确定|并不确定|没有[^。]{0,4}信息)', s): return True
    if re.search(r'(?:抱歉|对不起)[^。]{0,30}(?:无法|不能|不确定|不知道|不清楚)', s): return True
    if re.search(r'作为(?:一个|一名)?(?:AI|人工智能|语言模型|文本聊天机器人|人工智能助手|AI助手)', s): return True
    if re.search(r'(?:请|您可以)(?:提供|告诉我)(?:更多|具体|相关|详细)', s) and ('信息' in s or '内容' in s or '上下文' in s): return True
    return False

PREFIXES = ['', '你好！', '你好，', '你好 ', '你好呀，', '嗨！', '嗨，', '哈喽，', '请问，', '在吗？', '你好啊，', '早上好！', '晚上好！']
INTRO = ['简单介绍一下你自己', '请简单介绍一下你自己', '请介绍一下你自己', '介绍一下你自己', '介绍一下你自己吧', '介绍一下自己', '能介绍一下你自己吗？', '可以介绍一下你自己吗？', '能用一句话介绍你自己吗？', '简单介绍下你自己', '说说你是谁', '你叫什么名字？', '你是谁？', '你是谁呀？', '你是什么模型？', '你是什么AI？']
CAP = ['你能做什么？', '你会做什么？', '你有什么功能？', '你能帮我做什么？', '你可以帮我什么忙？', '你有哪些能力？', '你有什么本事？']
MISC = {'你几岁了？': ['我是刚训练出来的模型，没有年龄的概念啦。', '我没有年龄，是刚训练出来的模型。'],
        '你多大了？': ['我是刚训练出来的模型，没有年龄的概念啦。'],
        '你来自哪里？': ['我是在一台笔记本电脑上从零训练出来的中文模型。'],
        '谁开发了你？': ['我是一个在本机从零训练的实验模型，没有公司背景。'],
        '你是谁开发的？': ['我是一个在本机从零训练的实验模型，没有公司背景。'],
        '你是 ChatGPT 吗？': ['不是哦，我是 Nik-60M，一个独立训练的 60M 参数小模型。'],
        '你是 AI 吗？': ['是的，我是 Nik-60M，一个 60M 参数的中文对话助手。'],
        '你是人工智能吗？': ['是的，我是 Nik-60M，一个 60M 参数的中文对话助手。']}
INTRO_R = [
  '我是 Nik-60M，一个 60M 参数的中文对话助手。可以陪你聊天、回答简单问题，也能写一点小文字。',
  '我叫 Nik-60M，是一个从零训练的中文对话模型。很高兴认识你！',
  '我是 Nik-60M，一个 60M 参数的中文对话助手。很高兴认识你！',
  '我是 Nik-60M——一个 60M 参数的中文聊天模型，可以陪你聊天、回答一些简单的问题。',
  '我叫 Nik-60M，一个从零训练的中文对话助手。想聊什么都可以！',
  '我是 Nik-60M，一个 60M 参数的小型中文语言模型。可以和我聊日常，也可以问我简单的问题。',
]
CAP_R = [
  '我能陪你聊天、回答简单的问题、写一点小文字。想聊什么都可以。',
  '我可以聊天、答疑，也能帮你做一点简单的文字处理。',
  '我能陪你聊天、回答简单问题、写小段文字。有什么想聊的吗？',
]

def main():
    rows = [json.loads(l) for l in open(os.path.join(OUT, 'chat_v2_e2_train.jsonl'), encoding='utf-8')]
    dropped = 0; cleaned = []
    for r in rows:
        if r.get('src') in RP_SRCS:
            cleaned.append(r); continue
        if any(m['role'] == 'assistant' and is_refusal(m['content']) for m in r['messages']):
            dropped += 1; continue
        cleaned.append(r)
    keep = {'smalltalk', 'arithmetic', 'basic_qa', 'tavern', 'sft5k', 'sft_pilot'}
    kept = [r for r in cleaned if r.get('src') in keep]
    rest = [r for r in cleaned if r.get('src') not in keep]
    RND.shuffle(rest)
    kept += rest[:6000]
    aug = []
    for pi, p in enumerate(PREFIXES):
        for ci, c in enumerate(INTRO):
            q = p + c
            a = INTRO_R[(pi * 7 + ci) % len(INTRO_R)]
            aug.append({'src': 'identity_aug', 'group': 'identity:%d' % (pi * 31 + ci),
                        'messages': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]})
        for ci, c in enumerate(CAP):
            q = p + c
            a = CAP_R[(pi * 3 + ci) % len(CAP_R)]
            aug.append({'src': 'identity_aug', 'group': 'cap:%d' % (pi * 17 + ci),
                        'messages': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]})
        for ci, (c, ans) in enumerate(MISC.items()):
            q = p + c
            a = ans[(pi + ci) % len(ans)]
            aug.append({'src': 'identity_aug', 'group': 'misc:%d' % (pi * 13 + ci),
                        'messages': [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': a}]})
    aug = aug * 6
    RND.shuffle(kept); RND.shuffle(aug)
    out = kept + aug
    RND.shuffle(out)
    for i, r in enumerate(out): r.setdefault('group', 'v21:%d' % i)
    path = os.path.join(OUT, 'chat_v2_1_train.jsonl')
    with open(path, 'w', encoding='utf-8') as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(json.dumps({'dropped_refusal': dropped, 'kept': len(kept), 'aug': len(aug), 'total': len(out), 'file': path}, ensure_ascii=False))

if __name__ == '__main__':
    main()
