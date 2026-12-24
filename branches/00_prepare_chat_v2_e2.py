# -*- coding: utf-8 -*-
"""00_prepare_chat_v2_e2.py —— v2 第二轮数据：强化 smalltalk（x15）并补少量算术/常识短问答。

v2 epoch1 检查发现：「你好」已正常，但「你是谁？」「我今天心情不好」等只有 1 条 smalltalk
样本被 80k 数据淹没；1+1 等算术也不会。第二轮将 smalltalk 复制 15 份，并补 600 条
算术 / 40 条常识短问答后，从 branches/chat_v2/chat_model.pt 再训 1 epoch。
"""
import json, os, random

WS = r"D:\DSH-Files-v2\15-模型训练\Nik-60M"
DATA = os.path.join(WS, "branches", "data")
src = os.path.join(DATA, "chat_v2_train.jsonl")
out = os.path.join(DATA, "chat_v2_e2_train.jsonl")

rows = [json.loads(l) for l in open(src, encoding="utf-8")]
n0 = len(rows)
st = [r for r in rows if r["src"] == "smalltalk"]
print("base", n0, "smalltalk", len(st))
rows += st * 15   # 原 1 份 + 15 份 = 16 份

# ---- 算术 ----
rnd = random.Random(20261224)
ar = []
def addq(q, a):
    ar.append({"src": "arithmetic", "group": "arith",
               "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
for i in range(300):
    a, b = rnd.randint(1, 99), rnd.randint(1, 99)
    addq("%d + %d 等于多少？" % (a, b), "%d + %d = %d。" % (a, b, a + b))
for i in range(150):
    a, b = rnd.randint(2, 99), rnd.randint(1, 99)
    if a < b: a, b = b, a
    addq("%d - %d 等于多少？" % (a, b), "%d - %d = %d。" % (a, b, a - b))
for i in range(150):
    a, b = rnd.randint(2, 12), rnd.randint(2, 12)
    addq("%d × %d 等于多少？" % (a, b), "%d × %d = %d。" % (a, b, a * b))
rows += ar

# ---- 常识短问答 ----
QA = [
("中国的首都是哪里？", "中国的首都是北京。"),
("世界上最高的山峰是哪座？", "世界最高峰是珠穆朗玛峰。"),
("水的化学式是什么？", "水是 H2O。"),
("一年有多少天？", "通常一年有 365 天，闰年有 366 天。"),
("一周有几天？", "一周有 7 天。"),
("太阳从哪边升起？", "太阳从东方升起，在西方落下。"),
("《红楼梦》的作者是谁？", "《红楼梦》的作者是曹雪芹。"),
("《西游记》的作者是谁？", "《西游记》的作者是吴承恩。"),
("《静夜思》的作者是谁？", "《静夜思》的作者是李白。"),
("地球围绕什么转？", "地球围绕太阳转。"),
("月亮是地球的什么？", "月亮是地球的卫星。"),
("中国有多少个省级行政区？", "中国有 34 个省级行政区。"),
("圆周率约等于多少？", "圆周率 π 约等于 3.14159。"),
("一千克等于多少克？", "1 千克 = 1000 克。"),
("1+1等于几？", "1 + 1 = 2。"),
("2的平方是多少？", "2 的平方是 4。"),
("一年有哪四个季节？", "一年有春、夏、秋、冬四个季节。"),
("中国的四大发明是什么？", "中国的四大发明是造纸术、印刷术、火药和指南针。"),
("世界上面积最大的海洋是哪个？", "世界上面积最大的海洋是太平洋。"),
("中国最长的河流是哪条？", "中国最长的河流是长江。"),
("太阳系有几颗行星？", "太阳系有 8 颗行星。"),
("谁是第一个登上月球的人？", "第一个登上月球的人是尼尔·阿姆斯特朗。"),
("什么是 CPU？", "CPU 是中央处理器，是计算机进行运算和控制的核心部件。"),
("光速大约是多少？", "光在真空中的速度约为每秒 30 万公里。"),
("人体最大的器官是什么？", "人体最大的器官是皮肤。"),
("地球的卫星是什么？", "地球的卫星是月球。"),
("英语的“apple”是什么意思？", "“apple”的意思是苹果。"),
("汉语拼音的“nihao”是什么意思？", "“nihao”是“你好”。"),
("世界上最长的河流是哪条？", "世界上最长的河流一般认为是尼罗河。"),
("中国的国旗是什么？", "中国的国旗是五星红旗。"),
("水的沸点是多少摄氏度？", "在标准大气压下，水的沸点约 100 摄氏度。"),
("冰融化会变成什么？", "冰融化会变成水。"),
("太阳是什么？", "太阳是太阳系中心的一颗恒星。"),
("地球是一颗什么星？", "地球是一颗行星。"),
("熊猫吃什么？", "熊猫主要吃竹子。"),
("中国的国宝是什么？", "中国的国宝是大熊猫。"),
]
for i, (q, a) in enumerate(QA):
    rows.append({"src": "basic_qa", "group": "basic_qa:%02d" % i,
                 "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})

random.Random(20261224).shuffle(rows)
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("[E2 DATA] rows=%d smalltalk=%d arith=%d basic_qa=%d" % (
    len(rows), sum(1 for r in rows if r["src"] == "smalltalk"), len(ar), len(QA)))
