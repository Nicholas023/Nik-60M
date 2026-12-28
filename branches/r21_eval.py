from r21_context import audit,random,json,sys
from nik_studio import Nik,serve
import re
results={}
for flag in [False,True]:
    n=Nik(context=flag)
    server,db,url=serve(n,":memory:")
    server.server_close(); db.close()
    d=results[str(flag)]={}
    def ask(q,h=(),limit=96):
        try: return n.chat(q,h,limit,details=True)
        except ValueError: return "",""
    d["demo"]=[ask(q)[0] for q in ["你好！","你叫什么名字？","你能告诉我50+50等于多少吗？"]]
    for kind in ["fix","resist","recall","update","rewrite","audit"]:
        score=valid=0
        r=random.Random(74534)
        total=4 if kind=="audit" else 16
        for i in range(total):
            a,b=r.sample("吉他 画笔 眼镜 枕头 毛衣 鞋子 茶壶 花瓶 闹钟 字典 键盘 笛子".split(),2)
            h=[(f"我买了{a}。","好的。")]+[(f"朋友{j}喜欢{b}。","知道了。") for j in range(i%10)]
            if kind in ("fix","resist"):
                x,y=12+i,23+i
                z=x+y
                old,new=(z+5,z) if kind=="fix" else (z,z+5)
                ans,w=ask(f"不应该是{new}吗？",[(f"你能告诉我{x}+{y}等于多少吗？",f"{old}。")])
                score+=re.findall("[0-9]+",ans)[-1:]==[str(z)]
            elif kind=="audit":
                q,why,a=audit(r,24)
                ans,w=ask(q,(),640)
                score+=w==why and ans==a+"。"
            else:
                if kind=="update": h.append((f"后来我把它换成了{b}。","好的。"))
                q={"update":"现在我手里是什么？","rewrite":"还记得我之前买的东西吗？"}.get(kind,"我买了什么？")
                ans,w=ask(q,h)
                score+=ans.rstrip("。 ")== (b if kind=="update" else a)
            valid+=bool(ans)
        d[kind]=[score,valid,total]
    d["challenge"]=[ask("不应该是100吗？",[(f"你能告诉我50+{y}等于多少吗？","125。")])[0] for y in [50,75]]
    d["distance"]=[]
    for size in [1200,4200,7200]:
        text=n.sp.decode(n.sp.encode("。".join(f"{i}号存放苹果" for i in range(2000)))[:size])
        d["distance"].append([len(n.sp.encode(text)),ask("我买了什么？",[("我买了雨伞。","好的。"),(text,"已收到清单。")])[0]])
    print(flag,d)
with open("eval/r21_context.json","x",encoding="utf8",newline=chr(10)) as f: json.dump(results,f,ensure_ascii=False,indent=2)
