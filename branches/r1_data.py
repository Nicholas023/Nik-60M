"""Deterministic matched questions; test cases constructed first."""
import random
from datetime import datetime, timedelta

NAMES = "小明 小红 小雨 小林 小华 小丽 阿杰 小梅 小川 小飞 小青 小东 小兰 小白 小安 小康 小刚 小芳 小新 小秋 小夏 小春 小冬 小美".split()
SIZES = dict(calc=20000, stock=15000, order=10000, clock=10000, rule=10000, unit=5000, read=10000, unknown=5000)

def item(r, k, test):
    a,b,c,d = r.sample(NAMES,4)
    x,y = sorted(r.sample(range(1,100),2),reverse=True)
    z = r.randint(1,30)
    if k in ("calc","range","combo"):
        if k=="range": x += 100
        op = r.choice("+-×÷")
        if op=="÷": x *= y
        v = {"+":x+y,"-":x-y,"×":x*y,"÷":x//y}[op]
        expr = f"{x}{op}{y}"
        q = f"求{expr}的值。" if test and k!="combo" else r.choice([expr+"等于多少？","计算："+expr,expr+"=?"])
        return q, f"{expr}={v}。", str(v), expr
    if k in ("stock","depth"):
        obj = r.choice("苹果 梨 桃子 橙子 气球 纸箱".split())
        extra = r.randint(1,12) if k=="depth" else 0
        q = f"{a}有{x}个{obj}，送出{y}个，又买了{z}个，现在有几个？"
        if test:
            more = f"，再收到{extra}个" if extra else ""
            q = f"原有{x}个{obj}，{a}拿走{y}个，补进{z}个{more}。最后有几个？"
        v = x-y+z+extra
        why = f"{x}-{y}={x-y}，{x-y}+{z}={x-y+z}。"
        if extra: why += f"{x-y+z}+{extra}={v}。"
        return q,why,str(v),(x,y,z,extra)
    if k in ("order","unknown"):
        t = r.choice("高 快 重 大".split())
        u,w = r.sample([a,c],2)
        facts = [f"{a}比{b}{t}",f"{b}比{c}{t}" if k=="order" else f"{c}比{b}{t}"]
        r.shuffle(facts)
        ask = f"{u}和{w}谁更{t}？" if not test else f"只比较{u}与{w}，更{t}的是谁？"
        if k=="order": why,ans = f"按{t}的程度从高到低是{a}、{b}、{c}。",a
        else: why,ans = f"两人都比{b}{t}，彼此没有比较。","无法确定"
        return "，".join(facts)+"。"+ask,why,ans,(a,b,c,t)
    if k=="clock":
        h,m,n = r.randrange(24),r.randrange(60),r.randint(1,119)
        start = datetime(2000,1,1,h,m)
        end = start+timedelta(minutes=n)
        assert (60*h+m+n)%1440==60*end.hour+end.minute
        q = f"现在{start:%H:%M}，{n}分钟后是几点？" if not test else f"从{start:%H:%M}起计时{n}分钟，结束时刻是？"
        return q,f"{m}+{n}={m+n}分钟，进{(m+n)//60}小时，余{end.minute}分钟。",end.strftime("%H:%M"),(h,m,n)
    if k=="unit":
        source,target,factor = r.choice([("米","厘米",100),("小时","分钟",60),("千克","克",1000),("天","小时",24)])
        n = r.randint(1,2000)
        q = f"{n}{source}是多少{target}？" if not test else f"把{n}{source}换成{target}，数值是多少？"
        return q,f"1{source}等于{factor}{target}，{n}×{factor}={n*factor}。",str(n*factor),(source,n)
    if k=="rule":
        x,limit = r.randrange(101),r.randrange(5,96)
        sign = r.choice([True,False])
        cond = "至少" if sign else "低于"
        yes = x>=limit if sign else x<limit
        q = f"得分{cond}{limit}分就合格，否则不合格。{a}得了{x}分，合格吗？"
        if test: q = f"{a}考了{x}分。规定分数{cond}{limit}分即合格，否则不合格。结果如何？"
        relation = ">" if x>limit else "=" if x==limit else "<"
        return q,f"{x}{relation}{limit}，"+("符合条件。" if yes else "不符合条件。"),"合格" if yes else "不合格",(x,limit,sign)
    things = r.sample("书包 铅笔 皮球 雨伞 水杯 钥匙 手表 帽子".split(),3)
    facts = [f"{p}带了{o}" for p,o in zip([a,b,c],things)]
    r.shuffle(facts)
    ask = f"{a}带了什么？" if not test else f"请找出{a}携带的物品。"
    return "，".join(facts)+"。"+ask,f"记录中写着{a}带了{things[0]}。",things[0],(a,b,c,*things)

def dataset():
    seen,held = set(),set()
    train,test = [],[]
    for testing,sizes,out in [(True,dict.fromkeys([*SIZES,"combo","range","depth"],64),test),(False,SIZES,train)]:
        r = random.Random(610 if testing else 611)
        for k,n in sizes.items():
            for _ in range(n):
                for attempt in range(10000):
                    q,why,ans,key = item(r,k,testing)
                    if q not in seen and key not in held: break
                else: raise RuntimeError(k)
                seen.add(q)
                if testing: held.add(key)
                out.append((k,q,why,ans))
    return train,test

if __name__=="__main__":
    train,test = dataset()
    print(len(train),len(test),test[0])
