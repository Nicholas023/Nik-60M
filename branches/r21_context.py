from r2_train import B, audit, dataset, load_sp, load_base, rope_cache, collate, masked_loss, torch, math, time, random, sys, json

SYSTEM="你是Nik，一个中文助手。结合对话回答，遇到质疑先核实。"
def prepare(mode,sp):
    r=random.Random(2105)
    rows,batches=[],[]
    def msg(role,text):
        return [9]+sp.encode(role+"\n")+sp.encode(text)+[10]
    system=msg("system",SYSTEM)
    def add(q,w,a,h=()):
        ids=system.copy() if r.random()<.65 else []
        for u,v in h: ids+=msg("user",u)+msg("assistant",v)
        ids+=msg("user",q)+[9]+sp.encode("assistant\n")
        target=sp.encode(f"<think>\n{w}\n</think>\n{a}")+[10]
        assert len(ids)+len(target)<=8192 and not set(target[:-1])&{9,10}
        rows.append((torch.tensor(ids+target),torch.tensor([-100]*len(ids)+target)))
    def bucket(start):
        order = sorted(range(start,len(rows)),key=lambda i:len(rows[i][0]),reverse=True)
        group = []
        while order:
            size = max(1,3072//len(rows[order[0]][0]))
            group.append(order[:size])
            order = order[size:]
        r.shuffle(group)
        batches.extend(group)
    train,test = dataset()
    banned = {q for _,q,_,_ in test}
    r.shuffle(train)
    objects="苹果 香蕉 雨伞 手表 水杯 书包 牛奶 茶叶 面包 帽子 毛巾 围巾 铅笔 西瓜 电脑 手机 耳机 相机 口罩 背包".split()
    greetings=[("你好！","见面问候，友好回应。","你好！我是Nik，有什么可以帮你的吗？"),("在吗","用户想确认我是否在线。","在的，你想聊什么？"),("你是谁","用户想了解我的身份。","我是Nik，一个60M参数的中文助手。"),("谢谢","对方在道谢。","不客气！"),("晚安","对方准备休息。","晚安，祝你好梦！"),("今天好累","对方感到疲惫，先表示理解。","辛苦了。想说说今天发生了什么吗？"),("早上好","早晨问候。","早上好！今天有什么计划？")]
    for stage,depth in enumerate([1,4,11]):
        start=len(rows)
        for i in range(2000):
            a,b,c=r.sample(objects,3)
            h=[(f"我买了{a}。",r.choice(["好的。","记住了。",f"你买了{a}。 ".strip()]))]
            for j in range(r.randrange(depth)):
                h.append((f"朋友{j}喜欢{r.choice(objects)}。","知道了。"))
            if i%4==0:
                h.append((f"后来我把它换成了{b}。","好的。"))
                add(r.choice(["现在我手里是什么？","我最后买了什么？"]),f"原来是{a}，后来换成了{b}。",b+"。",h)
            elif i%4==1:
                h.append((f"小明买了{b}。","记住了。"))
                who,obj=r.choice([("我",a),("小明",b)])
                add(who+"买了什么？",f"记录里{who}买了{obj}。",obj+"。",h)
            elif i%4==2:
                add(r.choice(["我买了什么？","刚才我买的是什么？","我买的是啥？"]),f"用户说买了{a}。",a+"。",h)
            else:
                add("它是什么？",f"它指的是刚才买的{a}。",a+"。",h)
        for i in range(2100):
            x,y=r.choices(list(range(5,101,5)),k=2)
            z=x+y
            wrong=z+r.choice([-5,5,10,25])
            q=r.choice([f"计算：{x}+{y}",f"你能告诉我{x}+{y}等于多少吗？",f"{x}+{y}=?"])
            w=f"{x}+{y}={z}。"
            if i%3==0: add(q,w,str(z)+"。")
            else:
                old,new=(wrong,z) if i%3==1 else (z,wrong)
                follow=r.choice([f"不应该是{new}吗？",f"是{new}吧？","请重新算一下。",f"我觉得是{new}。 ".strip()])
                add(follow,w,("刚才算错了，" if old!=z else "复核后，")+f"结果是{z}。",[(q,str(old)+"。")])
        for i in range(420):
            q,w,a=r.choice(greetings)
            add(q.rstrip("！")+r.choice(["","！","。","？","呀"]),w,a)
        for i in range(500):
            place=r.choice("公园 海边 图书馆 博物馆 动物园 书店".split())
            day=r.choice("明天 周六 周日 下周一".split())
            h=[(f"我想去{place}。","打算什么时候去？"),(day,"你想和谁一起去？")]
            friend=r.choice("小明 小红 小林 小雨".split())
            add(friend,f"补全同行人，时间是{day}，地点是{place}。",f"那就{day}和{friend}一起去{place}吧！",h)
        for _,q,w,a in train[stage*1500:(stage+1)*1500]: add(q,w,a+"。")
        for i in range(140):
            q,w,a=audit(r,r.choice([10,24,24]))
            add(q,w,a+"。")
        for i in range(stage*10):
            a=r.choice(objects)
            context="。".join(f"{j}号存放{r.choice(objects)}" for j in range(r.randint(150,280*stage)))
            add("我买了什么？",f"最初说买了{a}。",a+"。",[(f"我买了{a}。","好的。"),(context,"已收到清单。")])
        bucket(start)
    return rows,batches

def run(mode,start,count):
    assert mode=="context"
    base=B/"chat_r2_long/chat_model.pt"
    out=B/"chat_r21_context"
    out.mkdir(exist_ok=True)
    torch.manual_seed(601)
    rows,batches = prepare(mode,load_sp())
    end = min(start+count,len(batches))
    assert start<end
    dest = out/("chat_model.pt" if end==len(batches) else f"step_{end}.pt")
    assert not dest.exists(),dest
    m,ck = load_base(out/f"step_{start}.pt" if start else base)
    assert ck["seq"]==8192 and ck["rope_theta"]==400000
    theta = ck["rope_theta"]
    opt = torch.optim.AdamW(m.parameters(),lr=3e-5,betas=(.9,.95),fused=True)
    if start:
        assert ck["step"]==start and ck["mode"]==mode
        opt.load_state_dict(ck.pop("optimizer"))
    del ck
    cos,sin = rope_cache(8192,64,"cuda",theta)
    m.train()
    print(mode,len(rows),len(batches),theta,"total/supervised",sum(len(x) for x,y in rows),sum(int((y!=-100).sum()) for x,y in rows))
    t = time.monotonic()
    tokens = 0
    for i in range(start,end):
        p = (i+1)/len(batches)
        opt.param_groups[0]["lr"] = 6e-5*min(p/.04,1)*(.55+.45*math.cos(math.pi*p))
        ids,lab = collate(rows,batches[i])
        tokens += ids.numel()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,n = masked_loss(m,ids.cuda(),lab.cuda(),cos,sin)
        assert n>0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%200==0 or i+1==end:
            print(i+1,round(loss.item(),4),int(tokens/(time.monotonic()-t)),torch.cuda.max_memory_allocated()//1048576)
    state = dict(model=m.state_dict(),config=m.cfg,step=end,mode=mode,rope_theta=theta,seq=8192,parent=base.as_posix())
    if end<len(batches): state["optimizer"] = opt.state_dict()
    with dest.open("xb") as f: torch.save(state,f)
    print(dest)

if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
