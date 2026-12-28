import json, math, random, sys, time
from pathlib import Path
import torch
from common_branch import load_base, load_sp, rope_cache
from train_chat import Builder, collate, masked_loss, IM_END
from r1_data import dataset

B = Path("branches")

BASE = Path("ckpt8/step_640.pt")

def audit(r,n):
    records, steps = [], []
    for i in range(1,n+1):
        a,b = r.choices("红蓝黄绿",k=2)
        records.append(f"{i}号{a}/{b}")
        result = "通过" if a==b else "拒绝"
        steps.append(f"第{i}号：登记为{a}，实测为{b}，两项{'一致' if a==b else '不同'}，判定{result}。")
    return "登记与实测同色才通过。"+"，".join(records)+"。逐项核验，最后一项是否通过？", "".join(steps),result

def prepare(mode,sp):
    r = random.Random(842)
    b = Builder(sp,1536,900)
    rows,batches = [],[]
    def add(q,w,a,history=None):
        text = f"<think>\n{w}\n</think>\n{a}。"
        messages = (history or []) + [dict(role="user",content=q),dict(role="assistant",content=text)]
        ex = b.make(dict(messages=messages))[-1]
        assert ex[1][ex[1]!=-100].tolist()==sp.encode(text)+[IM_END]
        rows.append(ex)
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
    if mode=="short":
        with open(B/"data/chat_v2_1_train.jsonl",encoding="utf8") as f:
            for line in f:
                ms = json.loads(line)["messages"]
                if len(ms)!=2 or ms[0]["content"] in banned: continue
                q,a = [m["content"] for m in ms]
                if not q or not a or len(q)+len(a)>100 or "think>" in q+a: continue
                w = "用户询问身份，需要介绍自己。" if "你是谁" in q else "根据问题给出简洁回答。"
                add(q,w,a.rstrip("。"))
                if len(rows)>=3000: break
        for i in range(1800):
            obj = r.choice("水杯 书包 雨伞 苹果 手表 牛奶 毛巾 口罩".split())
            add("我买了什么？",f"上轮用户说买了{obj}。",obj,[dict(role="user",content=f"我买了{obj}。"),dict(role="assistant",content="好的。")])
        for _,q,w,a in train[:32000]: add(q,w,a)
        bucket(0)
    else:
        for n,count in [(5,300),(10,300),(16,300),(22,600),(24,600)]:
            start = len(rows)
            for _ in range(count): add(*audit(r,n))
            for _,q,w,a in r.sample(train,800): add(q,w,a)
            print(n,len(sp.encode(audit(r,n)[1])))
            bucket(start)
    return rows,batches

def run(mode,start,count):
    assert mode in ("short","long")
    base = BASE if mode=="short" else B/"chat_r2_short/chat_model.pt"
    out = B/("chat_r2_"+mode)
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
        opt.param_groups[0]["lr"] = (9e-5 if mode=="short" else 5e-5)*min(p/.04,1)*(.55+.45*math.cos(math.pi*p))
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
