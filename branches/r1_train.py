import json, math, random, sys, time
from pathlib import Path
import torch
from common_branch import load_base, load_sp, rope_cache
from train_chat import Builder, collate, masked_loss, IM_END
from r1_data import dataset

B = Path("branches")
BASE = B/"chat_v2_1/chat_model.pt"

def prepare(mode,sp):
    train,test = dataset()
    banned = {q for _,q,_,_ in test}
    b = Builder(sp,512,320)
    rng = random.Random(603)
    rows = []
    for _,q,why,ans in train:
        text = (why if mode=="short" else "")+"答案："+ans+"。"
        ex, = b.make(dict(messages=[dict(role="user",content=q),dict(role="assistant",content=text)]))
        ids,lab = ex
        target = sp.encode(text)+[IM_END]
        assert lab[-len(target):].tolist()==target and (lab[:-len(target)]==-100).all()
        rows.append(ex)
    groups = [list(range(len(rows)))]
    with open(B/"data/chat_v2_1_train.jsonl",encoding="utf8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["src"]=="arithmetic" or any(m["content"] in banned for m in rec["messages"]): continue
            if rec["src"]=="identity_aug" and rng.random()>.19: continue
            options = [ex for ex in b.make(rec) if len(ex[0])<=256]
            if options: rows.append(rng.choice(options))
    replay = list(range(len(train),len(rows)))
    for lo,hi in [(0,80),(80,160),(160,256)]:
        groups.append([i for i in replay if lo<len(rows[i][0])<=hi])
    batches = []
    for group,size in zip(groups,[80,64,32,20]):
        rng.shuffle(group)
        batches.extend(group[i:i+size] for i in range(0,len(group),size))
    rng.shuffle(batches)
    return rows,batches

def run(mode,start,count,*,builder=prepare,base=BASE):
    assert mode in ("direct","short") or builder is not prepare
    out = B/("chat_r1_"+mode)
    out.mkdir(exist_ok=True)
    torch.manual_seed(601)
    rows,batches = builder(mode,load_sp())
    end = min(start+count,len(batches))
    assert start<end
    dest = out/("chat_model.pt" if end==len(batches) else f"step_{end}.pt")
    assert not dest.exists(),dest
    m,ck = load_base(out/f"step_{start}.pt" if start else base)
    theta = ck["rope_theta"]
    opt = torch.optim.AdamW(m.parameters(),lr=3e-5,betas=(.9,.95),fused=True)
    if start:
        assert ck["step"]==start and ck["mode"]==mode
        opt.load_state_dict(ck.pop("optimizer"))
    del ck
    cos,sin = rope_cache(512,64,"cuda",theta)
    m.train()
    print(mode,len(rows),len(batches),theta,"total/supervised",sum(len(x) for x,y in rows),sum(int((y!=-100).sum()) for x,y in rows))
    t = time.monotonic()
    tokens = 0
    for i in range(start,end):
        p = (i+1)/len(batches)
        opt.param_groups[0]["lr"] = 3e-5*min(p/.04,1)*(.55+.45*math.cos(math.pi*p))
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
    state = dict(model=m.state_dict(),config=m.cfg,step=end,mode=mode,rope_theta=theta)
    if end<len(batches): state["optimizer"] = opt.state_dict()
    with dest.open("xb") as f: torch.save(state,f)
    print(dest)

if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
