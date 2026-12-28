import json, re
import torch
from r1_train import B, BASE, Builder, load_sp, load_base, rope_cache, IM_END
from train_chat import build_examples, evaluate
from r1_data import dataset

CHAT = ["你好呀！","你是谁？","你好！简单介绍一下你自己。","我今天好累。","推荐一种早餐。","帮我写一句生日祝福。","为什么会下雨？","谢谢你，晚安。"]

@torch.inference_mode()
def generate(m,sp,qs,cos,sin):
    b = Builder(sp)
    prompts = [b.pref["user"]+sp.encode(q)+[IM_END]+b.pref["assistant"] for q in qs]
    lengths = torch.tensor(list(map(len,prompts)),device="cuda")
    x = torch.zeros((len(qs),max(map(len,prompts))+48),device="cuda",dtype=torch.long)
    for i,p in enumerate(prompts): x[i,:len(p)] = torch.tensor(p,device="cuda")
    idx = torch.arange(len(qs),device="cuda")
    done = torch.zeros_like(lengths,dtype=torch.bool)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for j in range(48):
            h = m.tok(x[:,:x.size(1)-48+j])
            for block in m.blocks: h = block(h,cos,sin)
            token = m.head(m.nf(h[idx,lengths+j-1])).argmax(-1)
            x[idx,lengths+j] = token
            done |= token==IM_END
            if done.all(): break
    for p,row in zip(prompts,x.tolist()):
        ids = row[len(p):len(p)+48]
        n = ids.index(IM_END) if IM_END in ids else 48
        yield sp.decode(ids[:n]),n

def score(text,ans):
    last = re.split("答案[:：]",text)[-1].strip().rstrip("。.!！")
    return last==ans

def main():
    sp = load_sp()
    test = dataset()[1]
    val,_ = build_examples(B/"data/chat_general_val.jsonl",Builder(sp))
    results = {}
    for mode in ["base","direct","short"]:
        path = BASE if mode=="base" else B/f"chat_r1_{mode}/chat_model.pt"
        m,ck = load_base(path)
        cos,sin = rope_cache(1024,64,"cuda",ck["rope_theta"])
        del ck
        loss,n = evaluate(m,val,cos,sin,"cuda",8,torch.autocast("cuda",dtype=torch.bfloat16),4096)
        m.eval()
        rows = []
        counts = {}
        for i in range(0,len(test),32):
            batch = test[i:i+32]
            for (k,q,why,a),(text,size) in zip(batch,generate(m,sp,[r[1] for r in batch],cos,sin)):
                hit = score(text,a) and size<48
                counts[k] = counts.get(k,0)+int(hit)
                rows.append(dict(task=k,q=q,gold=a,text=text,tokens=size,correct=hit))
        assert len(rows)==704
        stats = dict(counts=counts,total=sum(counts.values()),general_loss=loss,val_tokens=n,mean_tokens=sum(r["tokens"] for r in rows)/len(rows),truncated=sum(r["tokens"]==48 for r in rows))
        print(mode,stats)
        stats["chat"] = dict(zip(CHAT,[s for s,_ in generate(m,sp,CHAT,cos,sin)]))
        print(list(stats["chat"].values())[:4])
        results[mode] = stats
        (B/f"data/r1_{mode}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf8")
        del m
    (B/"r1_results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")

if __name__=="__main__":
    main()
