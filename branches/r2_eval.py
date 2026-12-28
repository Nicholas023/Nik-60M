import re, statistics
from r2_train import B, torch, load_base, load_sp, dataset, audit, random, json, sys, rope_cache, Builder, IM_END
from r1_eval import CHAT

@torch.inference_mode()
def generate(m,sp,qs,cos,sin,limit):
    b = Builder(sp)
    prompts = [b.pref["user"]+sp.encode(q)+[IM_END]+b.pref["assistant"] for q in qs]
    if max(map(len,prompts))+limit>8192: raise ValueError("超过8192上下文")
    lengths = torch.tensor(list(map(len,prompts)),device="cuda")
    x = torch.zeros((len(qs),max(map(len,prompts))+limit),device="cuda",dtype=torch.long)
    for i,p in enumerate(prompts): x[i,:len(p)] = torch.tensor(p,device="cuda")
    idx = torch.arange(len(qs),device="cuda")
    done = torch.zeros_like(lengths,dtype=torch.bool)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        for j in range(limit):
            h = m.tok(x[:,:x.size(1)-limit+j])
            for block in m.blocks: h = block(h,cos,sin)
            token = m.head(m.nf(h[idx,lengths+j-1])).argmax(-1)
            x[idx,lengths+j] = token
            done |= token==IM_END
            if done.all(): break
    for p,row in zip(prompts,x.tolist()):
        ids = row[len(p):len(p)+limit]
        n = ids.index(IM_END) if IM_END in ids else limit
        yield sp.decode(ids[:n]),IM_END in ids


def split(text,ended):
    if text.count("<think>")!=1 or text.count("</think>")!=1: return "",""
    match = re.fullmatch(r"\s*<think>(.+?)</think>(.+)",text,re.S)
    if match and ended and all(s.strip() for s in match.groups()):
        return tuple(s.strip() for s in match.groups())
    return "",""

def main(mode,question=None):
    sp = load_sp()
    m,ck = load_base(B/f"chat_r2_{mode}/chat_model.pt")
    m.eval()
    cache = rope_cache(ck["seq"],64,"cuda",ck["rope_theta"])
    if question:
        w,a = split(*next(generate(m,sp,[question],*cache,704)))
        if "--show" in sys.argv and w: print(w)
        print(a or "未生成完整的思考和回答。")
        return
    r = random.Random(90210)
    results = {}
    for key,items,limit,size in [("short",[x[1:] for x in dataset()[1]],160,48),("chat",[(q,"","") for q in CHAT],160,8),("audit",[audit(r,24) for _ in range(16)],640,16)]:
        lengths,answers,steps,ends,leaks = [],0,0,0,0
        for i in range(0,len(items),size):
            chunk = items[i:i+size]
            for (_,ref,ans),(raw,end) in zip(chunk,generate(m,sp,[x[0] for x in chunk],*cache,limit),strict=True):
                w,a = split(raw,end)
                ends += end
                if not w: continue
                lengths.append(len(sp.encode(w)))
                answers += a.rstrip("。") == ans
                steps += w==ref
                leaks += w in a
        results[key] = dict(total=len(items),valid=len(lengths),ended=ends,exact=answers if key!="chat" else None,trace_exact=steps if key!="chat" else None,verbatim_leak=leaks,median=statistics.median(lengths or [0]),p95=sorted(lengths or [0])[int(len(lengths)*.95)],near500=sum(440<=n<=560 for n in lengths))
        print(key,results[key])
    with open(f"eval/r2_native_{mode}.json","x") as f: json.dump(results,f,indent=2)

if __name__=="__main__":
    main(*sys.argv[1:3])
