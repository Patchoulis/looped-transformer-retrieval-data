from collections import Counter
import json
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
prompts = json.loads((root/"prompts.json").read_text())
rng = np.random.default_rng(980342)
ranks=np.array([q["meta"]["target_root_rank"] for q in prompts])
strata=[np.flatnonzero(ranks==k) for k in (1,2,3)]
assert all(len(s)==8 for s in strata)
draws=np.concatenate([rng.choice(s,(20000,8),replace=True) for s in strata],axis=1)
stats = []
scores = []
for model, expected in [("Ouro",14),("Nanbeige",5)]:
    data = pd.read_json(root/f"{model.lower()}.jsonl",lines=True)
    assert len(data)==expected*24 and not data.duplicated(["item","loops","ffn"]).any()
    for r in data.itertuples():
        prompt=prompts[r.item]
        gold=set(prompt["answers"])
        decoys=set(prompt["meta"]["distractors"])
        first=next((s for s in r.answer.splitlines() if s.strip()),"")
        row=dict(model=model,item=r.item,A=r.loops,F=r.ffn)
        for window, text in [("",first),("_full",r.answer)]:
            words=set(re.findall(r"(?<![A-Za-z0-9_])[A-Za-z]{5}(?![A-Za-z0-9_])",text.upper()))
            correct=words & gold
            wrong=bool(words & decoys)
            row.update({k+window:v for k,v in dict(recall=len(correct)/4, wrong=int(wrong),
                       clean=0 if wrong else len(correct)/4, exact=int(correct==gold and not wrong)).items()})
        scores.append(row)

df=pd.DataFrame(scores)
df.to_csv(root/"item-scores.csv",index=False)
metrics=["clean","recall","wrong","exact","clean_full","recall_full","wrong_full","exact_full"]
summary=df.groupby(["model","A","F"])[metrics].mean().mul(100)
summary.to_csv(root/"means.csv")
print(summary.round(2).to_string())

def paired(model, before, after, family, metric):
    def values(key):
        return df[(df.model==model)&(df.A==key[0])&(df.F==key[1])].sort_values("item")[metric].to_numpy()
    a,b=values(before),values(after)
    assert len(a)==len(b)==24
    delta=b-a
    q=np.rint(4*delta).astype(int)
    counts=Counter({0:1})
    for weight in abs(q[q!=0]):
        nxt=Counter()
        for s,n in counts.items():
            nxt[s+weight]+=n
            nxt[s-weight]+=n
        counts=nxt
    p=sum(n for s,n in counts.items() if abs(s)>=abs(q.sum()))/sum(counts.values())
    lo,hi=100*np.quantile(delta[draws].mean(axis=1), [.025,.975])
    stats.append(dict(model=model,before=str(before),after=str(after),metric=metric,family=family,
                      diff=100*delta.mean(),lo=lo,hi=hi,wins=sum(delta>0),losses=sum(delta<0),p=p))

for model,base in [("Ouro",(4,4)),("Nanbeige",(2,2))]:
    settings=list(summary.loc[model].index)
    for dest in settings:
        if dest==base:
            continue
        for metric in ["clean","clean_full","recall","exact"]:
            primary=metric=="clean" and dest==((5,4) if model=="Ouro" else (3,3))
            paired(model,base,dest,"primary" if primary else "secondary",metric)
    if model=="Ouro":
        paired(model,(2,2),(3,3),"secondary","clean")
        paired(model,(5,4),(5,5),"secondary","clean")
    else:
        paired(model,(2,1),(3,1),"secondary","clean")
res=pd.DataFrame(stats)
for _,g in res.groupby("family"):
    ix=g.sort_values("p").index
    res.loc[ix,"holm"]=np.minimum(1,np.maximum.accumulate(res.loc[ix,"p"]*np.arange(len(ix),0,-1)))
res.to_csv(root/"paired-stats.csv",index=False)
print(res[(res.family=="primary")|((res.metric=="clean")&(res.after.isin(["(5, 5)","(3, 2)"])))].to_string(index=False))

fig,axes=plt.subplots(2,1,figsize=(7,6),layout="constrained")
for ax,model,groups in [(axes[0],"Ouro",[(lambda d:d.A==d.F,"Full passes","#aa4c20","s"),
                   (lambda d:d.F==4,"FFN fixed at 4","#126782","o")]),
                (axes[1],"Nanbeige",[(lambda d:d.A==2,"Attention fixed at 2","#aa4c20","s"),
                   (lambda d:d.A==3,"Attention fixed at 3","#126782","o")])]:
    sub=df[df.model==model]
    for mask,label,color,mark in groups:
        pts=[]
        for k,g in sub[mask(sub)].groupby("A" if model=="Ouro" else "F"):
            v=g.sort_values("item").clean.to_numpy()*100
            lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975])
            pts.append((k,v.mean(),v.mean()-lo,hi-v.mean()))
        x,y,lo,hi=np.array(pts).T
        if model=="Nanbeige":
            x=x+(-.045 if mark=="s" else .045)
        ax.errorbar(x,y,yerr=[lo,hi],color=color,marker=mark,ls="--" if mark=="s" else "-",capsize=2,label=label)
    ks=list(range(1,9 if model=="Ouro" else 4))
    ax.set(xticks=ks,ylim=(-5,105),yticks=[0,25,50,75,100],ylabel="Distractor-free recall (%)",
           xlabel="Attention passes" if model=="Ouro" else "FFN passes")
    ax.set_title(model,loc="left",fontweight="bold")
    ax.legend(loc="upper right",frameon=False,fontsize=9)
    ax.grid(axis="y",alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
fig.savefig(root/"distractor-curves.png",dpi=180,bbox_inches="tight")
