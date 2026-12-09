import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

root = Path(__file__).parent
prompts = json.loads((root/"prompts.json").read_text())
draws = np.random.default_rng(980342).integers(24, size=(20000,24))
records = []

def contrast(label, family, a, b):
    d = (b-a).to_numpy()
    counts = Counter({0:1})
    quarter_units = np.rint(4*d).astype(int)
    for v in abs(quarter_units[quarter_units != 0]):
        other = Counter()
        for total, n in counts.items():
            other[total+v] += n
            other[total-v] += n
        counts = other
    p = sum(n for total,n in counts.items() if abs(total)>=abs(quarter_units.sum()))/sum(counts.values())
    lo,hi = np.quantile(d[draws].mean(axis=1), [.025,.975])
    records.append(dict(contrast=label,family=family,change=100*d.mean(),lo=100*lo,hi=100*hi,
                        improved=int((d>0).sum()),worse=int((d<0).sum()),p=p))

for model, expected in (("ouro",8),("nanbeige",5)):
    df = pd.read_json(root/f"{model}.jsonl",lines=True)
    df["full"] = [np.mean([n.lower() in r.answer.lower() for n in prompts[r.item]["answers"]]) for r in df.itertuples()]
    if model=="ouro":
        df["ffn"]=4
    assert len(df)==24*expected and len(df.drop_duplicates(["item","loops","ffn"]))==len(df)
    print(model,df.groupby(["loops","ffn"])[["score","full"]].mean())
    for metric in ("score","full"):
        mat = df.pivot(index="item",columns=["loops","ffn"],values=metric)
        if model=="ouro":
            pairs=[((4,4),(k,4)) for k in range(1,9) if k!=4]
        else:
            pairs=[((2,2),(3,3)),((2,2),(3,2)),((2,1),(3,1)),((2,2),(2,1))]
        for a,b in pairs:
            primary = (model=="ouro" and b==(5,4) or model=="nanbeige" and (a,b)==((2,2),(3,3))) and metric=="score"
            contrast(f"{model} {a} to {b} {metric}", "primary" if primary else "secondary",mat[a],mat[b])
results=pd.DataFrame(records)
for _,g in results.groupby("family"):
    order=g.sort_values("p").index
    vals=results.loc[order,"p"].to_numpy()*np.arange(len(g),0,-1)
    results.loc[order,"holm"]=np.minimum(1,np.maximum.accumulate(vals))
results.to_csv(root/"contrasts.csv",index=False)
print(results.to_string(index=False))
