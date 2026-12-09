"""Full-completion LongBench QA F1 and paired question-level inference."""
from collections import Counter
from itertools import product
import csv
import json
from pathlib import Path
import re
import string
import numpy as np

out = Path(__file__).resolve().parent
def words(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()

def f1(pred, ref):
    a,b = words(pred),words(ref)
    common = sum((Counter(a) & Counter(b)).values())
    return 2*common/(len(a)+len(b)) if common else 0.

def save(name, rows):
    with (out/name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

groups = {}
costs = {}
items = []
for line in (out/"predictions.jsonl").read_text(encoding="utf8").splitlines():
    row = json.loads(line)
    model,depth,t = row["model"],row["passes"],row["input_tokens"]
    layers,ffn,kv = (24,5632,2048) if model == "Ouro" else (28,6144,1024)
    flops = layers*depth*(2*t*(2*2048*(2048+kv)+3*2048*ffn)+2*2048*t*(t+1))/1e12
    key = f"{model}-{depth}"
    group = groups.setdefault(key,{})
    assert row["id"] not in group
    group[row["id"]] = 100*max(f1(row["answer"],ref) for ref in row["gold"])
    costs.setdefault(key,[]).append(flops)
    exact = any(words(row["answer"]) == words(ref) for ref in row["gold"])
    # Post hoc sensitivity: remove a standalone leading role line from any model.
    stripped = re.sub(r"^\s*assistant[ \t]*\r?\n","",row["answer"],count=1,flags=re.I)
    items.append(dict(id=row["id"],setting=key,input_tokens=t,TFLOPs=flops,F1=group[row["id"]],exact=exact,
                      role_line_removed=stripped!=row["answer"],
                      stripped_F1=100*max(f1(stripped,ref) for ref in row["gold"]),
                      stripped_exact=any(words(stripped)==words(ref) for ref in row["gold"])))
ids = sorted(groups["Qwen-1"])
assert len(ids)==13 and all(set(g)==set(ids) for g in groups.values())
arrays = {k:np.array([v[i] for i in ids]) for k,v in groups.items()}
draws = np.random.default_rng(614278).integers(len(ids),size=(20000,len(ids)))
def describe(x):
    lo,hi = np.quantile(x[draws].mean(axis=1),[.025,.975])
    return dict(mean=x.mean(),low=lo,high=hi)
summary = []
for k,v in arrays.items():
    condition = [r for r in items if r["setting"]==k]
    summary.append(dict(setting=k,mean_TFLOPs=np.mean(costs[k]),exact=sum(r["exact"] for r in condition),
                        removed=sum(r["role_line_removed"] for r in condition),
                        stripped_F1=np.mean([r["stripped_F1"] for r in condition]),
                        stripped_exact=sum(r["stripped_exact"] for r in condition),**describe(v)))
comparisons = []
for a,b in [('Ouro-1','Qwen-1'),('Ouro-4','Qwen-1'),('Ouro-4','Ouro-3'),('Ouro-5','Ouro-4')]:
    diff = arrays[a]-arrays[b]
    nz = diff[diff!=0]
    signs = np.array(list(product([-1.,1.],repeat=len(nz))))
    p = np.mean(np.abs(signs@nz)>=abs(diff.sum())-1e-10)
    comparisons.append(dict(first=a,second=b,**describe(diff),wins=sum(diff>0),ties=sum(diff==0),
                            losses=sum(diff<0),p=p))
last = 0
for j,row in enumerate(sorted(comparisons,key=lambda r:r['p'])):
    last = min(1.,max(last,(len(comparisons)-j)*row['p']))
    row['holm_p'] = last
save('scores.csv',items)
save('summary.csv',summary)
save('contrasts.csv',comparisons)
print(summary, comparisons)
