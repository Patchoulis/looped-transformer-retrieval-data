"""Pair the original single-chain task with the competing-chain pilot by target identity."""
from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
pilot = root / 'distractors'
prompts = json.loads((root / 'prompts.json').read_text())
mixed = json.loads((pilot / 'prompts.json').read_text())
targets = [sorted(p['answers']) for p in prompts]
assert targets == [sorted(p['answers']) for p in mixed]
# Checked against the first 24 original 512-token records, sorted by example index.
assert hashlib.sha256(json.dumps(targets,separators=(',',':')).encode()).hexdigest() == '8ca61ad71aea8899b99ff988900274098c016d2dd1a0ad86607cdf008d8b4638'
original = pd.read_csv(root.parent / 'experiment-audit/retrieval_scores.csv').query('context == 512 and example < 24')
orig_ouro = original.pivot(index='example', columns='loops',values='score')
expanded = pd.read_csv(pilot / 'extension/expanded-scores.csv')
rows = []
def add(item,model,passes,task,value):
    rows.append(dict(item=item,model=model,passes=passes,task=task,recall=value))
for i in range(24):
    for p in [1,4,5]: add(i,'Ouro',p,'single',orig_ouro.loc[i,p])
    # All 20 original Qwen observations were verified in Kaggle run 378449197.
    if i<20: add(i,'Qwen',1,'single',1.)
for task,folder in [('single',root),('competing',pilot)]:
    for model in (['Nanbeige'] if task=='single' else ['Ouro','Qwen','Nanbeige']):
        for line in (folder / (model.lower()+'.jsonl')).read_text().splitlines():
            r=json.loads(line);p=r.get('loops',1)
            if p!=r.get('ffn',1) or p not in {'Nanbeige':[2,3],'Ouro':[1,4,5],'Qwen':[1]}[model]:continue
            answer=next((s.lower() for s in r['answer'].splitlines() if s.strip()),'')
            score=sum(n.lower() in answer for n in targets[r['item']])/4
            add(r['item'],model,p,task,score)
items=pd.DataFrame(rows)
items.to_csv(root/'matched-task-scores.csv',index=False)
wide=items.pivot(index='item',columns=['task','model','passes'],values='recall')
def paired_p(d):
    weights=np.rint(d*4).astype(int)
    counts=Counter({0:1})
    for w in weights[weights!=0]:
        nxt=Counter()
        for k,c in counts.items():
            nxt[k+w]+=c
            nxt[k-w]+=c
        counts=nxt
    return sum(c for k,c in counts.items() if abs(k)>=abs(weights.sum()))/sum(counts.values())
out=[]
for label,(ma,pa),(mb,pb),n in [('Ouro4 minus Qwen',('Ouro',4),('Qwen',1),20),('Ouro5 minus Ouro4',('Ouro',5),('Ouro',4),24),('Nanbeige3 minus Nanbeige2',('Nanbeige',3),('Nanbeige',2),24)]:
    contrasts=[]
    for task in ['single','competing']:
        a=wide[task,ma,pa].iloc[:n].to_numpy();b=wide[task,mb,pb].iloc[:n].to_numpy()
        assert np.isfinite(a+b).all()
        contrasts.append(a-b)
        print(label,task,'model means',100*a.mean(),100*b.mean())
    d=contrasts[1]-contrasts[0]
    draw=np.random.default_rng(20261209).integers(0,n,size=(50000,n))
    lo,hi=100*np.quantile(d[draw].mean(1),[.025,.975])
    out.append(dict(contrast=label,n=n,single=100*contrasts[0].mean(),competing=100*contrasts[1].mean(),change=100*d.mean(),lo=lo,hi=hi,p=paired_p(d)))
df=pd.DataFrame(out);ix=df.p.sort_values().index
df.loc[ix,'holm']=np.minimum(1,np.maximum.accumulate(df.loc[ix,'p']*np.arange(3,0,-1)))
df.to_csv(root/'matched-task-contrasts.csv',index=False)
print(df.to_string(index=False))
sub=expanded.query("item<20 and (model=='qwen' or passes==4)")
print('same 20 penalized scores',sub.groupby('model').score.mean().to_dict())
print('192 unpenalized scores',expanded.groupby(['model','passes']).target_names.mean().div(4).to_dict())
