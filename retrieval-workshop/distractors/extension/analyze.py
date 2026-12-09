"""Analyze the fixed-size extension together with the original 24 paired prompts."""
from pathlib import Path
from collections import Counter
import re, hashlib, json
import numpy as np
import pandas as pd

ext = Path(__file__).resolve().parent
rows=[]
seen=set()
for folder,offset,n in [(ext.parent,0,24),(ext,24,168)]:
    prompts=json.loads((folder/'prompts.json').read_text())
    assert len(prompts)==n
    for p in prompts:
        assert p['prompt'] not in seen
        seen.add(p['prompt'])
    for model in ['ouro','qwen']:
        records=[json.loads(s) for s in (folder/(model+'.jsonl')).read_text().splitlines()]
        for r in records:
            if model=='ouro' and not (r['loops']==r['ffn'] and r['loops'] in (1,4)): continue
            i=r['item'];p=prompts[i];gold=set(p['answers']);decoys=set(p['meta']['distractors'])
            if model=='qwen': assert r['prompt_sha256']==hashlib.sha256(p['prompt'].encode()).hexdigest()
            line=next((s for s in r['answer'].splitlines() if s.strip()),'')
            def extract(s):
                words=set(re.findall(r'(?<![A-Za-z0-9_])[A-Za-z]{5}(?![A-Za-z0-9_])',s.upper()))
                return len(words&gold),int(bool(words&decoys))
            hit,wrong=extract(line);fh,fw=extract(r['answer'])
            rows.append(dict(item=i+offset,model=model,passes=r.get('loops',1),rank=p['meta']['target_root_rank'],tokens=r.get('tokens',514),target_names=hit,wrong_chain=wrong,full_names=fh,full_wrong=fw,score=hit*(1-wrong)/4))
data=pd.DataFrame(rows).sort_values(['model','passes','item'])
assert len(data)==576 and not data.duplicated(['model','passes','item']).any()
data.to_csv(ext/'expanded-scores.csv',index=False)
def signflip(delta):
    counts=Counter({0:1})
    for v in abs(np.rint(delta[delta!=0]*4).astype(int)):
        new=Counter()
        for k,ct in counts.items():
            new[k+v]+=ct
            new[k-v]+=ct
        counts=new
    return sum(ct for k,ct in counts.items() if abs(k)>=abs(round(delta.sum()*4)))/sum(counts.values())
def report(frame):
    pivot=frame.pivot(index='item',columns=['model','passes'],values='score')
    ranks=frame.drop_duplicates('item').set_index('item').loc[pivot.index,'rank'].to_numpy()
    rng=np.random.default_rng(980342)
    draws=np.concatenate([rng.choice(ids,(20000,len(ids))) for k in [1,2,3] if len(ids:=np.flatnonzero(ranks==k))],axis=1)
    def interval(v):return [round(x,4) for x in 100*np.quantile(v[draws].mean(1),[.025,.975])]
    for key,col in pivot.items(): print(key,100*col.mean(),interval(col.to_numpy()))
    for passes in [1,4]:
        d=(pivot['ouro',passes]-pivot['qwen',1]).to_numpy()
        print('Ouro minus Qwen',passes,100*d.mean(),interval(d),signflip(d), 'wins ties losses',int(sum(d>0)),int(sum(d==0)),int(sum(d<0)))
for label,f in [('combined',data),('fresh',data[data.item>=24])]:
    print(label);report(f)
print(data.groupby(['model','passes'])[['target_names','wrong_chain']].mean())
q=data.query("model=='qwen'");t=q.tokens
print('Qwen cost mean, token range', (28*(2*t*(2*2048*3072+3*2048*6144)+4096*t*(t+1))/1e12).mean(),t.min(),t.max())
