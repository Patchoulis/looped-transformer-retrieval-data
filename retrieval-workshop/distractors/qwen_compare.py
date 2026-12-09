from pathlib import Path
from collections import Counter
import hashlib,json,re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
prompts=json.loads((root/'prompts.json').read_text())
qwen=[json.loads(s) for s in (root/'qwen.jsonl').read_text().splitlines()]
ouro=[json.loads(s) for s in (root/'ouro.jsonl').read_text().splitlines()]
metrics=['clean','recall','wrong','exact','clean_full']
def score(answer,p):
    gold=set(p['answers'])
    decoys=set(p['meta']['distractors'])
    def window(text):
        words=set(re.findall(r'(?<![A-Za-z0-9_])[A-Za-z]{5}(?![A-Za-z0-9_])',text.upper()))
        wrong=bool(words & decoys)
        recall=len(words&gold)/len(gold)
        return [0 if wrong else recall,recall,int(wrong),int(recall==1 and not wrong)]
    return window(next((s for s in answer.splitlines() if s.strip()),''))+window(answer)[:1]
ranks=np.array([p['meta']['target_root_rank'] for p in prompts])
rng=np.random.default_rng(980342)
draw=np.concatenate([rng.choice(np.where(ranks==k)[0],(20000,8)) for k in [1,2,3]],axis=1)
def values(data):
    data=sorted(data,key=lambda r:r['item'])
    assert [r['item'] for r in data]==list(range(24))
    return np.array([score(r['answer'],p) for r,p in zip(data,prompts)])
b=values(qwen)
conditions={}
for passes in (1,4):
    a=values([r for r in ouro if r["loops"]==r["ffn"]==passes])
    conditions[passes]=a
    prev=pd.read_csv(root/'item-scores.csv').query("model=='Ouro' and A==@passes and F==@passes").sort_values('item')
    assert np.array_equal(a,prev[metrics])
    assert all(r['prompt_sha256']==hashlib.sha256(prompts[r['item']]['prompt'].encode()).hexdigest() for r in qwen)
    rows=[]
    for i,metric in enumerate(metrics):
        diff=b[:,i]-a[:,i]
        counts=Counter({0:1})
        for w in np.abs(np.rint(4*diff[diff!=0])).astype(int):
            nxt=Counter()
            for k,n in counts.items():
                nxt[k+w]+=n
                nxt[k-w]+=n
            counts=nxt
        p=sum(n for k,n in counts.items() if abs(k)>=abs(round(4*sum(diff))))/sum(counts.values())
        lo,hi=100*np.quantile(diff[draw].mean(axis=1),[.025,.975])
        rows.append(dict(metric=metric,ouro=100*a[:,i].mean(),qwen=100*b[:,i].mean(),diff=100*diff.mean(),lo=lo,hi=hi,w=int(sum(diff>0)),t=int(sum(diff==0)),l=int(sum(diff<0)),p=p))
    df=pd.DataFrame(rows)
    idx=df.iloc[1:].p.sort_values().index
    df['adjusted']=df.p
    df.loc[idx,'adjusted']=np.minimum(1,np.maximum.accumulate(df.loc[idx,'p']*np.arange(4,0,-1)))
    filename='qwen-ouro-paired.csv' if passes==4 else 'qwen-ouro-one-pass-paired.csv'
    df.to_csv(root/filename,index=False)
    print(passes,df.to_string(index=False))

def cost(t,l,k,m):
    return l*(2*t*(2*2048*(2048+k)+3*2048*m)+4096*t*(t+1))/1e12
fig,ax=plt.subplots(figsize=(5.7,3.15),layout='constrained')
for label,arr,ts,l,k,m,c in [('Qwen',b,np.array([r['tokens'] for r in qwen]),28,1024,6144,'#663c90'),('Ouro (1 pass)',conditions[1],np.full(24,514),24,2048,5632,'#247962'),('Ouro (4 passes)',conditions[4],np.full(24,514),96,2048,5632,'#17647c')]:
    x=cost(ts,l,k,m)
    y=100*arr[:,0].mean()
    lo,hi=100*np.quantile(arr[draw,0].mean(axis=1),[.025,.975])
    print(label,'tokens',min(ts),max(ts),'TFLOPs',min(x),x.mean(),max(x),'score CI',lo,hi)
    ax.errorbar(x.mean(),y,xerr=[[x.mean()-x.min()],[x.max()-x.mean()]],yerr=[[y-lo],[hi-y]],fmt='o',capsize=4,color=c)
    ax.annotate(label,(x.mean(),y),xytext=(12,10) if label=='Qwen' else ((-6,18) if label=='Ouro (1 pass)' else (-8,0)),textcoords='offset points',ha='left' if label=='Qwen' else 'right',va='center',color=c)
ax.set(xlim=(0,6),ylim=(-4,104),xlabel='Estimated prefill TFLOPs per prompt',ylabel='Wrong-chain-penalized recall (%)')
ax.grid(alpha=.2)
ax.spines[['top','right']].set_visible(False)
fig.savefig(root/'qwen-ouro-distractor-flops.png',dpi=180)
print(df.to_string(index=False))
