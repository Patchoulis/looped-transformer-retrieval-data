"""Convert every archived retrieval condition to analytic nominal prefill TFLOPs."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

out=Path(__file__).parent
src=pd.read_csv(out.parent/"experiment-audit/retrieval_scores.csv")
cfg=json.loads(next((Path.home()/".cache/huggingface/hub").glob("models--ByteDance--Ouro-1.4B/snapshots/574fa66*/config.json")).read_text())
d,m,layers=cfg["hidden_size"],cfg["intermediate_size"],cfg["num_hidden_layers"]
q=cfg["num_attention_heads"]*cfg["head_dim"]
kv=cfg["num_key_value_heads"]*cfg["head_dim"]
assert (d,m,layers,q,kv)==(2048,5632,24,2048,2048)
assert len(src)==5600 and not src.duplicated(["context","example","loops"]).any()
assert src.groupby(["context","loops"]).size().eq(100).all()
fig,axes=plt.subplots(4,2,figsize=(8,9.2),layout="constrained",sharey=True)
rng=np.random.default_rng(361129)
rows=[]
paired_rows=[]
subgroups=[]
for ax,(t,g) in zip(axes.flat,src.groupby("context"),strict=True):
    a=g.pivot(index="example",columns="loops",values="score")
    assert a.shape==(100,7) and a.notna().all().all()
    draws=rng.integers(100,size=(20000,100))
    ci=np.quantile(a.to_numpy()[draws].mean(axis=1)*100,[.025,.975],axis=0)
    y=a.mean().to_numpy()*100
    r=a.columns.to_numpy()
    pairs=t*(t+1)//2
    cost=layers*r*(2*t*(2*d*(q+kv)+3*d*m)+4*q*pairs)/1e12
    for k,f,mean,low,high in zip(r,cost,y,*ci,strict=True):
        rows.append(dict(model="Ouro",target_tokens=t,passes=k,prefill_TFLOPs=f,recall_pct=mean,
                         lo_pct=low,hi_pct=high,n=100))
    # Kaggle version 8 reports n=20 and mean=1.000 at each length. With four names
    # per prompt, the smallest nonzero deficit in that mean is 0.0125.
    qw=28*(2*t*(2*2048*(2048+1024)+3*2048*6144)+4*2048*pairs)/1e12
    lower=100*beta.ppf(.025,20,1)
    rows.append(dict(model="Qwen",target_tokens=t,passes=1,prefill_TFLOPs=qw,recall_pct=100.,
                     lo_pct=lower,hi_pct=100.,n=20))
    shared=a.loc[range(20)]
    delta=shared[4].to_numpy()-1
    subgroups.append(delta)
    lo,hi=100*np.quantile(delta[rng.integers(20,size=(20000,20))].mean(axis=1),[.025,.975])
    losses=int((delta<0).sum())
    paired_rows.append(dict(length=t,n=20,ouro4=100*shared[4].mean(),qwen=100.,diff=100*delta.mean(),
                            lo=lo,hi=hi,losses=losses,p=min(1,2.**(1-losses)),ouro4_TFLOPs=cost[3],qwen_TFLOPs=qw))
    ax.errorbar(cost,y,yerr=[y-ci[0],ci[1]-y],color="#17647c",marker="o",ms=4,lw=1.3,capsize=2,label="Ouro")
    ax.errorbar([qw],[100],yerr=[[100-lower],[0]],fmt="D",color="#683990",capsize=3,ms=5,label="Qwen")
    ax.grid(alpha=.22)
    ax.set_title(f"{t:,} target tokens",loc="left",fontsize=11)
    ax.set_ylim(-5,106)
    ax.set_xlabel("Estimated prefill TFLOPs / prompt",fontsize=8)
    ax.spines[["top","right"]].set_visible(False)
for ax in axes[:,0]:
    ax.set_ylabel("Name recall (%)",fontsize=8)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside upper center",ncol=2,frameon=False)
fig.savefig(out/"archive-prefill-flops.png",dpi=180,bbox_inches="tight")
pd.DataFrame(rows).to_csv(out/"archive-prefill-flops.csv",index=False)
cross=pd.DataFrame(paired_rows)
ix=cross.p.sort_values().index
cross.loc[ix,"holm"]=np.minimum(1,np.maximum.accumulate(cross.loc[ix,"p"]*np.arange(8,0,-1)))
print(cross.round(4).to_string(index=False))
d=np.concatenate(subgroups)
boot=np.mean([v[rng.integers(20,size=(20000,20))].mean(axis=1) for v in subgroups],axis=0)
print("Primary common-stage pooled",100*d.mean(),100*np.quantile(boot,[.025,.975]),(d<0).sum(),2.**(1-int((d<0).sum())))
print("Matched first-stage means by pass",src[src.example<20].groupby("loops").score.mean().mul(100).round(3).to_dict())
cross.to_csv(out/"archive-model-comparisons.csv",index=False)
