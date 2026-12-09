"""Paired audit of the completed loop experiments. Run from any directory."""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import beta, binom

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
rng = np.random.default_rng(520412)
records = []

def sign_flip(values):
    # Under exchangeability within each independent unit, a magnitude k contributes +/-k.
    # The convolution gives the exact distribution without enumerating 2**n assignments.
    vals = np.asarray(values, dtype=int)
    magnitudes, counts = np.unique(np.abs(vals[vals != 0]), return_counts=True)
    dist = np.ones(1)
    for k, n in zip(magnitudes, counts):
        kernel = np.zeros(k*n+1)
        kernel[::k] = binom.pmf(np.arange(n+1), n, 0.5)
        dist = np.convolve(dist, kernel)
    tail = (len(dist)-1-abs(vals.sum()))//2
    return min(1., 2*dist[:tail+1].sum())

def cp(k,n):
    # Two simultaneous 97.5% Clopper-Pearson intervals give >=95% joint coverage.
    return (beta.ppf(.0125,k,n-k+1) if k else 0.,
            beta.ppf(.9875,k+1,n-k) if k<n else 1.)

def audit(family, subset, a, b, frame, method):
    d = (frame[b].astype(float)-frame[a].astype(float))
    assert len(d) and not d.isna().any()
    gain, loss = int((d>0).sum()), int((d<0).sum())
    if method=='binary':
        g, l = cp(gain,len(d)), cp(loss,len(d))
        lo,hi = max(-1,g[0]-l[1]), min(1,g[1]-l[0])
        vals = d.to_numpy(dtype=int)
    else:
        if method=='world':
            group = d.groupby(level='world')
            assert group.size().nunique()==1
            vals=group.sum().to_numpy(dtype=int)
            strata=[group.mean().to_numpy()]
        else:
            vals=np.rint(4*d).astype(int)
            strata=[v.to_numpy() for _,v in d.groupby(level='context')]
        replicates=np.zeros(10000)
        for v in strata:
            outcomes,counts=np.unique(v,return_counts=True)
            draws=rng.multinomial(len(v),counts/len(v),size=len(replicates))
            replicates+=draws@outcomes
        lo,hi=np.quantile(replicates/sum(map(len,strata)), [.025,.975])
    records.append(dict(family=family,subset=subset,before=a,after=b,n_pairs=len(d),units=len(vals),
                        before_pct=100*frame[a].mean(),after_pct=100*frame[b].mean(),
                        change_pp=100*d.mean(),low_pp=100*lo,high_pp=100*hi,
                        gains=gain,losses=loss,p_raw=sign_flip(vals),method=method))

def holm(p):
    p=np.asarray(p)
    ix=np.argsort(p)
    out=np.empty(len(p))
    out[ix]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[ix]))
    return out

def pivot(path, keys):
    d=pd.read_csv(ROOT/path)
    d['setting']=np.where(d.model.str.startswith('ByteDance'),'Ouro '+d.loops.astype(str),'Qwen')
    f=d.pivot(index=keys,columns='setting',values='correct')
    assert not f.isna().any().any()
    return f

r=pd.read_csv(OUT/'retrieval_scores.csv').pivot(index=['context','example'],columns='loops',values='score')
assert r.shape==(800,7) and not r.isna().any().any()
for label,frame in [('pooled',r),*r.groupby(level='context')]:
    for a,b in combinations(r.columns,2):
        audit('Variable tracking',str(label),a,b,frame,'fractional')

v=pd.DataFrame(records)
v['holm']=holm(v.p_raw)
print(v[(v.subset=='pooled') & (((v.before==3)&(v.after==4))|((v.before==4)&(v.after==5)))].to_string(index=False))
