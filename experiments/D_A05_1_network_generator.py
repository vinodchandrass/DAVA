import json, gzip, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
ROOT=Path('results/D-A05-1'); ROOT.mkdir(parents=True,exist_ok=True)
SIZES=(5,10,20,50); TYPES=('independent','chain','star','clustered','hierarchical','mixed')
def graph(n,t,rng):
    p=[]
    for i in range(n):
        if i==0 or t=='independent': a=[]
        elif t=='chain': a=[i-1]
        elif t=='star': a=[0]
        elif t=='clustered': a=[] if i%5==0 else [i-i%5]
        elif t=='hierarchical': a=[(i-1)//2]
        else: a=sorted(rng.choice(i,size=int(rng.integers(0,min(3,i)+1)),replace=False).tolist())
        p.append(a)
    return p

def probability(y,x,p,r,g,w,i):
    q=r[i] if y else 1-r[i]
    return q if not p[i] else g[i]*q+(1-g[i])*sum(v*x[j] for j,v in zip(p[i],w[i]))

def posterior(x,p,r,g,w):
    ll=[]
    for y in (0,1):
        q=np.array([probability(y,x,p,r,g,w,i) for i in range(len(x))]); z=np.where(np.array(x)==1,q,1-q)
        with np.errstate(divide='ignore'): ll.append(np.log(z).sum())
    return float(np.exp(ll[1]-logsumexp(ll)))

def validate():
    for n in (2,3,5):
        p=[[]]+[[0] for _ in range(n-1)]; r=[.8]*n; w=[[]]+[[1.]]*(n-1)
        assert abs(posterior([1]*n,p,r,[1.]+[0.]*(n-1),w)-.8)<1e-12
        assert abs(posterior([1]*n,p,r,[1.]*n,w)-.8**n/(.8**n+.2**n))<1e-12
        g=[1.]+[.4]*(n-1)
        for y in (0,1):
            total=0.
            for x in itertools.product((0,1),repeat=n):
                q=[probability(y,x,p,r,g,w,i) for i in range(n)]
                total+=np.prod([v if z else 1-v for z,v in zip(x,q)])
            assert abs(total-1)<1e-12
    assert abs(probability(1,[0,1,0],[[],[],[0,1]],[.8]*3,[1,1,.25],[[],[],[.3,.7]],2)-.725)<1e-12

def main():
    validate(); counts={}; seen=set(); records=[]
    for split,seed,reps in [('development',20261219,50),('calibration',20261220,50),('test',20261221,100)]:
        rng=np.random.default_rng(seed); counts[split]=0
        with gzip.open(ROOT/f'{split}_observations.jsonl.gz','wt',encoding='utf8') as obs,gzip.open(ROOT/f'{split}_ground_truth.jsonl.gz','wt',encoding='utf8') as truth:
            for n in SIZES:
                for t in TYPES:
                    for k in range(reps):
                        p=graph(n,t,rng); r=rng.uniform(.55,.95,n).tolist(); g=[float(rng.uniform(.05,.8)) if a else 1. for a in p]; w=[rng.dirichlet(np.ones(len(a))).tolist() if a else [] for a in p]
                        y=int(rng.integers(2)); x=[]
                        for i in range(n):
                            assert all(0<=j<i for j in p[i]); q=probability(y,x,p,r,g,w,i); assert 0<=q<=1; x.append(int(rng.random()<q))
                        key=f'{split}-{n}-{t}-{k:03d}'; fingerprint=hashlib.sha256(json.dumps([p,r,g,w]).encode()).hexdigest(); assert fingerprint not in seen; seen.add(fingerprint)
                        oracle=posterior(x,p,r,g,w); naive=posterior(x,[[] for _ in x],r,[1.]*n,[[] for _ in x]); assert 0<=oracle<=1
                        obs.write(json.dumps(dict(id=key,n=n,evidence=x,source_reliability=r))+'\n'); truth.write(json.dumps(dict(id=key,structure=t,truth=y,parents=p,innovation=g,weights=w,oracle_posterior=oracle))+'\n')
                        records.append((split,n,t,y,oracle,naive)); counts[split]+=1
        print(split,counts[split],flush=True)
    import pandas as pd
    df=pd.DataFrame(records,columns=['split','n','structure','truth','oracle','naive']); df['oracle_brier']=(df.oracle-df.truth)**2; df['naive_brier']=(df.naive-df.truth)**2
    df.to_csv(ROOT/'reference_predictions.csv.gz',index=False); summary=df.groupby(['split','n','structure'])[['oracle_brier','naive_brier']].mean(); summary.to_csv(ROOT/'reference_summary.csv'); print(summary.loc['test'].to_string())
    result=dict(status='PASS',episodes=len(df),splits=counts,unique_parameterized_networks=len(seen),analytic_checks=True,known_graph_inference=True,hidden_graph_inference=False,policy_evaluation=False,topology_disjoint=False)
    assert len(df)==4800; (ROOT/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2)); print('D-A05.1: PASS')
if __name__=='__main__': main()
