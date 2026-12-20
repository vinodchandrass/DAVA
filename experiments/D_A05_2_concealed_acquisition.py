import argparse,gzip,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

def read(p):
    with gzip.open(p,'rt') as f: return [json.loads(l) for l in f]
def risk(p): return np.minimum(np.minimum(9*(1-p),p),.3)
def decision(p): return int(np.argmin([p,9*(1-p),.3])) # 0 reject,1 accept,2 abstain

def bank(graphs,n):
    gs=[g for g in graphs if len(g['parents'])==n]; k=len(gs)
    W=np.zeros((k,n,n)); I=np.array([g['innovation'] for g in gs]); S=np.zeros((k,n))
    for j,g in enumerate(gs):
        for i,(pa,w) in enumerate(zip(g['parents'],g['weights'])):
            W[j,i,pa]=w; S[j,i]=bool(pa)
    return W,I,S

def belief(x,r,B):
    W,I,S=B; copy=W@x
    copy=np.where(x==1,copy,1-copy)
    L=np.stack([I*np.where(x==y,r,1-r)+(1-I)*copy for y in (0,1)],axis=1)
    z=np.log(np.maximum(L,1e-300)).sum(axis=2); b=np.exp(z-logsumexp(z))
    return b

def channels(B):
    S=B[2]; k,n=S.shape
    F=np.broadcast_to([.2,.8],(k,2)); A=np.broadcast_to((.1+.8*S)[:,None,:],(k,2,n))
    return np.concatenate([F[:,:,None],A],axis=2)
def policy(b,C,mode,h,uniforms,truth,parents):
    b=b.copy(); used=set(); calls=0; sc=0
    for t in range(h):
        p=b[:,1].sum(); q=(b[:,:,None]*C).sum(axis=(0,1)); j=(b[:,1,None]*C[:,1,:]).sum(axis=0)
        v=risk(p)-q*risk(j/np.maximum(q,1e-15))-(1-q)*risk((p-j)/np.maximum(1-q,1e-15))
        v-=.005
        if mode=='FE': v[1:]=-np.inf
        for a in used: v[a]=-np.inf
        a=int(np.argmax(v))
        if v[a]<=1e-12: break
        if a==0: prob=.2+.6*truth
        else: prob=.1+.8*bool(parents[a-1]); used.add(a); sc+=1
        o=uniforms[t,a]<prob; b*=C[:,:,a] if o else 1-C[:,:,a]; b/=b.sum(); calls+=1
    return b[:,1].sum(),calls,sc

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='results/D-A05-1'); ap.add_argument('--output',default='results/D-A05-2'); ap.add_argument('--limit',type=int,default=0); args=ap.parse_args(); start=time.time()
    src=Path(args.input); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    dev=read(src/'development_ground_truth.jsonl.gz'); banks={n:bank(dev,n) for n in (5,10,20,50)}; cs={n:channels(B) for n,B in banks.items()}; rows=[]; rng=np.random.default_rng(20261219)
    for split in ('calibration','test'):
        obs=read(src/f'{split}_observations.jsonl.gz'); gt={g['id']:g for g in read(src/f'{split}_ground_truth.jsonl.gz')}; assert len(gt)==len(obs)
        for idx,o in enumerate(obs[:args.limit or None]):
            g=gt[o['id']]; n=o['n']; x=np.array(o['evidence']); r=np.array(o['source_reliability']); y=g['truth']; B=banks[n]; C=cs[n]; b=belief(x,r,B); assert abs(b.sum()-1)<1e-10
            u=rng.random((5,n+1)); naive=1/(1+np.exp(-np.sum((2*x-1)*np.log(r/(1-r)))))
            for h in (3,5):
                results={'naive':(naive,0,0),'hidden_static':(b[:,1].sum(),0,0),'oracle_graph':(g['oracle_posterior'],0,0)}
                for mode in ('FE','FSE'): results[mode]=policy(b,C,mode,h,u,y,g['parents'])
                for mode,(p,c,s) in results.items():
                    d=decision(p); loss=(y if d==0 else 9*(1-y) if d==1 else .3)
                    rows.append(dict(split=split,episode=idx,n=n,structure=g['structure'],horizon=h,policy=mode,posterior=p,brier=(p-y)**2,loss=loss,total_loss=loss+.005*c,calls=c,structural_calls=s,false_accept=int(d==1 and y==0),abstain=int(d==2)))
            if (idx+1)%300==0: print(split,idx+1,flush=True)
    df=pd.DataFrame(rows); assert np.isfinite(df.select_dtypes('number')).all().all(); assert (df.calls<=df.horizon).all(); df.to_csv(out/'policy_grid.csv.gz',index=False); df.groupby(['split','horizon','policy'])[['brier','loss','total_loss','calls','structural_calls','false_accept','abstain']].mean().to_csv(out/'summary.csv'); summary=dict(status='PASS',rows=len(df),development_graphs=len(dev),robust_certification=False,policy='myopic',runtime_seconds=time.time()-start); (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
