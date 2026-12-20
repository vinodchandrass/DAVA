"""D-A07.4B/C: restricted finite ancestry-family replay, not full V3.1.
Run from DAVA root. Reuses D-A07.3 stance cache; no LLM calls.
"""
import argparse, hashlib, json, itertools
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
COST=.005
LABELS=('REFUTED','SUPPORTED','NEUTRAL','INVALID')
def risk(p): return min(p,9*(1-p),.3)
def decision(p): return int(np.argmin([p,9*(1-p),.3]))
def partitions(n):
    if n==0: yield (); return
    for p in partitions(n-1):
        for k in range(max(p,default=-1)+2): yield p+(k,)
P=list(partitions(4))
def canonical(x):
    d={};return tuple(d.setdefault(v,len(d)) for v in x)
def read(p): return [json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def load(src,split,cache,mock):
    obs=read(src/f'{split}_observations.jsonl'); gt={g['id']:g for g in read(src/f'{split}_ground_truth.jsonl')}; rows=[]
    for o in obs:
        g=gt[o['id']]; mp={z['source_id']:z['original_evidence_index'] for z in g['labels']}; reports=o['reports']; ix=[mp[r['source_id']] for r in reports]; texts=[r['text'] for r in reports]
        if mock: ss=[LABELS[int(hashlib.sha256(t.encode()).hexdigest(),16)%4] for t in texts]
        else:
            z=json.loads((cache/(g['claim_id']+'.json')).read_text(encoding='utf8')); assert z['id']==g['claim_id']; ss=[str(z['stances'][i]).upper() for i in ix]
        rows.append((g['claim_id'],g['structure'],int(g['truth']),canonical(ix),texts,ss))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,default=ROOT/'results/D-A07-4A');ap.add_argument('--cache',type=Path,default=ROOT/'results/D-A07-3-A08/cache');ap.add_argument('--output',type=Path,default=ROOT/'results/D-A07-4BC');ap.add_argument('--mock',action='store_true');a=ap.parse_args();out=a.output
    if a.mock and out==ROOT/'results/D-A07-4BC': raise ValueError('Use separate --output for mock')
    m=json.loads((a.source/'manifest.json').read_text());assert all(hashlib.sha256((a.source/k).read_bytes()).hexdigest()==v for k,v in m['files'].items())
    cal=load(a.source,'calibration',a.cache,a.mock); test=load(a.source,'heldout',a.cache,a.mock);assert not {r[0] for r in cal}&{r[0] for r in test}
    labs=sorted({s for r in cal for s in r[5]}); assert set(s for r in test for s in r[5])<=set(labs)
    # One calibration scenario per claim for channel fitting, one observation per generated family.
    counts=np.ones((2,len(labs))); prior=np.ones(2);seen=set(); weights=np.ones(len(P))
    for cid,st,y,p,tx,ss in cal:
        weights[P.index(p)]+=1
        if cid in seen: continue
        seen.add(cid);prior[y]+=1
        for k in set(p): counts[y,labs.index(ss[p.index(k)])]+=1
    ch=counts/counts.sum(1,keepdims=True);prior/=prior.sum();weights/=weights.sum()
    # Enumerate joint latent truth, family partition and family stance assignments.
    states=[]; w=[]
    for p,pw in zip(P,weights):
        for y in (0,1):
            for s in itertools.product(range(len(labs)),repeat=max(p)+1):
                states.append((y,p,tuple(s[k] for k in p)));w.append(pw*prior[y]*np.prod([ch[y,k] for k in s]))
    w=np.array(w);ys=np.array([s[0] for s in states]);pairs=list(itertools.combinations(range(4),2)); outcomes=np.array([list(s[2])+[int(s[1][i]==s[1][j]) for i,j in pairs] for s in states]); masks=[[outcomes[:,k]==v for v in range(len(labs) if k<4 else 2)] for k in range(10)]
    def planner(init,allowed,h):
        @lru_cache(None)
        def solve(hist,h):
            b=init.copy()
            for k,v in hist:b*=masks[k][v]
            z=b.sum()
            if z<=0:return 0.,-1
            b/=z;best=(risk(float(b@ys)),-1)
            if h:
                used={k for k,v in hist}
                for k in allowed:
                    if k in used:continue
                    val=COST
                    for v,mask in enumerate(masks[k]):
                        q=b@mask
                        if q>1e-14:val+=q*solve(tuple(sorted(hist+((k,v),))),h-1)[0]
                    if val<best[0]-1e-10:best=(val,k)
            return best
        return solve
    rows=[]; planners={}
    for cid,st,y,p,tx,ss in test:
        actual=[labs.index(s) for s in ss]+[int(p[i]==p[j]) for i,j in pairs]
        for budget in (1,2,3):
            for mode in ('independent','dedup','static','factual','structural','joint_greedy','joint_lookahead','oracle'):
                hist=();calls=0;sc=0;seen_text=set();b=w.copy()
                # Common initial factual observation, free for all policies.
                hist=((0,actual[0]),);seen_text.add(tx[0]);b*=masks[0][actual[0]]
                if mode=='oracle':b*=np.array([s[1]==p for s in states])
                init=b.copy(); allowed=tuple(range(4,10)) if mode=='structural' else tuple(range(10)) if mode.startswith('joint') else tuple(range(4))
                key=(actual[0],allowed,p if mode=='oracle' else None)
                if mode not in ('independent','dedup','static') and key not in planners: planners[key]=planner(init,allowed,budget)
                solve=planners.get(key)
                used={0}; posterior=prior.copy();posterior*=ch[:,actual[0]];posterior/=posterior.sum()
                for t in range(budget):
                    if mode=='static':break
                    if mode in ('independent','dedup'):k=next((i for i in range(4) if i not in used),-1)
                    else:k=solve(hist,1 if mode=='joint_greedy' else budget-t)[1]
                    if k<0:break
                    used.add(k);calls+=1;sc+=int(k>=4);v=actual[k];hist=tuple(sorted(hist+((k,v),)));b*=masks[k][v]
                    if k<4 and (mode!='dedup' or tx[k] not in seen_text):posterior*=ch[:,v];posterior/=posterior.sum();seen_text.add(tx[k])
                pp=float(posterior[1]) if mode in ('independent','dedup') else float(b@ys/b.sum());d=decision(pp)
                rows.append(dict(claim_id=cid,structure=st,policy=mode,budget=budget,truth=y,posterior=pp,decision=d,loss=[y,9*(1-y),.3][d]+COST*calls,brier=(pp-y)**2,calls=calls,structural_calls=sc))
    df=pd.DataFrame(rows);assert len(df)==len(test)*24 and (df.calls<=df.budget).all();out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'policy_grid.csv',index=False);metrics=df.groupby(['budget','policy'])[['loss','brier','calls','structural_calls']].mean();metrics.to_csv(out/'metrics.csv');rng=np.random.default_rng(20261219);comp=[]
    for budget in (1,2,3):
        z=df[df.budget==budget].groupby(['claim_id','policy']).loss.mean().unstack();ix=rng.integers(len(z),size=(5000,len(z)))
        for mode in z:
            delta=(z.factual-z[mode]).to_numpy();comp.append(dict(budget=budget,policy=mode,gain=float(delta.mean()),ci95=np.quantile(delta[ix].mean(1),[.025,.975]).tolist()))
    summary=dict(status='PASS execution',mock=a.mock,rows=len(df),claims=df.claim_id.nunique(),comparisons=comp,full_DAVA=False,local_certificate=False,controlled_family_replay=True,oracle_privileged=True,initial_report_free=True,root_independence_working_assumption=True,cache_replay_not_live=True);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(metrics.to_string());print('PASS execution',out)
if __name__=='__main__':main()
