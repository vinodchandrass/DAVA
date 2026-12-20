"""Finite-model robust rollout; fixed model per episode, nominal history policy."""
from pathlib import Path
from functools import lru_cache
import itertools, json, time, hashlib
import numpy as np
import pandas as pd
ROOT=Path.cwd(); SRC=ROOT/'results'/'D-A03-3'; OUT=ROOT/'results'/'D-A04'
PARAMS=['source_accuracy','observations','prior_shared_probability','structural_probe_accuracy','independent_evidence_accuracy','dependent_evidence_accuracy','false_acceptance_loss','abstention_loss']
ZERO=(0,)*6; TOL=1e-10

def model(x):
    r,n,g,a,i,d,cf,ca=x
    b=np.array([(1-g)*(1-r)**n,g*(1-r),(1-g)*r**n,g*r]); b/=b.sum()
    L=np.array([[1-a,1-a,a,a],[1-i,1-d,i,d],[1-a,a,1-a,a]])
    return b,L

def run(x,H,delta):
    # Finite ensemble: nominal plus all corners of four-dimensional perturbation.
    xs=[list(x)]
    for signs in itertools.product((-1,1),repeat=4):
        y=list(x)
        for j,s in zip((2,3,4,5),signs): y[j]=float(np.clip(y[j]+s*delta,.01,.99))
        xs.append(y)
    B,L=map(np.array,zip(*(model(y) for y in xs))); cf,ca=x[-2:]
    def child(c,a,o):
        z=list(c); z[2*a+o]+=1; return tuple(z)
    @lru_cache(None)
    def post(c):
        b=B.copy()
        for a in range(3):
            b*=L[:,a,:]**c[2*a+1]*(1-L[:,a,:])**c[2*a]
        return b/b.sum(axis=1,keepdims=True)
    @lru_cache(None)
    def terminal(c):
        b=post(c); p=b[:,2:].sum(axis=1); losses=np.array([p,cf*(1-p),np.full(len(B),ca)])
        # Same terminal decision in every model, chosen under nominal belief.
        return losses[np.argmin(losses[:,0])]
    def q(c,h,a,V):
        if a==-1:return terminal(c)
        p=(post(c)*L[:,a,:]).sum(axis=1)
        return (1-p)*V(child(c,a,0),h-1)+p*V(child(c,a,1),h-1)
    @lru_cache(None)
    def base(c,h):
        opts=[-1,0,1] if h else [-1]
        vals=[q(c,h,a,baseval) for a in opts]; k=int(np.argmin([v[0] for v in vals])); return opts[k],vals[k]
    def baseval(c,h):return base(c,h)[1]
    counters={m:[0,0,0] for m in ('nominal','separate','paired')}
    @lru_cache(None)
    def policy(c,h,m):
        a0,v0=base(c,h)
        if not h:return v0
        best=a0; bestgain=0.
        for a in (-1,0,1,2):
            if a==a0:continue
            v=q(c,h,a,baseval); diff=v-v0
            paired=float(diff.max()); separate=float(v.max()-v0.min())
            assert paired<=separate+TOL
            score={'nominal':float(diff[0]),'separate':separate,'paired':paired}[m]
            counters[m][0]+=1
            if score < -TOL and -diff[0]>bestgain+TOL:best=a;bestgain=-diff[0]
        counters[m][1]+=int(best!=a0); counters[m][2]+=int(best==2)
        return q(c,h,best,lambda z,t:policy(z,t,m))
    v0=baseval(ZERO,H); rows=[]
    for m in counters:
        v=policy(ZERO,H,m); diff=v-v0
        if m!='nominal':assert diff.max()<=TOL,(m,diff)
        rows.append(dict(mode=m,nominal_risk=v[0],baseline_risk=v0[0],nominal_gain=-diff[0],worst_harm=max(0.,float(diff.max())),worst_gain=-float(diff.max()),violating_models=int((diff>TOL).sum()),checks=counters[m][0],switch_states=counters[m][1],structural_states=counters[m][2]))
    return rows

def main():
    start=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((SRC/'frozen_manifest.json').read_text(encoding='utf-8-sig'))
    def verify():
        for f,d in manifest.items():assert hashlib.sha256((SRC/f).read_bytes()).hexdigest()==d
    verify(); data=pd.read_csv(SRC/'fresh_test_grid.csv.gz'); configs=data[data.horizon==2]; assert len(configs)==2000
    # Preselected random subset, not enriched by oracle gain.
    configs=configs.sample(n=400,random_state=20261223); rows=[]
    for i,r in enumerate(configs.itertuples(index=False)):
        x=tuple(getattr(r,p) for p in PARAMS)
        for h in (3,5):
            for d in (0.,.025,.05,.10):
                for v in run(x,h,d):rows.append(dict(configuration_id=r.configuration_id,horizon=h,delta=d,**v))
        if (i+1)%25==0:print(f'{i+1}/400 configurations',flush=True)
    df=pd.DataFrame(rows); assert len(df)==9600; verify()
    df.to_csv(OUT/'robust_grid.csv.gz',index=False)
    s=df.groupby(['horizon','delta','mode']).agg(mean_gain=('nominal_gain','mean'),max_harm=('worst_harm','max'),violating_models=('violating_models','sum'),switch_states=('switch_states','sum'),structural_states=('structural_states','sum'),checks=('checks','sum')).reset_index(); s.to_csv(OUT/'summary.csv',index=False); print(s.to_string(index=False))
    result=dict(status='PASS',configurations=400,evaluations=len(df),ensemble_models=17,robust_violations=int(df[df['mode']!='nominal'].violating_models.sum()),continuous_set_certified=False,certification_budget_enforced=False,runtime_seconds=time.perf_counter()-start); (OUT/'summary.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
