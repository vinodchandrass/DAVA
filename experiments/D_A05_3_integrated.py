import argparse, json, time, importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',default='results/D-A05-1'); ap.add_argument('--output',default='results/D-A05-3'); ap.add_argument('--reps',type=int,default=100); args=ap.parse_args()
    start=time.time(); here=Path(__file__).parent; gen=load(here/'D_A05_1_network_generator.py','generator'); old=load(here/'D_A05_2_concealed_acquisition.py','previous'); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    dev=old.read(Path(args.input)/'development_ground_truth.jsonl.gz'); rng=np.random.default_rng(20261223); rows=[]; checks=0
    # Fixed model ensemble: nominal and two shifts in probe accuracy and innovation.
    for n in gen.SIZES:
        B=old.bank(dev,n); W,I,S=B; models=[(B,old.channels(B))]
        for shift in (-.05,.05):
            Bm=(W,np.where(S>0,np.clip(I+shift,.01,.99),1),S); C=old.channels(Bm); C[:,0,0]=.2-shift; C[:,1,0]=.8+shift; C[:,:,1:]=np.where(S[:,None,:]>0,.9+shift,.1-shift); models.append((Bm,C))
        for typ in gen.TYPES:
            for rep in range(args.reps):
                pa=gen.graph(n,typ,rng); r=rng.uniform(.55,.95,n); inn=[rng.uniform(.05,.8) if a else 1. for a in pa]; w=[rng.dirichlet(np.ones(len(a))) if a else [] for a in pa]; y=int(rng.integers(2)); x=[]
                for i in range(n): x.append(int(rng.random()<gen.probability(y,x,pa,r,inn,w,i)))
                bs=[old.belief(np.array(x),r,bm) for bm,c in models]; cs=[c for bm,c in models]; u=rng.random((5,n+1)); cost=.005
                def update(b,c,a,o):
                    z=b*(c[:,:,a] if o else 1-c[:,:,a]); return z/z.sum()
                def terminal(b): return old.decision(b[:,1].sum())
                def loss(b,d):
                    p=b[:,1].sum(); return [p,9*(1-p),.3][d]
                def baseline(b,h):
                    # Exact factual-only finite-horizon planning under nominal model.
                    if h==0: return old.risk(b[:,1].sum()),-1
                    q=(b*cs[0][:,:,0]).sum(); v=cost+sum(prob*baseline(update(b,cs[0],0,o),h-1)[0] for o,prob in [(0,1-q),(1,q)])
                    stop=old.risk(b[:,1].sum()); return (v,0) if v<stop-1e-12 else (stop,-1)
                def continuation(b0,bm,m,h,forced=None):
                    a=baseline(b0,h)[1] if forced is None else forced
                    if a==-1: return loss(bm,terminal(b0))
                    q=(bm*cs[m][:,:,a]).sum(); return cost+sum(prob*continuation(update(b0,cs[0],a,o),update(bm,cs[m],a,o),m,h-1) for o,prob in [(0,1-q),(1,q)])
                for h in (3,5):
                    for mode in ('FE','joint_rollout','nominal','separate','paired'):
                        b=[z.copy() for z in bs]; used=set(); calls=sc=0; tic=time.perf_counter()
                        for t in range(h):
                            rem=h-t; base=baseline(b[0],rem)[1]; a=base
                            if mode!='FE':
                                # shortlist by nominal one-step value; evaluate two structural candidates with full factual continuation.
                                p=b[0][:,1].sum(); C=cs[0]; q=(b[0][:,:,None]*C).sum((0,1)); j=(b[0][:,1,None]*C[:,1,:]).sum(0); v=old.risk(p)-q*old.risk(j/np.maximum(q,1e-15))-(1-q)*old.risk((p-j)/np.maximum(1-q,1e-15)); candidates=sorted((i for i in range(1,n+1) if i not in used),key=lambda i:-v[i])[:2]
                                ref=np.array([continuation(b[0],b[m],m,rem) for m in range(3)]); best=0.
                                for k in candidates:
                                    val=np.array([continuation(b[0],b[m],m,rem,k) for m in range(3)]); paired=max(val-ref); separate=max(val)-min(ref); assert paired<=separate+1e-10
                                    score=val[0]-ref[0] if mode in ('joint_rollout','nominal') else separate if mode=='separate' else paired
                                    if score<best-1e-12: best=score; a=k
                                if a>0 and mode in ('paired','separate'): checks+=1; assert best<0
                            if a==-1: break
                            prob=.2+.6*y if a==0 else .1+.8*bool(pa[a-1]); o=int(u[t,a]<prob); b=[update(z,c,a,o) for z,c in zip(b,cs)]; calls+=1
                            if a>0: used.add(a); sc+=1
                        d=terminal(b[0]); p=b[0][:,1].sum(); realized=[y,9*(1-y),.3][d]; rows.append(dict(n=n,structure=typ,rep=rep,horizon=h,policy=mode,total_loss=realized+cost*calls,brier=(p-y)**2,calls=calls,structural_calls=sc,seconds=time.perf_counter()-tic))
            print(n,typ,'complete',flush=True)
    df=pd.DataFrame(rows); assert len(df)==24*args.reps*2*5; df.to_csv(out/'policy_grid.csv.gz',index=False); df.groupby(['horizon','policy'])[['total_loss','brier','calls','structural_calls','seconds']].mean().to_csv(out/'summary.csv'); result=dict(status='PASS',rows=len(df),certified_actions=checks,ensemble_models=3,seed=20261223,continuous_certification=False,matched_horizon_not_compute=True,runtime_seconds=time.time()-start); (out/'summary.json').write_text(json.dumps(result,indent=2)); print(result)
if __name__=='__main__': main()
