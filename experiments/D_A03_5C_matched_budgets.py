"""DAVA: per-decision planning-state caps; exact risk and simulated latency."""
from pathlib import Path
from functools import lru_cache
import ast, hashlib, json, time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path.cwd(); SRC=ROOT/'results'/'D-A03-3'; OUT=ROOT/'results'/'D-A03-5C'; FIG=ROOT/'figures'/'D-A03-5C'
BUDGETS=(15,35,70,126,210); HORIZONS=(2,3,4,5); ZERO=(0,)*6
MODES=('FE','FSE','adaptive','root'); TOL=1e-9
PARAMS=['source_accuracy','observations','prior_shared_probability','structural_probe_accuracy','independent_evidence_accuracy','dependent_evidence_accuracy','false_acceptance_loss','abstention_loss']

def load():
    source=ROOT/'experiments'/'D_A03_4_adaptive_planning.py'
    node=next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body if isinstance(n,ast.ClassDef) and n.name=='Environment')
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
    verify(); models=joblib.load(SRC/'frozen_models.joblib'); thresholds=joblib.load(SRC/'frozen_thresholds.joblib')
    coeff={}
    for h,m in models.items():
        w=m.steps[1][1].coef_[0]/m.steps[0][1].scale_; coeff[h]=(w,float(m.steps[1][1].intercept_[0]-w@m.steps[0][1].mean_))
    return coeff,thresholds

def verify():
    for name,digest in json.loads((SRC/'frozen_manifest.json').read_text(encoding='utf-8-sig')).items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest,name

def depth_for(h,k,cap):
    # Number of distinct count vectors of length 2k with total <= d.
    from math import comb
    return max(d for d in range(h+1) if comb(d+2*k,2*k)<=cap)

class Planner:
    def __init__(self,env,H,mode,cap,coeff,thresholds):
        self.env=env; self.H=H; self.mode=mode; self.cap=cap; self.coeff=coeff; self.thresholds=thresholds; self.root_gate=None
    def gate(self,c,h):
        w,b=self.coeff[h]; return float(self.env.diagnostics(self.env.posterior(c))@w+b)>=self.thresholds[('HCCS-05',h,.2)]
    def decide(self,c,h):
        if h==0: return -1,0,0,0
        screens=0
        if self.mode=='root' and self.root_gate is None:
            self.root_gate=self.gate(ZERO,self.H); screens=1
        expanded=self.mode=='FSE'
        if h>=2 and self.mode=='adaptive': expanded=self.gate(c,h); screens=1
        if h>=2 and self.mode=='root': expanded=self.root_gate
        k=3 if expanded else 2; d=depth_for(h,k,self.cap)
        @lru_cache(None)
        def posterior(x): return self.env.posterior(x)
        @lru_cache(None)
        def plan(x,left):
            best=self.env.risk(posterior(x)); a=-1
            if left:
                for j in range(k):
                    p=float(posterior(x)@self.env.likelihood[j]); v=0.
                    for o,z in ((0,1-p),(1,p)):
                        y=list(x); y[2*j+o]+=1; v+=z*plan(tuple(y),left-1)[0]
                    if v<best-1e-12: best,a=v,j
            return best,a
        _,a=plan(c,d); states=plan.cache_info().misses
        assert states<=self.cap,(states,self.cap)
        plan.cache_clear(); posterior.cache_clear()
        return a,states,screens,d

def exact(env,H,mode,cap,coeff,thresholds):
    planner=Planner(env,H,mode,cap,coeff,thresholds)
    # Root gate is constant for the entire episode; charge it once separately.
    root_screen=int(mode=='root')
    if root_screen: planner.root_gate=planner.gate(ZERO,H)
    peak=0
    @lru_cache(None)
    def visit(c,h):
        nonlocal peak
        b=env.posterior(c); a,n,s,d=planner.decide(c,h); peak=max(peak,n)
        if a<0: return np.array([env.risk(b),0.,0.,n,s,0.])
        p=float(b@env.likelihood[a]); v=np.array([0.,1.,float(a==2),n,s,0.])
        for o,z in ((0,1-p),(1,p)):
            y=list(c); y[2*a+o]+=1; v+=z*visit(tuple(y),h-1)
        return v
    v=visit(ZERO,H); v[4]+=root_screen; visit.cache_clear()
    assert v[1]<=H+TOL and v[2]<=v[1]+TOL
    return dict(risk=v[0],expected_calls=v[1],expected_structural_calls=v[2],expected_planning_states=v[3],expected_screening_calls=v[4],peak_decision_states=peak)

def trajectory(env,H,mode,cap,coeff,thresholds,latent,uniforms):
    start=time.perf_counter_ns(); planner=Planner(env,H,mode,cap,coeff,thresholds); c=ZERO; states=0; calls=0; screens=0; peak=0
    for h in range(H,0,-1):
        a,n,s,d=planner.decide(c,h); states+=n; screens+=s; peak=max(peak,n)
        if a<0: break
        o=int(uniforms[a,c[2*a]+c[2*a+1]]<env.likelihood[a,latent]); y=list(c); y[2*a+o]+=1; c=tuple(y); calls+=1
    b=env.posterior(c); p=float(b[2]+b[3]); env.risk(b)
    return dict(latency_ms=(time.perf_counter_ns()-start)/1e6,trajectory_calls=calls,trajectory_states=states,trajectory_screens=screens,trajectory_peak=peak)

def main():
    print('DAVA V1 - D-A03.5C MATCHED COMPUTATIONAL BUDGETS',flush=True); start=time.perf_counter(); coeff,thresholds=load()
    OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(SRC/'fresh_test_grid.csv.gz'); configs=data[data.horizon==2]; assert len(configs)==2000 and configs.configuration_id.is_unique
    refs=data.set_index(['configuration_id','horizon']); rng=np.random.default_rng(20261221); rows=[]; timings=[]; err=0.
    # Preselected latency subset, independent of outcomes; 2 paired trajectories per setting.
    sample=set(rng.choice(configs.configuration_id.to_numpy(),size=200,replace=False)); specs=[(m,c) for m in MODES for c in BUDGETS]
    first=Environment(tuple(configs.iloc[0][p] for p in PARAMS))
    for m,c in specs: trajectory(first,5,m,c,coeff,thresholds,0,np.full((3,5),.5))
    for i,row in enumerate(configs.itertuples(index=False)):
        cid=int(row.configuration_id); env=Environment(tuple(getattr(row,p) for p in PARAMS))
        for h in HORIZONS:
            ref=refs.loc[(cid,h)]; local={}
            for idx in rng.permutation(len(specs)):
                m,c=specs[idx]; v=exact(env,h,m,c,coeff,thresholds); local[m,c]=v
                assert v['risk']>=ref.FSE_oracle_risk-TOL
                if m=='FE' and depth_for(h,2,c)==h:
                    err=max(err,abs(v['risk']-ref.FE_oracle_risk)); assert err<TOL
                if m=='FSE' and depth_for(h,3,c)==h:
                    err=max(err,abs(v['risk']-ref.FSE_oracle_risk)); assert err<TOL
                rows.append(dict(configuration_id=cid,horizon=h,mode=m,budget=c,oracle_regret=v['risk']-ref.FSE_oracle_risk,**v))
            if cid in sample:
                for rep in range(2):
                    latent=int(rng.choice(4,p=env.posterior(ZERO))); u=rng.random((3,5))
                    for idx in rng.permutation(len(specs)):
                        m,c=specs[idx]; timings.append(dict(configuration_id=cid,horizon=h,replicate=rep,mode=m,budget=c,**trajectory(env,h,m,c,coeff,thresholds,latent,u)))
        if (i+1)%50==0: print(f'{i+1}/2000 configurations',flush=True)
    df=pd.DataFrame(rows); lat=pd.DataFrame(timings); assert len(df)==160000 and len(lat)==32000
    assert (df.peak_decision_states<=df.budget).all() and (lat.trajectory_peak<=lat.budget).all()
    df.to_csv(OUT/'policy_grid.csv.gz',index=False); lat.to_csv(OUT/'trajectory_latency.csv.gz',index=False)
    keys=['horizon','budget','mode']; metrics=['risk','oracle_regret','expected_calls','expected_structural_calls','expected_planning_states','expected_screening_calls']
    s=df.groupby(keys)[metrics].mean().reset_index(); t=lat.groupby(keys).latency_ms.agg(mean_ms='mean',median_ms='median',p95_ms=lambda x:x.quantile(.95)).reset_index(); s=s.merge(t,on=keys); s.to_csv(OUT/'horizon_summary.csv',index=False)
    wide=df.pivot(index=['configuration_id','horizon','budget'],columns='mode',values='risk'); pairs=[]
    for m in MODES[1:]:
        g=(wide.FE-wide[m]).rename('gain').reset_index()
        for (h,c),x in g.groupby(['horizon','budget']):
            z=x.gain; pairs.append(dict(horizon=h,budget=c,mode=m,mean_gain=z.mean(),improved=int((z>TOL).sum()),degraded=int((z<-TOL).sum()),tied=int((abs(z)<=TOL).sum()),max_harm=max(0.,-z.min())))
    pd.DataFrame(pairs).to_csv(OUT/'paired_comparisons.csv',index=False)
    agg=df.groupby(['budget','mode'])[metrics].mean().reset_index(); ta=lat.groupby(['budget','mode']).latency_ms.agg(mean_ms='mean',median_ms='median',p95_ms=lambda x:x.quantile(.95)).reset_index(); agg=agg.merge(ta,on=['budget','mode']); agg.to_csv(OUT/'aggregate_summary.csv',index=False)
    for h,x in s.groupby('horizon'):
        fig,ax=plt.subplots(figsize=(7,5))
        for m,z in x.groupby('mode'): ax.plot(z.mean_ms,z.risk,'o-',label=m)
        ax.set(xlabel='Mean simulated trajectory latency (ms)',ylabel='Expected terminal risk',title=f'Horizon {h}'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/f'risk_latency_H{h}.png',dpi=600); plt.close(fig)
    verify(); report=dict(status='PASS',configurations=2000,policy_evaluations=len(df),trajectory_evaluations=len(lat),budget_violations=0,maximum_oracle_recovery_error=err,frozen_integrity=True,per_decision_cap=True,diagnostics_in_state_cap=False,diagnostics_in_latency=True,external_tool_latency_included=False,runtime_seconds=time.perf_counter()-start)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)); print(agg.to_string(index=False)); print(pd.DataFrame(pairs).to_string(index=False)); print(json.dumps(report,indent=2)); print('D-A03.5C: PASS')

if __name__=='__main__': main()
