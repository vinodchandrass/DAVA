from pathlib import Path
from functools import lru_cache
import hashlib, json, time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Reuse the previously validated environment, without executing its experiment.
import ast
ROOT=Path.cwd()
source=ROOT/'experiments'/'D_A03_4_adaptive_planning.py'
tree=ast.parse(source.read_text(encoding='utf-8-sig'))
node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Environment')
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'))
SRC=ROOT/'results'/'D-A03-3'; OUT=ROOT/'results'/'D-A03-5B'; FIG=ROOT/'figures'/'D-A03-5B'
OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
manifest=json.loads((SRC/'frozen_manifest.json').read_text(encoding='utf-8-sig'))
def verify():
    for name,digest in manifest.items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest,name
verify()
models=joblib.load(SRC/'frozen_models.joblib'); thresholds=joblib.load(SRC/'frozen_thresholds.joblib')
coeff={h:(m.steps[1][1].coef_[0]/m.steps[0][1].scale_,float(m.steps[1][1].intercept_[0]-(m.steps[1][1].coef_[0]/m.steps[0][1].scale_)@m.steps[0][1].mean_)) for h,m in models.items()}
PARAMS=['source_accuracy','observations','prior_shared_probability','structural_probe_accuracy','independent_evidence_accuracy','dependent_evidence_accuracy','false_acceptance_loss','abstention_loss']
data=pd.read_csv(SRC/'fresh_test_grid.csv.gz'); configs=data[data.horizon==2]; assert len(configs)==2000
old=pd.read_csv(ROOT/'results'/'D-A03-4'/'adaptive_policy_grid.csv.gz').set_index(['configuration_id','horizon','policy'])
ZERO=(0,)*6; TOL=1e-9
specs={f'B{5*i+j+1:02d}':(d,mode) for i,d in enumerate((2,3)) for j,mode in enumerate(('FE','FSE','original','optimized','root'))}

def evaluate(env,H,depth,mode,audit=False):
    start=time.perf_counter_ns(); checks=[]
    @lru_cache(None)
    def posterior(c): return env.posterior(c)
    @lru_cache(None)
    def branches(c,j):
        p=float(posterior(c)@env.likelihood[j]); out=[]
        for o,z in ((0,1-p),(1,p)):
            child=list(c); child[2*j+o]+=1; out.append((z,tuple(child)))
        return tuple(out)
    @lru_cache(None)
    def plan(c,h,expanded):
        best=env.risk(posterior(c)); action=-1
        if h:
            for j in range(3 if expanded else 2):
                v=sum(z*plan(k,h-1,expanded)[0] for z,k in branches(c,j))
                if v<best-1e-12: best,action=v,j
        return best,action
    @lru_cache(None)
    def gate(c,h):
        x=env.diagnostics(posterior(c)); w,b=coeff[h]; t=thresholds[('HCCS-05',h,.2)]
        if mode=='original': s=float(models[h].decision_function(x.reshape(1,-1))[0])
        else: s=float(x@w+b)
        if audit:
            ref=float(models[h].decision_function(x.reshape(1,-1))[0]); checks.append((abs(s-ref),int((s>=t)!=(ref>=t))))
        return s>=t
    @lru_cache(None)
    def rollout(c,h):
        risk=env.risk(posterior(c))
        if not h: return risk,0.,0.,-1
        expanded=mode=='FSE' or (h>=2 and mode in ('original','optimized','root') and (gate(ZERO,H) if mode=='root' else gate(c,h)))
        _,j=plan(c,min(depth,h),expanded)
        if j<0: return risk,0.,0.,j
        children=[(z,rollout(k,h-1)) for z,k in branches(c,j)]
        return sum(z*v[0] for z,v in children),1+sum(z*v[1] for z,v in children),float(j==2)+sum(z*v[2] for z,v in children),j
    r,c,s,j=rollout(ZERO,H)
    result=dict(risk=r,expected_calls=c,expected_structural_calls=s,first_action=('STOP' if j<0 else 'FES'[j]),planning_states=plan.cache_info().misses,rollout_states=rollout.cache_info().misses,screening_calls=gate.cache_info().misses,runtime_ms=(time.perf_counter_ns()-start)/1e6,gate_checks=len(checks),max_score_error=max((x[0] for x in checks),default=0.),gate_mismatches=sum(x[1] for x in checks))
    assert 0<=s<=c+TOL and c<=H+TOL
    for f in (posterior,branches,plan,gate,rollout): f.cache_clear()
    return result

def main():
    print('DAVA V1 - D-A03.5B OPTIMIZED ADAPTIVE AND ROOT-ONLY PLANNING',flush=True)
    start=time.perf_counter(); rows=[]; rng=np.random.default_rng(20261220)
    mapping={'B01':'P03_L2_FE','B02':'P04_L2_FSE','B03':'P07_DAVA20_L2','B04':'P07_DAVA20_L2','B06':'P05_L3_FE','B07':'P06_L3_FSE','B08':'P08_DAVA20_L3','B09':'P08_DAVA20_L3'}
    for i,row in enumerate(configs.itertuples(index=False)):
        cid=int(row.configuration_id); env=Environment(tuple(getattr(row,p) for p in PARAMS))
        for h in (2,3,4,5):
            local={}
            for key in rng.permutation(list(specs)):
                d,mode=specs[key]; v=evaluate(env,h,d,mode); local[key]=v
                if key in mapping:
                    ref=old.loc[(cid,h,mapping[key])]; assert abs(v['risk']-ref.risk)<TOL,(cid,h,key,v,ref.risk)
                    assert v['first_action']==ref.first_action
                if mode=='optimized':
                    audit=evaluate(env,h,d,mode,True)
                    assert audit['gate_mismatches']==0 and audit['max_score_error']<TOL
                    assert audit['first_action']==v['first_action'] and abs(audit['risk']-v['risk'])<TOL
                    for k in ('gate_checks','max_score_error','gate_mismatches'): v[k]=audit[k]
                rows.append(dict(configuration_id=cid,horizon=h,policy=key,depth=d,mode=mode,**v))
            for a,b in [('B03','B04'),('B08','B09')]:
                for k in ('risk','expected_calls','expected_structural_calls','planning_states','rollout_states','screening_calls'):
                    assert abs(local[a][k]-local[b][k])<TOL,(cid,h,k)
        if (i+1)%50==0: print(f'{i+1}/2000 configurations',flush=True)
    df=pd.DataFrame(rows); assert len(df)==80000 and not df.duplicated(['configuration_id','horizon','policy']).any()
    df.to_csv(OUT/'policy_grid.csv.gz',index=False)
    metrics=['risk','expected_calls','expected_structural_calls','planning_states','rollout_states','screening_calls','runtime_ms']
    summary=df.groupby(['horizon','policy'])[metrics].mean().reset_index(); summary.to_csv(OUT/'horizon_summary.csv',index=False)
    aggregate=df.groupby('policy')[metrics].mean(); aggregate.to_csv(OUT/'aggregate_summary.csv')
    wide=df.pivot(index=['configuration_id','horizon'],columns='policy',values='risk'); comparisons=[]
    for candidate,baseline in [('B02','B01'),('B04','B01'),('B05','B01'),('B07','B06'),('B09','B06'),('B10','B06'),('B05','B04'),('B10','B09')]:
        g=wide[baseline]-wide[candidate]
        for h in (0,2,3,4,5):
            x=g if h==0 else g.xs(h,level='horizon'); comparisons.append(dict(candidate=candidate,baseline=baseline,horizon=h,mean_gain=x.mean(),improved=int((x>TOL).sum()),degraded=int((x<-TOL).sum()),tied=int((abs(x)<=TOL).sum()),max_harm=max(0.,-x.min())))
    comp=pd.DataFrame(comparisons); comp.to_csv(OUT/'paired_comparisons.csv',index=False)
    for metric in ('risk','runtime_ms','planning_states'):
        fig,ax=plt.subplots(figsize=(8,5))
        for key,sub in summary.groupby('policy'): ax.plot(sub.horizon,sub[metric],marker='o',label=key)
        ax.set_xlabel('Acquisition horizon'); ax.set_ylabel(metric); ax.legend(ncol=2); fig.tight_layout(); fig.savefig(FIG/f'{metric}.png',dpi=600); plt.close(fig)
    verify(); report=dict(status='PASS',configurations=2000,policy_evaluations=len(df),gate_checks=int(df.gate_checks.sum()),gate_mismatches=int(df.gate_mismatches.sum()),max_score_error=float(df.max_score_error.max()),depth2_speedup=float(aggregate.loc['B03','runtime_ms']/aggregate.loc['B04','runtime_ms']),depth3_speedup=float(aggregate.loc['B08','runtime_ms']/aggregate.loc['B09','runtime_ms']),frozen_integrity=True,runtime_seconds=time.perf_counter()-start)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)); print(aggregate.to_string()); print(comp.to_string(index=False)); print(json.dumps(report,indent=2)); print('D-A03.5B: PASS')
if __name__=='__main__': main()
