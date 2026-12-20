"""Nominal whole-policy selection reference; not a budget-certified algorithm."""
from pathlib import Path
import json, hashlib, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path.cwd(); OUT=ROOT/'results'/'D-A03-6A'; FIG=ROOT/'figures'/'D-A03-6A'
SRC=ROOT/'results'/'D-A03-3'; PREV=ROOT/'results'/'D-A03-5C'; TOL=1e-9
MARGINS=(0.,1e-5,1e-4,1e-3); MODES=('FSE','adaptive','root')

def verify():
    for name,digest in json.loads((SRC/'frozen_manifest.json').read_text(encoding='utf-8-sig')).items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest,name

def main():
    start=time.perf_counter(); print('DAVA V1 - D-A03.6A NOMINAL BASELINE PROTECTION',flush=True)
    verify(); OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    path=PREV/'policy_grid.csv.gz'; digest=hashlib.sha256(path.read_bytes()).hexdigest()
    report=json.loads((PREV/'summary.json').read_text()); assert report['status']=='PASS' and report['budget_violations']==0
    df=pd.read_csv(path); keys=['configuration_id','horizon','budget']; assert len(df)==160000 and not df.duplicated(keys+['mode']).any()
    assert set(df['mode'])=={'FE',*MODES} and set(df.horizon)=={2,3,4,5} and set(df.budget)=={15,35,70,126,210}
    assert df.configuration_id.nunique()==2000 and (df.peak_decision_states<=df.budget).all()
    metrics=['risk','expected_calls','expected_structural_calls','expected_planning_states','expected_screening_calls','peak_decision_states']
    assert np.isfinite(df[metrics]).all().all()
    base=df[df['mode']=='FE'].set_index(keys).sort_index(); assert len(base)==40000
    ref=pd.read_csv(SRC/'fresh_test_grid.csv.gz').set_index(['configuration_id','horizon']); assert len(ref)==8000 and ref.index.is_unique
    oracle=ref.FSE_oracle_risk.reindex(base.index.droplevel('budget')).to_numpy(); assert np.isfinite(oracle).all()
    b=base.risk.to_numpy(); assert (b>=oracle-TOL).all(); rows=[]
    for mode in MODES:
        cand=df[df['mode']==mode].set_index(keys).sort_index(); assert cand.index.equals(base.index)
        c=cand.risk.to_numpy(); assert (c>=oracle-TOL).all(); gain=b-c
        for tau in MARGINS:
            # Conservative numerical guard; exact mathematical rule uses tau alone.
            select=gain>tau+TOL; risk=np.where(select,c,b)
            assert (risk<=b+TOL).all() and (risk>=oracle-TOL).all()
            assert np.allclose(risk,np.minimum(b,c),atol=TOL,rtol=0) if tau==0 else True
            x=base.index.to_frame(index=False); x['candidate']=mode; x['margin']=tau; x['selected']=select
            x['baseline_risk']=b; x['candidate_risk']=c; x['protected_risk']=risk; x['gain']=b-risk; x['oracle_regret']=risk-oracle
            x['unprotected_harm']=np.maximum(c-b,0); x['protected_harm']=np.maximum(risk-b,0)
            for metric in metrics[1:]: x[metric]=np.where(select,cand[metric],base[metric])
            rows.append(x)
    out=pd.concat(rows,ignore_index=True); assert len(out)==480000
    assert (out.expected_calls<=out.horizon+TOL).all() and (out.peak_decision_states<=out.budget).all()
    assert (out.protected_harm<=TOL).all()
    out.to_csv(OUT/'protected_grid.csv.gz',index=False)
    def summarize(x):
        return pd.Series(dict(cases=len(x),selected=int(x.selected.sum()),selection_rate=x.selected.mean(),baseline_risk=x.baseline_risk.mean(),candidate_risk=x.candidate_risk.mean(),protected_risk=x.protected_risk.mean(),mean_gain=x.gain.mean(),oracle_regret=x.oracle_regret.mean(),unprotected_degraded=int((x.unprotected_harm>TOL).sum()),protected_degraded=int((x.protected_harm>TOL).sum()),max_protected_harm=x.protected_harm.max(),expected_execution_states=x.expected_planning_states.mean()))
    groups=['candidate','margin','budget']; agg=out.groupby(groups).apply(summarize).reset_index(); agg.to_csv(OUT/'aggregate_summary.csv',index=False)
    out.groupby(groups+['horizon']).apply(summarize).reset_index().to_csv(OUT/'horizon_summary.csv',index=False)
    for mode,z in agg.groupby('candidate'):
        fig,ax=plt.subplots(figsize=(7,5))
        for tau,q in z.groupby('margin'): ax.plot(q.budget,q.mean_gain,'o-',label=f'margin={tau:g}')
        ax.set(xlabel='Per-decision execution state cap',ylabel='Mean nominal protected gain',title=mode); ax.legend(); fig.tight_layout(); fig.savefig(FIG/f'{mode}_gain.png',dpi=600); plt.close(fig)
    verify(); assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    result=dict(status='PASS',configurations=2000,matched_settings=40000,protected_evaluations=len(out),protected_degradation_cases=int((out.protected_harm>TOL).sum()),maximum_protected_harm=float(out.protected_harm.max()),frozen_integrity=True,source_sha256=digest,nominal_only=True,posthoc_exact_reference=True,certification_cost_measured=False,certification_budget_enforced=False,runtime_seconds=time.perf_counter()-start)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)); print(agg.to_string(index=False)); print(json.dumps(result,indent=2)); print('D-A03.6A: PASS')
if __name__=='__main__': main()
