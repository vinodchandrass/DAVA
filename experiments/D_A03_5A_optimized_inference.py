from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path.cwd()
SRC=ROOT/'results'/'D-A03-3'
OUT=ROOT/'results'/'D-A03-5A'
FIG=ROOT/'figures'/'D-A03-5A'
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
print('DAVA V1 - D-A03.5A OPTIMIZED INFERENCE')
manifest=json.loads((SRC/'frozen_manifest.json').read_text(encoding='utf-8-sig'))
def verify():
    for name,digest in manifest.items():
        assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==digest,name
verify()
models=joblib.load(SRC/'frozen_models.joblib')
thresholds=joblib.load(SRC/'frozen_thresholds.joblib')
data=pd.read_csv(SRC/'fresh_test_grid.csv.gz')
features=['C01_reliability_variance','C02_inverse_ancestry','C03_structural_value','C04_SE_complementarity','C05_SF_complementarity','C06_max_complementarity','C07_adaptive_uplift']
assert len(data)==8000
rng=np.random.default_rng(20261219)
records=[]; timings=[]; coefficients={}
for h in (2,3,4,5):
    model=models[h]
    scaler,clf=[step for _,step in model.steps]
    assert clf.coef_.shape==(1,7)
    w=clf.coef_[0]/scaler.scale_
    b=float(clf.intercept_[0]-w@scaler.mean_)
    coefficients[str(h)]={'weights':w.tolist(),'intercept':b}
    subset=data[data.horizon==h]
    X=subset[features].to_numpy(dtype=float)
    assert X.shape==(2000,7)
    old=model.decision_function(X)
    new=X@w+b
    err=np.abs(old-new)
    assert err.max()<1e-9
    for rate in (.1,.2,.3):
        t=thresholds[('HCCS-05',h,rate)]
        mismatch=int(np.sum((old>=t)!=(new>=t)))
        assert mismatch==0,(h,rate,mismatch)
        records.append(dict(horizon=h,target_rate=rate,rows=len(X),max_score_error=float(err.max()),gate_mismatches=mismatch,minimum_threshold_margin=float(np.min(abs(old-t)))))
    # Warm up both single-row paths, then alternate order to reduce timing bias.
    for x in X[:20]:
        model.decision_function(x.reshape(1,-1)); float(x@w+b)
    for repeat in range(7):
        order=rng.permutation(len(X))[:500]
        for method in (('pipeline','numpy') if repeat%2==0 else ('numpy','pipeline')):
            start=time.perf_counter_ns()
            if method=='pipeline':
                scores=[float(model.decision_function(X[i].reshape(1,-1))[0]) for i in order]
            else:
                scores=[float(X[i]@w+b) for i in order]
            elapsed=time.perf_counter_ns()-start
            assert np.max(np.abs(np.array(scores)-old[order]))<1e-9
            timings.append(dict(horizon=h,repeat=repeat,method=method,calls=len(order),ns_per_call=elapsed/len(order)))
    print('Horizon',h,'max score error',err.max(),'gate mismatches: 0')
verify()
checks=pd.DataFrame(records); times=pd.DataFrame(timings)
summary=times.groupby(['horizon','method']).ns_per_call.median().unstack()
summary['speedup']=summary.pipeline/summary.numpy
checks.to_csv(OUT/'equivalence_checks.csv',index=False)
times.to_csv(OUT/'timing_replicates.csv',index=False)
summary.to_csv(OUT/'timing_summary.csv')
(OUT/'optimized_coefficients.json').write_text(json.dumps(coefficients,indent=2))
fig,ax=plt.subplots(figsize=(7,4))
ax.bar(summary.index-.15,summary.pipeline/1000,width=.3,label='Frozen pipeline')
ax.bar(summary.index+.15,summary.numpy/1000,width=.3,label='NumPy')
ax.set_yscale('log'); ax.set_xticks([2,3,4,5]); ax.set_xlabel('Horizon'); ax.set_ylabel('Median inference time (microseconds)'); ax.legend(); fig.tight_layout(); fig.savefig(FIG/'inference_latency.png',dpi=600); plt.close(fig)
report={'status':'PASS','configurations':2000,'score_evaluations':8000,'threshold_comparisons':24000,'gate_mismatches':int(checks.gate_mismatches.sum()),'max_score_error':float(checks.max_score_error.max()),'frozen_integrity':True,'timing_replicates':len(times),'median_speedup_by_horizon':{str(k):float(v) for k,v in summary.speedup.items()},'end_to_end_speedup_established':False}
(OUT/'summary.json').write_text(json.dumps(report,indent=2))
print(summary.to_string()); print(json.dumps(report,indent=2)); print('D-A03.5A: PASS')
