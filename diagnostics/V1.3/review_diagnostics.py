"""New exact mathematical extension and archived-output descriptive audit.
No historical experiment, LLM inference, fitting, or policy replay is run.
Private archive input is read-only; output contains only aggregate values.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import csv, io, json, sys
from pathlib import Path
from zipfile import ZipFile
FE=('F','E'); FSE=('F','E','S')
def witness(q=F(1,10),acc=F(1,2),c=F(0)):
    b=( (1-q)*F(1,5)**2,q*F(1,5),(1-q)*F(4,5)**2,q*F(4,5))
    b=tuple(x/sum(b) for x in b)
    L={'F':(F(1,5),F(1,5),F(4,5),F(4,5)), 'S':(F(1,5),F(4,5),F(1,5),F(4,5)), 'E':(F(1,20),1-acc,F(19,20),acc)}
    def stop(w): return min(19*sum(w[:2]),sum(w[2:]),F(2,5)*sum(w))
    def branch(w,a,z): return tuple(x*(l if z else 1-l) for x,l in zip(w,L[a]))
    def forced(w,h,A,a): return c*sum(w)+sum(opt(branch(w,a,z),h-1,A)[0] for z in (0,1))
    @lru_cache(None)
    def opt(w,h,A):
        v=[(stop(w),'stop')]+([(forced(w,h,A,a),a) for a in A] if h else [])
        return min(v,key=lambda x:x[0])
    def rec(w,h,A,depth):
        _,a=opt(w,min(depth,h),A)
        return stop(w) if a=='stop' else c*sum(w)+sum(rec(branch(w,a,z),h-1,A,depth) for z in (0,1))
    def trace(w,h,A,depth,path=()):
        _,a=opt(w,min(depth,h),A)
        yield (''.join(path) or 'root',h,a,float(sum(w)))
        if a!='stop':
            for z in (0,1): yield from trace(branch(w,a,z),h-1,A,depth,path+(f'{a}{z}',))
    qs={a:forced(b,3,FSE,a) for a in FSE}; qs['stop']=stop(b)
    val,a=opt(b,3,FSE)
    return {'q':str(q),'shared_E_accuracy':str(acc),'cost':str(c),'first':a,'strict_S':qs['S']<min(qs[x] for x in qs if x!='S'),'margin':str(min(qs[x] for x in qs if x!='S')-qs['S']),
    'one_step_S_net':str(stop(b)-forced(b,1,FSE,'S')),
    'horizons':[{'h':h,'FE':str(opt(b,h,FE)[0]),'FSE':str(opt(b,h,FSE)[0]),'gain':str(opt(b,h,FE)[0]-opt(b,h,FSE)[0])} for h in range(1,6)],
    'depth2_h4':{'FE':str(rec(b,4,FE,2)),'FSE':str(rec(b,4,FSE,2)),'harm':str(rec(b,4,FSE,2)-rec(b,4,FE,2))},
    'Q3':{k:str(v) for k,v in qs.items()},'trace_FE':list(trace(b,4,FE,2)),'trace_FSE':list(trace(b,4,FSE,2))}
zero=witness(); paid=witness(c=F(1,200))
assert zero['depth2_h4']['harm']=='14069/1112500'
assert zero['Q3']['S']=='6177/44500'
points=[]
for q,acc in product((F(1,20),F(1,10),F(3,20),F(1,5)),(F(1,2),F(11,20),F(3,5),F(13,20),F(7,10))):
    r=witness(q,acc,F(1,200))
    points.append({k:r[k] for k in ('q','shared_E_accuracy','cost','first','strict_S','margin','one_step_S_net')})
# Exact verification is dependency-free and does not write to the artifact.
if len(sys.argv)>1 and sys.argv[1]=='--check-exact':
    expected=json.loads(Path(__file__).with_name('exact_extension.json').read_text())
    actual={'zero_cost':zero,'positive_cost':paid,'local_grid':points}
    # JSON roundtrip converts trace tuples to lists.
    if json.loads(json.dumps(actual))!=expected:
        raise ValueError('Exact extension differs from archived results')
    print('PASS exact extension and 20-point rational family (read-only)')
    sys.exit(0)
if len(sys.argv)==1 or sys.argv[1]=='--exact-only':
    out={'zero_cost':zero,'positive_cost':paid,'local_grid':points}
    Path(__file__).with_name('exact_extension.json').write_text(json.dumps(out,indent=2))
    print('PASS exact witness extension and local rational family')
    sys.exit(0)
import numpy as np
import pandas as pd
if sys.argv[1]=='--check-public':
    from math import comb, isclose
    root=Path(__file__).resolve().parents[2]
    saved=json.loads(Path(__file__).with_name('review_diagnostics.json').read_text())
    for model,path in [('llama','results/D-A06-4/policy_grid.csv'),('qwen','results/D-A06-5/evaluation/policy_grid.csv')]:
        with ZipFile(root/'archived_results'/Path(path).relative_to('results').with_suffix('.csv.zip')) as z:
            x=pd.read_csv(io.BytesIO(z.read(path)))
        w=x.pivot(index='episode',columns='policy',values='loss')
        p=x.pivot(index='episode',columns='policy',values='posterior')
        g=w.factual-w.paired; plus=int((g>1e-12).sum());minus=int((g< -1e-12).sum())
        n=plus+minus
        sign=min(1,2*sum(comb(n,k) for k in range(min(plus,minus)+1))/2**n) if n else 1
        check={'better':plus,'worse':minus,'ties':len(g)-n,'two_sided_sign_test':sign,'paired_nominal_different_loss_rows':int(((w.paired-w.nominal).abs()>1e-12).sum()),'paired_nominal_different_posterior_rows':int(((p.paired-p.nominal).abs()>1e-12).sum())}
        if check!=saved['llm'][model]:raise ValueError('Public LLM aggregate differs: '+model)
    grid=pd.read_csv(root/'results/D-A01-3/independent_oracle_grid.csv.gz',compression='gzip')
    if len(grid)!=4000 or grid.positive_structural_gain.sum()!=78:raise ValueError('Public grid counts differ')
    for key,expected in saved['positive_case_medians'].items():
        got={str(k):float(v) for k,v in grid.groupby('positive_structural_gain')[key].median().items()}
        if got.keys()!=expected.keys() or not all(isclose(got[k],expected[k],rel_tol=1e-12,abs_tol=1e-14) for k in got):
            raise ValueError('Public median differs: '+key)
    print('PASS public archived-output diagnostics (two LLM episode summaries; 4,000 sampled parameter-horizon rows)')
    sys.exit(0)
archive=Path(sys.argv[1])
with ZipFile(archive) as z:
    def df(n):return pd.read_csv(io.BytesIO(z.read(n)))
    ext=df('results/D-A07-3-A08/policy_grid.csv')
    print('external policies/discounts:',ext.groupby('policy').discount.unique().to_dict())
    # Primary independent and adaptive rows: single discount for each (verified).
    d=ext[(ext.budget==3)&ext.label.isin(['Supported','Refuted'])&ext.policy.isin(['independent','adaptive'])]
    assert len(d)==854 and d.groupby('policy').id.nunique().to_dict()=={'adaptive':427,'independent':427}
    post={}
    for (policy,label),g in d.groupby(['policy','label']):
        post[policy+'_'+label]={'n':len(g),'min':float(g.posterior.min()),'q25':float(g.posterior.quantile(.25)),'median':float(g.posterior.median()),'q75':float(g.posterior.quantile(.75)),'max':float(g.posterior.max()),'above_half':int((g.posterior>=.5).sum()),'at_or_above_point7':int((g.posterior>=.7).sum())}
    wide=d.pivot(index='id',columns='policy',values='calls')
    assert len(wide)==427 and not wide.isna().any().any()
    vals=wide.independent.to_numpy()-wide.adaptive.to_numpy(); rng=np.random.default_rng(20261221)
    ix=rng.integers(0,len(wide),(10000,len(wide)))
    ref=wide.independent.to_numpy()[ix].mean(1)
    gain=vals[ix].mean(1)
    ext_summary={'posteriors':post,'mean_calls_saved':float(vals.mean()),'calls_saved_ci95':np.quantile(gain,[.025,.975]).tolist(),'relative_savings_ci95_percent':np.quantile(100*gain/ref,[.025,.975]).tolist(),'relative_savings_percent':float(100*vals.mean()/wide.independent.mean()),'seed':20261221,'replicates':10000,'always_abstain_loss':.3,'always_reject_loss':122/427}
    text={}
    for model,path in [('llama','results/D-A06-4/policy_grid.csv'),('qwen','results/D-A06-5/evaluation/policy_grid.csv')]:
        x=df(path)
        w=x.pivot(index='episode',columns='policy',values='loss')
        p=x.pivot(index='episode',columns='policy',values='posterior')
        g=w.factual-w.paired; plus=int((g>1e-12).sum());minus=int((g< -1e-12).sum())
        from math import comb
        n=plus+minus
        sign=min(1,2*sum(comb(n,k) for k in range(min(plus,minus)+1))/2**n) if n else 1
        text[model]={'better':plus,'worse':minus,'ties':len(g)-n,'two_sided_sign_test':sign,'paired_nominal_different_loss_rows':int(((w.paired-w.nominal).abs()>1e-12).sum()),'paired_nominal_different_posterior_rows':int(((p.paired-p.nominal).abs()>1e-12).sum())}
    copy=df('results/D-A07-4BC/policy_grid.csv')
    eligible=copy[copy.policy.isin(['structural','joint_greedy','joint_lookahead'])]
    assert len(eligible)==2700 and eligible.structural_calls.sum()==0
    grid=pd.read_csv(io.BytesIO(z.read('results/D-A01-3/independent_oracle_grid.csv.gz')),compression='gzip')
    assert grid.positive_structural_gain.sum()==78 and len(grid)==4000
    positive_case_medians={c:{str(k):float(v) for k,v in grid.groupby('positive_structural_gain')[c].median().items()} for c in ('posterior_ancestry','decision_boundary_distance','prior_shared_probability','posterior_truth','reliability_gap','dependent_evidence_accuracy')}
out={'zero_cost':zero,'positive_cost':paid,'local_grid':points,'external':ext_summary,'llm':text,'eligible_family_rows':len(eligible),'positive_case_medians':positive_case_medians}
Path(__file__).with_name('review_diagnostics.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ('zero_cost','positive_cost')},indent=2))
print('positive cost horizons', paid['horizons'],paid['depth2_h4'])
print('zero-cost trace',zero['trace_FE'],zero['trace_FSE'])
