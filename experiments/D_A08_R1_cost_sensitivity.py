"""Post-hoc cost sensitivity; offline only, no new LLM calls."""
import json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import D_A07_3_A08_external as ext

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'results/D-A07-3-A08'
OUT=ROOT/'results/D-A08-R1'
MODES=('independent','document','domain','adaptive','robust')

def main():
    start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((OLD/'config.json').read_text())
    assert ext.sha(Path(ext.__file__))==cfg['script'], 'Original script hash mismatch'
    assert ext.sha(Path(ext.__file__).with_name('D_A06_3B_R1_corrected.py'))==cfg['interface']
    for k,v in cfg['corpus'].items(): assert ext.sha(ext.SRC/f'{k}.jsonl')==v
    cal=ext.read(ext.SRC/'calibration.jsonl'); held=ext.read(ext.SRC/'heldout.jsonl')
    assert len(cal)==611 and len(held)==500
    cache={}
    for r in cal+held:
        p=OLD/'cache'/f'{r["id"]}.json'
        z=json.loads(p.read_text(encoding='utf8'))
        assert z['id']==r['id'] and len(z['stances'])==len(r['evidence']) and all(s in ext.LABELS for s in z['stances'])
        cache[r['id']]=z
    assert len(cache)==1111
    ch,prior=ext.channel(cal,cache)
    saved=json.loads((OLD/'calibration.json').read_text())
    np.testing.assert_allclose(ch,saved['channel'],rtol=0,atol=1e-14)
    assert abs(prior-saved['prior'])<1e-14
    rows=[]
    for fa in (1,2,4,9,19):
        for ca in (.1,.2,.3,.4,.5):
            ext.risk=lambda p:min(p,fa*(1-p),ca)
            ext.decide=lambda p:int(np.argmin([p,fa*(1-p),ca]))
            for r in held:
                y=ext.BINARY.get(r['label'])
                for b in (1,2,3):
                    for mode in MODES:
                        z=ext.evaluate(r,cache[r['id']]['stances'],ch,prior,mode,b)
                        z.update(false_acceptance_loss=fa,abstention_loss=ca,loss=None if y is None else [y,fa*(1-y),ca][z['decision']]+ext.COST*z['calls'])
                        rows.append(z)
            print('Completed costs',fa,ca,flush=True)
    df=pd.DataFrame(rows); assert len(df)==187500
    keys=['id','policy','budget']; orig=pd.read_csv(OLD/'policy_grid.csv'); orig=orig[orig.policy.isin(MODES)]
    base=df[(df.false_acceptance_loss==9)&(df.abstention_loss==.3)]
    j=base.merge(orig,on=keys,suffixes=('_new','_old'),validate='one_to_one'); assert len(j)==7500
    for k in ('posterior','decision','calls','loss','brier'):
        np.testing.assert_allclose(j[k+'_new'],j[k+'_old'],rtol=0,atol=1e-12,equal_nan=True)
    assert (j.sequence_new==j.sequence_old).all()
    assert (df.calls<=df.budget).all()
    df['accepted']=df.decision==1;df['rejected']=df.decision==0;df['abstained']=df.decision==2
    g=['false_acceptance_loss','abstention_loss','budget','policy']
    binary=df[df.loss.notna()]; assert binary.id.nunique()==427
    metrics=binary.groupby(g)[['loss','brier','calls','accepted','rejected','abstained']].mean().reset_index()
    ref=metrics[metrics.policy=='independent'].drop(columns='policy').rename(columns={'loss':'reference_loss','calls':'reference_calls'})[g[:-1]+['reference_loss','reference_calls']]
    metrics=metrics.merge(ref,on=g[:-1]);metrics['gain']=metrics.reference_loss-metrics.loss;metrics['acquisition_reduction']=metrics.reference_calls-metrics.calls
    df.to_csv(OUT/'policy_grid.csv.gz',index=False);metrics.to_csv(OUT/'metrics.csv',index=False)
    df[df.loss.isna()].groupby(g+['label'])[['accepted','rejected','abstained','calls']].mean().reset_index().to_csv(OUT/'nonbinary.csv',index=False)
    summary=dict(status='PASS execution',rows=len(df),binary_claims=427,original_replay_rows=len(j),original_replay_verified=True,new_llm_calls=0,posthoc_exploratory=True,document_level_only=True,seconds=time.perf_counter()-start,script_sha256=ext.sha(Path(__file__)),cache_manifest_sha256=hashlib.sha256(json.dumps({k:ext.sha(OLD/'cache'/f'{k}.json') for k in sorted(cache)},sort_keys=True).encode()).hexdigest())
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('D-A08-R1: PASS execution')
if __name__=='__main__':main()
