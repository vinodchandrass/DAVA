"""Read-only archive, provenance, and saved-output reconciliation.
No experiment module is imported, no model is run, no source text is emitted.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import ast, collections, csv, gzip, hashlib, io, json, re, zipfile
import numpy as np
import pandas as pd

def sha(b): return hashlib.sha256(b).hexdigest()

def audit(archive, prior_root):
    checks={}
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        manifest=json.loads(z.read('_recovery/manifest.json'))
        entries=manifest['files']
        assert len(names)==len(z.namelist()) and len({r['path'] for r in entries})==len(entries)
        assert names=={r['path'] for r in entries}|{'_recovery/environment_current.json','_recovery/manifest.json'}
        assert z.testzip() is None
        idx=collections.defaultdict(list)
        actual={}
        for r in entries:
            p=r['path']; b=z.read(p); assert len(b)==r['bytes'] and sha(b)==r['sha256'],p
            actual[p]=r['sha256'];idx[r['sha256']].append(p)
        checks['archive']={'files_sha256_verified':len(entries),'archive_sha256':sha(Path(archive).read_bytes()),'crc_verified':True}
        old_results=list(csv.DictReader((prior_root/'audit/archived_result_inventory.csv').open(encoding='utf8')))
        old_scripts=list(csv.DictReader((prior_root/'audit/source_inventory.csv').open(encoding='utf8')))
        for r in old_results: assert actual['results/'+r['path_under_results']]==r['sha256'],r['path_under_results']
        for r in old_scripts: assert actual['experiments/'+r['script']]==r['sha256'],r['script']
        scripts=[n for n in actual if n.endswith('.py')]
        for n in scripts: ast.parse(z.read(n),filename=n)
        checks['previous_deposit']={'result_members_matched':len(old_results),'scripts_matched':len(old_scripts),'scripts_recovered_and_syntax_checked':len(scripts)}
        # Historical hash references, including the composite cache identity.
        def refs(x,path=''):
            if isinstance(x,dict):
                for k,v in x.items():yield from refs(v,path+'/'+k)
            elif isinstance(x,list):
                for i,v in enumerate(x):yield from refs(v,path+'/'+str(i))
            elif isinstance(x,str) and re.fullmatch('[a-fA-F0-9]{64}',x):yield path,x
        cached={n.rsplit('/',1)[-1][:-5]:v for n,v in actual.items() if n.startswith('results/D-A07-3-A08/cache/') and n.endswith('.json')}
        composite=sha(json.dumps(cached,sort_keys=True).encode())
        refrows=[]
        for n in sorted(actual):
            if not n.startswith('results/') or '/cache/' in n or '/checkpoints/' in n or n.rsplit('/',1)[-1] not in {'manifest.json','summary.json','config.json','frozen_manifest.json'}:continue
            for field,digest in refs(json.loads(z.read(n))):
                if digest in idx: status='MATCH_FILE_BYTES'
                elif field=='/cache_manifest_sha256' and digest==composite:status='MATCH_COMPOSITE_CACHE'
                elif field=='/digest': status='MODEL_DIGEST_RECORDED_NOT_BINARY_VERIFIED'
                else:status='UNRESOLVED'
                refrows.append({'manifest':n,'field':field,'sha256':digest,'status':status})
        rc=dict(collections.Counter(r['status'] for r in refrows)); assert rc.get('UNRESOLVED',0)==0,rc
        checks['historical_digest_references']={'total':len(refrows),**rc}
        # Verify cache coverage and schema against the original extractor's declared labels.
        label_src=ast.parse(z.read('experiments/D_A06_3B_R1_corrected.py'))
        labels=next(ast.literal_eval(x.value) for x in label_src.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LABELS' for t in x.targets))
        counts={}; seen=set(); invalid=0
        for part in ('calibration','heldout'):
            rows=[json.loads(l) for l in z.read(f'results/D-A07-2A/{part}.jsonl').splitlines()]
            counts[part]=len(rows)
            for r in rows:
                k=r['id']; assert k not in seen and k in cached;seen.add(k)
                q=json.loads(z.read(f'results/D-A07-3-A08/cache/{k}.json'))
                assert q['id']==k and len(q['stances'])==len(r['evidence']) and set(q['stances'])<=set(labels)
                invalid+=q['stances'].count('INVALID')
        assert seen==set(cached) and counts=={'calibration':611,'heldout':500}
        checks['external_stance_cache']={'records':len(cached),'original_composite_sha256':composite,'partition_counts':counts,'schema_valid':True,'invalid_model_stances_preserved':invalid}
        # Saved-output arithmetic only: reconstruct aggregate tables from the existing grids.
        def frame(n):
            b=z.read('results/'+n)
            if n.endswith('.gz'):b=gzip.decompress(b)
            return pd.read_csv(io.BytesIO(b))
        def same(a,b,keys):
            cols=[c for c in a.columns if c not in keys]
            assert all(c in b for c in a.columns)
            a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
            assert len(a)==len(b) and a[keys].equals(b[keys]),keys
            np.testing.assert_allclose(a[cols].astype(float),b[cols].astype(float),atol=1e-10,rtol=1e-10,equal_nan=True)
            return len(a)
        recon={}
        d=frame('D-A03-5C/policy_grid.csv.gz');t=frame('D-A03-5C/trajectory_latency.csv.gz')
        assert len(d)==160000 and len(t)==32000
        for name,keys in [('horizon_summary.csv',['horizon','budget','mode']),('aggregate_summary.csv',['budget','mode'])]:
            cols=['risk','oracle_regret','expected_calls','expected_structural_calls','expected_planning_states','expected_screening_calls']
            a=d.groupby(keys)[cols].mean().reset_index()
            lat=t.groupby(keys).latency_ms.agg(mean_ms='mean',median_ms='median',p95_ms=lambda x:x.quantile(.95)).reset_index()
            recon['D-A03-5C/'+name]={'rows_in_grid':len(d),'aggregate_rows_verified':same(a.merge(lat,on=keys),frame('D-A03-5C/'+name),keys)}
        d=frame('D-A03-6A/protected_grid.csv.gz');assert len(d)==480000
        for name,keys in [('aggregate_summary.csv',['candidate','margin','budget']),('horizon_summary.csv',['candidate','margin','budget','horizon'])]:
            d['unprotected_degraded']=(d.unprotected_harm>1e-9).astype(int);d['protected_degraded']=(d.protected_harm>1e-9).astype(int)
            a=d.groupby(keys).agg(cases=('selected','size'),selected=('selected','sum'),selection_rate=('selected','mean'),baseline_risk=('baseline_risk','mean'),candidate_risk=('candidate_risk','mean'),protected_risk=('protected_risk','mean'),mean_gain=('gain','mean'),oracle_regret=('oracle_regret','mean'),unprotected_degraded=('unprotected_degraded','sum'),protected_degraded=('protected_degraded','sum'),max_protected_harm=('protected_harm','max'),expected_execution_states=('expected_planning_states','mean')).reset_index()
            recon['D-A03-6A/'+name]={'rows_in_grid':len(d),'aggregate_rows_verified':same(a,frame('D-A03-6A/'+name),keys)}
        d=frame('D-A04/robust_grid.csv.gz');keys=['horizon','delta','mode'];a=d.groupby(keys).agg(mean_gain=('nominal_gain','mean'),max_harm=('worst_harm','max'),violating_models=('violating_models','sum'),switch_states=('switch_states','sum'),structural_states=('structural_states','sum'),checks=('checks','sum')).reset_index()
        recon['D-A04/summary.csv']={'rows_in_grid':len(d),'aggregate_rows_verified':same(a,frame('D-A04/summary.csv'),keys)}
        for name in ['D-A05-3','D-A05-3-pilot']:
            d=frame(name+'/policy_grid.csv.gz');keys=['horizon','policy'];cols=['total_loss','brier','calls','structural_calls','seconds']
            recon[name+'/summary.csv']={'rows_in_grid':len(d),'aggregate_rows_verified':same(d.groupby(keys)[cols].mean().reset_index(),frame(name+'/summary.csv'),keys)}
        for name in ['D-A06-4','D-A06-5/evaluation']:
            d=frame(name+'/policy_grid.csv'); seen_summary=pd.DataFrame(json.loads(z.read('results/'+name+'/summary.json'))['metrics']);keys=['policy']; cols=[c for c in seen_summary.columns if c!='policy']
            recon[name+'/summary.json']={'rows_in_grid':len(d),'aggregate_rows_verified':same(d.groupby(keys)[cols].mean().reset_index(),seen_summary,keys)}
        orig=frame('D-A07-3-A08/policy_grid.csv');assert len(orig)==12000
        keys=['policy','budget','discount'];cols=['loss','brier','calls','controller_seconds']
        recon['D-A07-3-A08/metrics.csv']={'rows_in_grid':len(orig),'aggregate_rows_verified':same(orig[orig.loss.notna()].groupby(keys)[cols].mean().reset_index(),frame('D-A07-3-A08/metrics.csv'),keys)}
        d=frame('D-A07-4BC/policy_grid.csv');assert len(d)==7200
        keys=['budget','policy'];cols=['loss','brier','calls','structural_calls']
        recon['D-A07-4BC/metrics.csv']={'rows_in_grid':len(d),'aggregate_rows_verified':same(d.groupby(keys)[cols].mean().reset_index(),frame('D-A07-4BC/metrics.csv'),keys)}
        d=frame('D-A08-R1/policy_grid.csv.gz');assert len(d)==187500
        keys=['false_acceptance_loss','abstention_loss','budget','policy']; cols=['loss','brier','calls','accepted','rejected','abstained']
        for col in ('accepted','rejected','abstained'):
            d[col]=d[col].astype(float)
        a=d[d.loss.notna()].groupby(keys)[cols].mean().reset_index()
        ref=a[a.policy=='independent'].rename(columns={'loss':'reference_loss','calls':'reference_calls'})[keys[:-1]+['reference_loss','reference_calls']]
        a=a.merge(ref,on=keys[:-1]);a['gain']=a.reference_loss-a.loss;a['acquisition_reduction']=a.reference_calls-a.calls
        recon['D-A08-R1/metrics.csv']={'rows_in_grid':len(d),'aggregate_rows_verified':same(a,frame('D-A08-R1/metrics.csv'),keys)}
        nk=keys+['label']; cols=['accepted','rejected','abstained','calls'];a=d[d.loss.isna()].groupby(nk)[cols].mean().reset_index()
        recon['D-A08-R1/nonbinary.csv']={'rows_in_grid':len(d),'aggregate_rows_verified':same(a,frame('D-A08-R1/nonbinary.csv'),nk)}
        # Verify the archived sensitivity baseline equals the original replay, not re-evaluate policy.
        keys=['id','policy','budget'];base=d[(d.false_acceptance_loss==9)&(d.abstention_loss==.3)]
        orig=orig[orig.policy.isin(base.policy.unique())]
        j=base.merge(orig,on=keys,suffixes=('_sensitivity','_original'),validate='one_to_one')
        assert len(j)==7500
        for c in ['posterior','decision','calls','loss','brier']:np.testing.assert_allclose(j[c+'_sensitivity'],j[c+'_original'],atol=1e-12,rtol=0,equal_nan=True)
        assert j.sequence_sensitivity.equals(j.sequence_original)
        checks['saved_output_reconciliation']={'tables':len(recon),'table_details':recon,'original_replay_baseline_rows_matched':len(j),'empirical_experiments_rerun':False}
        env=json.loads(z.read('_recovery/environment_current.json'))
        checks['current_capture']={'python':env['python'],'averitec_revision':env['averitec_git_revision'],'package_count':len(env['packages']),'ollama_version':env['ollama_version'],'historical_environment_equivalence':False}
        checks['unresolved']=['Original D-A07-3-R1 candidate-exclusion script / exact exclusion and resampling configuration','Exact historical dava environment and full model binaries/digests (current capture is not historical proof)','Independent rerun of all experiments was not performed','Third-party and reviewer materials remain restricted; public package does not contain the entire private archive']
    return {'status':'PASS_ARCHIVE_INTEGRITY_AND_SAVED_OUTPUT_RECONCILIATION','checks':checks,'historical_digest_reference_details':refrows}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path);ap.add_argument('--prior-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    result=audit(a.archive,a.prior_root)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v for k,v in result['checks'].items() if k not in {'saved_output_reconciliation'}},indent=2))
    print('Saved numerical tables verified:',result['checks']['saved_output_reconciliation']['tables'])
