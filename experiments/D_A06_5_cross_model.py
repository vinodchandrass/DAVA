"""Cross-model replication using unchanged A06.4 controller and sample."""
import json, sys, urllib.request, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import D_A06_3B_R1_corrected as ext
import D_A06_4_integrated_evaluation as integ

def main():
    root=Path('results/D-A06-5'); root.mkdir(parents=True,exist_ok=True)
    original=Path('results/D-A06-4'); cfg=json.loads((original/'config.json').read_text())
    assert cfg['model']=='llama3.2:3b' and cfg['networks']==96 and not cfg['mock']
    assert ext.sha(Path(integ.__file__))==cfg['script'], 'Original controller changed'
    src=Path('results/D-A06-3A'); assert ext.sha(src/'manifest.json')==cfg['benchmark']
    manifest=json.loads((src/'manifest.json').read_text()); assert all(ext.sha(src/k)==v for k,v in manifest['files'].items())
    old=pd.read_csv(original/'policy_grid.csv'); assert len(old)==768 and old.episode.nunique()==96
    model='qwen3:4b'
    with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=15) as f: tags=json.load(f)['models']
    digest=next(x['digest'] for x in tags if x['name']==model)
    obs=ext.read(src/'calibration_observations.jsonl.gz'); truth={x['id']:x for x in ext.read(src/'calibration_ground_truth.jsonl.gz')}
    chosen=np.random.default_rng(20261226).permutation(len(obs))[24:48]
    config=dict(model=model,digest=digest,benchmark=cfg['benchmark'],controller=cfg['script'],extractor=ext.sha(Path(ext.__file__)),script=ext.sha(Path(__file__)),calibration_ids=[obs[j]['id'] for j in chosen],think=False)
    cp=root/'config.json'; assert not cp.exists() or json.loads(cp.read_text())==config; cp.write_text(json.dumps(config,indent=2))
    # Keep extraction prompt/schema unchanged; explicitly disable Qwen thinking.
    original_request=ext.urllib.request.Request
    def request(url,*args,**kwargs):
        if url.endswith('/api/generate'):
            payload=json.loads(kwargs['data']); payload['think']=False; kwargs['data']=json.dumps(payload).encode()
        return original_request(url,*args,**kwargs)
    ext.urllib.request.Request=request
    trace=root/'calibration_batches.jsonl'; cache={}
    if trace.exists():
        for line in trace.read_text(encoding='utf8').splitlines():
            z=json.loads(line); cache[z['key']]=z
    counts=np.ones((4,3)); total=correct=invalid=tp=fp=fn=0
    for ix,j in enumerate(chosen):
        e=obs[j]; labels={x['source_id']:x for x in truth[e['id']]['labels']}
        for k in range(0,len(e['reports']),4):
            batch=[{v:r[v] for v in ('source_id','text')} for r in e['reports'][k:k+4]]; key=f'{e["id"]}:{k}'
            if key not in cache:
                items,stats=ext.call(model,e['claim'],batch); z=dict(key=key,items=items,stats=stats)
                with trace.open('a',encoding='utf8') as f:f.write(json.dumps(z)+'\n')
                cache[key]=z
            pred=ext.normalize(cache[key]['items'],{r['source_id'] for r in batch},set(labels))
            for r in batch:
                sid=r['source_id']; t=labels[sid]; s,p,_=pred.get(sid,('INVALID',None,None)); label=t['expressed_stance']; counts[ext.LABELS.index(s),ext.LABELS.index(label)]+=1
                total+=1;correct+=s==label;invalid+=s=='INVALID';p=set(p or []);q=set(t['explicit_parents']);tp+=len(p&q);fp+=len(p-q);fn+=len(q-p)
        print('Qwen calibration',ix+1,'/24',flush=True)
    channel=counts/counts.sum(0); cal=root/'calibration.json'; cal.write_text(json.dumps(dict(labels=ext.LABELS,channel=channel.tolist(),counts=counts.tolist(),reports=total,accuracy=correct/total,invalid=invalid,edge_f1=2*tp/max(1,2*tp+fp+fn)),indent=2))
    # Redirect only the calibration file, leaving original controller code intact.
    def path(*args):
        p=Path(*args)
        return cal if p==Path('results/D-A06-3B-R1/calibration.json') else p
    integ.Path=path
    sys.argv=[str(integ.__file__),'--model',model,'--networks','96','--output',str(root/'evaluation')]
    integ.main()
    new=pd.read_csv(root/'evaluation/policy_grid.csv'); assert len(new)==768
    merged=old.merge(new,on=['episode','policy'],suffixes=('_llama','_qwen'),validate='one_to_one'); assert len(merged)==768 and (merged.truth_llama==merged.truth_qwen).all()
    rng=np.random.default_rng(20261231); comparisons=[]
    for policy,g in merged.groupby('policy'):
        d=(g.loss_llama-g.loss_qwen).to_numpy(); boot=d[rng.integers(0,len(d),(5000,len(d)))].mean(1)
        comparisons.append(dict(policy=policy,llama_loss=float(g.loss_llama.mean()),qwen_loss=float(g.loss_qwen.mean()),gain=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist()))
    merged.to_csv(root/'cross_model_pairs.csv',index=False)
    result=dict(status='PASS execution',calibration=json.loads(cal.read_text()),cross_model=comparisons,evaluation=json.loads((root/'evaluation/summary.json').read_text()),same_networks=True,matched_compute=False)
    (root/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('D-A06.5: PASS execution')
if __name__=='__main__':main()
