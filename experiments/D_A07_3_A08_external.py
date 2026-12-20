"""Restricted external document-level evaluation, not a validation of latent ancestry.
Run from DAVA root. Gold Q/A replay; no truth-oracle probes. Cache once, evaluate many.
"""
import argparse, json, hashlib, time, math, urllib.request
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from D_A06_3B_R1_corrected import call, normalize, LABELS, sha

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/D-A07-2A'
COST=.005
BINARY={'Supported':1,'Refuted':0}

def read(p):
    return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def dump(p,z):
    p.write_text(json.dumps(z,indent=2,ensure_ascii=False),encoding='utf8')
def risk(p): return min(p,9*(1-p),.3)
def decide(p): return int(np.argmin([p,9*(1-p),.3]))
def update(p,l):
    z=np.array([1-p,p])*l
    return float(z[1]/z.sum())
def group(e,i,kind):
    if kind=='domain': return e.get('domain') or e.get('source_url') or f'unknown:{i}'
    return e.get('source_url') or f'unknown:{i}'
def reports(r):
    return [dict(source_id=f'S{i+1:03d}',text='Question: '+str(e.get('question') or '')+'\nAnswer: '+str(e.get('answer') or '')) for i,e in enumerate(r['evidence'])]
def channel(rows,cache):
    c=np.ones((4,2)); prior=np.ones(2)
    for r in rows:
        if r['label'] not in BINARY: continue
        y=BINARY[r['label']];prior[y]+=1
        ss=cache[r['id']]['stances']; seen=set()
        for i,e in enumerate(r['evidence']):
            g=group(e,i,'url')
            if g in seen:continue
            seen.add(g);c[LABELS.index(ss[i]),y]+=1
    return c/c.sum(axis=0),float(prior[1]/prior.sum())
def evaluate(r,ss,ch,prior,mode,budget,discount=0.):
    # Metadata known at start; answer content and stance revealed only on acquisition.
    p=prior;seen=set();used=set();seq=[];t=time.perf_counter()
    kind='domain' if mode=='domain' else 'url'
    groups=[group(e,i,kind) for i,e in enumerate(r['evidence'])]
    for _ in range(budget):
        candidates=[i for i in range(len(ss)) if i not in used]
        if not candidates:break
        if mode in ('document','domain','adaptive','robust'):
            novel=[i for i in candidates if groups[i] not in seen]
            if not novel:break
            i=novel[0]
        else:i=candidates[0]
        if mode in ('adaptive','robust'):
            # One-step expected improvement; robust check over finite shrinkage models.
            gains=[]
            for d in ([0.,.1,.2] if mode=='robust' else [0.]):
                cm=(1-d)*ch+d*ch.mean(axis=1,keepdims=True)
                probs=cm@np.array([1-p,p]); expected=sum(float(w)*risk(update(p,l)) for w,l in zip(probs,cm))
                gains.append(risk(p)-expected-COST)
            if min(gains)<=1e-12:break
        used.add(i); repeated=groups[i] in seen;seen.add(groups[i]);seq.append(i)
        l=ch[LABELS.index(ss[i])].copy()
        if mode=='discount' and repeated:l=l**discount
        p=update(p,l)
    d=decide(p); y=BINARY.get(r['label']); loss=None if y is None else [y,9*(1-y),.3][d]+COST*len(seq)
    return dict(id=r['id'],label=r['label'],policy=mode,budget=budget,discount=discount,posterior=p,decision=d,loss=loss,brier=None if y is None else (p-y)**2,calls=len(seq),sequence=json.dumps(seq),controller_seconds=time.perf_counter()-t)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='llama3.2:3b');ap.add_argument('--output',default='results/D-A07-3-A08');ap.add_argument('--extract-only',action='store_true');a=ap.parse_args()
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);start=time.time()
    m=json.loads((SRC/'manifest.json').read_text());assert all(sha(SRC/f'{k}.jsonl')==v for k,v in m['output_hashes'].items())
    rows={k:read(SRC/f'{k}.jsonl') for k in ('calibration','heldout')}
    assert len(rows['calibration'])==611 and len(rows['heldout'])==500
    with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=20) as f: models=json.load(f)['models']
    model=next(z for z in models if z['name']==a.model or z.get('model')==a.model)
    cfg=dict(model=a.model,digest=model['digest'],corpus=m['output_hashes'],script=sha(Path(__file__)),interface=sha(Path(__file__).with_name('D_A06_3B_R1_corrected.py')),seed=20261231)
    cp=out/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==cfg,'Configuration changed; use new output directory'
    else:dump(cp,cfg)
    cache={}; cd=out/'cache';cd.mkdir(exist_ok=True)
    for split,rr in rows.items():
        for j,r in enumerate(rr):
            path=cd/(r['id']+'.json');rp=reports(r);ids={z['source_id'] for z in rp}
            if path.exists(): z=json.loads(path.read_text(encoding='utf8'))
            else:
                pred={};stats=[]
                for k in range(0,len(rp),4):
                    batch=rp[k:k+4];items,st=call(a.model,r['claim'],batch);pred.update(normalize(items,{v['source_id'] for v in batch},ids));stats.append(st)
                z=dict(id=r['id'],stances=[pred.get(v['source_id'],('INVALID',None,None))[0] for v in rp],stats=stats)
                tmp=path.with_suffix('.tmp');dump(tmp,z);tmp.replace(path)
            assert z['id']==r['id'] and len(z['stances'])==len(rp) and all(s in LABELS for s in z['stances']);cache[r['id']]=z
            if (j+1)%10==0 or j+1==len(rr):print(split,j+1,'/',len(rr),flush=True)
    if a.extract_only:return
    ch,prior=channel(rows['calibration'],cache);dump(out/'calibration.json',dict(channel=ch.tolist(),prior=prior,claim_label_conditioned=True,stance_ground_truth=False))
    grid=[]
    for r in rows['heldout']:
        ss=cache[r['id']]['stances']
        for b in (1,2,3):
            for mode in ('independent','document','domain','adaptive','robust'):
                grid.append(evaluate(r,ss,ch,prior,mode,b))
            for d in (0.,.5,1.):grid.append(evaluate(r,ss,ch,prior,'discount',b,d))
    df=pd.DataFrame(grid);df.to_csv(out/'policy_grid.csv',index=False)
    binary=df[df.loss.notna()];assert binary.id.nunique()==427
    metrics=binary.groupby(['policy','budget','discount'])[['loss','brier','calls','controller_seconds']].mean().reset_index()
    metrics.to_csv(out/'metrics.csv',index=False)
    primary=binary[(binary.budget==3)&(binary.policy!='discount')].pivot(index='id',columns='policy',values='loss');rng=np.random.default_rng(20261231);comp=[]
    for mode in primary:
        delta=(primary.independent-primary[mode]).to_numpy();boot=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(1);comp.append(dict(policy=mode,gain=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),improved=int(sum(delta>1e-12)),degraded=int(sum(delta< -1e-12))))
    abst=df[df.loss.isna()].assign(abstain=lambda x:x.decision==2).groupby(['label','policy','budget','discount']).abstain.mean().reset_index();abst.to_csv(out/'abstention.csv',index=False)
    summary=dict(status='PASS execution',calibration_claims=611,heldout_claims=500,binary_claims=427,rows=len(df),comparisons=comp,invalid_stances=sum(s=='INVALID' for z in cache.values() for s in z['stances']),total_stances=sum(len(z['stances']) for z in cache.values()),extraction_seconds=sum(st.get('seconds',0) for z in cache.values() for st in z['stats']),seconds=time.time()-start,document_level_only=True,gold_evidence_replay=True,real_ancestry_validated=False,full_DAVA_controller=False,robust_one_step_sensitivity_not_certificate=True,matched_query_caps_not_compute=True,near_duplicate_sensitivity_pending=True)
    dump(out/'summary.json',summary);print(json.dumps(summary,indent=2));print('D-A07.3 restricted external: PASS execution')
if __name__=='__main__':main()
