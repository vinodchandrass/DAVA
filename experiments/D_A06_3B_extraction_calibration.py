import argparse,csv,gzip,hashlib,json,re,time,urllib.request
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
LABELS=['CONTRADICT','SUPPORT','UNCLEAR','INVALID']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return [json.loads(l) for l in f]
def rule(text):
    s=text.lower(); label='UNCLEAR'
    if re.search(r'\b(contradict\w*|inconsistent|against|disput\w*|challeng\w*)\b',s):label='CONTRADICT'
    elif re.search(r'\b(support\w*|consistent|favor\w*|corroborat\w*)\b',s):label='SUPPORT'
    return label,sorted(set(re.findall(r'\bS\d{3}\b',text)))
def call(model,claim,reports):
    prompt='Extract the expressed stance of each report toward the claim, not whether the claim is true. SUPPORT, CONTRADICT, or UNCLEAR. Extract only explicitly attributed parent source IDs; never infer hidden parents. Return JSON object {"reports":[{"source_id":"S001","stance":"SUPPORT","parents":[],"confidence":0.9}]} with one entry per input. Confidence is probability your stance extraction is correct. Claim: '+claim+'\nReports: '+json.dumps(reports)
    payload=dict(model=model,prompt=prompt,stream=False,format='json',options=dict(temperature=0,seed=20261226,num_ctx=4096,num_predict=1200),keep_alive='30m')
    t=time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:11434/api/generate',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'}),timeout=300) as f:r=json.load(f)
    try: items=json.loads(r['response'])['reports']; assert isinstance(items,list)
    except (ValueError,KeyError,TypeError,AssertionError):items=[]
    return items,dict(seconds=time.perf_counter()-t,input_tokens=r.get('prompt_eval_count',0),output_tokens=r.get('eval_count',0),done_reason=r.get('done_reason'))
def normalize(items,ids,allowed):
    result={}; counts=Counter(i.get('source_id') for i in items if isinstance(i,dict) and isinstance(i.get('source_id'),str))
    for i in items:
        if not isinstance(i,dict):continue
        sid=i.get('source_id'); s=i.get('stance'); p=i.get('parents'); c=i.get('confidence')
        if not isinstance(sid,str) or sid not in ids or counts[sid]!=1:continue
        if s not in LABELS[:3] or not isinstance(p,list) or any(not isinstance(x,str) or x not in allowed or x==sid for x in p) or not isinstance(c,(float,int)) or isinstance(c,bool) or not 0<=c<=1:continue
        result[sid]=(s,sorted(set(p)),float(c))
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',default='results/D-A06-3A');ap.add_argument('--output',default='results/D-A06-3B-pilot');ap.add_argument('--model',default='llama3.2:3b');ap.add_argument('--networks',type=int,default=24);ap.add_argument('--batch',type=int,default=8);a=ap.parse_args();assert 1<=a.batch<=10 and 1<=a.networks<=200
    src=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True); manifest=json.loads((src/'manifest.json').read_text());assert all(sha(src/k)==v for k,v in manifest['files'].items()),'Benchmark fingerprint mismatch'
    cfg=dict(model=a.model,networks=a.networks,batch=a.batch,seed=20261226,script=sha(Path(__file__)),benchmark=sha(src/'manifest.json')); cp=out/'config.json'; trace=out/'batches.jsonl'
    if cp.exists():assert json.loads(cp.read_text())==cfg,'Use a new output directory for changed configuration'
    else:cp.write_text(json.dumps(cfg,indent=2))
    cache={}
    if trace.exists():
        for l in trace.read_text(encoding='utf8').splitlines():
            z=json.loads(l);cache[z['key']]=z
    rows=[]; rng=np.random.default_rng(20261226)
    for split in ('calibration','test'):
        obs=read(src/f'{split}_observations.jsonl.gz'); truth={x['id']:x for x in read(src/f'{split}_ground_truth.jsonl.gz')}; chosen=rng.permutation(len(obs))[:a.networks]
        for ix,j in enumerate(chosen):
            e=obs[j];g=truth[e['id']]; labels={x['source_id']:x for x in g['labels']}; allowed=set(labels)
            for k in range(0,len(e['reports']),a.batch):
                batch=[{v:r[v] for v in ('source_id','text')} for r in e['reports'][k:k+a.batch]]; key=f'{split}:{e["id"]}:{k}'
                if key not in cache:
                    items,stats=call(a.model,e['claim'],batch); z=dict(key=key,items=items,stats=stats)
                    with trace.open('a',encoding='utf8') as f:f.write(json.dumps(z)+'\n')
                    cache[key]=z
                pred=normalize(cache[key]['items'],{r['source_id'] for r in batch},allowed)
                for r in batch:
                    sid=r['source_id'];t=labels[sid];rs,rp=rule(r['text']);ls,lp,c=pred.get(sid,('INVALID',[],None));rows.append(dict(split=split,episode=e['id'],source=sid,truth=t['expressed_stance'],explicit=t['explicit_parents'],rule=rs,rule_parents=rp,llm=ls,llm_parents=lp,confidence=c))
            print(split,ix+1,'/',a.networks,flush=True)
    cal=[r for r in rows if r['split']=='calibration']; counts=np.ones((4,3)); bins=defaultdict(list)
    for r in cal:
        counts[LABELS.index(r['llm']),LABELS.index(r['truth'])]+=1
        if r['confidence'] is not None:bins[min(4,int(r['confidence']*5))].append(int(r['llm']==r['truth']))
    # P(extracted label | expressed stance), including invalid; columns sum to one.
    channel=counts/counts.sum(axis=0); conf={i:(sum(bins[i])+1)/(len(bins[i])+2) for i in range(5)}
    (out/'calibration.json').write_text(json.dumps(dict(labels=LABELS,channel=channel.tolist(),confidence_bins=conf,bin_counts={i:len(bins[i]) for i in range(5)},smoothing=1),indent=2))
    metrics=[]
    for split in ('calibration','test'):
        rr=[r for r in rows if r['split']==split]
        for method in ('rule','llm'):
            tp=fp=fn=0
            for r in rr:
                p=set(r[method+'_parents']);t=set(r['explicit']);tp+=len(p&t);fp+=len(p-t);fn+=len(t-p)
            m=dict(split=split,method=method,reports=len(rr),stance_accuracy=sum(r[method]==r['truth'] for r in rr)/len(rr),invalid=sum(r[method]=='INVALID' for r in rr),edge_precision=tp/max(1,tp+fp),edge_recall=tp/max(1,tp+fn),edge_f1=2*tp/max(1,2*tp+fp+fn))
            if method=='llm':
                valid=[r for r in rr if r['confidence'] is not None];m['confidence_brier_raw']=float(np.mean([(r['confidence']-int(r['llm']==r['truth']))**2 for r in valid])) if valid else None;m['confidence_brier_calibrated']=float(np.mean([(conf[min(4,int(r['confidence']*5))]-int(r['llm']==r['truth']))**2 for r in valid])) if valid else None
            metrics.append(m)
    with (out/'predictions.jsonl').open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    result=dict(status='PASS execution',networks_per_split=a.networks,reports=len(rows),llm_batches=len(cache),metrics=metrics,synthetic=True,calibration_fit_on_calibration_only=True,actual_claim_truth_calibration=False)
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print('D-A06.3B: PASS execution')
if __name__=='__main__':main()
