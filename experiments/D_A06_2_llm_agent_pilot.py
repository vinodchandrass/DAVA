"""DAVA V3.1 integration pilot: real LLM, controlled synthetic DAG tools."""
import argparse, json, time, hashlib, urllib.request, os
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import D_A05_1_network_generator as gen
import D_A05_2_concealed_acquisition as old

METHODS=['M01_direct','M02_factual','M03_joint','M04_nominal','M05_paired','M06_controller']
COST=.005
DEC=['REJECT','ACCEPT','ABSTAIN']
def update(b,c,a,o):
    z=b*(c[:,:,a] if o else 1-c[:,:,a]); return z/z.sum()
def call(model,prompt):
    body=dict(model=model,prompt=prompt,format='json',stream=False,think=False,keep_alive='30m',options=dict(temperature=0,num_predict=96,num_ctx=2048,seed=20261224))
    req=urllib.request.Request('http://127.0.0.1:11434/api/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=180) as f: raw=json.load(f)
    try: obj=json.loads(raw['response']); obj=obj if isinstance(obj,dict) else {}
    except (ValueError,KeyError): obj={}
    return obj,raw

def planner(bs,cs):
    @lru_cache(None)
    def beliefs(hist):
        if not hist:return bs
        a,o=hist[-1];return tuple(update(b,c,a,o) for b,c in zip(beliefs(hist[:-1]),cs))
    @lru_cache(None)
    def base(hist,h):
        b=beliefs(hist); d=old.decision(b[0][:,1].sum()); stop=tuple(float([p,9*(1-p),.3][d]) for p in (z[:,1].sum() for z in b))
        if not h:return -1,stop
        v=q(hist,h,0);return (0,v) if v[0]<stop[0]-1e-12 else (-1,stop)
    @lru_cache(None)
    def q(hist,h,a):
        if a==-1:
            b=beliefs(hist);d=old.decision(b[0][:,1].sum());return tuple(float([p,9*(1-p),.3][d]) for p in (z[:,1].sum() for z in b))
        assert h>0
        children=[base(hist+((a,o),),h-1)[1] for o in (0,1)]
        return tuple(float(COST+(1-p)*children[0][i]+p*children[1][i]) for i,p in enumerate((b*c[:,:,a]).sum() for b,c in zip(beliefs(hist),cs)))
    return beliefs,base,q

def main():
    p=argparse.ArgumentParser();p.add_argument('--episodes',type=int,default=4);p.add_argument('--model',default='llama3.2:3b');p.add_argument('--input',default='results/D-A05-1');p.add_argument('--output',default='results/D-A06-2-pilot');a=p.parse_args();assert a.episodes>0
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);src=Path(a.input)/'development_ground_truth.jsonl.gz';dev=old.read(src)
    manifest=dict(episodes=a.episodes,model=a.model,seed=20261224,budgets=[2,3],methods=METHODS,development_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),synthetic_tools=True,matched_query_budget_only=True)
    mf=out/'manifest.json';canonical=json.dumps(manifest,sort_keys=True)
    if mf.exists() and mf.read_text()!=canonical:raise ValueError('Manifest mismatch: choose a new output directory')
    mf.write_text(canonical);path=out/'episodes.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else [];done={(r['episode'],r['budget'],r['method']) for r in rows}
    assert len(done)==len(rows)
    for i in range(a.episodes):
        rng=np.random.default_rng(20261224+i);n=gen.SIZES[i%4];typ=gen.TYPES[i%6];pa=gen.graph(n,typ,rng);r=rng.uniform(.55,.95,n);inn=[rng.uniform(.05,.8) if z else 1. for z in pa];w=[rng.dirichlet(np.ones(len(z))).tolist() if z else [] for z in pa];y=int(rng.integers(2));x=[]
        for j in range(n):x.append(int(rng.random()<gen.probability(y,x,pa,r,inn,w,j)))
        B=old.bank(dev,n);W,I,S=B;bs=[];cs=[]
        for shift in (0,-.05,.05):
            bm=(W,np.where(S>0,np.clip(I+shift,.01,.99),1),S);c=old.channels(bm);c[:,0,0]=.2-shift;c[:,1,0]=.8+shift;c[:,:,1:]=np.where(S[:,None,:]>0,.9+shift,.1-shift);bs.append(old.belief(np.array(x),r,bm));cs.append(c)
        tape=rng.random((3,n+1))
        for h in (2,3):
            for method in METHODS:
                if (i,h,method) in done:continue
                beliefs,base,q=planner(tuple(bs),tuple(cs));hist=();trace=[];invalid=certified=overrides=llm_calls=input_tokens=output_tokens=0;llm_seconds=0.;start=time.perf_counter();controlled=method in METHODS[3:];d=2
                for step in range(h+1):
                    rem=h-step;allowed=[-1] if not rem or method==METHODS[0] else [-1,0]+([j for j in range(1,n+1) if j not in {k for k,o in hist}] if method!=METHODS[1] else [])
                    obj={};proposal=-1
                    if method!=METHODS[5]:
                        prompt=f'Fictional claim: sample contains marker Z. Source reports (1 supports, 0 opposes): {x}. Source accuracies: {r.round(3).tolist()}. Reports may share ancestry. Action -1 stops; 0 is a noisy factual test (80% accuracy); action j>=1 checks whether source j (1-based) has parents (90% accuracy). Observations (action,result): {hist}. Remaining queries: {rem}. Allowed actions: {allowed}. Loss false accept 9, false reject 1, abstain .3, query .005. Return JSON only with integer action and decision REJECT, ACCEPT or ABSTAIN.'
                        t=time.perf_counter();obj,raw=call(a.model,prompt);llm_seconds+=time.perf_counter()-t;llm_calls+=1;input_tokens+=raw.get('prompt_eval_count',0);output_tokens+=raw.get('eval_count',0);proposal=obj.get('action');valid=type(proposal) is int and proposal in allowed and obj.get('decision') in DEC
                        if not valid:invalid+=1;proposal=-1;obj={}
                        trace.append(dict(prompt=prompt,response=raw.get('response'),done_reason=raw.get('done_reason'),valid=valid,proposal=proposal))
                    action=proposal
                    if controlled:
                        ba,bv=base(hist,rem);action=ba
                        if method!=METHODS[5] and obj and proposal!=ba:
                            v=q(hist,rem,proposal);delta=np.array(v)-np.array(bv);score=float(max(delta) if method==METHODS[4] else delta[0]);trace.append(dict(candidate=proposal,baseline=ba,delta=delta.tolist(),score=score))
                            if score < -1e-12:action=proposal;certified+=int(method==METHODS[4])
                        overrides+=int(method!=METHODS[5] and action!=proposal)
                    if action==-1:
                        d=old.decision(beliefs(hist)[0][:,1].sum()) if controlled else DEC.index(obj.get('decision','ABSTAIN'));break
                    assert rem>0 and action in allowed
                    prob=.2+.6*y if action==0 else .1+.8*bool(pa[action-1]);o=int(tape[step,action]<prob);hist+=((action,o),);trace.append(dict(executed=action,observation=o))
                row=dict(episode=i,budget=h,method=method,n=n,structure=typ,truth=y,decision=DEC[d],loss=float([y,9*(1-y),.3][d]+COST*len(hist)),tool_calls=len(hist),structural_calls=sum(k>0 for k,o in hist),llm_calls=llm_calls,input_tokens=input_tokens,output_tokens=output_tokens,invalid=invalid,certified=certified,overrides=overrides,planning_states=base.cache_info().misses+q.cache_info().misses,seconds=time.perf_counter()-start,llm_seconds=llm_seconds,trace=trace)
                assert row['tool_calls']<=h
                with path.open('a',encoding='utf8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                rows.append(row);print(i+1,h,method,'calls',len(hist),'invalid',invalid,flush=True)
    assert len(rows)==a.episodes*2*len(METHODS);df=pd.DataFrame(rows);df.groupby(['budget','method'])[['loss','tool_calls','structural_calls','llm_calls','input_tokens','output_tokens','invalid','certified','overrides','planning_states','seconds','llm_seconds']].mean().to_csv(out/'summary.csv');print('PASS execution:',len(rows),'evaluations; invalid responses:',sum(r['invalid'] for r in rows),flush=True)
if __name__=='__main__':main()
