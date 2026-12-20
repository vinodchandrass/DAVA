"""Targeted four-state diagnostic, actual Ollama extraction, simulated tools.
Run from DAVA root. No claim of representative or full-policy certification.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
from functools import lru_cache
import numpy as np
from D_A06_3B_R1_corrected import call, normalize, LABELS

COST=.005
MODES=('static','factual','joint','nominal','separate','paired','known_ancestry')
Y=np.array([0,0,1,1]); G=np.array([0,1,0,1])
def risk(b,cfa,cu):return min(b@Y,cfa*(1-b@Y),cu)
def decision(b,cfa,cu):return int(np.argmin([b@Y,cfa*(1-b@Y),cu]))
def update(b,k,o):
    z=b*(k if o else 1-k); return z/z.sum()
def channels(a,ri,rd,shift):
    return np.array([np.where(Y,a+shift,1-a-shift),np.where(G,a+shift,1-a-shift),np.where(Y,np.where(G,rd,ri)+shift,1-np.where(G,rd,ri)-shift)])
def solve(bs,ks,h,cfa,cu,mode):
    # Local candidate followed by fixed nominal factual/evidence baseline.
    def base(b,h,actions):
        best=(risk(b,cfa,cu),-1)
        if h:
            for a in actions:
                k=ks[0][a]; p=b@k
                q=COST+sum(w*base(update(b,k,o),h-1,actions)[0] for o,w in ((0,1-p),(1,p)))
                if q<best[0]-1e-12:best=(q,a)
        return best
    def cont(b0,bm,m,h,forced=None):
        a=base(b0,h,(0,2))[1] if forced is None else forced
        if a==-1:
            d=decision(b0,cfa,cu);p=bm@Y;return [p,cfa*(1-p),cu][d]
        k=ks[m][a];p=bm@k
        return COST+sum(w*cont(update(b0,ks[0][a],o),update(bm,k,o),m,h-1) for o,w in ((0,1-p),(1,p)))
    if not h or mode=='static':return -1,None
    if mode=='joint':return base(bs[0],h,(0,1,2))[1],None
    a=base(bs[0],h,(0,2))[1]
    if mode in ('factual','known_ancestry'):return a,None
    ref=np.array([cont(bs[0],b,m,h) for m,b in enumerate(bs)])
    val=np.array([cont(bs[0],b,m,h,1) for m,b in enumerate(bs)])
    paired=float(max(val-ref));separate=float(max(val)-min(ref));nominal=float(val[0]-ref[0]);assert paired<=separate+1e-10
    score={'nominal':nominal,'separate':separate,'paired':paired}[mode]
    return (1 if score < -1e-12 else a),dict(nominal=nominal,paired=paired,separate=separate,accepted=bool(score < -1e-12))
def belief(stances,channel,r,rho,shift):
    # Initial reports either independent or perfect copies of a single latent root.
    # Independent extraction errors conditional on latent report; no explicit attribution.
    b=[]
    for y,g in zip(Y,G):
        p=r+shift if y else 1-r-shift
        l0=[channel[LABELS.index(s),0] for s in stances];l1=[channel[LABELS.index(s),1] for s in stances]
        likelihood=(1-p)*np.prod(l0)+p*np.prod(l1) if g else np.prod((1-p)*np.array(l0)+p*np.array(l1))
        b.append(.5*(rho if g else 1-rho)*likelihood)
    b=np.array(b);return b/b.sum()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='results/D-A06-3C');ap.add_argument('--model',default='llama3.2:3b');ap.add_argument('--mock',action='store_true');a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    cp=Path('results/D-A06-3B-R1/calibration.json');channel=np.array(json.loads(cp.read_text())['channel']) if not a.mock else np.array([[.98,.01,.01],[.01,.98,.01],[.005,.005,.97],[.005,.005,.01]])
    assert channel.shape==(4,3) and np.allclose(channel.sum(0),1) and np.all(channel>0)
    rng=np.random.default_rng(20261228);rows=[];traces=[];checks=0;rejects=0;start=time.time()
    # Fixed factorial diagnostic design, deliberately not a population sample.
    for i,(r,rho,ri,rd,cfa,cu) in enumerate([(r,rho,ri,rd,cfa,cu) for r in (.8,.9) for rho in (.1,.5) for ri,rd in ((.95,.5),(.85,.6)) for cfa,cu in ((19,.4),(4,.2))]):
        claim='the device met the specified tolerance'; reports=[dict(source_id=f'S{j+1:03d}',text='The available findings favor the conclusion that '+claim+'.') for j in range(2)]
        if a.mock:items=[dict(source_id=z['source_id'],stance='SUPPORT',parents=[]) for z in reports];stats={}
        else:items,stats=call(a.model,claim,reports)
        ids={z['source_id'] for z in reports};pred=normalize(items,ids,ids);stances=[pred.get(z['source_id'],('INVALID',None,None))[0] for z in reports]
        traces.append(dict(case=i,items=items,stats=stats,stances=stances))
        # Conditional on actual expressed reports both SUPPORT; truth sampled from exact latent-report posterior, not inferred LLM output.
        exact=np.array([.5*(rho if g else 1-rho)*(r if y else 1-r)**(1 if g else 2) for y,g in zip(Y,G)]);exact/=exact.sum()
        state=int(rng.choice(4,p=exact));y=int(Y[state]);g=int(G[state]);u=rng.random((3,3))
        shifts=(0.,-.025,.025);bs=[belief(stances,channel,r,rho,s) for s in shifts];ks=[channels(.8,ri,rd,s) for s in shifts]
        # exact nominal tool channel, same uniforms for all policies
        for mode in MODES:
            b=[z.copy() for z in bs];calls=struct=0;cert=[]
            if mode=='known_ancestry':
                b=[z*(G==g)/(z*(G==g)).sum() for z in b]
            for t in range(3):
                act,info=solve(b,ks,3-t,cfa,cu,mode)
                if info is not None:
                    cert.append(info)
                    if mode in ('paired','separate'):
                        if info['accepted']:checks+=1;assert info['paired']<0
                        else:rejects+=1
                if act<0:break
                o=int(u[t,act]<ks[0][act,state]);b=[update(z,k[act],o) for z,k in zip(b,ks)];calls+=1;struct+=int(act==1)
            d=decision(b[0],cfa,cu);rows.append(dict(case=i,policy=mode,truth=y,shared=g,decision=d,loss=[y,cfa*(1-y),cu][d]+COST*calls,calls=calls,structural_calls=struct,certificates=json.dumps(cert)))
        print('case',i+1,'/ 16',flush=True)
    with (out/'policy_grid.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (out/'extraction_traces.jsonl').open('w',encoding='utf8') as f:
        for z in traces:f.write(json.dumps(z)+'\n')
    summary=dict(status='PASS execution',mock=a.mock,cases=16,rows=len(rows),actual_llm_calls=0 if a.mock else 16,invalid_stances=sum(s=='INVALID' for z in traces for s in z['stances']),certified_actions=checks,rejected_candidates=rejects,local_certificate_only=True,synthetic_tools=True,representative=False,matched_query_horizon_not_compute=True,calibration_sha256=None if a.mock else hashlib.sha256(cp.read_bytes()).hexdigest(),metrics=[dict(policy=m,mean_loss=float(np.mean([z['loss'] for z in rows if z['policy']==m])),structural_calls=sum(z['structural_calls'] for z in rows if z['policy']==m)) for m in MODES],seconds=time.time()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('D-A06.3C: PASS execution')
if __name__=='__main__':main()
