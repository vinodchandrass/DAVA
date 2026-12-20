"""Representative held-out textual DAG evaluation; actual extraction, simulated probes.
Finite particle approximation; local certificates conditional on particle models.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from D_A06_3B_R1_corrected import read,call,normalize,rule,LABELS,sha
from D_A05_2_concealed_acquisition import bank,channels,risk,decision

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',default='llama3.2:3b');p.add_argument('--networks',type=int,default=96);p.add_argument('--output',default='results/D-A06-4');p.add_argument('--mock',action='store_true');a=p.parse_args();assert 1<=a.networks<=152
 src=Path('results/D-A06-3A');out=Path(a.output);out.mkdir(parents=True,exist_ok=True);start=time.time()
 manifest=json.loads((src/'manifest.json').read_text());assert all(sha(src/k)==v for k,v in manifest['files'].items())
 cp=Path('results/D-A06-3B-R1/calibration.json');channel=np.array(json.loads(cp.read_text())['channel']) if not a.mock else np.array([[.97,.01,.01],[.01,.97,.01],[.01,.01,.97],[.01,.01,.01]])
 assert channel.shape==(4,3) and np.all(channel>0) and np.allclose(channel.sum(0),1)
 cfg=dict(model=a.model,networks=a.networks,mock=a.mock,seed=20261229,script=sha(Path(__file__)),benchmark=sha(src/'manifest.json'),calibration=None if a.mock else sha(cp),horizon=3,particles_per_graph_truth=32)
 f=out/'config.json';assert not f.exists() or json.loads(f.read_text())==cfg;f.write_text(json.dumps(cfg,indent=2))
 obs=read(src/'test_observations.jsonl.gz');gt={g['id']:g for g in read(src/'test_ground_truth.jsonl.gz')};dev=read(src/'development_ground_truth.jsonl.gz');rng=np.random.default_rng(20261226);rng.permutation(len(read(src/'calibration_observations.jsonl.gz')));pool=rng.permutation(len(obs))[48:];chosen=np.random.default_rng(20261229).permutation(pool)[:a.networks]
 graphs={n:[g for g in dev if len(g['source_order'])==n] for n in (5,10,20,50)};trace=out/'extraction_traces.jsonl';cache={}
 if trace.exists():
  for l in trace.read_text(encoding='utf8').splitlines():z=json.loads(l);cache[z['key']]=z
 rows=[];cost=.005; modes=('static','independent','rule_factual','factual','joint_myopic','nominal','separate','paired')
 for ix,j in enumerate(chosen):
  e=obs[j];g=gt[e['id']];reports=sorted(e['reports'],key=lambda r:r['source_id']);ids=[r['source_id'] for r in reports];n=len(ids);r=np.array([z['source_reliability'] for z in reports]);pred={};stats=[]
  for k in range(0,n,4):
   batch=[{v:z[v] for v in ('source_id','text')} for z in reports[k:k+4]];key=f'{e["id"]}:{k}'
   if key not in cache:
    if a.mock:items=[dict(source_id=z['source_id'],stance=rule(z['text'])[0],parents=rule(z['text'])[1]) for z in batch];st={}
    else:items,st=call(a.model,e['claim'],batch)
    z=dict(key=key,items=items,stats=st)
    with trace.open('a',encoding='utf8') as f:f.write(json.dumps(z)+'\n')
    cache[key]=z
   z=cache[key];pred.update(normalize(z['items'],{v['source_id'] for v in batch},set(ids)));stats.append(z['stats'])
  ll=[pred.get(s,('INVALID',None,None)) for s in ids];rr=[rule(z['text']) for z in reports];rr=[(s,[v for v in pp if v in ids and v!=sid],None) for sid,(s,pp) in zip(ids,rr)]
  # Development graph bank only. Prior simulation marginalizes latent reports and extraction errors.
  gs=graphs[n];K=len(gs);W=np.zeros((K,n,n));I=np.array([v['innovation'] for v in gs]);S=np.zeros((K,n));
  for z,v in enumerate(gs):
   for i,(pa,w) in enumerate(zip(v['labels'],v['weights'])):
    jj=[ids.index(t) for t in pa['parents']];W[z,i,jj]=w;S[z,i]=bool(jj)
  rng=np.random.default_rng(20261230+int(j));U=rng.random((K,2,32,n));u=rng.random((3,n+1));y=g['truth'];truthparents={z['source_id']:z['parents'] for z in g['labels']}
  def posterior(extract,shift,det=False):
   inn=np.where(S,np.clip(I+shift,.01,.99),1);x=np.zeros_like(U,dtype=bool);logw=np.zeros(U.shape[:-1]);
   for i in range(n):
    q=inn[:,i,None,None]*np.array([1-r[i],r[i]])[None,:,None]+(1-inn[:,i,None,None])*np.einsum('kj,kypj->kyp',W[:,i,:i],x[:,:,:,:i]);x[:,:,:,i]=U[:,:,:,i]<q
    s,pa,_=extract[i];idx=LABELS.index(s)
    if det:lik=np.where(x[:,:,:,i],.999 if idx==1 else .001,.999 if idx==0 else .001) if idx<2 else 1.
    else:lik=.85*np.where(x[:,:,:,i],channel[idx,1],channel[idx,0])+.15*channel[idx,2]
    logw+=np.log(lik)
    if pa is not None:
     # Working attribution likelihood, not independently calibrated; soft support for graph hypotheses.
     for jj in range(i):
      pr=np.where(W[:,i,jj]>0,.42,.02);logw+=np.log(pr if ids[jj] in pa else 1-pr)[:,None,None]
   z=logsumexp(logw,axis=2);return np.exp(z-logsumexp(z))
  shifts=(0.,-.025,.025);bs=[posterior(ll,s) for s in shifts];rb=[posterior(rr,s,True) for s in shifts];cs=[]
  for s in shifts:
   C=channels((W,I,S));C[:,:,0]=[.2-s,.8+s];C[:,:,1:]=np.where(S[:,None,:]>0,.9+s,.1-s);cs.append(C)
  def upd(b,m,k,o):
   z=b*(cs[m][:,:,k] if o else 1-cs[m][:,:,k]);return z/z.sum()
  def base(b,h):
   stop=float(risk(b[:,1].sum()));
   if not h:return stop,-1
   q=(b*cs[0][:,:,0]).sum();v=cost+sum(w*base(upd(b,0,0,o),h-1)[0] for o,w in ((0,1-q),(1,q)));return (v,0) if v<stop-1e-12 else (stop,-1)
  def cont(b,bm,m,h,forced=None):
   k=base(b,h)[1] if forced is None else forced
   if k<0:return [bm[:,1].sum(),9*bm[:,0].sum(),.3][decision(b[:,1].sum())]
   q=(bm*cs[m][:,:,k]).sum();return cost+sum(w*cont(upd(b,0,k,o),upd(bm,m,k,o),m,h-1) for o,w in ((0,1-q),(1,q)))
  for mode in modes:
   tic=time.perf_counter();b=[v.copy() for v in (rb if mode=='rule_factual' else bs)];used=set();calls=sc=cert=reject=0
   if mode=='independent':
    logs=np.zeros(2)
    for i,(s,_,__) in enumerate(ll):
     idx=LABELS.index(s);q=np.array([1-r[i],r[i]]);logs+=np.log(.85*((1-q)*channel[idx,0]+q*channel[idx,1])+.15*channel[idx,2])
    b[0]=np.exp(logs-logsumexp(logs))[None,:]
   if mode not in ('static','independent'):
    for t in range(3):
     h=3-t;k=base(b[0],h)[1]
     if mode not in ('factual','rule_factual'):
      C=cs[0];q=(b[0][:,:,None]*C).sum((0,1));jv=(b[0][:,1,None]*C[:,1,:]).sum(0);pp=b[0][:,1].sum();v=risk(pp)-q*risk(jv/q)-(1-q)*risk((pp-jv)/(1-q));cand=sorted((i for i in range(1,n+1) if i not in used),key=lambda i:-v[i])[:2]
      if mode=='joint_myopic':
       cand=[0]+cand;k=max(cand,key=lambda i:v[i]);k=k if v[k]>cost else -1
      else:
       ref=np.array([cont(b[0],b[m],m,h) for m in range(3)]);best=0.
       for i in cand:
        val=np.array([cont(b[0],b[m],m,h,i) for m in range(3)]);paired=max(val-ref);sep=max(val)-min(ref);assert paired<=sep+1e-10
        score={'nominal':val[0]-ref[0],'paired':paired,'separate':sep}[mode]
        if score<best-1e-12:best=score;k=i
        if mode in ('paired','separate') and score>=-1e-12:reject+=1
       if k>0 and mode in ('paired','separate'):cert+=1;assert best<0
     if k<0:break
     prob=.2+.6*y if k==0 else .1+.8*bool(truthparents[ids[k-1]]);o=int(u[t,k]<prob);b=[upd(z,m,k,o) for m,z in enumerate(b)];calls+=1
     if k:used.add(k);sc+=1
   pp=float(b[0][:,1].sum());d=decision(pp);rows.append(dict(episode=e['id'],n=n,structure=g['structure'],policy=mode,truth=y,decision=d,posterior=pp,loss=[y,9*(1-y),.3][d]+cost*calls,brier=(pp-y)**2,calls=calls,structural_calls=sc,certified=cert,rejected=reject,controller_seconds=time.perf_counter()-tic,extraction_seconds=0 if mode=='rule_factual' else sum(s.get('seconds',0) for s in stats),input_tokens=0 if mode=='rule_factual' else sum(s.get('input_tokens',0) for s in stats),output_tokens=0 if mode=='rule_factual' else sum(s.get('output_tokens',0) for s in stats)))
  print('network',ix+1,'/',a.networks,flush=True)
 df=pd.DataFrame(rows);assert len(df)==a.networks*len(modes) and (df.calls<=3).all();df.to_csv(out/'policy_grid.csv',index=False);metrics=df.groupby('policy')[['loss','brier','calls','structural_calls','certified','rejected','controller_seconds','extraction_seconds','input_tokens','output_tokens']].mean().reset_index().to_dict('records');wide=df.pivot(index='episode',columns='policy',values='loss');rng=np.random.default_rng(20261231);comparisons=[]
 for m in modes:
  delta=(wide.factual-wide[m]).to_numpy();boot=delta[rng.integers(0,len(delta),(5000,len(delta)))].mean(1);comparisons.append(dict(policy=m,gain=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),improved=int((delta>1e-12).sum()),degraded=int((delta< -1e-12).sum())))
 summary=dict(status='PASS execution',mock=a.mock,networks=a.networks,rows=len(df),llm_batches=len(cache),matched_query_horizon_not_compute=True,synthetic_tools=True,particle_approximation=True,local_certificate_only=True,metrics=metrics,comparisons=comparisons,seconds=time.time()-start);(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('D-A06.4: PASS execution')
if __name__=='__main__':main()
