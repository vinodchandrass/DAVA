import zipfile,gzip,json,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.metrics import brier_score_loss,log_loss
z=zipfile.ZipFile(sys.argv[1]); out=Path(__file__).parent
def read(n):
 b=z.read(n.replace('/','\\'));return [json.loads(x) for x in (gzip.decompress(b) if n.endswith('.gz') else b).splitlines()]
obs={x['id']:x for x in read('D-A06-3A/test_observations.jsonl.gz')}; gt={x['id']:x for x in read('D-A06-3A/test_ground_truth.jsonl.gz')}
paths={'Llama':'D-A06-4/extraction_traces.jsonl','Qwen':'D-A06-5/evaluation/extraction_traces.jsonl'}
models={}
for name,path in paths.items():
 d={}
 for x in read(path):
  id=x['key'].split(':')[0]; a=d.setdefault(id,{})
  for r in x['items']:
   assert r['source_id'] not in a or a[r['source_id']]==r['stance'];a[r['source_id']]=r['stance']
 models[name]=d
ids=sorted(set(models['Llama'])&set(models['Qwen'])&set(obs));print('matched networks',len(ids))
def rule(t):
 if t.startswith(('According to the findings, there is support','The available findings favor')):return 'SUPPORT'
 if t.startswith(('According to the findings, there is evidence against','The available findings challenge')):return 'CONTRADICT'
 if t.startswith('The findings were insufficient'):return 'UNCLEAR'
 return 'INVALID'
# fixed common symmetric stance channel, same first three source IDs, no structural inference
rows=[]
for name in ['Rule','Llama','Qwen']:
 for id in ids:
  rr=sorted(obs[id]['reports'],key=lambda x:x['source_id'])[:3]; labels={r['source_id']:r['expressed_stance'] for r in gt[id]['labels']}; ss=[rule(r['text']) if name=='Rule' else models[name][id].get(r['source_id'],'INVALID') for r in rr]; y=gt[id]['truth']; p=expit(sum({'SUPPORT':1,'CONTRADICT':-1}.get(s,0)*np.log(4) for s in ss)); d=np.argmin([p,9*(1-p),.3]); loss=[y,9*(1-y),.3][d]+.005*len(rr);rows.append(dict(model=name,id=id,y=y,p=p,loss=loss,correct=sum(s==labels[r['source_id']] for s,r in zip(ss,rr)),n=len(rr),decision=int(d)))
d=pd.DataFrame(rows); res=[]
for name,g in d.groupby('model'):
 res.append(dict(model=name,n=len(g),stance_accuracy=g.correct.sum()/g.n.sum(),brier=brier_score_loss(g.y,g.p),logloss=log_loss(g.y,g.p),loss=g.loss.mean(),accept=sum(g.decision==1),reject=sum(g.decision==0),abstain=sum(g.decision==2)))
print(pd.DataFrame(res).to_string(index=False));pd.DataFrame(res).to_csv(out/'X13_results.csv',index=False)
