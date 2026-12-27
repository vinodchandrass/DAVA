import zipfile,json,io,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss,log_loss,roc_auc_score
z=zipfile.ZipFile(sys.argv[1]); out=Path(__file__).parent
read=lambda n:[json.loads(x) for x in z.read(n.replace('/','\\')).splitlines()]
cal=read('D-A07-2A/calibration.jsonl'); test=read('D-A07-2A/heldout.jsonl'); dev=read('D-A07-2A/development.jsonl')
assert not ({r['id'] for r in cal}&{r['id'] for r in test})
assert not ({r['id'] for r in dev}&{r['id'] for r in test})
cfg=json.loads(z.read('D-A07-3-A08\\calibration.json')); prior=cfg['prior']; channel=np.array(cfg['channel'])
# infer archived channel row mapping by matching one-step archived posteriors, without labels
p=pd.read_csv(io.BytesIO(z.read('D-A07-3-A08\\policy_grid.csv'))); one=p[(p.policy=='independent')&(p.budget==1)&(p.discount==0)]
cache=lambda id:json.loads(z.read('D-A07-3-A08\\cache\\'+id+'.json'))['stances']
from itertools import permutations
stances=sorted(set(s for r in cal+test for s in cache(r['id'])))
print('stances',stances)
assert len(stances)==4
pred=expit(logit(prior)+np.log(channel[:,1]/channel[:,0])); mapping={}
for s in stances:
 vals=[r.posterior for r in one.itertuples() if cache(r.id) and cache(r.id)[0]==s and r.calls==1]
 if vals: mapping[s]=int(np.argmin(abs(pred-np.median(vals))))
print('mapping',mapping,pred)
mapping["INVALID"]=next(iter(set(range(4))-set(mapping.values())))
assert len(set(mapping.values()))==4
# fixed independent first-three evidence replay; fit on original calibration partition only, never heldout labels
def build(records):
 rows=[]
 for r in records:
  if r['label'] not in ('Supported','Refuted'):continue
  ss=cache(r['id'])[:3]; x=logit(prior)+sum(np.log(channel[mapping[s],1]/channel[mapping[s],0]) for s in ss)
  rows.append((r['id'],int(r['label']=='Supported'),x,len(ss)))
 return pd.DataFrame(rows,columns=['id','y','logodds','calls'])
a,b=build(cal),build(test)
# channel was estimated on same calibration data: not independent calibration training; heldout evaluation remains separate
m=LogisticRegression(C=1,solver='lbfgs').fit(a[['logodds']],a.y)
rows=[]
for name,pr in [('original',expit(b.logodds)),('recalibrated',m.predict_proba(b[['logodds']])[:,1])]:
 y=b.y.to_numpy(); pr=np.asarray(pr); risks=np.stack([pr,9*(1-pr),np.full(len(pr),.3)],axis=1); d=risks.argmin(axis=1); loss=np.where(d==0,y,np.where(d==1,9*(1-y),.3))+.005*b.calls
 rows.append(dict(method=name,n=len(y),brier=brier_score_loss(y,pr),logloss=log_loss(y,pr),auc=roc_auc_score(y,pr),accept=int(sum(d==1)),false_accept=int(sum((d==1)&(y==0))),reject=int(sum(d==0)),false_reject=int(sum((d==0)&(y==1))),abstain=int(sum(d==2)),mean_loss=float(loss.mean()),max_p=float(max(pr))))
print('fit',len(a),m.intercept_,m.coef_); print(pd.DataFrame(rows).to_string(index=False)); pd.DataFrame(rows).to_csv(out/'X12_results.csv',index=False)
(out/'X12_metadata.json').write_text(json.dumps(dict(calibration_binary=len(a),heldout_binary=len(b),intercept=m.intercept_.tolist(),slope=m.coef_.tolist(),mapping=mapping,scope='fixed first-three cached stances; terminal recalibration only; calibration partition reused for original channel; not adaptive replay'),indent=2))
