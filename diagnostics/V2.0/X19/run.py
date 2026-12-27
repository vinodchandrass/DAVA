import tarfile,json,sys,collections,hashlib,time,platform
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from scipy.special import expit,logit
from scipy.sparse import hstack
P=Path(__file__).parent; start=time.perf_counter(); archive=Path(sys.argv[1]); rng=np.random.default_rng(19)
with tarfile.open(archive) as t:
 def read(n):return [json.loads(x) for x in t.extractfile('data/'+n+'.jsonl')]
 tr,dv,cor=map(read,['claims_train','claims_dev','corpus'])
 docs={x['doc_id']:x['abstract'] for x in cor}
def ids(x):return set(x['cited_doc_ids'])|set(map(int,x['evidence']))
def label(x):
 s={e['label'] for es in x['evidence'].values() for e in es};return int('SUPPORT' in s) if len(s)==1 else None
# connected document groups prevent training/calibration document overlap
parent={}
def root(i):
 parent.setdefault(i,i)
 if parent[i]!=i:parent[i]=root(parent[i])
 return parent[i]
for x in tr:
 d=sorted(ids(x));
 for j in d[1:]:parent[root(j)]=root(d[0])
groups=[root(min(ids(x))) if ids(x) else -x['id']-1 for x in tr]
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=19).split(tr,groups=groups)); fit=[tr[i] for i in a];cal=[tr[i] for i in b]; trainids=set().union(*map(ids,tr)); assert not set().union(*map(ids,fit))&set().union(*map(ids,cal))
# rank sentences by lexical similarity; train classifier only on annotated rationale sentences in fit
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=40000,sublinear_tf=True);v.fit([x['claim'] for x in fit]+[s for d in set().union(*map(ids,fit)) for s in docs[d]])
def features(cl,ss):
 q=v.transform([cl]*len(ss)); z=v.transform(ss); return hstack([q,z,q.multiply(z),abs(q-z)],format='csr')
cl=[];ss=[];yy=[]
for x in fit:
 for d,es in x['evidence'].items():
  for e in es:
   for i in e['sentences']:cl.append(x['claim']);ss.append(docs[int(d)][i]);yy.append(int(e['label']=='SUPPORT'))
model=LogisticRegression(max_iter=500,C=1,random_state=19).fit(features.__wrapped__(cl,ss) if hasattr(features,'__wrapped__') else hstack([v.transform(cl),v.transform(ss),v.transform(cl).multiply(v.transform(ss)),abs(v.transform(cl)-v.transform(ss))],format='csr'),yy)
def observations(x):
 # only cited documents, not evidence labels or rationale indices
 pairs=[(d,i,s) for d in sorted(set(x['cited_doc_ids'])) for i,s in enumerate(docs[d])];
 if not pairs:return []
 texts=[p[2] for p in pairs];sim=(v.transform(texts)@v.transform([x['claim']]).T).toarray().ravel(); order=np.argsort(-sim,kind='stable'); prob=model.predict_proba(features(x['claim'],texts))[:,1];return [(pairs[i][0],float(prob[i]),float(sim[i])) for i in order]
# fit binary observation channel on calibration first ranked sentence, no gold rationale selection
co=[(label(x),observations(x)) for x in cal if label(x)!=None];co=[(y,o) for y,o in co if o];prior=(sum(y for y,o in co)+1)/(len(co)+2); rates=[(sum(o[0][1]>=.5 for y,o in co if y==k)+1)/(sum(y==k for y,o in co)+2) for k in (0,1)]
# train-only channel, fixed original AVeriTeC costs; myopic risk reduction reused conceptually, not original full controller
C=.005
def risk(p):return min(9*(1-p),p,.3)
def update(p,z,w):return float(expit(logit(p)+w*np.log((rates[1] if z else 1-rates[1])/(rates[0] if z else 1-rates[0]))))
def run(o,policy):
 p=prior;seen=set();calls=0
 for d,s,_ in o:
  if calls==3:break
  if policy in ('document','adaptive') and d in seen:continue
  w=.5 if policy=='discount' and d in seen else 1
  if policy=='adaptive':
   z=p*rates[1]+(1-p)*rates[0]; gain=risk(p)-z*risk(update(p,1,w))-(1-z)*risk(update(p,0,w))
   if gain<=C:break
  p=update(p,s>=.5,w);seen.add(d);calls+=1
  if policy=='single':break
 return p,calls
rows=[]; audit=[]
for x in dv:
 y=label(x);disjoint=not bool(ids(x)&trainids);audit.append(dict(id=x['id'],binary=y is not None,disjoint=disjoint,annotated_docs=len(x['evidence']),cited_docs=len(x['cited_doc_ids'])))
 if y is None:continue
 o=observations(x)
 for policy in ['single','independent','document','discount','adaptive','abstain','reject']:
  p,n=run(o,policy) if policy not in ('abstain','reject') else (prior,0);a=['accept','reject','abstain'][np.argmin([9*(1-p),p,.3])] if policy not in ('abstain','reject') else policy
  loss=(9*(1-y) if a=='accept' else y if a=='reject' else .3)+C*n;rows.append(dict(id=x['id'],disjoint=disjoint,y=y,policy=policy,p=p,calls=n,decision=a,loss=loss))
f=pd.DataFrame(rows);out=[]
for scope,g in [('all',f),('disjoint',f[f.disjoint])]:
 base=g[g.policy=='independent'].set_index('id').loss
 for pol,h in g.groupby('policy'):
  delta=h.set_index('id').loss-base; boot=rng.choice(delta.to_numpy(),(5000,len(delta)),replace=True).mean(1); covered=h.decision!='abstain';fa=((h.decision=='accept')&(h.y==0)).sum();fr=((h.decision=='reject')&(h.y==1)).sum();out.append(dict(scope=scope,policy=pol,n=len(h),loss=h.loss.mean(),calls=h.calls.mean(),brier=brier_score_loss(h.y,h.p),logloss=log_loss(h.y,h.p,labels=[0,1]),auc=roc_auc_score(h.y,h.p),coverage=covered.mean(),accept=int((h.decision=='accept').sum()),false_accept=int(fa),false_reject=int(fr),selective_error=(fa+fr)/covered.sum() if covered.sum() else None,delta=delta.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
pd.DataFrame(out).to_csv(P/'summary.csv',index=False);pd.DataFrame(audit).to_csv(P/'eligibility.csv',index=False);f.to_csv(P/'private_claim_results.csv',index=False)
meta=dict(train=len(tr),dev=len(dv),corpus=len(cor),fit=len(fit),calibration=len(cal),calibration_binary=len(co),fit_rationales=len(yy),prior=prior,positive_rates=rates,disjoint_all=sum(x['disjoint'] for x in audit),disjoint_binary=sum(x['disjoint'] and x['binary'] for x in audit),multi_evidence_dev=sum(x['annotated_docs']>1 for x in audit),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),runtime_seconds=time.perf_counter()-start,python=platform.python_version(),scope='cited-document sentence replay; new proxy implementation; no verified ancestry or external SOTA baseline')
(P/'metadata.json').write_text(json.dumps(meta,indent=2));print(meta);print(pd.DataFrame(out).to_string(index=False))
