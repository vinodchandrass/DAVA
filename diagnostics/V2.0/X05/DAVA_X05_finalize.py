import zipfile, io, sys
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
z=zipfile.ZipFile(sys.argv[1] if len(sys.argv)>1 else root/'DAVA_X05_Inputs.zip')
def read(n): return pd.read_csv(io.BytesIO(z.read(n.replace('/','\\'))))
d=read('D-A07-3-A08/policy_grid.csv');d=d[(d.budget==3)&(d.discount==0)&d.label.isin(['Supported','Refuted'])].copy();d['y']=(d.label=='Supported').astype(int)
rows=[]
for policy,g in d.groupby('policy'):
 assert len(g)==427 and g.id.is_unique
 p=g.posterior.to_numpy(); y=g.y.to_numpy(); pred=p>=.5; conf=np.maximum(p,1-p)
 for t in [.5,.55,.6,.65,.7,.8,.9,29/30]:
  keep=conf>=t; n=int(keep.sum()); fa=int((keep&pred&(y==0)).sum()); fr=int((keep&~pred&(y==1)).sum())
  rows.append(dict(policy=policy,confidence=t,n=n,coverage=n/len(y),risk=(fa+fr)/n if n else np.nan,accept=int((keep&pred).sum()),false_accept=fa,false_reject=fr))
r=pd.DataFrame(rows);r.to_csv(root/'DAVA_X05_risk_coverage.csv',index=False)
print(r[r.confidence.isin([.5,.7,.9])].to_string(index=False))
rows=[]
for model,path in [('Llama','D-A06-4/policy_grid.csv'),('Qwen','D-A06-5/evaluation/policy_grid.csv')]:
 g=read(path)
 for policy,h in g.groupby('policy'):
  rows.append(dict(model=model,policy=policy,n=len(h),loss=h.loss.mean(),brier=h.brier.mean(),calls=h.calls.mean()))
r=pd.DataFrame(rows);r.to_csv(root/'DAVA_X05_policy_panels.csv',index=False);print(r.to_string(index=False))
