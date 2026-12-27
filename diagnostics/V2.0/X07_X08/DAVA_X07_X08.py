import zipfile,io
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
root=Path(__file__).resolve().parent
z=zipfile.ZipFile(root/'DAVA_X05_Inputs.zip')
rows=[]
for model,path in [('Llama','D-A06-4/policy_grid.csv'),('Qwen','D-A06-5/evaluation/policy_grid.csv')]:
 d=pd.read_csv(io.BytesIO(z.read(path.replace('/','\\')))); assert not d.duplicated(['episode','policy']).any()
 b=d[d.policy=='factual'].set_index('episode'); print(model,d.policy.unique())
 for policy,g in d.groupby('policy'):
  g=g.set_index('episode').loc[b.index]; assert len(g)==96
  delta=(g.loss-b.loss).to_numpy(); win=int((delta< -1e-10).sum()); lose=int((delta>1e-10).sum()); rng=np.random.default_rng(20261226); ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(axis=1),[.025,.975]);
  rows.append(dict(model=model,policy=policy,n=len(g),loss=g.loss.mean(),delta_loss=delta.mean(),ci_low=ci[0],ci_high=ci[1],wins=win,losses=lose,ties=len(g)-win-lose,sign_p=binomtest(win,win+lose).pvalue if win+lose else 1,calls=g.calls.mean(),structural_calls=g.structural_calls.mean(),certified=g.certified.sum(),rejected=g.rejected.sum(),median_controller_seconds=g.controller_seconds.median(),median_extraction_seconds=g.extraction_seconds.median()))
r=pd.DataFrame(rows);r.to_csv(root/'DAVA_X07_X08_results.csv',index=False);print(r.to_string(index=False))
