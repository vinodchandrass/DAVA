from fractions import Fraction as R
from functools import lru_cache
from time import perf_counter
import json
from pathlib import Path
B=tuple(R(x,178) for x in (9,5,144,20))
L={'F':tuple(R(x,5) for x in (1,1,4,4)), 'E':tuple(R(x,20) for x in (1,10,19,10)), 'S':tuple(R(x,5) for x in (1,4,1,4))}
def stop(w): return min(19*sum(w[:2]),sum(w[2:]),R(2,5)*sum(w))
def branch(w,a,z): return tuple(x*(p if z else 1-p) for x,p in zip(w,L[a]))
def run(h,A,c):
 @lru_cache(None)
 def opt(w,k):
  v=[(stop(w),'stop')]
  if k:
   v += [(c*sum(w)+sum(opt(branch(w,a,z),k-1)[0] for z in (0,1)),a) for a in A]
  return min(v,key=lambda x:x[0])
 t=perf_counter(); v,a=opt(B,h); elapsed=perf_counter()-t
 return v,a,opt.cache_info().misses,elapsed
rows=[]
for c in (R(0),R(1,200)):
 for h in range(1,9):
  f,fa,fn,ft=run(h,'FE',c); s,sa,sn,st=run(h,'FES',c)
  rows.append(dict(cost=str(c),h=h,FE=str(f),FSE=str(s),gain=str(f-s),gain_decimal=float(f-s),FE_first=fa,FSE_first=sa,FE_states=fn,FSE_states=sn,FE_seconds=ft,FSE_seconds=st))
  assert f>=s
assert rows[2]['FSE']=='6177/44500'
assert rows[3]['gain']=='163/278125'
Path(__file__).with_name('DAVA_X04_results.json').write_text(json.dumps(rows,indent=2))
for r in rows: print(r['cost'],r['h'],round(r['gain_decimal'],8),r['FSE_first'],r['FE_states'],r['FSE_states'])
