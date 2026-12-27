"""New exact arithmetic checks of X21 identities; no historical experiment rerun."""
from fractions import Fraction as F
from random import Random
from functools import lru_cache
import json
r=Random(20261227)
for _ in range(1000):
    n,m=r.randint(2,6),r.randint(2,6)
    w=[r.randint(1,9) for i in range(m)]; p=[F(x,sum(w)) for x in w]
    j=[[F(r.randint(0,40),10) for z in range(m)] for i in range(n)]
    jr=min(sum(a*b for a,b in zip(p,row)) for row in j)
    post=sum(p[z]*min(row[z] for row in j) for z in range(m))
    gamma=jr-post; omega=jr*F(r.randint(0,10),10); c=F(r.randint(0,10),10)
    assert jr-omega-(c+post)==gamma-c-omega
    assert (gamma==0)==any(all(row[z]==min(v[z] for v in j) for z in range(m)) for row in j)
    assert (jr-omega>c+post)==(gamma>c+omega)
checks=0
for _ in range(120):
    H=4; risk={}; cost={}; prob={}
    def gen(x):
        risk[x]=F(r.randint(0,20),20)
        if len(x)==H:return
        for a in range(2):
            cost[x,a]=F(r.randint(0,5),20); prob[x,a]=F(r.randint(1,9),10)
            for z in range(2):gen(x+((a,z),))
    gen(())
    def avg(x,a,fn):
        p=prob[x,a]; return p*fn(x+((a,1),))+(1-p)*fn(x+((a,0),))
    @lru_cache(None)
    def opt(x,k):
        v=[(risk[x],-1)]
        if k:v += [(cost[x,a]+avg(x,a,lambda y:opt(y,k-1)[0]),a) for a in range(2)]
        return min(v)
    def execute(x,k,d):
        a=opt(x,min(k,d))[1]
        return risk[x] if a==-1 else cost[x,a]+avg(x,a,lambda y:execute(y,k-1,d))
    eps=max([F(0)]+[risk[x]-cost[x,a]-avg(x,a,lambda y:risk[y]) for x,a in cost])
    for h in range(1,H+1):
        for d in range(1,h+1):
            v=execute((),h,d); j=opt((),h)[0]; gap=opt((),d)[0]-j
            assert 0<=v-j<=gap<=(h-d)*eps
            checks+=1
print(json.dumps({'status':'PASS','finite_loss_matrix_checks':1000,'finite_tree_depth_checks':checks,'seed':20261227,'arithmetic':'exact rational','scope':'algebraic finite-tree checks; not independent human proof review or empirical reproduction'},indent=2))
