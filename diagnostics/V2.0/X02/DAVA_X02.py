from fractions import Fraction as F
from functools import lru_cache
import json
B=tuple(F(x,178) for x in (9,5,144,20))
L={'F':tuple(F(x,5) for x in (1,1,4,4)),'E':tuple(F(x,20) for x in (1,10,19,10)),'S':tuple(F(x,5) for x in (1,4,1,4))}
def terminal(w): return min(19*sum(w[:2]),sum(w[2:]),F(2,5)*sum(w))
def branch(w,a,z): return tuple(x*(p if z else 1-p) for x,p in zip(w,L[a]))
# lower envelope on nonnegative costs: lines (intercept,slope), active interval starts
# descending slopes, discard parallel dominated lines
def hull(lines):
    d={}
    for b,m in lines: d[m]=min(b,d.get(m,b))
    H=[]
    for m,b in sorted(d.items(),reverse=True):
        while H:
            pb,pm,t=H[-1]; x=(b-pb)/(pm-m)
            if x>t: break
            H.pop()
        if not H: x=F(0)
        H.append((b,m,x))
    return tuple(H)
@lru_cache(None)
def opt(w,h):
    lines=[(terminal(w),F(0))]
    if h:
        for a in L: lines.extend((b,m) for b,m,t in forced(w,h,a))
    return hull(lines)
def forced(w,h,a):
    u,v=(opt(branch(w,a,z),h-1) for z in (0,1))
    return hull((b+d,m+n+sum(w)) for b,m,_ in u for d,n,_ in v)
H={a:forced(B,3,a) for a in L}; H['stop']=((terminal(B),F(0),F(0)),)
def val(a,c): return min(b+m*c for b,m,t in H[a])
points={F(0)}
for h in H.values(): points.update(t for b,m,t in h)
for a in H:
    for k in H:
        for b,m,_ in H[a]:
            for d,n,_ in H[k]:
                if m!=n and (x:=(d-b)/(m-n))>=0: points.add(x)
p=sorted(points); p.append(p[-1]+1)
def winners(c):
    v={a:val(a,c) for a in H}; return tuple(a for a in v if v[a]==min(v.values()))
segments=[]
for x,y in zip(p,p[1:]):
    win=winners((x+y)/2)
    if segments and segments[-1][2]==win: segments[-1]=(segments[-1][0],y,win)
    else: segments.append((x,y,win))
assert [val(a,F(0)) for a in L]==[F(35691,222500),F(70603,445000),F(6177,44500)]
print('envelopes',H)
print('segments',segments)
for x,y,win in segments: print(x,float(x),winners(x),win)
for c in [F(48,1000),F(49,1000)]: print(c,{a:str(val(a,c)) for a in H},winners(c))
c1=F(25201,521000); c2=F(18001,156000)
for c in p:
    expected=('S',) if c<c1 else ('F','S') if c==c1 else ('F',) if c<c2 else ('F','stop') if c==c2 else ('stop',)
    assert winners(c)==expected,(c,winners(c),expected)
for x,y in zip(p,p[1:]):
    c=(x+y)/2
    expected=('S',) if c<c1 else ('F',) if c<c2 else ('stop',)
    assert winners(c)==expected
print('PASS all breakpoints and open intervals',len(p))
print('threshold risk',val('S',c1), 'E',val('E',c1))
