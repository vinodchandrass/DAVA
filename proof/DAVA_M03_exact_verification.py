"""Independent exact proof verification of DAVA manuscript V0.1.
Uses only standard-library fractions; no data, models or experiment reruns.
"""
from fractions import Fraction as F
from functools import lru_cache
import json

B = tuple(F(x,178) for x in (9,5,144,20))
L = {
    'F': tuple(F(x,5) for x in (1,1,4,4)),
    'E': tuple(F(x,20) for x in (1,10,19,10)),
    'S': tuple(F(x,5) for x in (1,4,1,4)),
}
FE, FSE = ('F','E'), ('F','E','S')
def terminal(w):
    return min(19*sum(w[:2]), sum(w[2:]), F(2,5)*sum(w))
def branch(w, a, z):
    return tuple(x*(p if z else 1-p) for x,p in zip(w,L[a]))
@lru_cache(None)
def optimal(w, h, actions):
    options = [(terminal(w), 'stop')]
    if h:
        options += [(sum(optimal(branch(w,a,z),h-1,actions)[0] for z in (0,1)),a)
                    for a in actions]
    return min(options,key=lambda v:v[0])
@lru_cache(None)
def receding(w,h,actions,depth):
    value, a = optimal(w,min(h,depth),actions)
    if a=='stop': return terminal(w)
    return sum(receding(branch(w,a,z),h-1,actions,depth) for z in (0,1))
def fixed(w, probes):
    if not probes: return terminal(w)
    return sum(fixed(branch(w,probes[0],z),probes[1:]) for z in (0,1))
def exact(actual, expected, label):
    assert actual==F(expected), (label,actual,expected)
    return str(actual)

# Non-identifiability: average mixture over truth states, then posterior.
def joint(accuracy, copy):
    by_y=[]
    for p in (1-accuracy,accuracy):
        by_y.append(tuple((copy*(p if x==1 else 1-p) if x==y else 0)
                    +(1-copy)*(p if x else 1-p)*(p if y else 1-p)
                    for x,y in ((1,1),(1,0),(0,1),(0,0))))
    return tuple((a+b)/2 for a,b in zip(*by_y)), by_y[1][0]/(by_y[0][0]+by_y[1][0])
obs_a, p_a = joint(F(4,5),F(0))
obs_b, p_b = joint(F(3,5),F(1,3))
assert obs_a==obs_b==tuple(F(x,50) for x in (17,8,8,17))
results={'nonidentifiability': {'posterior_A':exact(p_a,'16/17','P1-A'),
                                'posterior_B':exact(p_b,'11/17','P1-B'),
                                'minimax_lower_bound':exact(abs(p_a-p_b)/2,'5/34','P1-bound')}}
# Prior masses for two initial positives.
init=(F(1,2)*F(9,10)*F(1,5)**2,F(1,2)*F(1,10)*F(1,5),
      F(1,2)*F(9,10)*F(4,5)**2,F(1,2)*F(1,10)*F(4,5))
assert tuple(v/sum(init) for v in init)==B
vs=terminal(B)-fixed(B,('S',))
ve=terminal(B)-fixed(B,('E',))
vse=terminal(B)-fixed(B,('S','E'))
results['fixed_observations']={'V_S':exact(vs,'0','V_S'),
    'V_E':exact(ve,'77/3560','V_E'),'V_SE':exact(vse,'1429/8900','V_SE'),
    'complementarity':exact(vse-vs-ve,'2473/17800','Gamma')}
results['forced_first_h3']={a:exact(sum(optimal(branch(B,a,z),2,FSE)[0] for z in (0,1)),v,a)
 for a,v in zip(FSE,('35691/222500','70603/445000','6177/44500'))}
assert optimal(B,3,FSE)[1]=='S'
expected=[('1347/3560','1347/3560','0'),
 ('16863/89000','16863/89000','0'),
 ('59429/356000','6177/44500','10013/356000'),
 ('60571/556250','12049/111250','163/278125'),
 ('41623/445000','1824477/22250000','256673/22250000')]
results['horizons']=[]
for h,(r,e,g) in enumerate(expected,1):
    r0=optimal(B,h,FE)[0]; e0=optimal(B,h,FSE)[0]
    results['horizons'].append({'h':h,'FE':exact(r0,r,'FE'),
        'FSE':exact(e0,e,'FSE'),'gain':exact(r0-e0,g,'gain')})
results['gain_transition_3_to_4']=exact(F(expected[3][2])-F(expected[2][2]),'-245109/8900000','transition')
r=receding(B,4,FE,2); e=receding(B,4,FSE,2)
results['depth2_rollout_h4']={'FE':exact(r,'60571/556250','rollout FE'),
    'FSE':exact(e,'135211/1112500','rollout FSE'),'harm':exact(e-r,'14069/1112500','harm')}
results['status']='PASS all exact numerical identities'
print(json.dumps(results,indent=2))
