import itertools as it, functools as ft, time, tracemalloc, csv, json, platform, statistics as st
from pathlib import Path
P=Path(__file__).parent; C=.005; A='FES'; H=3
# states (truth, ancestry): (0,0),(0,1),(1,0),(1,1)
def model(q,d): return ((.2*(1-q),.2*q,.8*(1-q),.8*q),{'F':(.2,.2,.8,.8),'E':(.05,1-d,.95,d),'S':(.2,.8,.2,.8)})
def stop(w): return min((19*sum(w[:2]),0),(sum(w[2:]),1),(.4*sum(w),2))
def branch(w,L,a,z): return tuple(x*(p if z else 1-p) for x,p in zip(w,L[a]))
def build(m,actions,mode):
 w,L=m; nodes=0
 @ft.lru_cache(None)
 def opt(w,h):
  nonlocal nodes; nodes+=1
  r,j=stop(w); best=(r,('stop',j))
  if h:
   for a in actions:
    bs=[branch(w,L,a,z) for z in (0,1)]
    if mode=='greedy':
     v=C*sum(w)+sum(stop(b)[0] for b in bs)
     if v<best[0]-1e-12: best=(v,(a,))
    else:
     ch=[opt(b,h-1) for b in bs]; v=C*sum(w)+sum(x[0] for x in ch)
     if v<best[0]-1e-12: best=(v,(a,ch[0][1],ch[1][1]))
  if mode=='greedy' and best[1][0]!='stop':
   a=best[1][0]; ch=[opt(branch(w,L,a,z),h-1) for z in (0,1)]; return C*sum(w)+sum(x[0] for x in ch),(a,ch[0][1],ch[1][1])
  return best
 # greedy ranking must use immediate risk, not recursive risk
 t=opt(w,H)[1]; return t,nodes

def evaluate(t,m):
 w,L=m
 def rec(t,w):
  if t[0]=='stop': return ((19*sum(w[:2]),sum(w[2:]),.4*sum(w))[t[1]],0.)
  a=t[0]; v=[rec(t[z+1],branch(w,L,a,z)) for z in (0,1)]; return C*sum(w)+sum(x[0] for x in v),sum(w)+sum(x[1] for x in v)
 return rec(t,w)
def policies(q,d):
 m=model(q,d); b,n=build(m,'FE','optimal'); s,k=build(m,'FES','optimal'); g,j=build(m,'FES','greedy'); f,l=build(m,'F','optimal'); e,o=build(m,'E','optimal')
 U=[model(q+x,d+y) for x,y in it.product((-.02,0,.02),(-.025,0,.025))]; worst=max(evaluate(s,u)[0]-evaluate(b,u)[0] for u in U); cert=worst< -1e-12
 return {'FE':b,'FSE':s,'greedy':g,'F_only':f,'E_only':e,'certified':s if cert else b}, {'FE':n,'FSE':k,'greedy':j,'F_only':l,'E_only':o},cert,worst
rows=[]; timing=[]
for q,d in it.product((.05,.10,.15,.20,.25),(.55,.60,.65,.70,.75)):
 pol,n,cert,worst=policies(q,d)
 for scope,offsets in [('in_set',list(it.product((-.02,0,.02),(-.025,0,.025)))),('outside_set',list(it.product((-.04,.12),(-.05,.15))))]:
  for dq,dd in offsets:
   m=model(q+dq,d+dd); base=evaluate(pol['FE'],m)[0]
   for name,t in pol.items():
    loss,calls=evaluate(t,m); rows.append(dict(q=q,d=d,scope=scope,true_q=q+dq,true_d=d+dd,policy=name,loss=loss,calls=calls,delta=loss-base,certified=cert,worst_in_set=worst))
 for name,actions,mode in [('FE','FE','optimal'),('FSE','FES','optimal'),('greedy','FES','greedy'),('F_only','F','optimal'),('E_only','E','optimal'),('certified',None,None)]:
  def work():
   if actions: return build(model(q,d),actions,mode)
   m=model(q,d); b,nb=build(m,'FE','optimal'); s,ns=build(m,'FES','optimal'); worst=max(evaluate(s,model(q+x,d+y))[0]-evaluate(b,model(q+x,d+y))[0] for x,y in it.product((-.02,0,.02),(-.025,0,.025))); return (s if worst< -1e-12 else b),nb+ns
  ts=[]
  for _ in range(5):
   t=time.perf_counter_ns(); _,nodes=work(); ts.append((time.perf_counter_ns()-t)/1e6)
  tracemalloc.start(); work(); _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); timing.append(dict(q=q,d=d,policy=name,median_ms=st.median(ts),peak_python_bytes=peak,planning_states=nodes))
assert all(r['delta']<=1e-10 for r in rows if r['policy']=='certified' and r['scope']=='in_set')
summary=[]
for scope in ['in_set','outside_set']:
 for name in pol:
  g=[r for r in rows if r['scope']==scope and r['policy']==name]; summary.append(dict(scope=scope,policy=name,n=len(g),loss=st.mean(r['loss'] for r in g),calls=st.mean(r['calls'] for r in g),delta=st.mean(r['delta'] for r in g),wins=sum(r['delta']< -1e-10 for r in g),violations=sum(r['delta']>1e-10 for r in g),max_harm=max(r['delta'] for r in g)))
for name,data in [('scenario_results',rows),('timing',timing),('summary',summary)]:
 with (P/(name+'.csv')).open('w',newline='') as f: wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
meta={'nominal_models':25,'certified_models':sum(policies(q,d)[2] for q,d in it.product((.05,.10,.15,.20,.25),(.55,.60,.65,.70,.75))),'horizon':H,'cost':C,'python':platform.python_version(),'platform':platform.platform(),'timing_summary':{name:{'median_ms':st.median(r['median_ms'] for r in timing if r['policy']==name),'median_peak_bytes':st.median(r['peak_python_bytes'] for r in timing if r['policy']==name)} for name in pol}}
(P/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2));print(*summary,sep='\n')
