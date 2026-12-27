from fractions import Fraction as R
from functools import lru_cache
import csv,json
from pathlib import Path
OUT=Path(__file__).resolve().parent/'X03_outputs'
OUT.mkdir(exist_ok=True)
c=R(1,200)
def evaluate(q,d):
    w=((1-q)/25,q/5,16*(1-q)/25,4*q/5)
    w=tuple(x/sum(w) for x in w)
    L={'F':(R(1,5),R(1,5),R(4,5),R(4,5)), 'E':(R(1,20),1-d,R(19,20),d),'S':(R(1,5),R(4,5),R(1,5),R(4,5))}
    def stop(w): return min(19*sum(w[:2]),sum(w[2:]),R(2,5)*sum(w))
    def branch(w,a,z): return tuple(x*(p if z else 1-p) for x,p in zip(w,L[a]))
    @lru_cache(None)
    def val(w,h):
        return min(options(w,h).values())
    def options(w,h):
        o={'stop':stop(w)}
        if h:
            for a in L: o[a]=c*sum(w)+sum(val(branch(w,a,z),h-1) for z in (0,1))
        return o
    o=options(w,3); best=min(o.values()); winners=[a for a,v in o.items() if v==best]
    margin=min(o[a] for a in ('F','E','stop'))-o['S']
    return dict(q=float(q),d=float(d),winner='+'.join(winners),margin=float(margin),margin_exact=str(margin),**{a:str(v) for a,v in o.items()})
rows=[evaluate(R(i,100),R(20+j,40)) for i in range(1,30) for j in range(11)]
from collections import Counter
counts=Counter(r['winner'] for r in rows)
with (OUT/'grid.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
s={'points':len(rows),'counts':dict(counts),'reviewer_count':123,'matches_reviewer':counts['S']==123,'witness':evaluate(R(1,10),R(1,2)),'max_margin':max(rows,key=lambda r:r['margin'])}
(OUT/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s,indent=2))
try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import numpy as np
    labels=['F','E','S','stop','tie']; colors=['#3478b8','#d99a32','#25856a','#808892','#bb66aa']
    a=np.array([[labels.index(r['winner']) if r['winner'] in labels else 4 for r in rows if r['d']==float(R(20+j,40))] for j in range(11)])
    fig,ax=plt.subplots(figsize=(8,4.5)); im=ax.imshow(a,origin='lower',aspect='auto',extent=(.005,.295,.4875,.7625),cmap=ListedColormap(colors),vmin=-.5,vmax=4.5,interpolation='nearest');ax.set(xlabel='Prior shared ancestry q',ylabel='Shared-channel accuracy d',title='Optimal first action, horizon 3, c = 0.005');cb=fig.colorbar(im,ax=ax,ticks=range(5));cb.ax.set_yticklabels(labels);fig.tight_layout();fig.savefig(OUT/'phase_diagram.png',dpi=600);fig.savefig(OUT/'phase_diagram.pdf');plt.close(fig)
except ImportError: pass
