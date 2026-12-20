"""Journal schematic of the DAVA V1.0 decision architecture.
Drawn from the frozen formulation; the two ancestry graphs are illustrative,
not inferred graphs or experimental results.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch,Circle
from PIL import Image
OUT=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,
    'mathtext.fontset':'dejavusans','pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(7.1,5.15),facecolor='white')
ax=fig.add_axes([0.012,0.018,0.976,0.964]);ax.set_xlim(0,100);ax.set_ylim(0,78);ax.axis('off')
ink='#182C37'; gray='#37454D'; stroke='#657984'; faint='#DDE6E9'
blue='#254E67'; teal='#215E59'; ochre='#87531E'
def rect(x,y,w,h,face='white',edge=stroke,lw=.75):
    ax.add_patch(Rectangle((x,y),w,h,fc=face,ec=edge,lw=lw,zorder=2))
def txt(x,y,t,size=8.6,weight='normal',color=ink,ha='center',va='center',**kw):
    ax.text(x,y,t,fontsize=size,fontweight=weight,color=color,ha=ha,va=va,
            linespacing=1.35,zorder=4,**kw)
def line(p,q,color=stroke,lw=.65):
    ax.plot([p[0],q[0]],[p[1],q[1]],color=color,lw=lw,zorder=3)
def arrow(pts,c=ink,lw=.95):
    for p,q in zip(pts[:-2],pts[1:-1]):
        ax.plot([p[0],q[0]],[p[1],q[1]],color=c,lw=lw,zorder=1,solid_capstyle='round')
    p,q=pts[-2:]
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',lw=lw,color=c,mutation_scale=10,
                                shrinkA=0,shrinkB=0,zorder=3))
def node(x,y,lab,root=False):
    ax.add_patch(Circle((x,y),1.65,fc='#E6EFF2' if root else 'white',ec=blue,lw=.85,zorder=4))
    txt(x,y,lab,7.0,color=blue)
def small_edge(p,q):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',lw=.8,color=blue,
                  mutation_scale=8,shrinkA=8,shrinkB=8,zorder=3))
def panel_header(y,letter,title):
    txt(7,y,letter+'  '+title,10.1,'bold',blue,ha='left')
    line((7,y-2.2),(96,y-2.2),faint,.75)
# (a) Observe, model and infer
panel_header(75,'a','Evidence and ancestry model')
rect(7,54,24,16,face='#F8FAFB');rect(35,54,27,16);rect(66,54,30,16,face='#F8FAFB')
txt(19,67.8,r'Observation history $H$',9.0,'bold',blue)
txt(19,63.9,'Interpret textual evidence',8.0)
txt(19,60.9,'Stance and attribution',8.0)
txt(19,57.9,'Structured observations',8.0)
txt(48.5,67.8,'Ancestry hypotheses',8.8,'bold',blue)
# Two hypotheses in a miniature panel: separate reports vs shared root report.
line((48.5,56),(48.5,65.8),faint,.7)
node(39.2,60.8,r'$R_1$');node(44.1,60.8,r'$R_2$')
txt(41.65,55.9,'Distinct roots',7.3,color=gray)
small_edge((55.2,64),(52.6,59.5));small_edge((55.2,64),(58.1,59.5))
node(55.2,64,r'$R_0$',True);node(52.6,59.5,r'$R_1$');node(58.1,59.5,r'$R_2$')
txt(55.2,55.9,'Shared root',7.3,color=gray)
txt(81,67.8,'Joint posterior',9.0,'bold',blue)
txt(81,63.0,r'$b_H^M(y,g,\theta)=P_M(y,g,\theta\mid H)$',8.3)
txt(81,58.8,r'Decision state $(H,\mathbf{B},h)$',8.4)
arrow([(31,62),(35,62)])
arrow([(62,62),(66,62)])
# (b) decision stage and an explicit distinction between nominal and protected policy.
panel_header(49.9,'b','Sequential decision and feedback')
# arrow from posterior to controller, keep section label free
arrow([(81,54),(81,46)])
rect(7,24.0,89,22.0)
rect(7,40.1,89,5.9,face='#EDF3F5',edge=stroke,lw=.75)
txt(51.5,43.1,r'Feasible acquisitions: factual $F,E$ or structural $S$;  $h>0$, $\mathbf{k}(a)\leq\mathbf{B}$',8.6)
line((51.5,27.6),(51.5,40.1),faint,.8)
rect(7,24.0,89,3.6,face='#F5F7F8',edge=stroke,lw=.65)
txt(51.5,25.8,'Selected action (either policy)',8.5,'bold',ink)
txt(29.25,37.5,'Nominal policy',9.0,'bold',blue)
txt(29.25,34.1,'Compare stopping risk against continuation loss:',7.7)
txt(29.25,30.4,r'$R(b_H^M)\quad\mathrm{vs.}\quad\min_{a\in\mathcal{A}_{\mathrm{feas}}} Q_M^*(H,\mathbf{B},h,a)$',8.6)
txt(73.75,37.5,'Protected policy',9.0,'bold',blue)
txt(73.75,34.0,r'Permit deviation if $\sup_{M\in\mathcal{U}}[Q_M^{\pi_B}-J_M^{\pi_B}]\leq-\tau$',8.0)
txt(73.75,30.3,r'Otherwise follow common baseline $\pi_B$.',8.1)
# Two mutually exclusive action outcomes.
line((51.5,24.0),(51.5,22.6),ink,.95)
arrow([(51.5,22.6),(29.25,22.6),(29.25,18.6)],ochre)
arrow([(51.5,22.6),(78,22.6),(78,18.6)],teal)
txt(29.25,20.9,'Acquire',8.3,'bold',ochre,bbox=dict(fc='white',ec='none',pad=.8))
txt(78,20.9,'Stop',8.3,'bold',teal,bbox=dict(fc='white',ec='none',pad=.8))
rect(7,4.0,45,14.6,edge=ochre,face='#FCF9F4')
rect(60,4.0,36,14.6,edge=teal,face='#F4F8F7')
txt(29.5,16.3,'Execute probe and update state',9,'bold',ochre)
txt(29.5,13.2,r'Observe $o$; incur $c(a)$',8.5)
txt(29.5,10.1,r'$H\leftarrow H\Vert(a,o)$',8.8)
txt(29.5,6.8,r'$\mathbf{B}\leftarrow\mathbf{B}-\mathbf{k}(a),\quad h\leftarrow h-1$',8.8)
txt(78,16.3,'Terminal verdict',9,'bold',teal)
txt(78,13.0,'Accept  /  reject  /  abstain',8.7)
txt(78,8.5,'Nominal: minimize decision risk;\nprotected: execute selected verdict.',8.0)
# Feedback through observed history. Stopping has no feedback edge.
arrow([(7,11.3),(2.9,11.3),(2.9,62),(7,62)],blue,.9)
txt(2.9,38.25,'Updated history and resources',8.0,color=blue,rotation=90,
      bbox=dict(fc='white',ec='none',pad=1.1))
txt(7,1.5,'Stopping remains feasible even when no acquisition is feasible.',7.3,color=gray,ha='left')
png=OUT/'DAVA_Figure_01_Journal_600dpi.png';pdf=OUT/'DAVA_Figure_01_Journal_Vector.pdf'
fig.savefig(png,dpi=600,facecolor='white')
fig.savefig(pdf,facecolor='white')
plt.close(fig)
with Image.open(png) as im: rgb=im.convert('RGB')
rgb.save(png,dpi=(600,600),optimize=True)
with Image.open(png) as im:
    print(im.size,im.info.get('dpi'),im.mode)
    im.thumbnail((1420,1030));im.save('/tmp/DAVA_Fig01_journal_preview.png')
