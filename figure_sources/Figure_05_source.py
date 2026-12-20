"""AVeriTeC gold-evidence replay: existing aggregate results only."""
from pathlib import Path
from zipfile import ZipFile
import csv, io, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, PercentFormatter
from PIL import Image

OUT=Path(__file__).resolve().parent
root=OUT.parent
release=root/'aggregates'
key='D-A07-3-A08/metrics.csv'
raw=(root/'results'/key).read_bytes()
assert raw==(release/key).read_bytes()
metrics=list(csv.DictReader(io.StringIO(raw.decode())))
summary=json.loads((root/'results/D-A07-3-A08/summary.json').read_bytes())
n=summary['binary_claims']
assert n==427 and summary['gold_evidence_replay'] and not summary['full_DAVA_controller']
with (release/'M09_1_reviewed_decision_counts.csv').open() as f:
    counts={r['policy']:{k:int(r[k]) for k in ('n','accept','reject','abstain','false_accept','false_reject')}
            for r in csv.DictReader(f) if r['setting']=='AVeriTeC_cap3'}
policies=['independent','document','domain','adaptive','robust']
names=dict(zip(policies,['Independent','Document','Domain','Adaptive','Robust shrinkage']))
colors=dict(zip(policies,['#254E67','#657984','#77718B','#215E59','#87531E']))
markers=dict(zip(policies,['o','^','D','s','v']))
styles=dict(zip(policies,['-','--',':','-.','--']))
rows={(r['policy'],int(r['budget'])):r for r in metrics if float(r['discount'])==0}
comparisons={r['policy']:r for r in summary['comparisons']}
cost=.005
loss={p:float(rows[p,3]['loss']) for p in policies}
expense={p:cost*float(rows[p,3]['calls']) for p in policies}
terminal={p:loss[p]-expense[p] for p in policies}
for p in policies:
    c=counts[p]
    assert c['n']==n and c['accept']==c['false_accept']==0 and c['reject']+c['abstain']==n
    assert abs(terminal[p]-(c['false_reject']+.3*c['abstain'])/n)<1e-12
    assert abs(loss['independent']-loss[p]-comparisons[p]['gain'])<1e-12

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'mathtext.fontset':'dejavusans',
 'axes.labelsize':8.7,'axes.titlesize':9.5,'xtick.labelsize':8.2,'ytick.labelsize':8.1,
 'legend.fontsize':7.8,'axes.edgecolor':'#657984','axes.linewidth':.7,'axes.labelcolor':'#182C37',
 'xtick.color':'#37454D','ytick.color':'#37454D','text.color':'#182C37','pdf.fonttype':42,'ps.fonttype':42})
blue='#254E67';teal='#215E59';ochre='#87531E'
fig,axs=plt.subplots(2,2,figsize=(7.1,5.6),facecolor='white')
fig.subplots_adjust(left=.155,right=.98,bottom=.095,top=.845,wspace=.54,hspace=.75)
def style(ax,letter,title,axis='y',pad=9):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(direction='out',length=3,width=.65)
    ax.grid(axis=axis,color='#DFE6E9',lw=.65)
    ax.set_axisbelow(True)
    ax.set_title(letter+'  '+title,loc='left',fontweight='bold',color=blue,pad=pad)
# a: observed acquisition count across matched caps
a=axs[0,0];style(a,'a','Acquisition demand')
for p in policies:
    a.plot([1,2,3],[float(rows[p,b]['calls']) for b in [1,2,3]],color=colors[p],marker=markers[p],
           ls=styles[p],ms=4.5,markeredgewidth=.85,lw=1.45,label=names[p],
           markerfacecolor='white' if p=='domain' else colors[p])
a.set(xlim=(.9,3.1),ylim=(.9,2.36),xticks=[1,2,3],xlabel='Matched acquisition cap',ylabel='Mean evidence calls')
a.yaxis.set_major_locator(MultipleLocator(.25))
a.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
saving=100*(1-expense['adaptive']/expense['independent'])
a.annotate(f'{saving:.2f}% fewer calls',xy=(3,float(rows['adaptive',3]['calls'])),
           xytext=(1.72,1.20),fontsize=7.5,color=teal,arrowprops=dict(arrowstyle='->',color=teal,lw=.75))
# b: gain components and net, independent reference
a=axs[0,1];style(a,'b','Mean loss decomposition')
ps=policies[1:];x=np.arange(len(ps));w=.31
t=np.array([terminal['independent']-terminal[p] for p in ps])*1000
e=np.array([expense['independent']-expense[p] for p in ps])*1000
g=np.array([comparisons[p]['gain'] for p in ps])*1000
np.testing.assert_allclose(t+e,g,atol=1e-10)
a.bar(x-w/2,t,w*.9,color=ochre,zorder=3,label='Terminal gain')
a.bar(x+w/2,e,w*.9,color=teal,zorder=3,label='Acquisition saving')
a.scatter(x,g,marker='D',s=17,c='#182C37',zorder=5,label='Net gain')
a.axhline(0,c='#657984',lw=.8,zorder=2)
a.set(xticks=x,xticklabels=['Doc.','Domain','Adaptive','Robust'],xlim=(-.48,3.48),ylim=(-30,8),
      ylabel=r'Mean gain vs independent ($\times 10^{-3}$)')
a.yaxis.set_major_locator(MultipleLocator(10))
a.legend(loc='lower left',frameon=False,fontsize=7.3,handlelength=1.25,labelspacing=.35,borderaxespad=.35)
# c: decision composition, no accepts
a=axs[1,0];style(a,'c','Decision composition',axis='x',pad=30)
ys=np.arange(5)
cats=['Correct rejection','False rejection','Abstention']
fills=[teal,ochre,'#DCE4E8']
for i,p in enumerate(policies):
    c=counts[p];left=0
    for val,fill in zip([c['reject']-c['false_reject'],c['false_reject'],c['abstain']],fills):
        width=val/n*100
        a.barh(i,width,left=left,height=.65,color=fill,edgecolor='white',linewidth=.4,zorder=3)
        a.text(left+width/2,i,str(val),ha='center',va='center',fontsize=7.1,
               color='white' if fill!=fills[-1] else '#182C37',zorder=4)
        left+=width
a.set(yticks=ys,yticklabels=['Independent','Document','Domain','Adaptive','Robust'],xlim=(0,100),
      ylim=(4.55,-.55),xlabel='Share of claims (%)')
a.tick_params(axis='y',length=0)
a.xaxis.set_major_locator(MultipleLocator(25))
a.legend([Patch(facecolor=c) for c in fills],['Correct reject','False reject','Abstain'],
         loc='lower left',bbox_to_anchor=(-.025,1.012),ncol=3,frameon=False,fontsize=6.9,
         handlelength=.85,handletextpad=.35,columnspacing=.65,borderaxespad=0)
# d: original paired bootstrap intervals
a=axs[1,1];style(a,'d','Paired total-loss gain',axis='x',pad=30)
a.axvline(0,c='#657984',lw=.85,ls='--',zorder=2)
for i,p in enumerate(ps):
    r=comparisons[p];v=r['gain']*1000;lo,hi=np.array(r['ci95'])*1000
    assert lo<=v<=hi
    a.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt=markers[p],c=colors[p],ms=4.8,
               markerfacecolor='white' if p=='domain' else colors[p],markeredgewidth=.9,lw=1.25,capsize=2.6,zorder=3)
a.set(yticks=np.arange(4),yticklabels=['Document','Domain','Adaptive','Robust'],ylim=(3.55,-.55),
      xlim=(-45,15),xlabel=r'Loss gain vs independent ($\times 10^{-3}$)')
a.xaxis.set_major_locator(MultipleLocator(10));a.tick_params(axis='y',length=0)
a.text(.0,1.035,'Mean and original 95% paired intervals',transform=a.transAxes,fontsize=7.3,color='#52636B')
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.982),ncol=5,frameon=False,
           fontsize=7.8,columnspacing=1.1,handletextpad=.45,handlelength=1.9)
png=OUT/'DAVA_Figure_05_External_Replay_600dpi.png';pdf=OUT/'DAVA_Figure_05_External_Replay_Vector.pdf'
fig.savefig(png,dpi=600,facecolor='white');fig.savefig(pdf,facecolor='white');plt.close(fig)
with Image.open(png) as im: rgb=im.convert('RGB')
rgb.save(png,dpi=(600,600),optimize=True)
with Image.open(png) as im:
    print('PNG',im.size,im.info.get('dpi'),im.mode)
    im.thumbnail((1420,1120));im.save('/tmp/DAVA_Fig05_preview.png')
print('Adaptive:',saving,'percent calls saved; terminal gain',t[2],'acquisition gain',e[2],'net',g[2])
