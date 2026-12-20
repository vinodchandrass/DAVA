"""Figure 3 from archived D-A03.5C aggregates and paired comparison counts.
No simulation, inference, or planning is executed.
"""
from pathlib import Path
from zipfile import ZipFile
import csv, io, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter, LogLocator, LogFormatterMathtext, NullFormatter, PercentFormatter
from PIL import Image

OUT=Path(__file__).resolve().parent
source=OUT.parent/'results/D-A03-5C'
def get(name): return (source/name).read_bytes()
aggbytes=get('aggregate_summary.csv')
horbytes=get('horizon_summary.csv')
assert aggbytes==(OUT.parent/'aggregates/D-A03-5C/aggregate_summary.csv').read_bytes()
assert horbytes==(OUT.parent/'aggregates/D-A03-5C/horizon_summary.csv').read_bytes()
agg=list(csv.DictReader(io.StringIO(aggbytes.decode())))
hor=list(csv.DictReader(io.StringIO(horbytes.decode())))
paired=list(csv.DictReader(io.StringIO(get('paired_comparisons.csv').decode())))
summary=json.loads(get('summary.json'))
assert summary['configurations']==2000 and summary['policy_evaluations']==160000
assert summary['trajectory_evaluations']==32000 and summary['per_decision_cap']
assert not summary['diagnostics_in_state_cap'] and summary['diagnostics_in_latency']
assert not summary['external_tool_latency_included']
caps=[15,35,70,126,210]; modes=['FE','FSE','adaptive','root']
assert len(agg)==len(caps)*len(modes)
assert len(hor)==len(caps)*len(modes)*4
assert len(paired)==len(caps)*3*4
A={(int(r['budget']),r['mode']):r for r in agg}
H={(int(r['horizon']),int(r['budget']),r['mode']):r for r in hor}
P={(int(r['horizon']),int(r['budget']),r['mode']):r for r in paired}
for key,r in P.items():
    h,b,m=key
    assert sum(int(r[k]) for k in ('improved','degraded','tied'))==summary['configurations']
    assert abs(float(r['mean_gain'])-(float(H[h,b,'FE']['risk'])-float(H[h,b,m]['risk'])))<1e-12
for b in caps:
 for m in modes:
  for field in ['risk','oracle_regret','mean_ms']:
   assert abs(float(A[b,m][field])-np.mean([float(H[h,b,m][field]) for h in [2,3,4,5]]))<1e-10
print('h=5, cap 210 degradation:',[(m,int(P[5,210,m]['degraded'])) for m in modes[1:]])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'mathtext.fontset':'dejavusans',
 'axes.labelsize':8.7,'axes.titlesize':9.5,'xtick.labelsize':8.3,'ytick.labelsize':8.3,
 'legend.fontsize':8.0,'axes.edgecolor':'#657984','axes.linewidth':.7,'axes.labelcolor':'#182C37',
 'xtick.color':'#37454D','ytick.color':'#37454D','text.color':'#182C37','pdf.fonttype':42,'ps.fonttype':42})
blue='#254E67';teal='#215E59';ochre='#87531E';gray='#77718B'
props={
 'FE':dict(color=blue,marker='o',ls='-',label=r'Restricted $\mathsf{FE}$',markerfacecolor='white'),
 'FSE':dict(color=teal,marker='s',ls='--',label=r'Expanded $\mathsf{FSE}$'),
 'adaptive':dict(color=ochre,marker='^',ls='-.',label='Adaptive screen'),
 'root':dict(color=gray,marker='D',ls=':',label='Root screen'),
}
fig,axs=plt.subplots(2,2,figsize=(7.1,5.45),facecolor='white')
fig.subplots_adjust(left=.116,right=.978,bottom=.105,top=.857,wspace=.36,hspace=.57)
def style(ax,letter,title):
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(direction='out',length=3,width=.65)
 ax.grid(axis='y',color='#DFE6E9',lw=.65)
 ax.set_axisbelow(True)
 ax.set_title(letter+'  '+title,loc='left',fontweight='bold',color=blue,pad=9)
 ax.set_xlim(4,221);ax.set_xticks(caps)
 ax.set_xlabel('Per-decision state cap')
def plot(ax,m,vals):
 ax.plot(caps,vals,lw=1.4,ms=4.6,markeredgewidth=.85,**props[m])
# a: archived risk, pooled over h=2 to 5.
ax=axs[0,0];style(ax,'a','Mean model-based risk')
for m in modes:plot(ax,m,[float(A[b,m]['risk']) for b in caps])
ax.set_ylim(.193,.278);ax.yaxis.set_major_locator(MultipleLocator(.02));ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
ax.set_ylabel('Expected terminal risk')
ax.annotate('Expanded planner\nhas higher risk',xy=(15,float(A[15,'FSE']['risk'])),xytext=(80,.265),
            fontsize=7.8,color='#53636B',ha='left',va='center',arrowprops=dict(arrowstyle='->',lw=.7,color='#53636B'))
# b: log regret relative to the uncapped expanded oracle (all positive).
ax=axs[0,1];style(ax,'b','Regret to expanded oracle')
for m in modes:
    vals=[float(A[b,m]['oracle_regret']) for b in caps]
    assert min(vals)>0
    plot(ax,m,vals)
ax.set_yscale('log');ax.set_ylim(1e-5,1e-1)
ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5));ax.yaxis.set_major_formatter(LogFormatterMathtext())
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_ylabel('Mean risk minus oracle risk')
# c: paired comparison counts at horizon five, expressed as percent of 2,000.
ax=axs[1,0];style(ax,'c','Degraded configurations at $h=5$')
for m in modes[1:]:
 plot(ax,m,[100*int(P[5,b,m]['degraded'])/summary['configurations'] for b in caps])
ax.set_ylim(-1.5,75);ax.yaxis.set_major_locator(MultipleLocator(20));ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
ax.set_ylabel('Risk higher than restricted FE')
# d: measured execution latency on the preselected simulation subset, excluding external tools.
ax=axs[1,1];style(ax,'d','Simulated trajectory latency')
for m in modes:plot(ax,m,[float(A[b,m]['mean_ms']) for b in caps])
ax.set_ylim(0,9);ax.yaxis.set_major_locator(MultipleLocator(2));ax.set_ylabel('Mean latency (ms)')
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.982),ncol=4,frameon=False,
           columnspacing=1.05,handletextpad=.55,handlelength=2.25,borderaxespad=.25)
png=OUT/'DAVA_Figure_03_Computational_Budgets_600dpi.png'
pdf=OUT/'DAVA_Figure_03_Computational_Budgets_Vector.pdf'
fig.savefig(png,dpi=600,facecolor='white');fig.savefig(pdf,facecolor='white');plt.close(fig)
with Image.open(png) as im: rgb=im.convert('RGB')
rgb.save(png,dpi=(600,600),optimize=True)
with Image.open(png) as im:
 print('PNG',im.size,im.info.get('dpi'),im.mode)
 im.thumbnail((1420,1100));im.save('/tmp/DAVA_Fig03_preview.png')
