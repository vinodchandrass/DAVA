"""Baseline-relative protection: plots from D-A04, D-A05.3, D-A06.4, D-A06.5.
Uses archived summaries, no new experiments or bootstrap runs."""
from pathlib import Path
from zipfile import ZipFile
import csv, io, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
from PIL import Image
OUT=Path(__file__).resolve().parent
root=OUT.parent
release=root/'aggregates'
def get(n): return (root/'results'/n).read_bytes()
def records(n):
 blob=get(n)
 assert blob==(release/n).read_bytes()
 return list(csv.DictReader(io.StringIO(blob.decode())))
robust=records('D-A04/summary.csv')
sim=records('D-A05-3/summary.csv')
meta=json.loads(get('D-A04/summary.json'))
assert meta['configurations']==400 and meta['ensemble_models']==17 and meta['robust_violations']==0
def llm(archive_name,release_name):
 full=json.loads(get(archive_name))
 sel=json.loads((release/release_name).read_text())
 assert all(sel[k]==full[k] for k in sel),archive_name
 return sel
llama=llm('D-A06-4/summary.json','D-A06-4/selected_aggregate.json')
qwen=llm('D-A06-5/evaluation/summary.json','D-A06-5/evaluation/selected_aggregate.json')
assert llama['networks']==qwen['networks']==96
R={(int(r['horizon']),float(r['delta']),r['mode']):r for r in robust}
S={(int(r['horizon']),r['policy']):r for r in sim}
deltas=[0,.025,.05,.1]; methods=['nominal','paired','separate']
comp=[{r['policy']:r for r in m['comparisons']} for m in (llama,qwen)]
for m,co in zip((llama,qwen),comp):
 loss={r['policy']:r['loss'] for r in m['metrics']}
 for p in methods:
  assert abs(loss['factual']-loss[p]-co[p]['gain'])<1e-12
  assert co[p]['ci95'][0]<=co[p]['gain']<=co[p]['ci95'][1]
  assert co['paired']['ci95'][0]<=0<=co['paired']['ci95'][1]
assert all(float(R[5,d,p]['max_harm'])==0 for d in deltas for p in ['paired','separate'])
assert int(R[5,.025,'paired']['structural_states'])==3
assert [c['paired']['improved'] for c in comp]==[2,1]
# Style consistent with Figures 1–3.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'mathtext.fontset':'dejavusans',
 'axes.labelsize':8.7,'axes.titlesize':9.5,'xtick.labelsize':8.3,'ytick.labelsize':8.3,
 'legend.fontsize':8.0,'axes.edgecolor':'#657984','axes.linewidth':.7,'axes.labelcolor':'#182C37',
 'xtick.color':'#37454D','ytick.color':'#37454D','text.color':'#182C37','pdf.fonttype':42,'ps.fonttype':42})
blue='#254E67';teal='#215E59';ochre='#87531E';gray='#77718B'
props={'nominal':dict(color=ochre,marker='o',ls='-',label='Nominal'),
       'paired':dict(color=teal,marker='s',ls='--',label='Paired protection'),
       'separate':dict(color=gray,marker='D',ls=':',label='Separate bound',markerfacecolor='white')}
fig,axs=plt.subplots(2,2,figsize=(7.1,5.45),facecolor='white')
fig.subplots_adjust(left=.114,right=.976,bottom=.10,top=.859,wspace=.54,hspace=.57)
def style(ax,letter,title,axis='y'):
 ax.spines[['top','right']].set_visible(False)
 ax.tick_params(direction='out',length=3,width=.65)
 ax.grid(axis=axis,color='#DFE6E9',lw=.65)
 ax.set_axisbelow(True)
 ax.set_title(letter+'  '+title,loc='left',fontweight='bold',color=blue,pad=9)
def line(ax,p,vals): ax.plot(deltas,vals,lw=1.45,ms=4.6,markeredgewidth=.85,**props[p])
def deltax(ax):
 ax.set_xlim(-.005,.105);ax.set_xticks(deltas,['0','0.025','0.05','0.10'])
 ax.set_xlabel(r'Perturbation width $\delta$')
# a: maximum harm versus common baseline at horizon five.
a=axs[0,0];style(a,'a','Worst harm in model set')
for p in methods:line(a,p,[float(R[5,d,p]['max_harm']) for d in deltas])
deltax(a);a.set_ylim(-.004,.098);a.yaxis.set_major_locator(MultipleLocator(.02))
a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'));a.set_ylabel('Maximum expected risk increase')
a.text(.072,.012,'Both protected\npolicies: zero harm',fontsize=7.7,color='#53636B',ha='center')
# b: number of structural states where the controller switches.
a=axs[0,1];style(a,'b','Structural switch states')
for p in methods:line(a,p,[int(R[5,d,p]['structural_states']) for d in deltas])
deltax(a);a.set_ylim(-1.8,35.2);a.yaxis.set_major_locator(MultipleLocator(10))
a.set_ylabel('Structural switch-state count')
a.annotate('3',xy=(.025,3),xytext=(.033,9),fontsize=8.1,color=teal,
           arrowprops=dict(arrowstyle='->',color=teal,lw=.7),ha='left')
# c: loss difference on simulated trajectories across horizons.
a=axs[1,0];style(a,'c','Synthetic-network loss gain')
xs=np.arange(2);width=.22
for idx,p in enumerate(methods):
 vals=[float(S[h,'FE']['total_loss'])-float(S[h,p]['total_loss']) for h in [3,5]]
 a.bar(xs+(idx-1)*width,np.array(vals)*1000,width*.88,color=props[p]['color'],zorder=3,
       edgecolor='white',linewidth=.4)
a.axhline(0,color='#657984',lw=.8)
a.set_xticks(xs,['3','5']);a.set_xlim(-.52,1.52);a.set_ylim(-5.9,5.5);a.yaxis.set_major_locator(MultipleLocator(2))
a.set_xlabel(r'Acquisition horizon $h$');a.set_ylabel(r'Loss gain vs FE ($\times 10^{-3}$)')
# d: archive's paired bootstrap mean loss gain intervals for nominal and protected policies.
a=axs[1,1];style(a,'d','LLM-extraction loss gain',axis='x')
a.axvline(0,color='#657984',lw=.8,ls='--',zorder=1)
ys=[5,4,3,1.6,.6,-.4]
labels=[f'{model}: {p}' for model in ['Llama','Qwen'] for p in ['nominal','paired','separate']]
for i,(y,label) in enumerate(zip(ys,labels)):
  m=i//3;p=methods[i%3]
  r=comp[m][p];g=r['gain']*1000;lo,hi=np.array(r['ci95'])*1000
  a.errorbar(g,y,xerr=[[g-lo],[hi-g]],fmt=props[p]['marker'],color=props[p]['color'],
             markerfacecolor='white' if p=='separate' else props[p]['color'],
             markeredgewidth=.9,ms=4.6,lw=1.1,capsize=2.6,zorder=4)
a.axhline(2.3,color='#DFE6E9',lw=.65)
a.set_yticks(ys,labels,fontsize=7.8);a.tick_params(axis='y',length=0)
a.set_ylim(-1.05,5.7);a.set_xlim(-24,18);a.xaxis.set_major_locator(MultipleLocator(10))
a.set_xlabel(r'Loss gain vs factual ($\times 10^{-3}$)')

# shared policy legend across the complete figure
handles,labels=axs[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.982),ncol=3,frameon=False,
           columnspacing=1.65,handletextpad=.6,handlelength=2.3)
png=OUT/'DAVA_Figure_04_Baseline_Protection_600dpi.png';pdf=OUT/'DAVA_Figure_04_Baseline_Protection_Vector.pdf'
fig.savefig(png,dpi=600,facecolor='white');fig.savefig(pdf,facecolor='white');plt.close(fig)
with Image.open(png) as im: rgb=im.convert('RGB')
rgb.save(png,dpi=(600,600),optimize=True)
with Image.open(png) as im:
 print('PNG',im.size,im.info.get('dpi'),im.mode)
 im.thumbnail((1420,1100));im.save('/tmp/DAVA_Fig04_preview.png')
