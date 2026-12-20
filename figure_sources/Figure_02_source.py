"""Plot the archived rational witness (DAVA M03). No experiment is executed."""
import json
from fractions import Fraction
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from PIL import Image

OUT=Path(__file__).resolve().parent
src=OUT.parent/'proof/DAVA_M03_exact_results.json'
w=json.loads(src.read_text())
q=Fraction
h=[r['h'] for r in w['horizons']]
fe=[q(r['FE']) for r in w['horizons']]
fse=[q(r['FSE']) for r in w['horizons']]
gain=[q(r['gain']) for r in w['horizons']]
assert all(v-u==g for v,u,g in zip(fe,fse,gain))
assert gain[3]-gain[2]==q(w['gain_transition_3_to_4'])
assert gain[4]>gain[3] and gain[0]==gain[1]==0
v=[q(w['fixed_observations'][k]) for k in ('V_S','V_E','V_SE')]
assert v[2]-v[1]-v[0]==q(w['fixed_observations']['complementarity'])
forced=[q(w['forced_first_h3'][k]) for k in ['F','E','S']]+[q('2/5')]
assert forced[2]==min(forced)
cf=lambda xs: [float(x) for x in xs]

plt.rcParams.update({
 'font.family':'DejaVu Sans','font.size':8.5,'font.weight':'normal',
 'mathtext.fontset':'dejavusans','axes.labelsize':8.7,'axes.titlesize':9.5,
 'xtick.labelsize':8.3,'ytick.labelsize':8.3,'legend.fontsize':8.0,
 'axes.edgecolor':'#657984','axes.linewidth':.7,'axes.labelcolor':'#182C37',
 'xtick.color':'#37454D','ytick.color':'#37454D','text.color':'#182C37',
 'pdf.fonttype':42,'ps.fonttype':42,
})
blue='#254E67';teal='#215E59';ochre='#87531E';gray='#737F86';ink='#182C37'
fig,axs=plt.subplots(2,2,figsize=(7.1,5.45),facecolor='white')
fig.subplots_adjust(left=.105,right=.982,bottom=.10,top=.925,wspace=.36,hspace=.59)
def style(a,letter,title,grid='y'):
 a.spines[['top','right']].set_visible(False)
 a.tick_params(direction='out',length=3,width=.65)
 a.grid(axis=grid,color='#DFE6E9',lw=.65,zorder=0)
 a.set_axisbelow(True)
 a.set_title(letter+'  '+title,loc='left',fontweight='bold',color=blue,pad=9)

# (a) Fixed sets of free observations. Values are distinct from sequential Qs.
a=axs[0,0]
style(a,'a','Value of fixed observations')
xs=[0,1,2]
vals=cf(v)
a.bar(xs,vals,width=.6,color=[ochre,blue,teal],edgecolor='white',linewidth=.65,zorder=3)
a.scatter([0],[0],color=ochre,marker='o',s=22,zorder=4,clip_on=False)
a.set_xticks(xs,[r'$S$',r'$E$',r'$\{S,E\}$'])
a.set_ylabel(r'Risk reduction $V(A)$')
a.set_xlabel('Observation set')
a.set_ylim(0,.181); a.yaxis.set_major_locator(MultipleLocator(.04))
a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
for i, val in enumerate(vals):
 a.text(i,val+.005,'0' if val==0 else f'{val:.4f}',ha='center',va='bottom',fontsize=8.2,
        fontweight='medium',color=ink)
a.text(.04,.97,rf'$\Gamma(S,E)={float(v[2]-v[1]-v[0]):.5f}$',transform=a.transAxes,ha='left',va='top',
       fontsize=8.1,color=gray)

# (b) Risk conditional on forcing each first action at h=3.
a=axs[0,1]
style(a,'b','First-action risk at horizon 3',grid='x')
ys=[3,2,1,0]; vals=cf(forced)
labels=[r'$F$',r'$E$',r'$S$','Stop']
cols=[blue,blue,ochre,gray]
a.set_yticks(ys,labels)
a.set_ylim(-.55,3.55); a.set_xlim(.10,.45)
for yy,val,c in zip(ys,vals,cols):
 a.scatter(val,yy,s=35,facecolor=c,edgecolor='white',linewidth=.5,zorder=4)
 a.text(val-.010 if yy==0 else val+.009,yy,f'{val:.5f}',ha='right' if yy==0 else 'left',va='center',fontsize=8.0,
        color=c,fontweight='bold' if yy==1 else 'normal')
a.set_xlabel('Expected terminal decision risk')
a.xaxis.set_major_locator(MultipleLocator(.1))
a.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
# vertical line highlights exact optimal forced first risk without a zero baseline assumption
a.axvline(vals[2],color=ochre,linestyle=':',lw=.85,zorder=1)

# (c) Both exact optimal risk curves are nonincreasing.
a=axs[1,0]
style(a,'c','Optimal risk by planning horizon')
a.plot(h,cf(fe),color=blue,marker='o',ms=4.6,lw=1.45,markerfacecolor='white',
       markeredgewidth=1.0,label=r'Restricted $\mathsf{FE}$',zorder=4)
a.plot(h,cf(fse),color=teal,marker='s',ms=3.8,lw=1.45,ls='--',
       label=r'Expanded $\mathsf{FSE}$',zorder=3)
a.fill_between(h,cf(fse),cf(fe),color='#DCE9E6',alpha=.85,zorder=1)
a.set_xlim(.77,5.25);a.set_ylim(0,.415)
a.set_xlabel(r'Acquisition horizon $h$');a.set_ylabel(r'Optimal expected risk $J^*$')
a.set_xticks(h);a.yaxis.set_major_locator(MultipleLocator(.1))
a.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
a.legend(loc='upper right',frameon=False,borderaxespad=.45,handlelength=2.4)

# (d) The difference is nonmonotone, despite (c).
a=axs[1,1]
style(a,'d','Structural expansion gain')
gg=cf(gain)
a.plot(h,gg,color=ochre,lw=1.5,marker='o',ms=4.6,markeredgecolor='white',
       markeredgewidth=.65,zorder=4)
a.axhline(0,color=gray,lw=.8)
a.set_xlim(.75,5.28);a.set_ylim(-.0016,.0353)
a.set_xticks(h);a.set_xlabel(r'Acquisition horizon $h$')
a.set_ylabel(r'$\Delta_h=J^*_{\mathsf{FE}}-J^*_{\mathsf{FSE}}$')
a.yaxis.set_major_locator(MultipleLocator(.01));a.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
for i,(hh,g) in enumerate(zip(h,gg)):
 dx=0;dy=.00125;ha='center'
 if hh==3:dy=.0016
 if hh==4:dx=.22;dy=.00065;ha='left'
 a.text(hh+dx,g+dy,'0' if g==0 else f'{g:.5f}',ha=ha,va='bottom',fontsize=8.0,color=ink)
a.annotate('Non-monotonicity',xy=(3.65,.0105),xytext=(4.9,.0275),fontsize=8.0,
           ha='right',va='center',color=gray,
           arrowprops=dict(arrowstyle='->',color=gray,lw=.75,shrinkA=3,shrinkB=3))
png=OUT/'DAVA_Figure_02_Structural_Value_600dpi.png';pdf=OUT/'DAVA_Figure_02_Structural_Value_Vector.pdf'
fig.savefig(png,dpi=600,facecolor='white');fig.savefig(pdf,facecolor='white')
plt.close(fig)
with Image.open(png) as im: rgb=im.convert('RGB')
rgb.save(png,dpi=(600,600),optimize=True)
with Image.open(png) as im:
 print(im.size,im.info.get('dpi'),im.mode)
 im.thumbnail((1420,1100));im.save('/tmp/DAVA_Fig02_preview.png')
print('Verified values (fixed, forced, gain):',cf(v),cf(forced),cf(gain))
