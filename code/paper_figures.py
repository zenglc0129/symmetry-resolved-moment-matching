"""Publication figures. The series are exact exports from the frozen inputs."""
from pathlib import Path
import csv,math,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parents[1]
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'manuscript/figures'
out.mkdir(parents=True,exist_ok=True)
def read(name):
    return list(csv.DictReader((root/'data/derived'/(name+'.tsv')).open(encoding='utf8'),delimiter='\t'))
navy='#16344b';blue='#12638b';red='#b64926';green='#007b67';slate='#666977';gray='#d8dfe5'
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.labelcolor':'black','xtick.labelcolor':'black','ytick.labelcolor':'black','text.color':'black',
 'font.size':9.2,'axes.titlesize':10.5,'axes.titleweight':'bold','xtick.labelsize':8.4,'ytick.labelsize':8.4,
 'xtick.color':navy,'ytick.color':navy,'legend.fontsize':8.2,'legend.frameon':False,'lines.markersize':4.8,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':navy,'axes.linewidth':.75,
 'legend.handlelength':1.65,'legend.borderaxespad':.35,'legend.handletextpad':.48,
 'xtick.direction':'out','ytick.direction':'out','axes.axisbelow':True,'pdf.fonttype':42})
def panels(titles):
    fig,axes=plt.subplots(1,2,figsize=(7.3,3.08),layout='constrained')
    for i,(a,title) in enumerate(zip(axes,titles)):
        a.grid(True,axis='y',color=gray,lw=.6);a.tick_params(length=3)
        a.set_title('('+chr(97+i)+')  '+title,loc='left',color='black',pad=8)
    return fig,axes
def save(fig,name):
    fig.savefig(out/(name+'.png'),dpi=360,facecolor='white')
    fig.savefig(out/(name+'.pdf'),metadata={'Creator':'Matplotlib','CreationDate':None,'ModDate':None})
    plt.close(fig)
fig,(a,b)=panels(['First-trace variance','One target at six sites'])
for mode,label,col,mk,ls,offset in [('component','Independent',slate,'s','--',-.12),('partners','Flip partners',red,'^',':',.12),('algebra','Full algebra',blue,'o','-',0)]:
    rows=[v for v in read('reference') if v['mode']==mode]
    a.plot([int(v['L'])+offset for v in rows],[float(v['var_m1']) for v in rows],ls,marker=mk,color=col,
           label=label,markerfacecolor='white' if mode!='algebra' else col,lw=1.45)
a.set_yscale('log');a.set_xlabel('Ring length  '+r'$L$');a.set_ylabel(r'$\mathrm{Var}(m_1)$')
a.set_xticks([6,8,10,12]);a.set_xlim(5.45,12.55);a.set_ylim(1.03e-5,.019)
a.legend(loc='lower left',bbox_to_anchor=(.005,.005),borderpad=.1)
b.axvspan(.2,.5,color='#e9f1f4',lw=0);b.axvline(.5,color=slate,lw=.8,ls=':')
for event,col,mk,label in [('pooled',blue,'o','Pooled'),('separate',red,'s','Separate')]:
    rows=[v for v in read('obs6') if v['event']==event]
    x,y,l,h=[np.array([float(v[t]) for v in rows]) for t in ['epsilon','frequency','low','high']]
    b.errorbar(x,y,[y-l,h-y],label=label,color=col,marker=mk,lw=1.45,elinewidth=.85,capsize=1.7,
               markerfacecolor='white' if event=='separate' else col)
b.set_yscale('log');b.set_xlim(.205,1.03);b.set_xticks([.25,.5,.75,1.])
b.set_ylim(4e-5,1.);b.set_xlabel(r'Active tolerance  $\epsilon$');b.set_ylabel('Hit probability')
b.legend(loc='lower right',borderpad=.2);b.text(.225,.74,'Controls\nexcluded',va='top',color='black',fontsize=8.2)
save(fig,'reference')
data=read('singular')
def pts(n,N,label):
    sub=[r for r in data if int(r['n'])==n and int(r['N'])==N and r['group']==label]
    assert sub
    return tuple(np.array([float(r[t]) for r in sub]) for t in ('log_inverse','ratio'))
fig,(a,b)=panels(['Four interior roots','Three roots at the wall'])
c=20480/(3*math.pi**4);x=np.linspace(0,35,101)
a.plot(x,c*(x+math.log(192*2.5**1.5)-7*math.log(2)/3),color=blue,lw=1.4)
a.plot(*pts(4,3,'sym'),'o',markerfacecolor='white',markeredgewidth=1.1,color=blue,label='Symmetric')
a.plot(*pts(4,3,'skew'),'--s',color=red,label='Asymmetric',markersize=4.1)
a.set(xlim=(0,35),ylim=(0,2980),xlabel=r'$\log(1/w_3)$',ylabel=r'$P/(g^8w_1w_2w_3)$')
b.plot(*pts(3,2,'resonant'),'-o',color=blue,lw=1.45,label='Full event',markerfacecolor='white')
for lab,col,mk,txt in [('strip9',green,'^','Resonant strip'),('strip10',red,'s','Regular strip')]:
    b.plot(*pts(3,2,lab),'--',marker=mk,color=col,markersize=4.1,lw=1.2,label=txt)
b.set(xlim=(0,92),ylim=(0,4080),xlabel=r'$\log(1/w_2)$',ylabel=r'$P/(g^{9/2}w_1w_2)$')
for ax in (a,b):
    ax.legend(loc='upper left');ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
save(fig,'singular')
fig,(a,b)=panels(['Fourth trace, interior','Third trace, wall'])
for n,N,ax,labels,vals in [(4,4,a,['cap1','cap4','cap5','cap6'],['1','4','5','6']),(3,3,b,['cap3','cap11','cap14.4'],['3','11','72/5'])]:
    for i,(lab,v) in enumerate(zip(labels,vals)):
        x,y=pts(n,N,lab);ax.plot(x,y,['-o','--s','-.^',':D'][i],color=[blue,red,green,slate][i],lw=1.35,markersize=4.3,label=r'$\sigma='+v+'$')
    ax.set_yscale('log');ax.set_xlabel(r'$\log(1/w_'+str(n-1)+')$')
    ax.set_ylabel('Probability / width product')
    ax.legend(loc='center right',ncol=2,borderpad=.12,columnspacing=.9)
    ax.set_ylim((20,1180) if n==4 else (2.65,285))
save(fig,'contact')
