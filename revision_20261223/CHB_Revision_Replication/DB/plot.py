import pandas as pd,numpy as np,matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).resolve().parent
t=pd.read_csv(root/'main.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(1,2,figsize=(9,4.3),sharey=True)
for ax,side in zip(axes,['native','text']):
 ax.axvline(0,color='#555555',lw=1,ls='--')
 ax.grid(axis='x',alpha=.25)
 for k,(sample,name,color,m) in enumerate([('baseline','Original PCA','#144567','o'),('equal','Equal magnitudes','#AD5025','s'),('adjusted','Adjusted PCA','#067965','D')]):
  r=t[(t['sample']==sample)&(t.side==side)]
  ax.errorbar(r.delta,np.array([2,1,0])+.21*(1-k),xerr=[r.delta-r.lower,r.upper-r.delta],fmt=m,capsize=3,color=color,label=name,ms=5)
 ax.spines[['left','top','right']].set_visible(False)
 ax.set(xlim=(-.275,.185),ylim=(-.48,2.5),yticks=[2,1,0],yticklabels=['Cyber','Physical','Social'])
 ax.tick_params(length=0,pad=5)
 ax.set_title('Native comparator' if side=='native' else 'Text comparator',fontsize=12,loc='left',weight='bold')
fig.subplots_adjust(left=.13,right=.98,bottom=.26,top=.87,wspace=.12)
fig.text(.55,.135,'Same-space correlation minus largest within-method comparator',ha='center')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3)
for ext in ['pdf','svg','png']:fig.savefig(root/('MTMM.'+ext),dpi=300)
