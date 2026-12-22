from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
r=pd.read_csv(D/'sensitivity.csv');s=pd.read_csv(D/'expanded.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(ax,b)=plt.subplots(2,1,figsize=(8.7,6.2))
fig.subplots_adjust(left=.32,right=.95,top=.90,bottom=.12,hspace=.92)
for a in (ax,b):
 a.spines[['left','right','top']].set_visible(False);a.tick_params(length=0,pad=5);a.grid(axis='x',color='#e1e8ec');a.set_axisbelow(True)
ax.axvline(0,color='#384a58',ls='--')
for j,k in enumerate([15,12,3]):
 v=r.iloc[k];ax.errorbar(v.delta,j,xerr=v.delta-v.lower,color='#146570',fmt='o',capsize=4,lw=2)
ax.set_yticks(range(3),['Content / thread (original)','Content / timestamp','Metadata / thread'])
ax.set_ylim(2.45,-.5);ax.set_xlim(-.009,.006)
ax.set_xlabel('CPST margin minus source margin',labelpad=8)
ax.set_title('A    Paired differences by link / reply assignment',x=-.49,ha='left',pad=13,fontweight='bold')
b.errorbar(s.trait_pct,s.rate*100,yerr=np.maximum(0,np.array([s.rate-s.low,s.high-s.rate])*100),color='#146570',fmt='o',capsize=4)
for x,y in zip(s.trait_pct,s.rate*100): b.text(x,y+6,('%g'%round(y,2))+'%',ha='center',fontsize=9)
b.set_xticks(s.trait_pct);b.set_ylim(-5,118);b.set_xlim(-6,106);b.set_yticks([0,25,50,75,100]);b.set_xlabel('Trait share of structured variance (%)');b.set_ylabel('R4 pass rate (%)')
b.set_title('B    R4 pass rates under the Gaussian model',x=-.49,ha='left',pad=8,fontweight='bold')
for ext in ['pdf','png','svg']:fig.savefig(D/('Figure6.'+ext),dpi=300)
