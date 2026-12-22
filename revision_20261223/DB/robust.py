from full import *
control=['C_anxiety_share','C_diseng_share','C_post_share']
c=counts[0]
coverage=c.parent/c.comment.replace(0,np.nan)
sets={'baseline':np.ones(len(d),bool),'adjusted':np.ones(len(d),bool),'anxiety':d.seed_block=='anxiety','disengagement':d.seed_block=='disengagement'}
for pct in [0,50,70,90]:
 sets['coverage'+str(pct)]=(c.comment>=10)&(coverage>=pct/100)
def run(spec):
 i,key,seed=spec
 sub=d.loc[sets[key]];n=len(sub)
 a=sub[['n_items','tenure_days']+features].to_numpy(float)
 co=sub[control].to_numpy(float)
 orig=slices[0].copy()
 if key!='baseline':slices[0]=np.array([ix for ix in orig if features[ix] not in control])
 def estimate(idx):
  return contrasts(abs(np.corrcoef(scores(a[idx],None if key=='baseline' else co[idx]))))
 rng=np.random.default_rng(i*1000+seed)
 B=[estimate(np.arange(n))]+[estimate(rng.integers(n,size=n)) for _ in range(100)]
 slices[0]=orig
 return np.array(B)
if __name__=='__main__':
 rows=[];point=[]
 with ProcessPoolExecutor(4) as pool:
  for i,key in enumerate(sets):
   sub=d.loc[sets[key]];n=len(sub)
   print(key,n,flush=True)
   if n<50:continue
   b=np.stack(list(pool.map(run,[(i,key,s) for s in range(50 if not i else 10)])))
   p=b[0,0];sim=b[:,1:].reshape(-1,18);lo,hi=np.quantile(sim,[.025,.975],axis=0)
   for j in range(6):
    k=j*3
    rows.append([key,n,len(sim),'CPS'[j//2],['native','text'][j%2],*p[k:k+3],lo[k+2],hi[k+2]])
   pd.DataFrame(rows,columns='sample n draws space side target max delta lower upper'.split()).to_csv(out/'robustness.csv',index=False)
