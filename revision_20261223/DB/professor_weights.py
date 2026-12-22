"""Additional weighting sensitivity; all author bootstrap fits follow robust.py."""
from robust import *
a=d[['n_items','tenure_days']+features].to_numpy(float)
specs=['equal_no_blocks','equal_no_blocks_adjusted','equal_no_blocks_role_excluded_adjusted']
def batch(seed):
 rng=np.random.default_rng(seed);ans=[]
 for key in specs:
  orig=slices[0].copy()
  exclude=['C_anxiety_share','C_diseng_share','C_offblock_share']+(['C_post_share'] if 'role_excluded' in key else [])
  slices[0]=np.array([i for i in orig if features[i] not in exclude])
  co=d[control].to_numpy(float) if 'adjusted' in key else None
  def evaluate(ix):
   return contrasts(abs(np.corrcoef(scores(a[ix],None if co is None else co[ix],True))))
  ans.append([evaluate(np.arange(len(d)))]+[evaluate(rng.integers(len(d),size=len(d))) for _ in range(100)])
  slices[0]=orig
 return np.array(ans)
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:B=np.stack(list(pool.map(batch,range(22300,22350))))
 rows=[]
 for i,key in enumerate(specs):
  p=B[0,i,0];lo,hi=np.quantile(B[:,i,1:,:],[.025,.975],axis=(0,1))
  for j in range(6):
   k=j*3;rows.append([key,len(d),5000,'CPS'[j//2],['native','text'][j%2],*p[k:k+3],lo[k+2],hi[k+2]])
 t=pd.DataFrame(rows,columns='sample n draws space side target max delta lower upper'.split())
 print(t.to_string(index=False));t.to_csv(out/'professor_weights.csv',index=False)
