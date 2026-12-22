from check import *
import check
controls=['C_anxiety_share','C_diseng_share','C_post_share']
check.slices[0]=np.array([i for i in slices[0] if features[i] not in controls])
values=d[['n_items','tenure_days']+features].to_numpy(float)
cov=d[controls].to_numpy(float)
def estimate(idx):
 r=np.abs(np.corrcoef(scores(values[idx],cov[idx])))
 return [r[j,j+2]-max(np.delete(r[j,:3],j)) for j in [1,2]]
def batch_adj(seed):
 rng=np.random.default_rng(seed)
 ans=[]
 for k in ['all','anxiety','disengagement']:
  idx=np.arange(len(d)) if k=='all' else np.where(d.seed_block==k)[0]
  ans.append([estimate(idx)]+[estimate(rng.choice(idx,len(idx))) for _ in range(100)])
 return np.array(ans)
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:
  x=np.array(list(pool.map(batch_adj,range(8100,8150))))
 p=x[0,:,0,:];q=np.quantile(x[:,:,1:,:],[.025,.975],axis=(0,2))
 t=pd.read_csv(out/'sensitivity.csv')
 t=t[(t.adjustment=='both')&(t.method=='PCA')&(t['sample']!='common')][['sample','n','space','difference']]
 assert np.allclose(t.difference,p.reshape(-1))
 t['lo']=q[0].flatten();t['hi']=q[1].flatten();print(t)
 t.to_csv(out/'adjusted_intervals.csv',index=False)
