from robust import *
def extra(seed):
 rng=np.random.default_rng(seed)
 ans=[]
 for key in ['adjusted','anxiety','disengagement','equal']:
  sub=d if key=='equal' else d.loc[sets[key]]
  a=sub[['n_items','tenure_days']+features].to_numpy(float)
  co=sub[control].to_numpy(float)
  orig=slices[0].copy()
  if key!='equal':slices[0]=np.array([ix for ix in orig if features[ix] not in control])
  def evaluate(idx):
   return contrasts(abs(np.corrcoef(scores(a[idx],None if key=='equal' else co[idx],key=='equal'))))
  ans.append([evaluate(np.arange(len(a)))]+[evaluate(rng.choice(len(a),len(a))) for _ in range(100)])
  slices[0]=orig
 return np.array(ans)
if __name__=='__main__':
 with ProcessPoolExecutor(7) as pool:B=np.stack(list(pool.map(extra,range(8100,8150))))
 rows=[]
 for i,key in enumerate(['adjusted','anxiety','disengagement','equal']):
  p=B[0,i,0];lo,hi=np.quantile(B[:,i,1:,:],[.025,.975],axis=(0,1))
  for j in range(6):
   k=j*3;rows.append([key,len(d) if i==3 else int(sets[key].sum()),5000,'CPS'[j//2],['native','text'][j%2],*p[k:k+3],lo[k+2],hi[k+2]])
 t=pd.read_csv(out/'robustness.csv')
 pd.concat([t[t['sample']=='baseline'],pd.DataFrame(rows,columns=t.columns)]).to_csv(out/'main.csv',index=False)
