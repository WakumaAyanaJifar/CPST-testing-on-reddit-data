from full import *
from scipy.stats import rankdata
def variables(a,c):
 x=pd.DataFrame(index=a.index)
 x['night']=a.P_night_share
 x['tempo']=a.P_burst_share
 x['conversation']=a.S_reply_to_comment_share
 x['submission']=a.C_post_share
 x['broad']=a.T_sleep_lex+a.T_somatic_lex
 x['sleep']=a.T_sleep_lex
 for f in ['anysleep','timed','nocturnal','use','address']:
  x[f]=c[f]/c.text.replace(0,np.nan)
 x['volume']=np.log1p(a.n_items);x['tenure']=np.log1p(a.tenure_days)
 return x
pairs=[('night','broad'),('night','sleep'),('night','anysleep'),('night','timed'),('night','nocturnal'),('tempo','timed'),('conversation','address'),('submission','use')]
def partial(u):
 # fixed midranks, re-fit both adjustment coefficients using weighted cross-products per bootstrap
 x=rankdata(u[:,:-2],axis=0);x=(x-x.mean(0))/x.std(0)
 return np.column_stack([np.ones(len(u)),u[:,-2:],x])
def calc(z,w):
 m=np.einsum('bij->bij', (w@(z[:,:,None]*z[:,None,:]).reshape(len(z),-1)).reshape(len(w),z.shape[1],-1))
 v=m[:,3:,3:]-m[:,3:,:3]@np.linalg.solve(m[:,:3,:3],m[:,:3,3:])
 sd=np.sqrt(np.maximum(0,np.diagonal(v,axis1=1,axis2=2)))
 with np.errstate(invalid='ignore',divide='ignore'):return v/sd[:,:,None]/sd[:,None,:]
def run():
 rng=np.random.default_rng(3412);rows=[]
 for k in [0,1,2]:
  a=variables(frames[k],counts[k]);b=variables(frames[3-k if k else 0],counts[3-k if k else 0])
  u=pd.concat([a.iloc[:,:4],b.iloc[:,4:-2],a.iloc[:,-2:]],axis=1).dropna()
  z=partial(u.to_numpy());n=len(z)
  def evaluate(w):
   v=calc(z,w)
   vals=np.stack([v[:,u.columns.get_loc(x),u.columns.get_loc(y)] for x,y in pairs],axis=1)
   return np.column_stack([vals,abs(vals[:,3])-abs(vals[:,0]),abs(vals[:,4])-abs(vals[:,0])])
  p=evaluate(np.ones((1,n)))[0]
  B=np.vstack([evaluate(rng.multinomial(n,np.full(n,1/n),size=100)) for _ in range(50)])
  for j,(x,y) in enumerate(pairs+[('gain','timed'),('gain','nocturnal')]):
   rows.append([k,x,y,n,int((u[y]>0).sum()),p[j],*np.nanquantile(B[:,j],[.025,.975]),np.isfinite(B[:,j]).sum()])
 pd.DataFrame(rows,columns='native_half native text n positive signed_or_gain lower upper valid'.split()).to_csv(out/'facets.csv',index=False)
 c=counts[0]
 pd.DataFrame([dict(proxy=f,records=int(c[f].sum()),authors=int((c[f]>0).sum())) for f in ['anysleep','timed','nocturnal','use','address']]).to_csv(out/'lexical_counts.csv',index=False)
 # reproduce composite criteria and compare equal weights
 z,_=RA.prep(d.reset_index(),features)
 v=[];rows=[]
 for name,ix in zip(lab,slices):
  t=z.iloc[:,ix].fillna(0).to_numpy();pc=composite(z,list(z.columns[ix]))
  eq=t@np.where(t.T@pc>=0,1,-1)/len(ix);v.append(eq)
  for j,i in enumerate(ix):rows.append([name,features[i],z.iloc[:,i].count(),np.corrcoef(t[:,j],pc)[0,1],np.var(pc)/np.var(t,axis=0).sum()])
 pd.DataFrame(rows,columns='score indicator n loading variance_share'.split()).to_csv(out/'pca.csv',index=False)
 for f in ['spearman','N']:
  ok=z.notna().astype(int)
  (z.corr(method='spearman') if f=='spearman' else ok.T@ok).to_csv(out/('indicator_'+f+'.csv'))
 pd.DataFrame(np.array(contrasts(abs(np.corrcoef(v)))).reshape(6,3),columns=['target','max','delta'],index=['C_native','C_text','P_native','P_text','S_native','S_text']).to_csv(out/'equal.csv')
 ar=arrays(keys)
 pd.DataFrame({'score':lab,'reliability':get_rel(*[scores(x) for x in ar[1:]])}).to_csv(out/'reliability.csv',index=False)
if __name__=='__main__':run()
