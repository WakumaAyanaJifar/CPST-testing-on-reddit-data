import os,sys
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
root,private=map(Path,sys.argv[1:3])
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'scripts'))
os.environ['CPST_BASE_DIR']=str(root/'data')
import pandas as pd,numpy as np
from revision3_checks import AV,RA,R2,composite
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
def read(folder,k=''):
 d=pd.read_csv(folder/('cpst_features'+k+'.csv')).set_index('author_hash',verify_integrity=True)
 assert not d.index.hasnans
 return d
d=read(root/'data')
halves=[]
for k in ['_h1','_h2']:
 p=read(private,k);a=read(root/'data',k)
 assert a.index.equals(d.index) and len(p)==len(a)
 for c in a:
  if a[c].dtype=='object':assert p[c].reset_index(drop=True).equals(a[c].reset_index(drop=True))
  else:assert np.allclose(p[c],a[c],rtol=1e-11,atol=1e-11,equal_nan=True)
 if not halves: keys=p.index
 assert keys.equals(p.index)
 halves.append(p)
assert not halves[0].reset_index(drop=True).drop(columns=['first_seen','last_seen']).duplicated().any()
d.index=keys
assert (d.n_items==halves[0].n_items+halves[1].n_items).all()
weeks=[read(private,'_wk_h'+k) for k in '12']
common=keys.intersection(weeks[0].index).intersection(weeks[1].index)
for h in weeks:
 assert h.index.isin(keys).all() and h.cohort.equals(d.loc[h.index,'cohort'])
assert (d.loc[common].n_items==sum(x.loc[common].n_items for x in weeks)).all()
cols=[c for c in d if c not in AV.NON_FEATURES and AV.block_of(c) in AV.BLOCKS and c not in AV.DROP_FEATURES]
full={k:[c for c in cols if c.startswith(k+'_')] for k in 'CPST'}
g={'C':[c for c in full['C'] if c not in R2.LINK],'P':[c for c in full['P'] if c not in R2.REPLY_TIMING],'S':full['S'],'Pt':['T_sleep_lex','T_somatic_lex'],'St':['T_self_pl','T_other_ref','T_second_person']}
names=list(g)
features=sum(g.values(),[])
slices=[np.array([features.index(c) for c in v]) for v in g.values()]
arr=[x.loc[common,['n_items','tenure_days']+features].to_numpy(float) for x in [d,*halves,*weeks]]
def scores(x,controls=None):
 z=np.column_stack((np.ones(len(x)),np.log1p(x[:,:2])))
 if controls is not None:z=np.column_stack([z,controls])
 y=x[:,2:].copy()
 good=np.isfinite(y).all(0)
 y[:,good]-=z@np.linalg.lstsq(z,y[:,good],rcond=None)[0]
 for j in np.where(~good)[0]:
  ok=np.isfinite(y[:,j]);y[ok,j]-=z[ok]@np.linalg.lstsq(z[ok],y[ok,j],rcond=None)[0]
 y=rankdata(y,axis=0,nan_policy='omit')
 y=np.nan_to_num((y-np.nanmean(y,0))/np.nanstd(y,0,ddof=1))
 a=[]
 for ix in slices:
  b=y[:,ix];v=np.linalg.eigh(b.T@b)[1][:,-1];a.append(b@v*(1 if (b@v)@b.mean(1)>=0 else -1))
 return np.stack(a)
def stats(idx):
 x,h,k,w,t=[scores(a[idx]) for a in arr]
 r=abs(np.corrcoef(x))
 rels=[]
 for b,c in [(h,k),(w,t)]:
  rho=np.diag(np.corrcoef(b,c)[:5,5:]);rels.append(2*rho/(1+rho))
 result=[]
 for rel in [np.ones(5),*rels]:
  with np.errstate(invalid='ignore',divide='ignore'):
   u=r/np.outer(np.sqrt(rel),np.sqrt(rel))
  for j in [1,2]:
   val=u[j,j+2];other=np.max(np.delete(u[j,:3],j))
   result.extend([val,other,val-other])
 return result+list(np.ravel(rels))
def batch(seed):
 rng=np.random.default_rng(seed)
 return [stats(rng.integers(len(common),size=len(common))) for _ in range(100)]
if __name__=='__main__':
 print(len(common),len(features),flush=True)
 point=stats(np.arange(len(common)));print(point,flush=True)
 with ProcessPoolExecutor(6) as pool:
  draws=np.vstack(list(pool.map(batch,range(12050,12100))))
 labels=[m+'_'+b+'_'+q for m in ['raw','records','weeks'] for b in 'PS' for q in ['target','max_native','difference']]+[m+'_rel_'+b for m in ['records','weeks'] for b in names]
 f=pd.DataFrame(draws,columns=labels).replace([np.inf,-np.inf],np.nan)
 p=dict(zip(labels,point))
 for b in 'PS':
  i='weeks_'+b+'_difference';j='records_'+b+'_difference';z=b+'_change_in_difference'
  f[z]=f[i]-f[j];p[z]=p[i]-p[j]
 pd.DataFrame({'point':pd.Series(p),'lo':f.quantile(.025),'hi':f.quantile(.975),'valid':f.count(),'negative_draws':(f<0).sum(),'above_one':(f>1).sum()}).to_csv(out/'bootstrap.csv')
 f.to_csv(out/'draws.csv.gz',index=False)
