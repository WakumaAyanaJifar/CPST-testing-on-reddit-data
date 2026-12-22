from core import *
import json
data=np.load(Path(sys.argv[3])/'private_counts.npz')
frames=[d,*halves,*weeks]
counts=[pd.DataFrame(a,index=keys,columns=data['fields']) for a in data['a']]
for df,c in zip(frames,counts):
 df['platform']=100*c.platform/c.tokens.clip(lower=1)
features.append('platform')
slices.insert(3,np.array([len(features)-1]))
lab=['C','P','S','Ct','Pt','St']
def arrays(ix):
 return [df.loc[ix,['n_items','tenure_days']+features].to_numpy(float) for df in frames[:5 if ix.equals(common) else 3]]
def contrasts(r):
 ans=[]
 for j in range(3):
  for t in [0,3]:
   target=r[j,3+j];mx=np.max(np.delete(r[t+j,t:t+3],j))
   ans.extend([target,mx,target-mx])
 return ans
def measures(x):
 return abs(np.corrcoef(scores(x)))
def test():
 a=arrays(keys)
 R=measures(a[0]);pd.DataFrame(R,index=lab,columns=lab).to_csv(out/'Table4.csv')
 old=json.loads((root/'results/revision3_checks.json').read_text())['T1_1b']['composite_abs_r']
 conv=lambda k:k[0]+('-text' if len(k)>1 else '-native')
 err=max(abs(R[i,j]-old[conv(k)][conv(l)]) for i,k in enumerate(lab) for j,l in enumerate(lab))
 print('archived max deviation',err,R)
 assert err<=.000051
def get_rel(x,y):
 t=np.corrcoef(x,y).diagonal(6)
 return 2*t/(1+t)
def calc(ar,idx):
 base,h,k,*wk=[scores(a[idx]) for a in ar]
 r=abs(np.corrcoef(base));vals=contrasts(r)
 for rel in [get_rel(h,k)]+([get_rel(*wk)] if wk else []):
  with np.errstate(invalid='ignore',divide='ignore'):u=r/np.outer(np.sqrt(rel),np.sqrt(rel))
  vals.extend(contrasts(u)+list(rel))
 return vals
pop=arrays(common)
def sample(seed):
 rng=np.random.default_rng(seed)
 return np.array([calc(pop,rng.integers(len(common),size=len(common))) for _ in range(100)])
def report(pt,B,types,file):
 labels=[]
 for m in types:
  labels.extend([m+'_'+k+'_'+t+'_'+q for k in 'CPS' for t in ['native','text'] for q in ['target','max','delta']])
  if m!='raw':labels.extend([m+'_reliability_'+k for k in lab])
 f=pd.DataFrame(B,columns=labels).replace([np.inf,-np.inf],np.nan)
 pd.DataFrame({'estimate':pt,'lower':f.quantile(.025),'upper':f.quantile(.975),'valid':f.count(),'over_one':(f>1).sum()}).to_csv(out/file)
if __name__=='__main__':
 test()
 with ProcessPoolExecutor(7) as pool:
  B=np.vstack(list(pool.map(sample,range(12050,12100))))
 report(calc(pop,np.arange(len(common))),B,['raw','record','weekly'],'paired.csv')
