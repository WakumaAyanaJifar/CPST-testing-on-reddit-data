"""Independent larger run of the archived Gaussian model. Bartlett decomposition of centered scatter."""
from setup_paths import base,out
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from revision2_channel import channel_of
import analyze_validity as AV
from scipy.stats import binomtest
cols=sorted(c for c in pd.read_csv(base/'data/cpst_features.csv',nrows=0) if c[:2] in ['C_','P_','S_','T_'] and c not in AV.DROP_FEATURES)
assert len(cols)==64
a=np.array(['CPST'.index(c[0]) for c in cols])
b=np.array([['metadata','time','thread','content'].index(channel_of(c)) for c in cols])
u,v=np.triu_indices(64,1)
p,q=np.tril_indices(64,-1)
groups=[np.where((a==k)&(a==b))[0] for k in range(4)]
diff=np.where(a!=b)[0]
def run(t):
 rng=np.random.default_rng(20261214+t)
 cov=.05+.03*((t/100)*(a[:,None]==a)+(1-t/100)*(b[:,None]==b))+.92*np.eye(64)
 chol=np.linalg.cholesky(cov)
 passes=[]
 for _ in range(2000):
  A=np.diag(np.sqrt(rng.chisquare(2594-np.arange(64))))
  A[p,q]=rng.normal(size=len(p))
  X=chol@A
  X/=np.linalg.norm(X,axis=1)[:,None]
  R=np.abs(X@X.T)
  def gap(labels):
   w=labels[u]==labels[v]
   return np.median(R[u[w],v[w]])-np.median(R[u[~w],v[~w]])
  mc=gap(a)
  wins=mc>gap(b)
  align=all(np.argmax([np.median(R[f,g]) for g in groups])==a[f] for f in diff)
  # Two distinct positions sampled uniformly per mixed channel per draw.
  lab=np.tile(b,(200,1))
  for g,new in [(3,0),(2,1)]:
   idx=np.where(b==g)[0]
   pos=np.argpartition(rng.random((200,len(idx))),1,axis=1)[:,:2]
   lab[np.arange(200)[:,None],idx[pos]]=new
  w=lab[:,u]==lab[:,v]
  y=np.broadcast_to(R[u,v],w.shape)
  null=np.median(y[w].reshape(200,-1),axis=1)-np.median(y[~w].reshape(200,-1),axis=1)
  beats=mc>np.percentile(null,95)
  passes.append([wins and beats and align,wins,beats,align])
 counts=np.sum(passes,axis=0)
 lo,hi=binomtest(int(counts[0]),2000).proportion_ci(method='wilson')
 return [t,2000,*counts,counts[0]/2000,lo,hi]
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:
  result=pd.DataFrame(pool.map(run,[0,25,50,75,100]),columns='trait_pct n joint channel null95 features rate low high'.split())
 print(result);result.to_csv(out/'expanded.csv',index=False)
