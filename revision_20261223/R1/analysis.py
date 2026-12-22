from setup_paths import base,out
from revision3_checks import AV,RA,R2,np,pd
import itertools
df=pd.read_csv(base/'data/cpst_features.csv')
print(df.groupby('matched').pair_id.agg(['size','nunique']),df.pair_id.value_counts().head())
cols=[c for c in df if c not in AV.NON_FEATURES and AV.block_of(c) in AV.BLOCKS and c not in AV.DROP_FEATURES]
a=np.array([AV.block_of(c) for c in cols])
b=np.array([dict(metadata='C',time='P',thread='S',content='T')[R2.channel_of(c)] for c in cols])
i,j=np.triu_indices(len(a),1)
print(len(cols),np.array(cols)[a!=b])
m=[]
for bits in itertools.product([0,1],repeat=4):
 x=a.copy();x[a!=b]=np.where(bits,b[a!=b],a[a!=b]);m.append(x[i]==x[j])
def calc(d):
 _,c=RA.prep(d,cols)
 y=np.abs(c.to_numpy()[i,j])
 return np.array([np.nanmedian(y[t])-np.nanmedian(y[~t]) for t in m])
o=calc(df);print(o)
rng=np.random.default_rng(42)
s=np.array([calc(df.iloc[rng.choice(len(df),len(df)//2,replace=False)].reset_index(drop=True)) for _ in range(500)])
e=1.96*(s[:,[0]]-s).std(axis=0,ddof=1);delta=o[0]-o
print(np.round(np.stack([o,delta,delta-e,delta+e],1),6))
# Enumerate all CPST relabellings within each alternative channel.
import json
corr=RA.prep(df,cols)[1]
y=np.abs(corr.to_numpy()[i,j])
assert np.isfinite(y).all()
original=json.loads((base/'results/revision3_checks.json').read_text())['T1_1a']
assert np.allclose([o[0],o[-1],delta[-1]-e[-1],delta[-1]+e[-1]],[original[k] for k in ['cpst','channel','lo','hi']],atol=1e-10,rtol=0)
def margins(L):
 w=L[:,i]==L[:,j]
 v=np.broadcast_to(y,w.shape)
 return np.median(v[w].reshape(len(L),-1),1)-np.median(v[~w].reshape(len(L),-1),1)
rng=np.random.default_rng(42)
rand=margins(np.array([a[np.argsort(rng.permutation(len(a)))] for _ in range(1000)]))
print("Unrestricted",np.percentile(rand,95),(1+(rand>=o[0]).sum())/1001)
rows=[]
for z in range(16):
 bits=format(z,'04b')
 x=a.copy();x[a!=b]=np.where(list(map(int,bits)),b[a!=b],a[a!=b])
 groups=[list(itertools.combinations(np.where(x==k)[0],sum((x==k)&(a!=k)))) for k in 'TS']
 L=np.tile(x,(len(groups[0])*len(groups[1]),1))
 for row,(links,replies) in zip(L,itertools.product(*groups)):
  row[list(links)]='C';row[list(replies)]='P'
 assert ((L==a).all(1)).sum()==1
 null=np.concatenate([margins(part) for part in np.array_split(L,1+len(L)//400)])
 rows.append([bits,' '.join(x[a!=b]),bits.count('1'),o[z],delta[z],delta[z]-e[z],delta[z]+e[z],len(null),np.percentile(null,95),sum(null>=o[0]-1e-12),np.mean(null>=o[0]-1e-12)])
r=pd.DataFrame(rows,columns='bits labels changes margin delta lower upper assignments q95 extreme p_exact'.split())
print(r.to_string(index=False));r.to_csv(out/'sensitivity.csv',index=False)
pd.DataFrame(s,columns=r.bits).to_csv(out/'paired_margins.csv',index=False)
rel=AV.reliability(*[pd.read_csv(base/f'data/cpst_features_h{k}.csv') for k in [1,2]],cols)
rm=dict(zip(rel.feature,rel.r_sb))
tab=[]
for f in list(np.array(cols)[a!=b])+['T_sleep_lex','T_somatic_lex']:
 pairs=[[(f,t) for t,k in zip(cols,a) if k==g and t!=f and t not in np.array(cols)[a!=b]] for g in 'CPST']
 tab.append([f]+[np.median(RA.dis_vals(corr,p,rm)) for p in pairs])
pd.DataFrame(tab,columns=['feature',*'CPST']).to_csv(out/'table3.csv',index=False)
