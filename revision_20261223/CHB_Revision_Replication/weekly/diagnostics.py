from check import *
import json
from itertools import combinations
old=json.loads((root/'results/revision3_checks.json').read_text())
control=json.loads((root/'results/revision4_final.json').read_text())['T3_positive_control']
rs=[]
for tag,pair in [('records',halves),('weeks',weeks),('records_common',halves),('weeks_common',weeks)]:
 r=AV.reliability(*[(h.loc[common] if 'common' in tag else h).reset_index() for h in pair],cols)
 r['split']=tag;rs.append(r)
r=pd.concat(rs);r.to_csv(out/'indicators.csv',index=False)
med=r.groupby(['block','split']).r_sb.median().unstack()
med.to_csv(out/'medians.csv');print(med)
for k in full:assert np.isclose(med.loc[k,'weeks'],old['T2_1'][k])
w=[]
for h in weeks:
 z,_=RA.prep(h.loc[common].reset_index(),cols)
 w.append(pd.DataFrame({k:composite(z,v) for k,v in full.items()}))
pos=[]
for k in full:
 same=abs(w[0][k].corr(w[1][k]));between=max(abs(z[k].corr(z[t])) for z in w for t in full if k!=t)
 assert np.allclose(control[k],[same,between]);pos.append([k,same,between])
pd.DataFrame(pos,columns=['block','across_weeks','largest_within_half']).to_csv(out/'repeatability.csv',index=False)
print(pos)
X,cor=RA.prep(d.reset_index(),cols)
cor.to_csv(out/'spearman.csv')
observed=X.notna().astype(int);(observed.T@observed).to_csv(out/'pair_N.csv')
extra={'rhythm':full['P'][:7],'tempo':full['P'][7:11],'density':full['P'][11:14],'reply':full['P'][14:]}
groups={**g,**extra}
loads=[];pcs={}
for k,v in groups.items():
 sub=X[v];ok=sub.notna().any(axis=1)
 Z=sub.loc[ok].fillna(0).to_numpy()
 Z-=Z.mean(0)
 _,s,V=np.linalg.svd(Z,full_matrices=False)
 pc=composite(sub.loc[ok],v);pcs[k]=pd.Series(pc,index=sub.index[ok])
 direction=1 if (Z@V[0])@pc>0 else -1
 for i,c in enumerate(v):loads.append([k,c,len(pc),sub[c].count(),V[0,i]*direction,np.corrcoef(Z[:,i],pc)[0,1],s[0]**2/(s@s)])
pd.DataFrame(loads,columns='group indicator composite_n observed_n weight loading explained'.split()).to_csv(out/'loadings.csv',index=False)
pcs=pd.DataFrame(pcs);pcs.corr().to_csv(out/'signed_components.csv')
print(pcs.corr().round(4))
for a,b in combinations(names,2):
 label=lambda t:t[0]+('-native' if len(t)==1 else '-text')
 assert abs(abs(pcs[a].corr(pcs[b]))-old['T1_1b']['composite_abs_r'][label(a)][label(b)])<=.000051
for x,df in zip(arr,[d,*halves,*weeks]):
 z,_=RA.prep(df.loc[common].reset_index(),features)
 assert np.allclose(scores(x),np.stack([composite(z,v) for v in g.values()]),atol=1e-7)
rows=[]
for sample in ['all','common','anxiety','disengagement']:
 df=d if sample=='all' else d.loc[common] if sample=='common' else d[d.seed_block==sample]
 for adj in ['base','reduced','composition','role','both']:
  controls=['C_anxiety_share','C_diseng_share'] if adj in ['both','composition'] else []
  if adj in ['role','both']:controls+=['C_post_share']
  cov=np.column_stack([np.ones(len(df)),np.log1p(df[['n_items','tenure_days']]),df[controls]])
  z=AV.rank_z(AV.residualise(df[features],pd.DataFrame(cov[:,1:])))
  for method in ['PCA','aligned_mean']:
   vals={}
   for k,v in g.items():
    if adj!='base':v=[c for c in v if c not in ['C_anxiety_share','C_diseng_share','C_post_share']]
    score=composite(z,v)
    if method!='PCA':
     zz=z[v].fillna(0).to_numpy();score=zz@np.where(zz.T@score>=0,1,-1)/len(v)
    vals[k]=score
   m=pd.DataFrame(vals).corr().abs()
   for k in 'PS':
    other=m.loc[k,[t for t in 'CPS' if t!=k]];target=m.at[k,k+'t']
    rows.append([sample,len(df),adj,method,k,target,other.idxmax(),other.max(),target-other.max()])
pd.DataFrame(rows,columns='sample n adjustment method space target comparator maximum difference'.split()).to_csv(out/'sensitivity.csv',index=False)
d.assign(eligible=d.index.isin(common)).groupby(['seed_block','cohort']).eligible.agg(['size','sum']).to_csv(out/'retention.csv')
