"""Record-level timed first-person sleep validation, matching the original MH design."""
import sys, sqlite3, re, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(sys.argv[1])/'scripts'))
import mh_robustness as mh
# The exact screens from extract.py (without executing its private-data loop).
source=Path(__file__).with_name('extract.py').read_text()
exec(source[source.index('def pat('):source.index("fields=")])
d=pd.read_csv(Path(sys.argv[2])/'cpst_features_h1.csv').set_index('author_hash')
full=pd.read_csv(Path(sys.argv[1])/'data/cpst_features.csv')
assert len(d)==len(full)
keys=dict(zip(d.index,range(len(d))))
H=np.zeros((len(d),24,5),dtype=np.int64)
with sqlite3.connect(Path(sys.argv[3]).resolve().as_uri()+'?mode=ro',uri=True) as con:
 for a,ts,body in con.execute('select author_hash,created_utc,body_raw from items where created_utc between ? and ?',(mh.WINDOW_START_TS,mh.WINDOW_END_TS)):
  if a not in keys:continue
  h=H[keys[a],int(ts//3600)%24]; h[0]+=1
  if not body:continue
  h[1]+=1; h[2]+=bool(mh.SLEEP_RE.search(body))
  s=quote.sub(' ',body).lower().replace('’',"'")
  hits=[t for t in sent.split(s) if wake.search(t)] if wake.search(s) else []
  h[3]+=any(time.search(t) for t in hits)
  h[4]+=any(night.search(t) for t in hits)
assert np.array_equal(H[:,:,0].sum(1),full.n_items)
assert H[:,:,3].sum()==543
assert (H[:,:,3].sum(1)>0).sum()==312
tables=[]; depths=[]; offsets=[]
for h in H:
 off,dep=mh.estimate_offset(h[:,0],4)
 depths.append(dep); offsets.append(off)
 n=h[[(i-off)%24 for i in range(5)]].sum(0)
 day=h[[(i-off)%24 for i in range(9,22)]].sum(0)
 if dep>mh.TROUGH_TRUST or min(n[1],day[1])<mh.MIN_PER_CELL:continue
 tables.append([[n[j],n[1]-n[j],day[j],day[1]-day[j]] for j in (2,3,4)])
T=np.array(tables)
assert len(T)==1290
rng=np.random.default_rng(20261223)
draws=np.array([[mh.mh_point(t) for t in T[rng.integers(len(T),size=len(T))].transpose(1,0,2)] for _ in range(5000)])
rows=[]
for i,label in enumerate(['broad_sleep','timed','nocturnal']):
 t=T[:,i,:]; p=mh.mh_point(t);lo,hi=np.nanquantile(draws[:,i],[.025,.975])
 rows.append(dict(probe=label,authors=len(T),authors_with_event=int(((t[:,0]+t[:,2])>0).sum()),night_hits=int(t[:,0].sum()),night_records=int(t[:,:2].sum()),day_hits=int(t[:,2].sum()),day_records=int(t[:,2:].sum()),OR=p,lower=lo,upper=hi))
result=pd.DataFrame(rows);print(result.to_string(index=False),flush=True);result.to_csv(Path(__file__).with_name('professor_timed.csv'),index=False)
print('ratio timed/broad',np.nanquantile(draws[:,1]/draws[:,0],[.025,.975]),flush=True)
pd.DataFrame([dict(ratio=rows[1]['OR']/rows[0]['OR'],lower=np.nanquantile(draws[:,1]/draws[:,0],.025),upper=np.nanquantile(draws[:,1]/draws[:,0],.975))]).to_csv(Path(__file__).with_name('professor_timed_ratio.csv'),index=False)
print('offset missing',full.P_utc_offset_est.isna().sum(),'depth untrusted',sum(np.array(depths)>.75),'night observed',full.P_night_share.notna().sum(),'untrusted night observed',full.loc[np.array(depths)>.75,'P_night_share'].notna().sum())
