from core import *
import sqlite3,re,json
from revision3_checks import PLATFORM_RE
from mh_robustness import WINDOW_START_TS as lo,WINDOW_END_TS as hi
con=sqlite3.connect(Path(sys.argv[3]).resolve().as_uri()+'?mode=ro',uri=True)
assert con.execute('pragma quick_check').fetchall()==[('ok',)]
sql="""select i.author_hash,count(*) from items i join authors a on a.author_hash=i.author_hash where a.cohort in ('seed','control') and i.created_utc between ? and ? group by i.author_hash having count(*)>=30"""
def audit(end):
 x=dict(con.execute(sql,(lo,end)));return x
assert audit(hi)==d.n_items.to_dict()
later=audit(hi+86399)
print('inclusive full day',len(later),sum(later.values()),'more records in existing cohort',sum(later[k] for k in keys)-d.n_items.sum())
K=dict(zip(keys,range(len(keys))))
I={('t1_' if kind=='comment' else 't3_')+id:K[a] for id,kind,a in con.execute('select id,kind,author_hash from items where created_utc between ? and ?',(lo,hi)) if a in K}
assert len(I)==d.n_items.sum()
def pat(s):return re.compile(s,re.I)
wake=pat(r"\bi(?:'m| am) (?:still |wide |fully )*awake\b|\bi (?:can(?:not|'t)|could(?: not|n't)|am unable to) (?:fall asleep|get (?:back )?to sleep|sleep)\b|\bi (?:just )?(?:woke up|fell asleep|went to (?:bed|sleep))\b")
time=pat(r"\b(?:to ?night|this (?:morning|night)|last night|right now|midnight|noon|today|currently|just now|[0-9]{1,2}(?::[0-9]{2})? ?[ap]\.?m)\b")
night=pat(r"\b(?:tonight|last night|middle of the night|midnight|all night|0?[1-5](?::[0-9]{2})? ?a\.?m)\b")
usage=pat(r"\bi (?:use|used|browse|browsed|scroll|scrolled|post|posted|comment|commented|check|checked) (?:on |through |in |to )?(?:this )?(?:reddit|subreddit)\b")
address=pat(r"\b(?:thank you|thanks for|i agree with you|i disagree with you|you mentioned|you said|you wrote|your (?:comment|reply|response|post))\b")
quote=pat(r'(?m)^\s*>[^\n]*|"[^"\n]*"|“[^”\n]*”')
sent=re.compile(r'[!?\n]+|[.]\s+')
fields='n tokens platform comment parent other replycomment timed nocturnal use address anysleep text'.split()
A=np.zeros((5,len(keys),len(fields)),dtype=np.int64)
for a,ts,body,p,kind in con.execute('select author_hash,created_utc,body_raw,parent_id,kind from items where author_hash is not null and created_utc between ? and ? order by author_hash,created_utc',(lo,hi)):
 if a not in K:continue
 j=K[a];body=body or '';m=kind=='comment';known=p in I
 s=quote.sub(' ',body).lower().replace('’',"'")
 hits=[t for t in sent.split(s) if wake.search(t)] if wake.search(s) else []
 v=np.array([1,len(body.split()),len(PLATFORM_RE.findall(body)),m,m and known,m and known and I[p]!=j,m and (p or '').startswith('t1_'),any(time.search(t) for t in hits),any(night.search(t) for t in hits),bool(usage.search(s)),bool(address.search(s)),bool(hits),bool(body.strip())],int)
 A[1+A[0,j,0]%2,j]+=v;A[3+int(ts//604800)%2,j]+=v;A[0,j]+=v
for i,frame in enumerate([d,*halves,*weeks]):
 assert np.array_equal(A[i,keys.get_indexer(frame.index),0],frame.n_items)
print('positive authors',dict(zip(fields,(A[0]>0).sum(0).tolist())))
print('coverage',np.percentile(A[0,:,4]/np.maximum(1,A[0,:,3]),[10,25,50,75,90]))
cache=Path(sys.argv[4]);cache.mkdir(exist_ok=True)
np.savez(cache/'private_counts.npz',a=A,fields=fields)
(out/'audit.json').write_text(json.dumps(dict(authors=len(d),records=int(d.n_items.sum()),matched_counts_all_splits=True,end_day_sensitivity_authors=len(later),end_day_sensitivity_records=sum(later.values()),existing_author_extra_records=int(sum(later[k] for k in keys)-d.n_items.sum()))))
