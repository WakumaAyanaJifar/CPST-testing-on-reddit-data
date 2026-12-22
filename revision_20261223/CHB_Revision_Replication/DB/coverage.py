from robust import *
import sqlite3
def band(arg):
 mask,seed=arg
 import robust
 robust.sets["band"]=mask
 return robust.run((9,"band",seed))
if __name__=='__main__':
 db=sqlite3.connect(Path(sys.argv[4]).resolve().as_uri()+'?mode=ro',uri=True)
 sql="""select i.author_hash,count(*),count(p.id) from items i left join items p on p.id=substr(i.parent_id,4) and p.kind=case substr(i.parent_id,1,3) when 't1_' then 'comment' when 't3_' then 'post' end where i.kind='comment' and i.created_utc between 1672531200 and 1767139200 group by i.author_hash"""
 t=pd.read_sql_query(sql,db);t.columns=['id','n','resolved'];t=t.set_index('id').reindex(keys).fillna(0)
 assert (t.n==c.comment).all() and (t.resolved>=c.parent).all()
 totals=[];rows=[]
 with ProcessPoolExecutor(2) as pool:
  for tag,num in [('sample',c.parent),('database',t.resolved)]:
   r=num/c.comment.replace(0,np.nan)
   print(tag,num.sum(),c.comment.sum())
   for i,(low,high) in enumerate([(0,.01),(.01,.03),(.03,.05),(.05,.1),(.1,1.001),(.5,1.001),(.7,1.001),(.9,1.001)]):
    ok=(c.comment>=10)&(r>=low)&(r<high)
    totals.append([tag,int(num.sum()),int(c.comment.sum()),low,high,int(ok.sum())])
    # Process workers receive masks explicitly for portability
    if ok.sum()<50 or i>=5:continue
    B=np.stack(list(pool.map(band,[(ok.to_numpy(),900+i*20+s) for s in range(10)])))
    for j in [12,15]:
     lo,hi=np.quantile(B[:,1:,j+2],[.025,.975])
     rows.append([tag,low,high,int(ok.sum()),'native' if j==12 else 'text',*B[0,0,j:j+3],lo,hi])
 pd.DataFrame(totals,columns='scope linked comments low high_exclusive n'.split()).to_csv(out/'coverage_counts.csv',index=False)
 pd.DataFrame(rows,columns='scope low high_exclusive n side target maximum delta lower upper'.split()).to_csv(out/'coverage_social.csv',index=False)
