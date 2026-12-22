from full import *
c=counts[0]
x=d[['n_items','tenure_days','P_night_share','P_burst_share','T_sleep_lex','T_somatic_lex']].copy()
for name in ['timed','nocturnal']:x[name]=c[name]/c.text
a=x.to_numpy()
def sleep(idx):
 u=a[idx];z=np.column_stack([np.ones(len(u)),np.log1p(u[:,:2])])
 y=u[:,2:];r=rankdata(y-z@np.linalg.lstsq(z,y,rcond=None)[0],axis=0)
 r=(r-r.mean(0))/r.std(0)
 t=r[:,2:4];v=np.linalg.eigh(t.T@t)[1][:,-1]
 b=t@v; b*=np.sign(b@t.mean(1))
 vals=np.corrcoef(np.column_stack([r[:,:2],b,r[:,4:]]).T)[:2,2:]
 return np.column_stack([vals,abs(vals[:,1:])-abs(vals[:,[0]])]).reshape(-1)
def run_sleep(seed):
 rng=np.random.default_rng(seed)
 return [sleep(rng.integers(len(d),size=len(d))) for _ in range(100)]
if __name__=='__main__':
 with ProcessPoolExecutor(3) as pool:
  B=np.vstack(list(pool.map(run_sleep,range(16200,16250))))
 lo,hi=np.quantile(B,[.025,.975],axis=0)
 t=pd.DataFrame(dict(measure=np.repeat(['night','burst'],5),comparison=['broad_PC','timed','nocturnal','timed_gain','nocturnal_gain']*2,estimate=sleep(np.arange(len(d))),lower=lo,upper=hi))
 print(t);t.to_csv(out/'sleep.csv',index=False)
