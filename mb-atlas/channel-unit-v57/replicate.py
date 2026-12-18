"""Reproduce the frozen-unit trial confirmation using the adjacent mb-atlas circuit files."""
import os,sys,time
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent

import numpy as np, pandas as pd
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
from functools import lru_cache
from scipy.stats import beta
sys.path.insert(0,str(R/'code'))
from engine import arr,stim,calc
T=R/'data/network'
sides=['FL','FR','ML','MR']
ROOT=D
D=ROOT/'build'
D.mkdir(exist_ok=True)
selsets=pd.read_csv(ROOT/'frozen.csv')
inputs=sorted(selsets.input.unique())
assert len(inputs)==8 and len(selsets)==190
MODE='confirm'
def export(z,name):
 z.to_csv(D/(name+'.csv'),index=False,float_format='%.10g')

@lru_cache(48)
def topology(i,j):
 h=sides[i];x=inputs[j]
 c=pd.read_csv(T/f'{h}_cells.csv.gz').set_index('id')
 e=pd.read_csv(T/f'{h}_edges.csv.gz');assert e.w.min()>=5
 O=c[c.group=='target'];K=c[~c.group.isin(['source','target'])]
 s=c[(c.group=='source')&(c.type==x)]
 ia=e[e.pre.isin(s.index)];v=K[K.index.isin(ia.post)]
 ob=e[e.pre.isin(v.index)]
 n=pd.concat([s,v,O]);eg=pd.concat([ia,ob]);I=n.index.get_indexer
 return h,x,s,v,O,K,ob,I,n,ia,eg

@lru_cache(None)
def branch(i,j,output):
 h,x,s,v,O,K,ob,I,n,ia,eg=topology(i,j)
 tar=O[O.type==output]
 links=ob[ob.post.isin(tar.index)]
 k=v[v.index.isin(links.pre)]
 cells=pd.concat([s,k,tar])
 ee=pd.concat([ia[ia.post.isin(k.index)],links])
 idx=cells.index.get_indexer
 g=arr(np.c_[idx(ee.pre),idx(ee.post)])
 w=np.ascontiguousarray(ee.w,float)
 assert g.min()>=0
 ids=I(cells.index);z=ids[-len(tar):]-len(v)-len(s)
 direct=np.array([k.index.isin(links.pre[links.post==t]) for t in tar.index])
 return cells,s,k,tar,g,w,ids,z,direct
def solve(net,st,ev,nt,drop=None):
 cells,s,k,tar,g,w,ids,z,direct=net; ns=len(s);nk=len(k);nc=len(cells)
 mask=np.zeros(nc,dtype=np.int32)
 if drop is not None:mask[ns:ns+nk]=drop
 results=np.zeros((nt,nc,3))
 calc(nc,ns,nk,len(g),g,w,nt,st,ev,mask,1,.1,20,5,.275,1.8,7,2.2,results)
 a=results[:,-len(tar):,0].astype(np.int16)
 return a,results
def timing(results):
 return np.where(results[:,:,0]>0,np.rint(results[:,:,1]*10),10000).astype(np.int16)
def per(net,f):
 cells,s,k,tar,g,w,ids,z,direct=net
 t=f[:,-len(tar):];t0=t.min(1)
 ix=np.flatnonzero(t0<10000)
 c=(f[ix,len(s):len(s)+len(k)]+18<t0[ix,None])
 eligible=(t[ix]==t0[ix,None])@direct
 ok=c&eligible
 assert (ok.sum(1)>0).all()
 return ix,ok,t0
def fraction(zz,sel):
 den=zz.sum(1)
 assert (den>0).all()
 num=zz[:,sel].sum(1)
 return (num*10>=9*den),num/den
def sim(k):
 i,j,b,hz=k
 h,x,s,v,O,K,ob,I,n,ia,eg=topology(i,j)
 p=D/MODE/f'{h}_{j}_{b}_{hz}.npz'
 if p.exists():return
 seed=960000000+100000*(i*8+j)+1000*b+hz;nt=1000
 g=arr(np.c_[I(eg.pre),I(eg.post)]);w=np.ascontiguousarray(eg.w,float)
 st,ev=stim(seed,len(s),hz,.1,nt);y=np.zeros((nt,len(n),3))
 calc(len(n),len(s),len(v),len(g),g,w,nt,st,ev,arr(np.zeros(len(n))),1,.1,20,5,.275,1.8,7,2.2,y)
 ff=timing(y)
 np.savez_compressed(p,first=ff,cell=n.index.to_numpy(dtype='int64'),out_count=y[:,I(O.index),0].astype(np.int16),seed=seed)
def score():
 q=selsets
 rows=[]
 for (h,x),cases in q.groupby(['side','input']):
  i=sides.index(h);j=inputs.index(x)
  for hz in [75,100,125]:
   for b in range(4):
    with np.load(D/MODE/f'{h}_{j}_{b}_{hz}.npz') as f:
     F=f['first'];cells=f['cell']
    for r in cases.itertuples():
     net=branch(i,j,r.output);g=net[2].group
     assert np.array_equal(cells[net[6]],net[0].index)
     ix,m,t=per(net,F[:,net[6]])
     for method,groups in [('trial',r.groups),('mean',r.prior_mean_set)]:
      sel=g.isin(groups.split('|')).to_numpy()
      yes,val=fraction(m,sel)
      rows.append(dict(side=h,pair_id=r.pair_id,hz=hz,b=b,method=method,n_positive=len(ix),n90=yes.sum(),total_share=val.sum(),n_in=sel.sum(),n_relays=len(sel)))
 z=pd.DataFrame(rows);assert len(z)==190*3*4*2
 export(z,'confirm_batches')
 z['rate']=100*z.n90/z.n_positive
 tab=z.groupby(['side','pair_id','hz','method']).agg(n_positive=('n_positive','sum'),n90=('n90','sum'),total_share=('total_share','sum'),min_hits=('n_positive','min'),min_batch=('rate','min'),n_in=('n_in','first'),n_relays=('n_relays','first')).reset_index()
 tab['trial90']=100*tab.n90/tab.n_positive;tab['mean']=100*tab.total_share/tab.n_positive
 tab['four']=(tab.min_batch>=90)&(tab.min_hits>0);tab['pass90']=tab.trial90>=90
 export(tab,'confirm_results')
 print(tab.groupby(['hz','method']).agg(mean=('mean','median'),median=('trial90','median'),lowest=('trial90','min'),n_pass=('pass90','sum'),four=('four','sum'),worst_n=('n_positive','min'),pooled_hits=('n_positive','sum'),pooled_pass=('n90','sum')).to_string(),flush=True)
 print('all three drives',tab.groupby(['side','pair_id','method']).pass90.all().groupby('method').sum().to_dict())
part=D/'ko';part.mkdir(exist_ok=True)
def run_ko(args):
 i0,b,hz=args
 r=selsets.iloc[i0];i=sides.index(r.side);j=inputs.index(r.input)
 name=part/f'{r.side}_{r.pair_id}_{hz}_{b}.npz'
 if name.exists():return
 net=branch(i,j,r.output);cells,s,k,tar,g,w,ids,z,direct=net
 sel=k.group.isin(r.groups.split('|')).to_numpy()
 fn=D/'confirm'/f'{r.side}_{j}_{b}_{hz}.npz'
 scan=r.side=='MR' and r.pair_id=='P804'
 nt=1000 if scan else 250
 with np.load(fn) as f:
  st,ev=stim(int(f['seed']),len(s),hz,.1,nt)
  cnt,y=solve(net,st,ev,nt)
  assert np.array_equal(cnt,f['out_count'][:nt,z]) and np.array_equal(timing(y),f['first'][:nt,ids])
 def reduced(cc,yy):
  return np.column_stack([cc.sum(1),timing(yy)[:,-len(tar):].min(1)])
 def apply(a):return reduced(*solve(net,st,ev,nt,a))
 out={'original':reduced(cnt,y)}
 if hz==100:
  out.update(cut=apply(sel),keep=apply(~sel))
  rng=np.random.default_rng(963000000+10000*i+int(r.pair_id[1:]))
  for it in range(8):
   mask=rng.permutation(sel)
   out[f'random{it}']=apply(mask)
 if scan:
  for g0 in sorted(k.group.unique()):out[g0]=apply((k.group==g0).to_numpy())
  for t in range(len(k)):out[f'cell_{t:02d}']=apply(np.arange(len(k))==t)
 np.savez_compressed(name,**out)
def finish():
 rows=[];scan=[];rn=[]
 for r in selsets.itertuples():
  for hz in ([75,100,125] if r.side=='MR' and r.pair_id=='P804' else [100]):
   vals=[]
   for b in range(4):
    with np.load(part/f'{r.side}_{r.pair_id}_{hz}_{b}.npz') as z:vals.append({k:z[k] for k in z.files})
   def metric(n,nt):
    c=np.vstack([v[n][:nt] for v in vals]);hit=c[:,0]>0
    return np.array([c[:,0].sum(),hit.sum(),c[hit,1].mean()*.1 if hit.any() else float('nan')])
   if hz==100:
    orig=metric('original',250)
    cut=metric('cut',250);keep=metric('keep',250)
    rc=np.array([metric(f'random{it}',250)[:2] for it in range(8)])
    assert min(orig[:2])>0
    rec=dict(side=r.side,pair_id=r.pair_id,input=r.input,output=r.output,n_selected=r.n_selected,n_candidate=r.n_candidate,n=1000)
    for t,label in enumerate(['spikes','positive']):
     rec.update({label+'_baseline':orig[t],label+'_cut':cut[t],label+'_keep':keep[t],label+'_loss_pct':100*(1-cut[t]/orig[t]),label+'_retained_pct':100*keep[t]/orig[t],label+'_random_loss_pct':100*(1-rc[:,t].mean()/orig[t]),label+'_gain_pp':100*(rc[:,t].mean()-cut[t])/orig[t]})
    rows.append(rec)
    for ii in range(8):rn.append(dict(side=r.side,pair_id=r.pair_id,draw=ii,spikes=rc[ii,0],positive=rc[ii,1]))
   if r.side=='MR' and r.pair_id=='P804':
    base=metric('original',1000)
    k=branch(3,inputs.index(r.input),r.output)[2]
    for name in vals[0]:
     if name!='original' and not name.startswith(('cell','MR')):continue
     a=metric(name,1000);unit=k.group.iloc[int(name.split('_')[1])] if name.startswith('cell') else name
     scan.append(dict(hz=hz,cut=name,unit=unit,n=4000,spikes=int(a[0]),hits=int(a[1]),resp_pct=100*a[1]/4000,ms=a[2],loss_pct=100*(1-a[0]/base[0])))
 z=pd.DataFrame(rows)
 export(pd.DataFrame(rn),'paired_random');export(z,'paired_units');ss=pd.DataFrame(scan);export(ss,'P804')
 print('paired 190')
 for k in ['spikes','positive']:
  for suffix in ['loss_pct','retained_pct','random_loss_pct','gain_pp']:
   e=z[k+'_'+suffix];print(k,suffix,'med',e.median(),'mean',e.mean(),'>=90',sum(e>=90-1e-9),'win',sum(e>1e-8),'ties',sum(e.abs()<1e-8))
 for hz,q in ss.groupby('hz'):
  print('drive',hz,'max individual',q[q.cut.str.startswith('cell')].nlargest(1,'loss_pct')[['unit','loss_pct']].to_dict('records'))
 print(ss[ss.cut.isin(['original','MR-029','MR-043','MR-028'])].round(4).to_string(index=False))
 df=pd.read_csv(D/'confirm_results.csv').query("method=='trial'").copy();assert len(df)==570
 for div in [1,570]:
  df['lower_'+str(div)]=100*beta.ppf(.05/div,df.n90,df.n_positive-df.n90+1)
  print('one-sided CP',div,df['lower_'+str(div)].ge(90).groupby(df.hz).sum().to_dict())
 export(df,'confirm_bounds')

def fit(job):
 i,j=job
 h,x,s,v,O,K,ob,I,n,ia,eg=topology(i,j)
 g=arr(np.c_[I(eg.pre),I(eg.post)]);w=np.ascontiguousarray(eg.w,float)
 ys=[]
 for k in range(10):
  st,ev=stim(541217000+2000*(8*i+j)+k,len(s),100,.1,1000)
  y=np.zeros((1000,len(n),3))
  calc(len(n),len(s),len(v),len(g),g,w,1000,st,ev,arr(np.zeros(len(n))),1,.1,20,5,.275,1.8,7,2.2,y)
  ys.append(timing(y))
 F=np.vstack(ys)
 cases=selsets[(selsets.side==h)&(selsets.input==x)]
 for r in cases.itertuples():
  net=branch(i,j,r.output)
  ix,m,_=per(net,F[:,net[6]])
  assert len(ix)==r.train_hit_n
  group=net[2].group.to_numpy();gu=np.unique(group)
  C=m.astype('int16')@(group[:,None]==gu).astype('int16')
  values=(C/C.sum(1,keepdims=True)).mean(0)
  for cut in np.unique(values)[::-1]:
   chosen=values>=cut-1e-10
   if fraction(C,chosen)[0].mean()>=.95:break
  assert set(gu[chosen])==set(r.groups.split('|')), (r.pair_id,h)
 return len(cases)

def compare(name,keys):
 old=pd.read_csv(ROOT/(name+'.csv')).sort_values(keys).reset_index(drop=True)
 new=pd.read_csv(D/(name+'.csv')).sort_values(keys).reset_index(drop=True)
 pd.testing.assert_frame_equal(old,new,rtol=1e-7,atol=1e-7,check_dtype=False)
 print('Matched',name,len(old))

if __name__=='__main__':
 mode=sys.argv[1] if len(sys.argv)>1 else 'smoke'
 assert mode in ('smoke','fit','confirmation','paired','all')
 workers=int(sys.argv[2]) if len(sys.argv)>2 else 4
 (D/MODE).mkdir(exist_ok=True)
 with ProcessPoolExecutor(max_workers=workers) as pool:
  if mode=='smoke':
   ix=int(selsets.index[(selsets.side=='MR')&(selsets.pair_id=='P804')][0])
   j=inputs.index('aMe12')
   sim((3,j,0,100));run_ko((ix,0,100))
   with np.load(part/'MR_P804_100_0.npz') as z:
    assert len(z['original'])==1000
    print('MR-P804, first 1000 paired stimuli',z['original'][:,0].sum(),z['MR-043'][:,0].sum())
  if mode in ('fit','all'):
   jobs=sorted({(sides.index(u.side),inputs.index(u.input)) for u in selsets.itertuples()})
   assert sum(pool.map(fit,jobs))==190
   print('Regenerated 190/190 frozen sets from training batch A.')
  if mode in ('confirmation','all'):
   list(pool.map(sim,product(range(4),range(8),range(4),[75,100,125])))
   score()
   compare('confirm_results',['side','pair_id','hz','method'])
  if mode in ('paired','all'):
   jobs=[(i,b,hz) for i,r in selsets.iterrows() for b in range(4) for hz in ([75,100,125] if r.side=='MR' and r.pair_id=='P804' else [100])]
   list(pool.map(run_ko,jobs))
   finish()
   compare('paired_units',['side','pair_id'])
   compare('P804',['hz','cut'])
