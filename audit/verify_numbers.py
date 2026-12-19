"""Independent recomputation of the numbers reported in the manuscript, from raw data and stored fit outputs."""
import numpy as np, pandas as pd, json, arviz as az
from scipy.stats import norm
B=''
def L(s,v): return np.load(f'{B}fits/s{s}_{v}.npz')
def con(s,a,b):
    d=L(s,a)['elpd_i']-L(s,b)['elpd_i']; return round(d.sum(),1), round(np.sqrt(len(d))*d.std(ddof=1),1), round(d.sum()/(np.sqrt(len(d))*d.std(ddof=1)),2)
print('== Table 3')
for s in (1,2):
    for a,b in (('W0','M0'),('W0','PU0'),('MU0','W0'),('F0','MU0'),('W1','M1'),('W1','PU1'),('MU1','W1'),('F1','MU1'),('MU2','W2')):
        try: print(s,a,'-',b,con(s,a,b))
        except Exception as e: print(s,a,b,'n.f.')
print('== k_bad study 2'); 
for l in open(B+'fits/summary.jsonl'):
    r=json.loads(l); print(r['study'],r['variant'],round(r['elpd'],1),'k',r['k_bad'],'rhat',round(r['max_rhat_alpha'],3),'div',r['divergences'])
print('== orig'); print(open(B+'fits/orig_summary.jsonl').read())
print('== data descriptives')
for s in (1,2):
    df=pd.read_csv(f'{B}data/copain_data_clean_study_{s}.txt',sep='\t')
    n=df['sub'].nunique(); print('study',s,'N',n,'rows',len(df),'per sub',df.groupby('sub').size().unique(), 'sessions',sorted(df.session.unique()))
    g=df.groupby(['sub','session']).agg(nc=('condition','nunique'),n=('rating','size')); print(' one cond per session:',(g.nc==1).all(),' 15 per session:',(g.n==15).all())
    print(' each intensity x5 per session:', (df.groupby(['sub','session','intensity']).size()==5).all(), ' sessions per cond:', df.groupby(['sub','condition']).session.nunique().unique())
    # within-subject SD per condition x intensity averaged (as published?)
    sd=df.groupby(['sub','condition','intensity']).rating.std().groupby('condition').mean(); print(' SD (sub x cond x int, mean):',sd.round(2).to_dict())
    z=df[df.intensity==30].groupby('condition').rating.apply(lambda x:(x==0).mean()*100).round(1); print(' %zero at 30:',z.to_dict(), ' %100 overall:', round((df.rating==100).mean()*100,2), '%0 overall', round((df.rating==0).mean()*100,2))
    m=df.groupby(['sub','condition','intensity']).rating.mean().unstack('condition'); d=(m.c-m.p).groupby('intensity').mean(); print(' raw C-P by intensity:',d.round(2).to_dict(), ' means C/P at 30:',m.c.groupby('intensity').mean().round(1).to_dict(), m.p.groupby('intensity').mean().round(1).to_dict())
    # order counterbalancing
    first=df[df.session==1].groupby('sub').condition.first().value_counts().to_dict(); print(' first-session condition counts:',first)
    seq=df.groupby(['sub','session']).condition.first().unstack().apply(lambda r:''.join(r),axis=1).value_counts(); print(' n distinct orders:',len(seq),' top:',seq.head(4).to_dict())
    # block-to-block
    bm=df.groupby(['sub','condition','intensity','session']).rating.mean().reset_index()
    bd=bm.groupby(['sub','condition','intensity']).rating.agg(lambda x:abs(x.iloc[0]-x.iloc[1])).unstack('condition'); print(' block-to-block:',bd.groupby('intensity').mean().round(1).to_dict('index'))
    print(' |C-P|:',(m.c-m.p).abs().groupby('intensity').mean().round(2).to_dict(), ' expected:', (bd[['c','p']].mean(axis=1).groupby('intensity').mean()/np.sqrt(2)).round(2).to_dict())
print('== Table 4 (cv2)')
for s,S in ((1,54),(2,59)):
    ref=np.load(f'{B}fits/cv2_s{s}_PU1B.npz')
    for v in ('W1B','MU1B','PU1','W1','MU1'):
        d=np.load(f'{B}fits/cv2_s{s}_{v}.npz'); out=[]
        for key in ('block','trial'):
            a=d[key]; r=ref[key]; ps=(a-r).reshape(-1,S).sum(0) if key=='block' else (a-r).sum((0,1))
            out.append((round(ps.sum(),1), round(np.sqrt(S)*ps.std(ddof=1),1)))
        print(s,v,'block',out[0],'trial',out[1], 'z_block',round(out[0][0]/out[0][1],2))
print('== cv2 diagnostics'); 
for l in open(B+'fits/cv2_summary.jsonl'): r=json.loads(l); print(r['study'],r['variant'],round(r['max_rhat_alpha'],3),r['divergences'],{k:v for k,v in r.items() if 'tau' in k})
print('== block full'); print(open(B+'fits/block_full_summary.jsonl').read()[:3000])
print('== Rhat / ESS over all saved parameters (full-data fits)')
for s in (1,2):
    for v in ('W0','M0','PU0','MU0','F0','W1','M1','PU1','MU1','F1','W2','MU2'):
        try: d=L(s,v)
        except: continue
        nd=d['alpha'].shape[-1]//4; worst=0; mess=1e9
        for k in ('alpha','sigma_log','means_prior','h'):
            x=d[k].reshape(-1,4,nd) if False else d[k].reshape(-1,d[k].shape[-1]).reshape(-1,4,nd)
            ds=az.convert_to_dataset({'x':np.moveaxis(x,0,-1)})
            worst=max(worst,float(az.rhat(ds)['x'].max())); mess=min(mess,float(az.ess(ds)['x'].min()))
        print(s,v,'max rhat all saved',round(worst,3),'min bulk ESS',int(mess))
print('== Table 6 bounds')
def cens(m,s): a=(0-m)/s; b=(100-m)/s; return 0*norm.cdf(a)+100*(1-norm.cdf(b))+m*(norm.cdf(b)-norm.cdf(a))-s*(norm.pdf(b)-norm.pdf(a))
def trunc(m,s): a=(0-m)/s; b=(100-m)/s; return m - s*(norm.pdf(b)-norm.pdf(a))/(norm.cdf(b)-norm.cdf(a))
for nm,sc,sp in (('s2',9.71,10.80),('s1',9.22,9.58)):
    for m in (5,10,30,50,70,75): print(nm,m,'cens',round(cens(m,sc)-cens(m,sp),3),'trunc',round(trunc(m,sc)-trunc(m,sp),3))
print('== alpha summaries')
for s in (1,2):
    a=L(s,'W0')['alpha'].mean(1); print(s,'W0 alpha mean',a.mean().round(3),'sd',a.std(ddof=1).round(3)); a=L(s,'W1')['alpha'].mean(1); print(s,'W1',a.mean().round(3),a.std(ddof=1).round(3))
print(open(B+'robust/withinblock_sd.json').read()[:1500]); print(open(B+'fits/trunc_contrasts.json').read())
