import pandas as pd, numpy as np, json, sys
out={}
rng=np.random.default_rng(20261104)
for study in (1,2):
    df=pd.read_csv(f'data/copain_data_clean_study_{study}.txt',sep='\t')
    df=df[df.include==1] if 'include' in df else df
    rows=[]
    for (s,sess,cond,inten),g in df.groupby(['sub','session','condition','intensity']):
        g=g.sort_values('trial'); y=g.rating.values.astype(float); x=g.trial.values.astype(float)
        if len(y)<3: continue
        sd=y.std(ddof=1)
        b=np.polyfit(x,y,1); res=y-np.polyval(b,x); sdd=np.sqrt((res**2).sum()/(len(y)-2))
        rows.append(dict(sub=s,cond=cond,inten=inten,sd=sd,sd_detr=sdd,slope=b[0]))
    R=pd.DataFrame(rows)
    per=R.groupby(['sub','cond'])[['sd','sd_detr','slope']].mean().unstack('cond')
    res={}
    for k in ['sd','sd_detr']:
        d=(per[(k,'p')]-per[(k,'c')]).dropna().values
        boot=[rng.choice(d,len(d)).mean() for _ in range(5000)]
        res[k+'_P_minus_C']=[round(d.mean(),3),round(np.percentile(boot,2.5),3),round(np.percentile(boot,97.5),3)]
        res[k+'_C_mean']=round(per[(k,'c')].mean(),2); res[k+'_P_mean']=round(per[(k,'p')].mean(),2)
    for c in 'cpu': res['abs_slope_'+c]=round(per[('slope',c)].abs().mean(),3)
    res['n_subs']=int(len(per))
    out[study]=res
print(json.dumps(out,indent=1))
json.dump(out,open('robust/withinblock_sd.json','w'),indent=1)
