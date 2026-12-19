"""Validation: fit the authors' own model files (syntax-converted only) and compare with flex.stan variants."""
import sys,json,numpy as np,pandas as pd,stan,arviz as az
sys.path.insert(0,'.'); from chains import split,diagnostics
study=int(sys.argv[1]); names=sys.argv[2:]
df=pd.read_csv(f'data/copain_data_clean_study_{study}.txt',sep='\t')
subs=list(dict.fromkeys(df['sub'])); S=len(subs)
R=np.zeros((6,15,S)); I=np.zeros((6,15,S),int); C=np.zeros((6,15,S),int)
for k,s in enumerate(subs):
    for _,r in df[df['sub']==s].iterrows():
        R[r.session-1,r.trial-1,k]=r.rating; I[r.session-1,r.trial-1,k]={30:1,50:2,70:3}[r.intensity]; C[r.session-1,r.trial-1,k]={'c':1,'p':2,'u':3}[r.condition]
for nm in names:
    code=open(f'models_conv/{nm}.stan').read()
    data=dict(n_subs=S,n_trials=15,n_sessions=6,n_ints=3,n_conds=3,mu_abs=[30,50,70],intensity=I.tolist(),condition=C.tolist(),rating=R.tolist())
    fit=stan.build(code,data=data,random_seed=100).sample(num_chains=4,num_samples=500,num_warmup=1000)
    ll=np.moveaxis(split(fit['log_lik'],4),0,-1)
    loo=az.loo(az.from_dict({'posterior':{'alpha':np.moveaxis(split(fit['alpha'],4),0,-1)},'log_likelihood':{'y':ll}}),pointwise=True)
    out=dict(study=study,model=nm,elpd=float(loo.elpd),se=float(loo.se),alpha_mean=float(fit['alpha'].mean(1).mean()),**diagnostics(fit,4))
    np.savez_compressed(f'fits_v21/s{study}_orig_{nm}.npz',elpd_i=np.asarray(loo.elpd_i),alpha=fit['alpha'])
    open('fits_v21/orig_summary.jsonl','a').write(json.dumps(out)+'\n'); print(json.dumps(out),flush=True)
