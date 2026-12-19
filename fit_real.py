"""Fit model variants (models_flex/flex.stan) to the published behavioural data.
Usage: python3.12 fit_real.py STUDY VARIANT [VARIANT ...]   STUDY = 1 (behavioural sample) or 2 (fMRI sample)
VARIANT codes: W = shared C/P means, SD for C,P,U (published winning model)
               M = separate C/P means, one SD (published mean-shift model)
               MU = separate C/P means, SD for C/P and U;  PU = shared means, SD for C/P and U;  F = separate means, SD for C,P,U
followed by likelihood digit: 0 normal (as published), 1 censored at 0/100, 2 truncated [0,100]. Example: W0 M0 W1"""
import sys,os,json,time,numpy as np,pandas as pd,stan,arviz as az
sys.path.insert(0,'.'); from chains import split,diagnostics
OUT=os.environ.get('OUT','fits_v21/')
study=int(sys.argv[1]); variants=sys.argv[2:]
df=pd.read_csv(f'data/copain_data_clean_study_{study}.txt',sep='\t')
subs=list(dict.fromkeys(df['sub'])); S=len(subs)
R=np.zeros((6,15,S)); I=np.zeros((6,15,S),int); C=np.zeros((6,15,S),int)
cmap={'c':1,'p':2,'u':3}; imap={30:1,50:2,70:3}
for k,s in enumerate(subs):
    d=df[df['sub']==s]
    for _,r in d.iterrows():
        R[r.session-1,r.trial-1,k]=r.rating; I[r.session-1,r.trial-1,k]=imap[r.intensity]; C[r.session-1,r.trial-1,k]=cmap[r.condition]
assert (I>0).all() and (C>0).all()
code=open('models_flex/flex.stan').read()
spec={'W':(1,3),'M':(0,1),'MU':(0,2),'PU':(1,2),'F':(0,3)}
for v in variants:
    fam,lik=v[:-1],int(v[-1]); shared,mode=spec[fam]
    data=dict(n_subs=S,n_trials=15,n_sessions=6,n_ints=3,n_conds=3,mu_abs=[30,50,70],intensity=I.tolist(),condition=C.tolist(),
              rating=R.tolist(),shared_cp=shared,sigma_mode=mode,lik=lik)
    t=time.time(); m=stan.build(code,data=data,random_seed=100)
    nms=2 if shared==1 else 3
    init=[dict(h_mean=0.1,h_sd=0.5,mean_priors_mean=[30.,50.,70.],mean_priors_sd_log=1.5,
               means_prior=np.tile(np.array([30.,50.,70.])[:,None,None],(1,nms,S)).tolist(),
               sigma_log=(np.full((mode,S),2.5)+0.1*np.random.default_rng(c).standard_normal((mode,S))).tolist(),
               h_raw=[0.]*S,alpha=[0.5]*S) for c in range(4)]
    NS=int(__import__("os").environ.get("NS","1000")); fit=m.sample(num_chains=4,num_samples=NS,num_warmup=NS,init=init)
    secs=time.time()-t
    ll=np.moveaxis(split(fit['log_lik'],4),0,-1)      # chain, draw, obs
    al=np.moveaxis(split(fit['alpha'],4),0,-1)
    idata=az.from_dict({'posterior':{'alpha':al},'log_likelihood':{'y':ll}})
    loo=az.loo(idata,pointwise=True)
    dg=diagnostics(fit,4)
    out=dict(study=study,variant=v,secs=round(secs,1),elpd=float(loo.elpd),se=float(loo.se),p_loo=float(loo.p),
             k_bad=int((np.asarray(loo.pareto_k)>0.7).sum()),**dg)
    np.savez_compressed(OUT+f's{study}_{v}.npz',alpha=fit['alpha'],sigma_log=fit['sigma_log'],
        means_prior=fit['means_prior'],h=fit['h'],elpd_i=np.asarray(loo.elpd_i),pareto_k=np.asarray(loo.pareto_k),subs=np.array(subs))
    open(OUT+'summary.jsonl','a').write(json.dumps(out)+'\n'); print(json.dumps(out),flush=True)
