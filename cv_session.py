"""Leave-one-session-out cross-validation: for fold k (1..6) the k-th session of every participant is held out.
Held-out log predictive density per trial = log mean over draws of exp(log_lik).  Usage: python3.12 cv_session.py STUDY VARIANT ..."""
import sys,json,numpy as np,pandas as pd,stan
from scipy.special import logsumexp
study=int(sys.argv[1]); variants=sys.argv[2:]
df=pd.read_csv(f'data/copain_data_clean_study_{study}.txt',sep='\t')
subs=list(dict.fromkeys(df['sub'])); S=len(subs)
R=np.zeros((6,15,S)); I=np.zeros((6,15,S),int); C=np.zeros((6,15,S),int)
for k,s in enumerate(subs):
    for _,r in df[df['sub']==s].iterrows():
        R[r.session-1,r.trial-1,k]=r.rating; I[r.session-1,r.trial-1,k]={30:1,50:2,70:3}[r.intensity]; C[r.session-1,r.trial-1,k]={'c':1,'p':2,'u':3}[r.condition]
code=open('models_flex/flex_cv.stan').read()
spec={'W':(1,3),'M':(0,1),'MU':(0,2),'PU':(1,2),'F':(0,3)}
for v in variants:
    fam,lik=v[:-1],int(v[-1]); shared,mode=spec[fam]; nms=2 if shared==1 else 3
    lpd=np.zeros((6,15,S))
    for fold in range(6):
        T=np.ones((6,15,S),int); T[fold]=0
        data=dict(n_subs=S,n_trials=15,n_sessions=6,n_ints=3,n_conds=3,mu_abs=[30,50,70],intensity=I.tolist(),condition=C.tolist(),
                  rating=R.tolist(),shared_cp=shared,sigma_mode=mode,lik=lik,train=T.tolist())
        init=[dict(h_mean=0.1,h_sd=0.5,mean_priors_mean=[30.,50.,70.],mean_priors_sd_log=1.5,
                   means_prior=np.tile(np.array([30.,50.,70.])[:,None,None],(1,nms,S)).tolist(),
                   sigma_log=(np.full((mode,S),2.5)+0.1*np.random.default_rng(c).standard_normal((mode,S))).tolist(),
                   h_raw=[0.]*S,alpha=[0.5]*S) for c in range(4)]
        fit=stan.build(code,data=data,random_seed=200+fold).sample(num_chains=4,num_samples=500,num_warmup=1000,init=init)
        ll=fit['log_lik'].reshape(S,6,15,-1)          # obs order: s, sess, t
        held=logsumexp(ll[:,fold,:,:],axis=-1)-np.log(ll.shape[-1])   # S x 15
        lpd[fold]=held.T
        print(json.dumps(dict(study=study,variant=v,fold=fold+1,elpd_fold=float(held.sum()))),flush=True)
    np.save(f'fits/cv_s{study}_{v}.npy',lpd)
    out=dict(study=study,variant=v,elpd_cv=float(lpd.sum()))
    open('fits/cv_summary.jsonl','a').write(json.dumps(out)+'\n'); print(json.dumps(out),flush=True)
