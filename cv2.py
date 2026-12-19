"""Leave-one-session-out CV (each session is one condition block). Fold k holds out session k of every participant.
Saves per-trial held-out lpd and block-joint lpd (log mean over draws of the joint density of the 15 held-out trials),
plus diagnostics. Variant code: family + likelihood digit [+ 'B' for per-session random offset], e.g. W1, PU1B.
Usage: python3.12 cv2.py STUDY VARIANT ..."""
import sys,os,json,time,numpy as np,pandas as pd,stan
sys.path.insert(0,'.'); from chains import split,diagnostics
OUT=os.environ.get('OUT','fits_v21/')
from scipy.special import logsumexp
NCH,NW,NS=2,700,500
study=int(sys.argv[1]); variants=sys.argv[2:]
df=pd.read_csv(f'data/copain_data_clean_study_{study}.txt',sep='\t')
subs=list(dict.fromkeys(df['sub'])); S=len(subs)
R=np.zeros((6,15,S)); I=np.zeros((6,15,S),int); C=np.zeros((6,15,S),int)
for k,s in enumerate(subs):
    for _,r in df[df['sub']==s].iterrows():
        R[r.session-1,r.trial-1,k]=r.rating; I[r.session-1,r.trial-1,k]={30:1,50:2,70:3}[r.intensity]; C[r.session-1,r.trial-1,k]={'c':1,'p':2,'u':3}[r.condition]
code=open('models_flex/flex_cv2.stan').read()
spec={'W':(1,3),'M':(0,1),'MU':(0,2),'PU':(1,2),'F':(0,3)}
for v in variants:
    blk=1 if v.endswith('B') else 0; core=v[:-1] if blk else v
    fam,lik=core[:-1],int(core[-1]); shared,mode=spec[fam]; nms=2 if shared==1 else 3
    trial=np.zeros((6,15,S)); block=np.zeros((6,S)); diag=[]
    for fold in range(6):
        t0=time.time(); T=np.ones((6,15,S),int); T[fold]=0
        data=dict(n_subs=S,n_trials=15,n_sessions=6,n_ints=3,n_conds=3,mu_abs=[30,50,70],intensity=I.tolist(),condition=C.tolist(),
                  rating=R.tolist(),shared_cp=shared,sigma_mode=mode,lik=lik,train=T.tolist(),block_re=blk)
        init=[]
        for c in range(NCH):
            d=dict(h_mean=0.1,h_sd=0.5,mean_priors_mean=[30.,50.,70.],mean_priors_sd_log=1.5,
                   means_prior=np.tile(np.array([30.,50.,70.])[:,None,None],(1,nms,S)).tolist(),
                   sigma_log=(np.full((mode,S),2.5)+0.1*np.random.default_rng(c).standard_normal((mode,S))).tolist(),
                   h_raw=[0.]*S,alpha=[0.5]*S)
            if blk: d.update(tau_b=[3.0],b_raw=np.zeros((6,S)).tolist())
            init.append(d)
        fit=stan.build(code,data=data,random_seed=300+fold).sample(num_chains=NCH,num_samples=NS,num_warmup=NW,init=init)
        ll=split(fit['log_lik'],NCH).reshape(S,6,15,NCH,NS)[:,fold]   # S x 15 x chain x draw
        flat=ll.reshape(S,15,-1)
        trial[fold]=(logsumexp(flat,axis=-1)-np.log(flat.shape[-1])).T
        joint=flat.sum(1)                                          # S x draws
        block[fold]=logsumexp(joint,axis=-1)-np.log(joint.shape[-1])
        bc=logsumexp(ll.sum(1),axis=-1)-np.log(NS)                 # S x chain block lpd
        dg=dict(study=study,variant=v,fold=fold+1,secs=round(time.time()-t0,1),**diagnostics(fit,NCH),
                chain_diff_block_total=float(abs(bc[:,0].sum()-bc[:,1].sum())),
                trial_sum=float(trial[fold].sum()),block_sum=float(block[fold].sum()))
        if blk: dg['tau_b_mean']=float(fit['tau_b'].mean())
        diag.append(dg); print(json.dumps(dg),flush=True)
    np.savez(OUT+f'cv2_s{study}_{v}.npz',trial=trial,block=block)
    out=dict(study=study,variant=v,elpd_trial=float(trial.sum()),elpd_block=float(block.sum()),
             max_rhat=max(d['max_rhat'] for d in diag),min_ess_bulk=min(d['min_ess_bulk'] for d in diag),min_ess_tail=min(d['min_ess_tail'] for d in diag),divergences=sum(d['divergences'] for d in diag))
    open(OUT+'cv2_summary.jsonl','a').write(json.dumps(out)+'\n'); print(json.dumps(out),flush=True)
