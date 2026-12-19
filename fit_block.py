"""Full-data fits of the session-offset models (flex_cv2.stan, all trials used). Reports group sigma_P - sigma_C, alpha, tau_b,
and C - P mean differences. Usage: python3.12 fit_block.py STUDY VARIANT ..."""
import sys,os,json,time,numpy as np,pandas as pd,stan
sys.path.insert(0,'.'); from chains import diagnostics
OUT=os.environ.get('OUT','fits_v21/')
study=int(sys.argv[1]); variants=sys.argv[2:]
df=pd.read_csv(f'data/copain_data_clean_study_{study}.txt',sep='\t')
subs=list(dict.fromkeys(df['sub'])); S=len(subs)
R=np.zeros((6,15,S)); I=np.zeros((6,15,S),int); C=np.zeros((6,15,S),int)
for k,s in enumerate(subs):
    for _,r in df[df['sub']==s].iterrows():
        R[r.session-1,r.trial-1,k]=r.rating; I[r.session-1,r.trial-1,k]={30:1,50:2,70:3}[r.intensity]; C[r.session-1,r.trial-1,k]={'c':1,'p':2,'u':3}[r.condition]
code=open(os.environ.get('STANFILE','models_flex/flex_cv2.stan')).read(); TAG=os.environ.get('TAG','')
spec={'W':(1,3),'M':(0,1),'MU':(0,2),'PU':(1,2),'F':(0,3)}
q=lambda x:[round(float(np.mean(x)),3),round(float(np.quantile(x,.025)),3),round(float(np.quantile(x,.975)),3)]
for v in variants:
    t0=time.time(); blk=1 if v.endswith('B') else 0; core=v[:-1] if blk else v
    fam,lik=core[:-1],int(core[-1]); shared,mode=spec[fam]; nms=2 if shared==1 else 3
    data=dict(n_subs=S,n_trials=15,n_sessions=6,n_ints=3,n_conds=3,mu_abs=[30,50,70],intensity=I.tolist(),condition=C.tolist(),
              rating=R.tolist(),shared_cp=shared,sigma_mode=mode,lik=lik,train=np.ones((6,15,S),int).tolist(),block_re=blk)
    init=[]
    for c in range(4):
        d=dict(h_mean=0.1,h_sd=0.5,mean_priors_mean=[30.,50.,70.],mean_priors_sd_log=1.5,
               means_prior=np.tile(np.array([30.,50.,70.])[:,None,None],(1,nms,S)).tolist(),
               sigma_log=(np.full((mode,S),2.5)+0.1*np.random.default_rng(c).standard_normal((mode,S))).tolist(),
               h_raw=[0.]*S,alpha=[0.5]*S)
        if blk: d.update(tau_b=[3.0],b_raw=np.zeros((6,S)).tolist())
        init.append(d)
    fit=stan.build(code,data=data,random_seed=11).sample(num_chains=4,num_samples=1000,num_warmup=1000,init=init)
    out=dict(study=study,variant=v,secs=round(time.time()-t0,1),**diagnostics(fit,4))
    a=fit['alpha']; am=a.mean(1); out['alpha_mean_of_means']=round(float(am.mean()),3); out['alpha_sd_of_means']=round(float(am.std(ddof=1)),3)
    sg=np.exp(fit['sigma_log'])   # n_sig x S x draws
    if mode==3: out['sigmaP_minus_sigmaC']=q((sg[1]-sg[0]).mean(0)); out['sigmaU_minus_sigmaC']=q((sg[2]-sg[0]).mean(0))
    if mode==2: out['sigmaU_minus_sigmaCP']=q((sg[1]-sg[0]).mean(0))
    if blk: out['tau_b']=q(fit['tau_b'][0])
    mp=fit['means_prior']         # 3 x nms x S x draws
    if shared==0: out['C_minus_P_by_intensity']=[q((mp[j,1]-mp[j,2]).mean(0)) for j in range(3)]
    np.savez_compressed(OUT+f'block{TAG}_s{study}_{v}.npz',alpha=fit['alpha'],sigma_log=fit['sigma_log'],means_prior=fit['means_prior'],h=fit['h'],**({'tau_b':fit['tau_b']} if blk else {}))
    print(json.dumps(out),flush=True); open(OUT+f'block_full{TAG}_summary.jsonl','a').write(json.dumps(out)+'\n')
