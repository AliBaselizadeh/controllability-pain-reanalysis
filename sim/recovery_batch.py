"""Parameter recovery for the published winning model (prec_change_dyn.stan, syntax-converted only).
Scenario 'authors': sigma_c=3, sigma_p=20 (as in pr_prec_change.r), alpha ~ TN(0.5,0.2).
Scenario 'empirical': sigma_c=9.7, sigma_p=10.8, sigma_u=14.3 (within-subject rating SDs reported for the fMRI sample),
alpha ~ TN(0.74,0.18) (reported group estimate). N = 59 participants, 4 chains x 500 warm-up + 500 draws (as in pr_prec_change.r).
Usage: python3.12 recovery_batch.py SCENARIO N_REPS START_SEED"""
import sys,json,time,numpy as np,stan
sys.path.insert(0,'sim'); from sim_prec_change import simulate
scen,nrep,seed0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
P={'authors':dict(sigma_c=3,sigma_p=20,sigma_u=10,alpha_mean=0.5,alpha_sd=0.2),
   'empirical':dict(sigma_c=9.7,sigma_p=10.8,sigma_u=14.3,alpha_mean=0.74,alpha_sd=0.18)}[scen]
code=open('models_conv/prec_change_dyn.stan').read()
N=59
for r in range(nrep):
    seed=seed0+r; rng=np.random.default_rng(seed); d=simulate(N,rng,**P)
    data=dict(n_subs=N,n_trials=15,n_sessions=6,n_ints=3,n_conds=3,mu_abs=[30,50,70],
              intensity=d['intensity'].tolist(),condition=d['condition'].tolist(),rating=np.clip(d['rating'],0,100).tolist())
    t=time.time(); m=stan.build(code,data=data,random_seed=seed)
    fit=m.sample(num_chains=4,num_samples=500,num_warmup=500)
    df=fit.to_frame()
    def rhat(x):  # split-free R-hat across 4 chains
        x=x.reshape(4,-1); W=x.var(axis=1,ddof=1).mean(); B=x.shape[1]*x.mean(axis=1).var(ddof=1); return float(np.sqrt(((x.shape[1]-1)/x.shape[1]*W+B/x.shape[1])/W))
    a=fit['alpha']; sc=fit['sigma_c']; sp=fit['sigma_p']
    ta=d['truth']['alpha']; tsig=d['truth']['sig']
    diff_post=(sp-sc).mean(axis=0)            # group-mean contrast draws
    res=dict(scenario=scen,seed=seed,N=N,secs=round(time.time()-t,1),
      max_rhat_alpha=max(rhat(a[i]) for i in range(N)),
      r_alpha=float(np.corrcoef(a.mean(1),ta)[0,1]),mae_alpha=float(np.abs(a.mean(1)-ta).mean()),
      sd_alpha_true=float(ta.std()),sd_alpha_est=float(a.mean(1).std()),
      cover_alpha=float(np.mean((np.quantile(a,0.025,1)<=ta)&(ta<=np.quantile(a,0.975,1)))),
      r_sigma_c=float(np.corrcoef(sc.mean(1),tsig[:,0])[0,1]),r_sigma_p=float(np.corrcoef(sp.mean(1),tsig[:,1])[0,1]),
      true_contrast=float((tsig[:,1]-tsig[:,0]).mean()),est_contrast=float(diff_post.mean()),
      contrast_ci=[float(np.quantile(diff_post,0.025)),float(np.quantile(diff_post,0.975))],
      sign_correct_indiv=float(np.mean(np.sign((sp-sc).mean(1))==np.sign(tsig[:,1]-tsig[:,0]))))
    open('sim/recovery_results.jsonl','a').write(json.dumps(res)+'\n'); print(json.dumps(res),flush=True)
