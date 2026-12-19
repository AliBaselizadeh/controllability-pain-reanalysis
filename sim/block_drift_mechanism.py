"""Mechanism check: can block-level drift alone make 'separate C and P means' win under trial-level LOO?
Per participant and intensity: C and P each have 2 blocks x 5 trials. y = m + d*(P) + b_block + e, b ~ N(0,tau), e ~ N(0,sigma).
Models (flat prior on means, sigma plug-in from residuals): SHARED (one mean for C and P) vs SEPARATE (one mean per condition).
Scores: trial-level exact LOO and leave-one-block-out, Gaussian predictive with variance s^2 (1 + 1/n_train).
Output: expected Delta ELPD (SEPARATE - SHARED) summed over N participants x 3 intensities, and P(SEPARATE wins)."""
import numpy as np, json, sys
rng=np.random.default_rng(20261104)
def lpd(y,mu,v): return -0.5*np.log(2*np.pi*v)-0.5*(y-mu)**2/v
def score(y,cond,blk,sep):
    # y: (R, 20) ; cond 0/1 ; blk 0..3
    R,n=y.shape; out_loo=np.zeros(R); out_blk=np.zeros(R)
    groups=[cond==0,cond==1] if sep else [np.ones(n,bool)]
    # residual SD under the model (full data), used as plug-in
    res=np.concatenate([y[:,g]-y[:,g].mean(1,keepdims=True) for g in groups],1)
    s2=(res**2).sum(1)/(n-len(groups))
    for g in groups:
        idx=np.where(g)[0]; yg=y[:,idx]; k=len(idx)
        m_loo=(yg.sum(1,keepdims=True)-yg)/(k-1)
        out_loo+=lpd(yg,m_loo,s2[:,None]*(1+1/(k-1))).sum(1)
    for b in range(4):
        test=blk==b
        for g in groups:
            tr=g&~test; te=g&test
            if te.sum()==0: continue
            m=y[:,tr].mean(1,keepdims=True)
            out_blk+=lpd(y[:,te],m,s2[:,None]*(1+1/tr.sum())).sum(1)
    return out_loo,out_blk
cond=np.repeat([0,0,1,1],5); blk=np.repeat([0,1,2,3],5)
N=59*3; REPS=4000; sigma=10.0
rows=[]
for d in [0.0,3.0]:
    for tau in [0,3,5,7,9]:
        R=REPS*N
        b=rng.normal(0,tau,(R,4))[:,blk] if tau>0 else 0
        y=50+d*cond+b+rng.normal(0,sigma,(R,20))
        l1,b1=score(y,cond,blk,True); l0,b0=score(y,cond,blk,False)
        dl=(l1-l0).reshape(REPS,N).sum(1); db=(b1-b0).reshape(REPS,N).sum(1)
        r=dict(true_CP_diff=d,tau=tau,sigma=sigma,N_cells=N,
               dLOO_mean=round(float(dl.mean()),1),dLOO_sd=round(float(dl.std()),1),P_sep_wins_LOO=round(float((dl>0).mean()),3),
               P_sep_wins_LOO_by2SE=round(float((dl>2*np.sqrt(N)*((l1-l0).reshape(REPS,N).std(1))).mean()),3),
               dBlock_mean=round(float(db.mean()),1),P_sep_wins_block=round(float((db>0).mean()),3))
        rows.append(r); print(json.dumps(r),flush=True)
json.dump(rows,open(__import__('os').environ.get('SIMOUT','sim/block_drift_mechanism.json'),'w'),indent=1)
