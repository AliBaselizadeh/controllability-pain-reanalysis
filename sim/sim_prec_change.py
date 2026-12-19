"""Python port of sim_prec_change.R (Habermann & Büchel code, GIN 10.12751/g-node.1qbf71).
Same generative process: per-subject condition order (two of each, shuffled within halves),
5 trials per intensity per 15-trial session, U prior = count-weighted mean of U-specific prior means,
alpha scales the prediction error, linear habituation, ratings ~ TruncNormal(mean_post, sigma, 0, 100)."""
import numpy as np
from scipy.stats import truncnorm
def rtn(rng,mean,sd,a,b,size=None):
    mean=np.asarray(mean,float); return truncnorm.rvs((a-mean)/sd,(b-mean)/sd,loc=mean,scale=sd,size=size if size else mean.shape,random_state=rng)
def simulate(n_subs,rng,mu_abs=(30,50,70),mu_prior_u=(30,50,70),mu_prior_cp=(30,50,70),sigma_c=3,sigma_p=20,sigma_u=10,
             alpha_mean=0.5,alpha_sd=0.2,h_mean=0.2,h_sd=0.2,n_trials=15,n_sess=6,truncate=True):
    I=np.zeros((n_sess,n_trials,n_subs),int); C=np.zeros_like(I); Rt=np.zeros((n_sess,n_trials,n_subs))
    truth=dict(alpha=[],h=[],sig=[],mu_u=[],mu_cp=[])
    mu_abs=np.array(mu_abs,float)
    for s in range(n_subs):
        order=np.concatenate([rng.permutation([1,2,3]),rng.permutation([1,2,3])])
        h=rng.normal(h_mean,h_sd)
        mu_u=rtn(rng,mu_prior_u,5,1,100); mu_cp=rtn(rng,mu_prior_cp,5,1,100)
        sig=np.array([rtn(rng,sigma_c,5,1,100,1)[0],rtn(rng,sigma_p,5,1,100,1)[0],rtn(rng,sigma_u,5,1,100,1)[0]])
        a=rtn(rng,alpha_mean,alpha_sd,0,1,1)[0]
        for k,v in zip(truth,[a,h,sig,mu_u,mu_cp]): truth[k].append(v)
        for sess in range(n_sess):
            I[sess,:,s]=rng.permutation(np.repeat([1,2,3],5)); C[sess,:,s]=order[sess]
            counter=np.array([5.,5.,5.])
            for t in range(n_trials):
                i=I[sess,t,s]-1; c=C[sess,t,s]; like=mu_abs[i]-h*(t+1)
                if c==3:
                    w=counter/counter.sum(); prior=mu_u@w; post=prior+a*(like-prior); sd=sig[2]
                    counter[i]-=1
                    if counter.sum()==0: counter[:]=5
                else:
                    post=mu_cp[i]; sd=sig[c-1]
                Rt[sess,t,s]=rtn(rng,post,sd,0,100,1)[0] if truncate else rng.normal(post,sd)
    return dict(intensity=I,condition=C,rating=Rt,truth={k:np.array(v) for k,v in truth.items()})
