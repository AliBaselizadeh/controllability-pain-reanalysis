"""Mean C - P difference that a pure SD difference can produce through the 0-100 bounds.
Means taken at the observed low/high-intensity rating means; SDs from the published within-subject SDs
(study 2: C 9.71, P 10.80; study 1: C 9.22, P 9.58) and from the block-adjusted fit (sigma_P - sigma_C)."""
from scipy.stats import norm, truncnorm
import json
def cen(mu,s): return mu*(norm.cdf(mu/s)-norm.cdf((mu-100)/s))+s*(norm.pdf(mu/s)-norm.pdf((100-mu)/s))+100*norm.sf((100-mu)/s)
def tr(mu,s): return truncnorm.mean((0-mu)/s,(100-mu)/s,loc=mu,scale=s)
cases={'study2_published_SD':(9.71,10.80),'study1_published_SD':(9.22,9.58),'study2_block_adjusted':(8.0,9.35)}
out={}
for k,(sc,sp) in cases.items():
    out[k]={}
    for mu in (5,10,15,50,70,75):
        out[k][mu]={'censored':round(cen(mu,sc)-cen(mu,sp),3),'truncated':round(tr(mu,sc)-tr(mu,sp),3)}
json.dump(out,open('robust/bound_mean_shift.json','w'),indent=1); print(json.dumps(out,indent=1))
