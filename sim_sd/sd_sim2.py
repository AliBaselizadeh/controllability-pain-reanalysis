"""Paper B v2.2 (Claude, 16 Dec 2026). SD simulation, participant-level SDs as in the published models.
59 participants; per condition (C, P) two sessions of 15 trials (5 per intensity); session offset b ~ N(0, tau)
shared by the three intensities of a session; e ~ N(0, sigma_cond), sigma_C = 10, sigma_P = 10 + delta.
Means: one per participant x condition x intensity, pooled over the two sessions (as in the published models, no session term).
Model S: one residual SD per participant for C and P. Model D: separate C and P SDs per participant.
Plug-in estimates; exact leave-one-trial-out and leave-one-session-out log predictive density summed over participants.
P(D preferred), P(D preferred by > 2 SE), SE over participants."""
import numpy as np, sys, json
rng = np.random.default_rng(20261216)
NP, NS, NI, NT = 59, 2, 3, 5          # participants, sessions per condition, intensities, trials per intensity per session
def lnorm(y, m, s): return -0.5*np.log(2*np.pi*s**2) - 0.5*((y-m)/s)**2
def run(delta, tau, R):
    sig = np.array([10.0, 10.0 + delta])[None, None, :, None, None, None]
    b = rng.normal(0, tau, (R, NP, 2, NS, 1, 1)) if tau > 0 else 0.0
    y = 50 + b + rng.normal(0, 1, (R, NP, 2, NS, NI, NT))*sig       # rep, part, cond, session, intensity, trial
    yi = np.moveaxis(y, 3, 4).reshape(R, NP, 2, NI, NS*NT)            # per cond x intensity: 10 trials
    n = NS*NT
    S = yi.sum(-1, keepdims=True); Q = (yi**2).sum(-1, keepdims=True)
    ss_cell = Q - S**2/n                                               # SS per cond x intensity
    ss_cond = ss_cell.sum(3, keepdims=True)                            # per condition (3 means estimated)
    df_cond = NI*(n-1)
    # leave-one-trial-out
    m_i = (S - yi)/(n-1)
    ss_own_i = ss_cond - (ss_cell - ((Q - yi**2) - (S - yi)**2/(n-1)))   # condition SS with trial i removed
    other = ss_cond[:, :, ::-1]
    sdD = np.sqrt(ss_own_i/(df_cond-1)); sdS = np.sqrt((ss_own_i + other)/(2*df_cond-1))
    lD = lnorm(yi, m_i, sdD).sum((2, 3, 4)); lS = lnorm(yi, m_i, sdS).sum((2, 3, 4))
    # leave-one-session-out
    lDb = np.zeros((R, NP)); lSb = np.zeros((R, NP))
    for c in range(2):
        for k in range(NS):
            keep = y[:, :, c, 1-k]                                     # (R,NP,NI,NT)
            m = keep.mean(-1, keepdims=True)
            ssk = ((keep - m)**2).sum((-1, -2))[..., None, None]
            ss_o = ss_cond[:, :, 1-c]                                  # (R,NP,1,1)
            sd_D = np.sqrt(ssk/(NI*(NT-1))); sd_S = np.sqrt((ssk + ss_o)/(NI*(NT-1) + df_cond))
            yo = y[:, :, c, k]
            lDb += lnorm(yo, m, sd_D).sum((-1, -2)); lSb += lnorm(yo, m, sd_S).sum((-1, -2))
    out = {}
    for name, d in (('trial', lD - lS), ('block', lDb - lSb)):
        tot = d.sum(1); se = np.sqrt(NP)*d.std(1, ddof=1)
        out[name] = (float((tot > 0).mean()), float((tot > 2*se).mean()), float(np.median(tot)))
    return out
R = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
res = []
for delta in (0, 1, 3):
    for tau in (0, 3, 5, 7, 9):
        o = run(delta, tau, R)
        r = dict(delta=delta, tau=tau); [r.update({f'{k}_{j}': round(v, 3) for j, v in zip(('pref', 'pref2se', 'med'), t)}) for k, t in o.items()]
        res.append(r); print(r, flush=True)
json.dump(res, open('sd_sim2_results.json', 'w'), indent=1)
