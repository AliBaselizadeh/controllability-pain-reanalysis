"""Figures for Paper B v2.0. All numbers are read from result files written by the analysis scripts,
except Fig. 1 block-drift descriptives, which are recomputed here from the data."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

C1, C2 = '#2a78d6', '#eb6834'          # study 1, study 2 (validated pair)
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.8, 'savefig.dpi': 300})
B = ''

# ---------- Fig 1: block drift versus C-P difference ----------
def drift(study):
    df = pd.read_csv(f'{B}data/copain_data_clean_study_{study}.txt', sep='\t')
    m = df.groupby(['sub', 'condition', 'intensity', 'session']).rating.mean().reset_index()
    rows = []
    for (s, c, i), g in m.groupby(['sub', 'condition', 'intensity']):
        if len(g) == 2: rows.append(dict(sub=s, cond=c, inten=i, bdiff=abs(g.rating.diff().iloc[-1]), mean=g.rating.mean()))
    R = pd.DataFrame(rows)
    out = []
    for i in (30, 50, 70):
        r = R[R.inten == i]
        cp = r.pivot(index='sub', columns='cond', values='mean').dropna()
        bd = r[r.cond.isin(['c', 'p'])].groupby('sub').bdiff.mean().reindex(cp.index)
        out.append(dict(inten=i, obs=np.mean(np.abs(cp.c - cp.p)), exp=np.mean(bd) / np.sqrt(2)))
    return pd.DataFrame(out)
d1, d2 = drift(1), drift(2)
fig, ax = plt.subplots(figsize=(3.4, 3.1))
lim = (0, 10)
ax.plot(lim, lim, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
for d, col, lab, mk in ((d1, C1, 'Study 1 (N = 54)', 'o'), (d2, C2, 'Study 2 (N = 59)', 's')):
    ax.scatter(d.exp, d.obs, s=46, color=col, edgecolor='#fcfcfb', linewidth=1.5, marker=mk, label=lab, zorder=3)
    for _, r in d.iterrows():
        dx, dy = ((5, -10) if (col == C1 and r.inten == 70) else (5, -3))
        ax.annotate(f"{int(r.inten)}", (r.exp, r.obs), xytext=(dx, dy), textcoords='offset points', fontsize=7.5, color=INK2)
ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.set_xlabel('Expected |C − P| from block drift alone\n(block-to-block difference / √2, VAS)')
ax.set_ylabel('Observed |C − P| of two-block means (VAS)')
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper left', fontsize=7.5)
fig.tight_layout(); fig.savefig(B + 'figures/Fig1_block_drift.png'); plt.close(fig)
json.dump({'study1': d1.round(2).to_dict('records'), 'study2': d2.round(2).to_dict('records')}, open(B + 'figures/fig1_data.json', 'w'), indent=1)

# ---------- Fig 2: model comparison under two cross-validation schemes ----------
def _con(s, a, b):   # trial-level PSIS-LOO contrast with participant-level SE, corrected fits
    d = np.load(f'{B}fits_v21/s{s}_{a}.npz')['elpd_i'] - np.load(f'{B}fits_v21/s{s}_{b}.npz')['elpd_i']
    S = 54 if s == 1 else 59; ps = d.reshape(S, 90).sum(1); return (float(d.sum()), float(np.sqrt(S) * ps.std(ddof=1)))
trial = [  # (label, s1 (d, se), s2 (d, se)) PSIS-LOO, censored likelihood, participant-level SE
    ('MU1 − W1\n(C/P mean difference vs\npublished structure)', _con(1, 'MU1', 'W1'), _con(2, 'MU1', 'W1')),
    ('W1 − PU1\n(C/P SD difference added)', _con(1, 'W1', 'PU1'), _con(2, 'W1', 'PU1')),
]
block = [  # leave-one-session-out, joint density of held-out block, relative to PU1B
    ('W1B − PU1B\n(C/P SD difference added)', (-20.8, 37.2), (-84.9, 29.6)),
    ('MU1B − PU1B\n(C/P mean difference added)', (-84.8, 52.6), (-77.5, 28.8)),
    ('PU1 − PU1B\n(session offset removed)', (-348.6, 85.7), (-299.8, 72.9)),
    ('W1 − PU1B\n(published structure)', (-400.2, 82.7), (-383.5, 85.2)),
]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={'width_ratios': [1, 1.25]})
for ax, rows, ttl in ((axs[0], trial, 'a  Trial-level PSIS-LOO'), (axs[1], block, 'b  Held-out session (block) ELPD')):
    y = np.arange(len(rows))[::-1]
    for k, (lab, s1, s2) in enumerate(rows):
        for (dv, se), col, off, mk in ((s1, C1, 0.13, 'o'), (s2, C2, -0.13, 's')):
            ax.plot([dv - 2 * se, dv + 2 * se], [y[k] + off] * 2, color=col, lw=2, solid_capstyle='round')
            ax.scatter(dv, y[k] + off, color=col, s=34, marker=mk, edgecolor='#fcfcfb', linewidth=1.2, zorder=3)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.3)
    ax.set_xlabel('ΔELPD (± 2 participant-level SE)')
    ax.set_title(ttl, loc='left', fontsize=9, color=INK)
    ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
h1 = plt.Line2D([], [], color=C1, marker='o', lw=2, label='Study 1'); h2 = plt.Line2D([], [], color=C2, marker='s', lw=2, label='Study 2')
axs[0].legend(handles=[h1, h2], frameon=False, loc='center right', fontsize=7.5)
fig.tight_layout(); fig.savefig(B + 'figures/Fig2_model_comparison.png'); plt.close(fig)

# ---------- Fig 3: simulation ----------
sim = pd.DataFrame(json.load(open(B + 'sim/block_drift_mechanism.json')))
fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.axvspan(7, 11, color='#ebeae6', zorder=0)
ax.text(9.0, 0.45, 'estimated\nτ range', ha='center', fontsize=7, color=INK2)
for dval, col, mk, lab in ((0.0, C1, 'o', 'true C − P = 0'), (3.0, C2, 's', 'true C − P = 3')):
    s = sim[sim.true_CP_diff == dval].sort_values('tau')
    ax.plot(s.tau, s.P_sep_wins_LOO, color=col, lw=2, marker=mk, ms=6, mec='#fcfcfb', mew=1.2, label=f'Trial LOO, {lab}')
    ax.plot(s.tau, s.P_sep_wins_block, color=col, lw=2, ls=(0, (3, 2)), marker=mk, ms=5, mfc='#fcfcfb', mec=col, label=f'Block CV, {lab}')
ax.set_xlabel('Block-offset SD τ (VAS); residual SD = 10')
ax.set_ylabel('P(separate C/P means preferred)')
ax.set_ylim(-0.03, 1.03); ax.set_xticks([0, 3, 5, 7, 9]); ax.set_xlim(-0.5, 11)
ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.8, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(B + 'figures/Fig3_simulation.png'); plt.close(fig)

# ---------- Fig 4: sigma_P - sigma_C across analyses ----------
bf = [json.loads(l) for l in open(B + 'fits_v21/block_full_summary.jsonl')]
w1b = {r['study']: r['sigmaP_minus_sigmaC'] for r in bf if r['variant'] == 'W1B'}
raw = json.load(open(B + 'robust/withinblock_sd.json'))
est = [
    ('Model W1, no session offset', {1: [0.47, -0.24, 1.18], 2: [1.76, 1.08, 2.43]}),
    ('Model W1B, with session offset', {1: w1b[1], 2: w1b[2]}),
    ('Raw within-block SD', {1: raw['1']['sd_P_minus_C'], 2: raw['2']['sd_P_minus_C']}),
    ('Raw within-block SD, detrended', {1: raw['1']['sd_detr_P_minus_C'], 2: raw['2']['sd_detr_P_minus_C']}),
]
fig, ax = plt.subplots(figsize=(4.6, 2.7))
y = np.arange(len(est))[::-1]
for k, (lab, d) in enumerate(est):
    for st, col, off, mk in ((1, C1, 0.13, 'o'), (2, C2, -0.13, 's')):
        m, lo, hi = d[st]
        ax.plot([lo, hi], [y[k] + off] * 2, color=col, lw=2, solid_capstyle='round')
        ax.scatter(m, y[k] + off, color=col, s=34, marker=mk, edgecolor='#fcfcfb', linewidth=1.2, zorder=3)
ax.axvline(0, color=INK2, lw=0.9)
ax.set_yticks(y); ax.set_yticklabels([e[0] for e in est], fontsize=7.6)
ax.set_xlabel('σP − σC, VAS points (95% interval)')
ax.grid(axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(handles=[h1, h2], frameon=False, loc='upper right', bbox_to_anchor=(1.0, 0.88), fontsize=7.5)
fig.tight_layout(); fig.savefig(B + 'figures/Fig4_sigma_difference.png'); plt.close(fig)
print(d1.round(2), d2.round(2), sep='\n')
