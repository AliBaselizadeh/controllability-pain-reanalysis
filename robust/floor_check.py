"""Floor-effect check for the model-free variability result: P - C difference in the SD of the five ratings per
session-by-intensity cell, by intensity and for the two higher intensities together (few ratings at the scale bounds).
Bootstrap over participants, 5,000 resamples."""
import json, numpy as np, pandas as pd
rng = np.random.default_rng(20261113); out = {}
for s in (1, 2):
    df = pd.read_csv(f'data/copain_data_clean_study_{s}.txt', sep='\t')
    c = df.groupby(['sub', 'condition', 'session', 'intensity']).rating.agg(sd='std', zero=lambda x: (x == 0).mean(), top=lambda x: (x == 100).mean()).reset_index()
    out[s] = {}
    for key, ints in (('30', [30]), ('50', [50]), ('70', [70]), ('50_70', [50, 70])):
        cc = c[c.intensity.isin(ints)]; m = cc.groupby(['sub', 'condition']).sd.mean().unstack(); d = (m.p - m.c).values
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        out[s][key] = dict(sd_C=round(float(m.c.mean()), 2), sd_P=round(float(m.p.mean()), 2),
                           P_minus_C=[round(float(d.mean()), 2)] + [round(float(q), 2) for q in np.percentile(bs, [2.5, 97.5])],
                           pct_zero_C=round(100 * float(cc[cc.condition == 'c'].zero.mean()), 1), pct_zero_P=round(100 * float(cc[cc.condition == 'p'].zero.mean()), 1),
                           pct_100_C=round(100 * float(cc[cc.condition == 'c'].top.mean()), 1), pct_100_P=round(100 * float(cc[cc.condition == 'p'].top.mean()), 1))
json.dump(out, open('robust/floor_check.json', 'w'), indent=1); print(json.dumps(out, indent=1))
