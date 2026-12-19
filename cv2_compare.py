"""Paired contrasts from cv2 results; SE clustered by participant (sum over that participant's 6 held-out blocks)."""
import sys,numpy as np,itertools,os
study=int(sys.argv[1]); vs=[v for v in sys.argv[2:] if os.path.exists(f'fits/cv2_s{study}_{v}.npz')]
Z={v:np.load(f'fits/cv2_s{study}_{v}.npz') for v in vs}
print(f'study {study}'); print('| Model | ELPD per trial | ELPD per block |'); print('|---|---|---|')
for v in vs: print(f'| {v} | {Z[v]["trial"].sum():.1f} | {Z[v]["block"].sum():.1f} |')
best=max(vs,key=lambda v:Z[v]['block'].sum())
print(f'\n| Contrast vs best by block ({best}) | ΔELPD block (SE) | ΔELPD trial (SE) |'); print('|---|---|---|')
for v in vs:
    if v==best: continue
    out=[]
    for key,ax in [('block',0),('trial',(0,1))]:
        d=Z[v][key]-Z[best][key]; ps=d.sum(ax); S=ps.size; out.append(f'{d.sum():.1f} ({np.sqrt(S)*ps.std(ddof=1):.1f})')
    print(f'| {v} − {best} | {out[0]} | {out[1]} |')
