"""One-column Fig. limdepth for the paper. Panel (a) of
limits_depthlaw.py only: its panel (b) showed the counts of Table tab:depthlaw as fractions, and the table stays.
Relative distance of the chain C_m from the outputs of depth h, against h, m = 3..6, zero exactly at h = m-1.
Numbers from limits_depthlaw.json (written by limits_depthlaw.py)."""
import json
import numpy as np
from paper_style import plt, COL, INK, label, save, OUT, RES

res = {int(k): v for k, v in json.load(open(RES / 'limits_depthlaw.json')).items()}
mks = {3: 'D', 4: '^', 5: 's', 6: 'o'}
cols = {3: '#fc9272', 4: '#ef3b2c', 5: '#b5121b', 6: '#67000d'}
fig, a = plt.subplots(figsize=(COL, 2.3))
fig.subplots_adjust(left=0.17, right=0.97, top=0.95, bottom=0.2)
for m in (3, 4, 5, 6):
    hs = np.arange(1, m); d = np.array(res[m]['dist'])
    a.plot(hs, 100 * d, color=cols[m], marker=mks[m], ms=4.5)
    a.plot([m - 1], [0], ls='none', marker=mks[m], ms=6.5, mfc=cols[m], mec=INK, mew=0.8, zorder=5)
    label(a, 1, 100 * d[0], f'$m={m}$', cols[m], dx=-6, dy={6: 4, 5: -4}.get(m, 0), ha='right')
a.annotate('exactly zero\nat $h=m-1$', (5, 0), xytext=(4.5, 45), fontsize=7, color=INK, ha='center',
           arrowprops=dict(arrowstyle='-', color=INK, lw=0.6))
a.set(xlabel='depth $h$', ylabel=r'distance of $C_m$ (%)', xticks=[1, 2, 3, 4, 5], xlim=(0.15, 5.4), ylim=(-4, 104))
save(fig, 'fig_limits_depthlaw_col')
