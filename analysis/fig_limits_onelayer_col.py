"""One-column Fig. limonelayer for the paper.
Limits section (one layer sees only run profiles). Exact, no training; numbers from limits_onelayer.py
(limits_onelayer.json).
(a) directions reached at word length L by one layer (number of run profiles, two letters), the reversal-symmetric
    count (2^L + 2^{ceil(L/2)})/2, which is the reachable set for two inputs, and all 2^L words.
(b) the run-order target g = (AABAB + BABAA) - (ABAAB + BAABA): relative error of the best one-layer output, exact
    least-squares projection on matrices (degree caps 5 and 7), against D, with the word-level value 1 and the
    depth-two network built from Jordan products of one-layer outputs."""
import json
import numpy as np
from paper_style import plt, WIDE, ROW, COL, BLK, GRY, RED1, INK, MUTED, label, panel, save, OUT, EXACT, RES

R = json.load(open(RES / 'limits_onelayer.json'))
L = np.array(R['L'])
# the counts agree with the exact ranks of Table tab:twoinput (paper_style.EXACT, L = 4..13)
for Lx, h1, c in zip(EXACT['L'], EXACT['h1'], EXACT['ceil']):
    assert R['onelayer'][Lx - 1] == h1 and R['revsym'][Lx - 1] == c, Lx

RL, RM, RD, RX = '#fc9272', '#ef3b2c', '#b5121b', '#67000d'   # a range of red, light to dark
fig, ax = plt.subplots(2, 1, figsize=(COL, 4.6), gridspec_kw=dict(hspace=0.42, left=0.17, right=0.97, top=0.96, bottom=0.1))
a = ax[0]
a.semilogy(L, R['all'], color=RL, ls=(0, (4, 2)), lw=1.0, label='all words, $2^L$')
a.semilogy(L, R['revsym'], color=RM, marker='s', ms=3.8, label='reversal-symmetric, the reachable set')
a.semilogy(L, R['onelayer'], color=RD, marker='o', ms=3.8, label='one layer, the run profiles')
a.legend(loc='upper left', fontsize=6.5, frameon=False, handlelength=2.2)
for Lx in (8,):
    i = Lx - 1
    label(a, Lx, R['onelayer'][i], f"{R['onelayer'][i]} of {R['revsym'][i]}", RD, dx=4 if Lx < 16 else 0, dy=-12, ha='left' if Lx < 16 else 'right')
a.set(xlabel='word length $L$, two inputs', ylabel='directions at length $L$', xticks=[1, 4, 8, 12, 16], ylim=(1, 2e6))
a.minorticks_off(); a.text(-0.2, 1.02, '(a)', transform=a.transAxes, fontsize=8, fontweight='bold', va='bottom')

b = ax[1]
Ds = [2, 4, 8, 16]
f5 = [next(r['test'] for r in R['floors'] if r['D'] == D and r['cap'] == 5) for D in Ds]
f7 = [next(r['test'] for r in R['floors'] if r['D'] == D and r['cap'] == 7) for D in Ds]
d2 = [R['depth_two']['matrix_error'][str(D)] for D in Ds]
b.axhline(1, color=RX, lw=0.8, ls=(0, (4, 2)))
label(b, 16, 1, 'one layer, word level, exactly 1', RX, dx=0, dy=7, ha='right')
b.plot(Ds, f5, color=RD, marker='o', ms=4.5, label=r'best one layer on matrices, degree $\leq5$')
b.plot(Ds, f7, color=RM, marker='x', ms=5, ls='none', mew=1.0, label=r'best one layer on matrices, degree $\leq7$')
b.plot(Ds, d2, color=RL, marker='s', ms=4.5, label=r'depth two, built, below $2\times10^{-15}$')
b.set(xscale='log', xlabel='input size $D$', ylabel='relative error on $g$', xticks=Ds, xticklabels=[str(D) for D in Ds],
      ylim=(-0.05, 1.15))
b.minorticks_off(); b.legend(loc='center left', bbox_to_anchor=(0.0, 0.3), fontsize=6.5, frameon=False, handlelength=2.0)
b.text(-0.2, 1.02, '(b)', transform=b.transAxes, fontsize=8, fontweight='bold', va='bottom')
save(fig, 'fig_limits_onelayer_col')
print('one-layer test floors deg5', [round(x, 4) for x in f5], 'deg7', [round(x, 4) for x in f7], 'depth two', d2)
