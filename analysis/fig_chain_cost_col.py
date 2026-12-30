"""The cost of the chain C_m against m.
(a) Queries Q = 2N: plain KA built layer by layer, its construction 2(3*2^(m-1) - 2) (Eq. kacost) and the
    fewest it can use, 2(2^m + m - 2) (Theorem querybound: A_1 and A_2 at least 2^(m-1) times each, every other input at
    least once); RegKAN structure-free on the cyclic schedule with r = m cycles, 2m^2 (filled where training succeeded,
    from chain_scaling.jsonl, open where not run or not yet successful); the ceiling, RegKAN on the shorter schedule,
    2(2m-2).
(b) Scale: plain KA construction 4^(m-1) (Eq. kacost); 2^(m-1), the smallest scale of any model of C_m and that of both
    exact RegKAN constructions; the |s| of the successful structure-free models (min-max over starts and register sizes,
    from chain_scaling_rerun.jsonl for m = 3, 4 and the saved models for m = 5).
"""
import json
import numpy as np
import torch
import paper_style as M
from paper_style import plt, COL, BLK, RED1, RED2, label, panel, save, RES, ROOT

ms = np.arange(3, 11)
q_layer = 2 * (3 * 2.0 ** (ms - 1) - 2)
q_lower = 2 * (2.0 ** ms + ms - 2)
q_sf = 2.0 * ms ** 2
import sys; PAL = len(sys.argv) > 1 and sys.argv[1] == 'pal'   # 2026-11-18 option B: ceiling on the palindrome, 2(2m-1)
q_ceil = 2 * (2 * ms - (1 if PAL else 2))

ok = {}                                   # m -> any successful structure-free start (test error below 1e-3)
for r in M.load(RES / 'chain_scaling.jsonl') + M.load(RES / 'chain_scaling_rerun.jsonl'):
    if r.get('schedule') == 'cyclic' and r['test_final'] == r['test_final'] and r['test_final'] < 1e-3:
        ok[r['m']] = True
scale = {}
for r in M.load(RES / 'chain_scaling_rerun.jsonl'):
    if r['test_final'] < 1e-3:
        scale.setdefault(r['m'], []).append(abs(r['scale']))
for s in (0, 1):
    sd = torch.load(ROOT / f'data/snapshots/chain_scaling_m5_d16_s{s}.pt', map_location='cpu')
    scale.setdefault(5, []).append(abs(float(sd['scale'])))
print('successful m:', sorted(ok), ' |s| ranges:', {m: (min(v), max(v)) for m, v in sorted(scale.items())})

fig, ax = plt.subplots(2, 1, figsize=(COL, 4.6), gridspec_kw=dict(hspace=0.38))  # one column, stacked
a = ax[0]
a.plot(ms, q_layer, color=BLK, marker='D', ms=4, lw=1.1, mfc='white', mec=BLK, mew=0.8, label='plain KA, construction')
a.plot(ms, q_lower, color=BLK, ls='--', lw=1.0, label='plain KA, fewest possible')
a.plot(ms, q_ceil, color=RED2, marker='^', ms=4, lw=1.0, ls='--', label='RegKAN, ceiling')
a.plot(ms, q_sf, color=RED1, lw=1.1, marker='s', ms=4.5, mfc='white', mec=RED1, label='RegKAN, structure-free')
for m, q in zip(ms, q_sf):
    a.plot([m], [q], marker='s', ms=4.5, color=RED1, mfc=RED1 if ok.get(m) else 'white', mec=RED1, mew=0.9)
a.legend(loc='upper left', fontsize=6, frameon=False); a.set(yscale='log', xlabel='number of inputs $m$', ylabel='queries $Q$', xticks=ms); a.minorticks_off(); panel(a, '(a)')

b = ax[1]
b.plot(ms, 4.0 ** (ms - 1), color=BLK, marker='D', ms=4, lw=1.1, mfc='white', mec=BLK, mew=0.8, label='plain KA, construction')
b.plot(ms, 2.0 ** (ms - 1), color=RED2, ls='--', lw=1.0, label='$2^{m-1}$, RegKAN ceiling')
for m, v in sorted(scale.items()):
    lo, hi = min(v), max(v)
    b.errorbar([m], [np.sqrt(lo * hi)], yerr=[[np.sqrt(lo * hi) - lo], [hi - np.sqrt(lo * hi)]], color=RED1, marker='s',
               ms=4.5, mec='white', mew=0.6, capsize=2, elinewidth=0.8, ls='none', label='RegKAN, trained' if m == 3 else None)
b.legend(loc='upper left', fontsize=6, frameon=False); b.set(yscale='log', xlabel='number of inputs $m$', ylabel='scale $|s|$', xticks=ms); b.minorticks_off(); panel(b, '(b)')
save(fig, 'fig_chain_cost_col')
