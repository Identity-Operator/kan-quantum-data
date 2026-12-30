"""What the trained structure-free chain models build, one column, panels stacked.
For each reversed pair of words of C_m, the block coefficients c_w of the two words (c_w = s * sum of the weights a_b of
the choices that read w, chain_readout.word_coeff). The output needs c_w + c_rev(w)^* = 2 for every pair; the trained
block puts the whole 2 on one word and nothing on the other. (a) m = 4, q = 2 (chain_scaling_m4_d4_s0, the model of the
fit figure); (b) m = 5, q = 4 (chain_scaling_m5_d16_s0). Red: words in which A_m acts last; black: A_m acts first."""
import sys
import numpy as np
import torch
import paper_style as M
from paper_style import plt, COL, BLK, GRY, RED1, panel, save, ROOT
sys.path.insert(0, str(ROOT / 'src'))
from chain_readout import unitaries, chain_words, word_coeff
fig, ax = plt.subplots(2, 1, figsize=(COL, 4.4), gridspec_kw=dict(hspace=0.75))
for a, (m, d, snap, tag) in zip(ax, ((4, 4, 'chain_scaling_m4_d4_s0', '(a)'), (5, 16, 'chain_scaling_m5_d16_s0', '(b)'))):
    sd = torch.load(ROOT / f'data/snapshots/{snap}.pt', map_location='cpu')
    U = unitaries(sd['H'].double()); s = float(sd['scale'])
    sched = [k + 1 for _ in range(m) for k in range(m)]
    C = chain_words(m); pairs = sorted({tuple(sorted((w, tuple(reversed(w))))) for w in C})
    x, labs = 0, []
    for i, pr in enumerate(pairs):
        last = [w for w in pr if w[-1] == m][0]; first = tuple(reversed(last))
        for w, col, mk in ((last, RED1, 'o'), (first, BLK, 's')):
            cw = word_coeff(U, s, sched, w, d)
            a.plot([x, x], [0, abs(cw)], color=col, lw=1.2); a.plot(x, abs(cw), mk, ms=3, color=col)
            labs.append(''.join(map(str, w))); x += 1
        x += 0.6
        if i < len(pairs) - 1: a.axvline(x - 0.8, color=GRY, lw=0.4, ls=':')
    pos = [p for i in range(len(pairs)) for p in (i * 2.6, i * 2.6 + 1)]
    a.set_xticks(pos); a.set_xticklabels(labs, rotation=90, fontsize=5)
    a.axhline(2, color=GRY, ls=':', lw=0.7); a.set(ylim=(-0.15, 2.5), xlim=(-0.8, pos[-1] + 0.8), ylabel=r'$|c_w|$')
    a.grid(axis='x', visible=False); a.minorticks_off(); panel(a, tag)
    a.text(0.99, 0.97, f'$C_{m}$, $q={int(np.log2(d))}$', transform=a.transAxes, ha='right', va='top', fontsize=6.5)
ax[1].set_xlabel('word $w$ (order in which the inputs act), grouped in reversed pairs')
save(fig, 'fig_chain_sf_words_col')
