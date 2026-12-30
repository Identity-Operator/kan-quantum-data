"""One-column Fig. limtetrad for the paper.
Limits section (the reachable set): the tetrad A1A2A3A4 + A4A3A2A1 passes the reversal test but lies
partly outside the reachable set. Exact, no training, word level (coefficients of the 24 words, words orthonormal).
The multilinear part of the reachable set (the Jordan algebra) is spanned by the tree elements 1_T of all grouping
trees on four inputs (limits_trees.py, the computation of Table tab:depthlaw), 11 of the 12 reversal-symmetric
directions. Since the Jordan algebra is multigraded, projecting the tetrad onto this span gives its exact distance.
(a) coefficient of each reversal pair {w, rev w} in the tetrad, in its reachable part and in its missed part (named as in Figs. limpolar, limcomm).
(b) for m = 3..6, the relative distance of A1...Am + Am...A1 from the reachable set, and the share of the
    reversal-symmetric multilinear directions that no network reaches."""
import itertools, json
import numpy as np
import sys
from paper_style import plt, WIDE, ROW, COL, BLK, GRY, RED1, INK, MUTED, label, panel, save, OUT, ROOT
sys.path.insert(0, str(ROOT / 'src'))
import limits_trees as LT


def sgn(p):
    s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            s = -s if p[i] > p[j] else s
    return s


info = {}
res = {}
for m in (3, 4, 5, 6):
    M, perms, idx = LT.tree_matrix(m, m - 1); Q = LT.span_basis(M); R = LT.revsym_basis(perms, idx)
    t = np.zeros(len(perms)); t[idx[tuple(range(m))]] = 1; t[idx[tuple(range(m))[::-1]]] = 1
    d, pt = LT.rel_dist(t, Q)
    res[m] = dict(dist=float(d), reach=Q.shape[1], revsym=R.shape[1], perms=perms, idx=idx, t=t, pt=pt)
    info[m] = dict(distance=float(d), reachable_dim=Q.shape[1], revsym_dim=R.shape[1])
r4 = res[4]; perms, idx, t, pt = r4['perms'], r4['idx'], r4['t'], r4['pt']
miss = t - pt
s4 = np.array([sgn(p) for p in perms], float)
info['m4_missing_over_s4'] = sorted(set(np.round(miss / s4, 12).tolist()))
info['m4_s4_orthogonal_to_trees'] = float(np.abs(LT.tree_matrix(4, 3)[0] @ s4).max())
print(info)

pairs, seen = [], set()
for p in perms:
    if p in seen:
        continue
    seen |= {p, p[::-1]}; pairs.append(p)
names = [''.join(str(i + 1) for i in p) for p in pairs]
x = np.arange(len(pairs)); w = 0.27
import matplotlib.gridspec as gs
fig = plt.figure(figsize=(COL, 4.4))
G = gs.GridSpec(2, 1, figure=fig, height_ratios=(1.25, 1), hspace=0.62, left=0.17, right=0.97, top=0.96, bottom=0.11)
a = fig.add_subplot(G[0])
nz = [i for i, p in enumerate(pairs) if abs(t[idx[p]]) > 1e-12]
a.bar(x[nz] - w, [t[idx[pairs[i]]] for i in nz], w, color=BLK, zorder=3)
a.bar(x, [pt[idx[p]] for p in pairs], w, color=GRY, zorder=3)
a.bar(x + w, [miss[idx[p]] for p in pairs], w, color=RED1, zorder=3)
a.axhline(0, color=INK, lw=0.5, zorder=1); a.set_axisbelow(True)
a.set_xticks(x); a.set_xticklabels(names, rotation=90, fontsize=6.5)
a.set(xlabel=r'reversal pair $\{w,\mathrm{rev}(w)\}$, labelled by $w$', ylabel='coefficient $f_w$', ylim=(-0.2, 1.1))
label(a, 0 - w, 1.0, 'tetrad', BLK, dx=-2, dy=6, ha='left')
label(a, 0, pt[idx[pairs[0]]], 'reachable part', GRY, dx=6, dy=-2)
label(a, 3 + w, miss[idx[pairs[3]]], r'missed part $s_4/12$', RED1, dx=4, dy=8)
a.text(-0.2, 1.02, '(a)', transform=a.transAxes, fontsize=8, fontweight='bold', va='bottom')
b = fig.add_subplot(G[1])
ms = [3, 4, 5, 6]
b.plot(ms, [100 * res[m]['dist'] for m in ms], color=RED1, marker='o', ms=5)
b.plot(ms, [100 * (1 - res[m]['reach'] / res[m]['revsym']) for m in ms], color=BLK, marker='s', ms=4.5, ls=(0, (4, 2)))
label(b, 6, 100 * res[6]['dist'], r'$A_1\cdots A_m+A_m\cdots A_1$, distance', RED1, dx=-4, dy=9, ha='right')
label(b, 6, 100 * (1 - res[6]['reach'] / res[6]['revsym']), 'reversal-symmetric directions missing', BLK, dx=-4, dy=-11, ha='right')
b.set(xlabel='number of inputs $m$', ylabel='share outside the\nreachable set (%)', xticks=ms, ylim=(-3, 38))
b.text(-0.2, 1.02, '(b)', transform=b.transAxes, fontsize=8, fontweight='bold', va='bottom')
save(fig, 'fig_limits_tetrad_col')
