"""Limits section (the depth law): the chain C_m needs depth m-1. Exact, no training, word level.
The multilinear part of the depth-h outputs W_h is spanned by the tree elements 1_T of the grouping trees of height
at most h (Proposition prop:trees), enumerated as for Table tab:depthlaw (limits_trees.py). W_h is multigraded, so
the distance of C_m from this span is the distance of C_m from every depth-h output, in coefficient space.
Writes data/limits_depthlaw.json: for m = 3..6 and every depth h < m, the relative distance of C_m from the depth-h
outputs (plotted by fig_limits_depthlaw_col.py) and the exact rank of the span (Table tab:depthlaw)."""
import itertools, json, pathlib, sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import limits_trees as LT

# exact ranks of the depth-h spans for m = 3..6, as printed in Table tab:depthlaw (checked below)
TABLE = {3: [1, 3], 4: [1, 8, 11], 5: [1, 29, 51, 55], 6: [1, 122, 287, 325, 330]}

res = {}
for m in (3, 4, 5, 6):
    perms = list(itertools.permutations(range(m))); idx = {p: i for i, p in enumerate(perms)}
    words = {(0,)}
    for k in range(1, m):
        words = {w + (k,) for w in words} | {(k,) + w for w in words}
    c = np.zeros(len(perms))
    for w in words:
        c[idx[w]] = 1
    dist, rank = [], []
    for h in range(1, m):
        M, _, _ = LT.tree_matrix(m, h); Q = LT.span_basis(M)
        d, _ = LT.rel_dist(c, Q); dist.append(float(d)); rank.append(Q.shape[1])
    res[m] = dict(trees=LT.ntrees(m), dist=dist, rank=rank, revsym=len(perms) // 2, table=TABLE[m])
    assert rank == TABLE[m], (m, rank)
print(json.dumps(res, indent=0))
json.dump(res, open(ROOT / 'data/limits_depthlaw.json', 'w'), indent=1)
