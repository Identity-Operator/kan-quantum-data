"""Word read-out for structure-free chain models (2026-11-16), the chain counterpart of readout_words.py.
Model: cyclic schedule (1..m)^m of raw slots, register of d levels, F = sum_b a_b X_L^{b_L} ... X_1^{b_1}, Y = s Herm(F).
With raw slots the product of a pattern b depends only on the inputs it applies, in time order, so the block is
F = sum_w c_w w over words w, with c_w = s * sum_{b reading w} a_b. We compute c_w for every word that uses each input
once (the m! permutations) by a dynamic programme over the slots: psi_j is the register vector after the slots seen so
far with the first j letters of w applied; a slot that reads w_{j+1} may apply (P_1) or skip (P_0) it, any other slot
must be skipped. The output coefficient of w is y_w = (c_w + conj(c_rev(w)))/2, which is 1 for the 2^{m-1} words of
C_m and 0 for the other permutations when the model is exact. For each reversed pair of chain words we report how the
block splits its weight between the two words (one word per pair, as on the shorter schedule, or both).
Check: on test inputs, F rebuilt from the permutation words only is compared with the model's F and Herm(F).
Usage: python chain_readout.py SNAPSHOT [SNAPSHOT ...]   (data/snapshots/chain_scaling_m{m}_d{d}_s{seed}.pt)
"""
import sys, re, itertools, json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plainka_chain import chain_data, ROOT


def unitaries(H):
    G = torch.complex(H[..., 0], H[..., 1])
    return torch.linalg.matrix_exp(1j * (G + G.mH) / 2).numpy()


def chain_words(m):
    W = {(1,)}
    for k in range(2, m + 1):
        W = {x for w in W for x in (w + (k,), (k,) + w)}   # time order: w then k, or k then w
    return W


def word_coeff(U, s, sched, w, d):
    h = d // 2
    P1 = np.zeros(d); P1[h:] = 1; P0 = 1 - P1
    psi = [U[0][:, 0].astype(complex)] + [np.zeros(d, complex) for _ in w]
    for l, v in enumerate(sched):
        new = []
        for j in range(len(w) + 1):
            x = P0 * psi[j]
            if j > 0 and v == w[j - 1]:
                x = x + P1 * psi[j - 1]
            new.append(U[l + 1] @ x)
        psi = new
    return s * psi[len(w)][0]


def readout(path):
    m, d, seed = map(int, re.findall(r'm(\d+)_d(\d+)_s(\d+)', path)[0])
    sd = torch.load(path, map_location='cpu')
    U = unitaries(sd['H'].double()); s = float(sd['scale'])
    sched = [k + 1 for _ in range(m) for k in range(m)]
    C = chain_words(m)
    c = {w: word_coeff(U, s, sched, w, d) for w in itertools.permutations(range(1, m + 1))}
    y = {w: (c[w] + np.conj(c[tuple(reversed(w))])) / 2 for w in c}
    err_chain = max(abs(y[w] - 1) for w in C)
    err_other = max(abs(y[w]) for w in c if w not in C)
    pairs = {frozenset((w, tuple(reversed(w)))) for w in C}
    split = []
    for pr in pairs:
        a, b = sorted(pr)
        tot = abs(c[a]) + abs(c[b])
        split.append(max(abs(c[a]), abs(c[b])) / tot if tot > 0 else float('nan'))
    # rebuild check on test inputs: F from permutation words only, against the model's F
    D = 4 if m <= 4 else 8
    g = torch.Generator().manual_seed(11)
    chain_data(m, D, 2000, g); (te, Tte) = chain_data(m, D, 300, g)
    X = [te[k][0].numpy() for k in range(m)]                     # (n, D, D) per input
    n = X[0].shape[0]
    h = d // 2
    S = np.broadcast_to(U[0][:, 0][None, :, None, None] * np.eye(D)[None, None], (n, d, D, D)).copy()
    for l, v in enumerate(sched):
        S[:, h:] = np.einsum('nij,nhjk->nhik', X[v - 1], S[:, h:])
        S = np.einsum('ab,nbij->naij', U[l + 1], S)
    F = s * S[:, 0]
    Fw = np.zeros_like(F)
    for w, cw in c.items():
        P = np.broadcast_to(np.eye(D), (n, D, D)).copy()
        for k in w:
            P = np.einsum('nij,njk->nik', X[k - 1], P)
        Fw += cw * P
    herm = lambda M: (M + np.conj(np.swapaxes(M, -1, -2))) / 2
    rel = lambda A, B: float(np.linalg.norm(A - B) / np.linalg.norm(B))
    out = dict(model=Path(path).name, m=m, d=d, seed=seed, scale=abs(s),
               max_err_chain_words=float(err_chain), max_other_permutations=float(err_other),
               pair_split_max_share=dict(min=float(np.nanmin(split)), median=float(np.nanmedian(split)), max=float(np.nanmax(split))),
               F_rest_rel=rel(Fw, F), HermF_rest_rel=rel(herm(Fw), herm(F)),
               HermF_vs_target=rel(herm(F), Tte.numpy()))
    return out


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(json.dumps(readout(p)), flush=True)
