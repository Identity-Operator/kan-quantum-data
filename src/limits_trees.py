"""Grouping trees and the multilinear part of the depth-h outputs W_h for the exact figures of the
limits section of the paper. The enumeration of trees and of their elements 1_T gives the exact ranks of Table tab:depthlaw. A tree on the inputs S gives the
element 1_T, the sum of the words that respect it (children in any order, Sym of the children's elements); the
multilinear part of W_h is spanned by the 1_T of the trees of height at most h (Proposition prop:trees).
Words are tuples of input indices 0..m-1; coefficient vectors are indexed by the m! permutations."""
import itertools
import numpy as np


def set_partitions(s):
    if not s:
        yield []; return
    f = s[0]
    for p in set_partitions(s[1:]):
        for i in range(len(p)):
            yield p[:i] + [[f] + p[i]] + p[i + 1:]
        yield [[f]] + p


_memo = {}


def elems(S):
    """dict height -> set of frozensets of words, one frozenset (the element 1_T) per tree on the inputs S."""
    if S in _memo:
        return _memo[S]
    out = {}
    if len(S) == 1:
        out = {0: {frozenset([S])}}
    else:
        for part in set_partitions(list(S)):
            if len(part) < 2:
                continue
            subs = [elems(tuple(sorted(b))) for b in part]
            choices = [[(h, ws) for h, st in d.items() for ws in st] for d in subs]
            for combo in itertools.product(*choices):
                h = 1 + max(c[0] for c in combo)
                words = set()
                for order in itertools.permutations(range(len(combo))):
                    for pieces in itertools.product(*[combo[o][1] for o in order]):
                        words.add(sum(pieces, ()))
                out.setdefault(h, set()).add(frozenset(words))
    _memo[S] = out
    return out


def tree_matrix(m, hmax):
    """Rows = 1_T for every tree on m inputs of height <= hmax, as 0/1 vectors over the m! words."""
    E = elems(tuple(range(m)))
    perms = list(itertools.permutations(range(m))); idx = {p: i for i, p in enumerate(perms)}
    rows = []
    for h in range(1, hmax + 1):
        for ws in E.get(h, ()):
            v = np.zeros(len(perms))
            for w in ws:
                v[idx[w]] = 1.0
            rows.append(v)
    return np.array(rows), perms, idx


def ntrees(m):
    return sum(len(s) for s in elems(tuple(range(m))).values())


def span_basis(M, tol=1e-9):
    """Orthonormal basis (columns) of the row space of M."""
    if len(M) == 0:
        return np.zeros((M.shape[1] if M.ndim == 2 else 0, 0))
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    r = int((s > tol * s[0]).sum())
    return Vt[:r].T


def rel_dist(v, Q):
    """Relative distance ||v - P v|| / ||v|| of v from the column span of the orthonormal Q."""
    pv = Q @ (Q.T @ v) if Q.shape[1] else np.zeros_like(v)
    return np.linalg.norm(v - pv) / np.linalg.norm(v), pv


def revsym_basis(perms, idx):
    """Orthonormal basis of the reversal-symmetric multilinear polynomials, one vector per pair {w, rev w}."""
    seen, cols = set(), []
    for w in perms:
        if w in seen:
            continue
        r = w[::-1]; seen |= {w, r}
        v = np.zeros(len(perms)); v[idx[w]] = 1; v[idx[r]] = 1
        cols.append(v / np.linalg.norm(v))
    return np.array(cols).T
