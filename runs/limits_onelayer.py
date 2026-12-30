"""Exact computations for the one-layer figure of the limits section of the paper. No training.
(1) The number of run profiles of two-letter words of length L, which is the dimension of the one-layer outputs of
    length L (Theorem thm:onelayer, Corollary cor:onelayer-gap), against the reversal-symmetric count and 2^L.
(2) The run-order target g = (AABAB + BABAA) - (ABAAB + BAABA). At the level of words it is orthogonal to every
    one-layer output. On matrices we compute the best one-layer output exactly, as the least-squares projection of g
    onto the span of the one-layer basis Sym(M) (multisets M of tiles A^k, B^k of total degree <= cap, plus I), with
    real coefficients, fitted on training pairs and evaluated on held-out pairs.
(3) A depth-two network that makes g exactly, built (not trained) from Jordan products of one-layer outputs,
    X o Y = ((X+Y)^2 - X^2 - Y^2)/2, each a depth-two operation.
Writes data/limits_onelayer.json."""
import itertools, json, pathlib
from itertools import groupby
import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / 'data/limits_onelayer.json'
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- (1) counts
def run_profiles(L, m=2):
    prof = set()
    for w in itertools.product(range(m), repeat=L):
        runs = [(k, len(list(g))) for k, g in groupby(w)]
        prof.add(tuple(tuple(sorted(n for k, n in runs if k == i)) for i in range(m)))
    return len(prof)


def revsym(L):
    return (2 ** L + 2 ** ((L + 1) // 2)) // 2


# ---------------------------------------------------------------- word algebra (two letters, A = 0, B = 1)
def multisets(cap):
    """All multisets of tiles (letter, power), power >= 1, of total degree between 1 and cap, as sorted tuples."""
    tiles = [(l, k) for l in (0, 1) for k in range(1, cap + 1)]
    out = []
    def rec(start, deg, cur):
        if cur:
            out.append(tuple(cur))
        for i in range(start, len(tiles)):
            if deg + tiles[i][1] <= cap:
                rec(i, deg + tiles[i][1], cur + [tiles[i]])
    rec(0, 0, [])
    return out


def sequences(M):
    return set(itertools.permutations(M))


def sym_words(M):
    """Sym(M) as a dict word -> coefficient (distinct sequences counted once, equal words added)."""
    d = {}
    for seq in sequences(M):
        w = sum(((l,) * k for l, k in seq), ())
        d[w] = d.get(w, 0) + 1
    return d


def jprod(x, y):
    d = {}
    for a, ca in x.items():
        for b, cb in y.items():
            for w in (a + b, b + a):
                d[w] = d.get(w, 0) + 0.5 * ca * cb
    return d


def content(w):
    return (w.count(0), w.count(1))


# ---------------------------------------------------------------- matrices
def herm_contraction(D, n):
    """n random Hermitian D x D matrices with eigenvalues uniform on [-1, 1] and Haar eigenvectors."""
    Z = rng.normal(size=(n, D, D)) + 1j * rng.normal(size=(n, D, D))
    Qm, R = np.linalg.qr(Z)
    ph = np.diagonal(R, axis1=1, axis2=2); Qm = Qm * (ph / np.abs(ph))[:, None, :]
    lam = rng.uniform(-1, 1, size=(n, D))
    return np.einsum('nij,nj,nkj->nik', Qm, lam, Qm.conj())


def word_mat(w, P):
    """Evaluate the word w (tuple of 0/1) on the batch of power tables P[letter][k] (n, D, D)."""
    n, D = P[0][1].shape[0], P[0][1].shape[1]
    out = np.broadcast_to(np.eye(D), (n, D, D)).astype(complex)
    for l, g in groupby(w):
        out = out @ P[l][len(list(g))]
    return out


def powers(A, kmax):
    P = {1: A}
    for k in range(2, kmax + 1):
        P[k] = P[k - 1] @ A
    return P


def poly_mat(d, P):
    return sum(c * word_mat(w, P) for w, c in d.items())


G = {(0, 0, 1, 0, 1): 1, (1, 0, 1, 0, 0): 1, (0, 1, 0, 0, 1): -1, (1, 0, 0, 1, 0): -1}   # AABAB+BABAA-ABAAB-BAABA


def rel_err(Y, T):
    return float(np.sqrt((np.abs(Y - T) ** 2).sum() / (np.abs(T) ** 2).sum()))


def _design(basis, D, n, cap):
    A, B = herm_contraction(D, n), herm_contraction(D, n)
    P = [powers(A, cap), powers(B, cap)]
    I = np.broadcast_to(np.eye(D), (n, D, D)).astype(complex)
    X = np.stack([I if b == {(): 1} else poly_mat(b, P) for b in basis], -1).reshape(n * D * D, -1)
    return X, poly_mat(G, P).reshape(-1)


def onelayer_floor(D, cap, ntr, nte, batch=100):
    """Best real combination of the one-layer basis, from the normal equations accumulated over ntr training pairs
    (Gram = Re X^dagger X, rhs = Re X^dagger g), then its error on nte held-out pairs."""
    basis = [{(): 1}] + [sym_words(M) for M in multisets(cap)]
    nb = len(basis); Gm = np.zeros((nb, nb)); h = np.zeros(nb); tt = 0.0
    for k in range(0, ntr, batch):
        X, T = _design(basis, D, min(batch, ntr - k), cap)
        Gm += (X.conj().T @ X).real; h += (X.conj().T @ T).real; tt += (np.abs(T) ** 2).sum()
    w, V = np.linalg.eigh(Gm); keep = w > w.max() * 1e-13
    c = V[:, keep] @ ((V[:, keep].T @ h) / w[keep])
    train = float(np.sqrt(max(tt - 2 * c @ h + c @ Gm @ c, 0) / tt))
    num = den = 0.0
    for k in range(0, nte, batch):
        X, T = _design(basis, D, min(batch, nte - k), cap)
        num += (np.abs(X @ c - T) ** 2).sum(); den += (np.abs(T) ** 2).sum()
    return dict(D=D, cap=cap, nbasis=nb, ntrain=ntr, ntest=nte, train=train, test=float(np.sqrt(num / den)))


# ---------------------------------------------------------------- (3) depth two, built
def depth_two():
    target_c = (3, 2)
    Ms = multisets(5)
    W1 = [sym_words(M) for M in Ms]
    W1 = [x for x in W1 if all(content(w)[0] <= 3 and content(w)[1] <= 2 for w in x)]
    words = sorted({w for w in itertools.permutations((0, 0, 0, 1, 1))})
    cand, recipe = [], []
    for i, x in enumerate(W1):
        cx = content(next(iter(x)))
        if cx == target_c:
            cand.append(x); recipe.append(('one-layer', i, None))
        for j in range(i, len(W1)):
            y = W1[j]; cy = content(next(iter(y)))
            if (cx[0] + cy[0], cx[1] + cy[1]) == target_c:
                cand.append(jprod(x, y)); recipe.append(('jordan', i, j))
    V = np.array([[d.get(w, 0) for w in words] for d in cand]).T
    g = np.array([G.get(w, 0) for w in words], float)
    coef, *_ = np.linalg.lstsq(V, g, rcond=None)
    word_res = float(np.linalg.norm(V @ coef - g) / np.linalg.norm(g))
    # evaluate the built network on matrices, each Jordan product made from squares of level-one nodes
    out = {}
    for D in (2, 4, 8, 16):
        n = 200
        A, B = herm_contraction(D, n), herm_contraction(D, n)
        P = [powers(A, 5), powers(B, 5)]
        mats = [poly_mat(x, P) for x in W1]
        Y = np.zeros((n, D, D), complex)
        for cf, (kind, i, j) in zip(coef, recipe):
            if abs(cf) < 1e-12:
                continue
            if kind == 'one-layer':
                Y += cf * mats[i]
            else:
                X1, Y1 = mats[i], mats[j]; S = X1 + Y1
                Y += cf * 0.5 * (S @ S - X1 @ X1 - Y1 @ Y1)
        out[D] = rel_err(Y, poly_mat(G, P))
    nz = int((np.abs(coef) > 1e-12).sum())
    return dict(word_residual=word_res, matrix_error=out, terms=nz, ncand=len(cand))


if __name__ == '__main__':
    res = {}
    res['L'] = list(range(1, 17))
    res['onelayer'] = [run_profiles(L) for L in res['L']]
    res['revsym'] = [revsym(L) for L in res['L']]
    res['all'] = [2 ** L for L in res['L']]
    print('L', res['L']); print('one layer', res['onelayer']); print('revsym', res['revsym'])
    # word-level check that every one-layer basis element gives g zero overlap
    ov = max(abs(sum(sym_words(M).get(w, 0) * c for w, c in G.items())) for M in multisets(7))
    print('max word-level overlap of g with the one-layer basis (cap 7):', ov)
    res['word_overlap'] = ov
    fl = []
    for D, ntr, nte in ((2, 40000, 10000), (4, 12000, 4000), (8, 4000, 2000), (16, 1500, 1000)):
        for cap in (5, 7):
            r = onelayer_floor(D, cap, ntr, nte); print(r); fl.append(r)
    res['floors'] = fl
    d2 = depth_two(); print('depth two', d2); res['depth_two'] = d2
    json.dump(res, open(OUT, 'w'), indent=1)
