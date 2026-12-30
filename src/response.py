"""Response-function targets, data and schedules.

Conventions (design Section 1):
  X(t) = e^{iHt} X e^{-iHt}  (Heisenberg picture), E_t = e^{iHt}.
  Nested commutator J_1 = A_1, J_k = i [J_{k-1}, A_k]; A_1 is the innermost letter.
Targets (random ensemble, D = 4; H, A, B, C independent ka.herm_ensemble draws, eigenvalues uniform on [-1, 1]):
  "J3"  second-order response  J3 = i^2 [[C(t1+t2), B(t1)], A],   (t1, t2) = (1.0, 0.5)
  "lin" linear response        R1 = i [B(t), A],                    t = 1.5
Schedules (slot 1 first; input 0 = H, 1 = A, 2 = B, 3 = C; raw slots are the observables):
  J3  sandwich A, e^{-iHt1}, B, e^{-iHt2}, C, e^{iH(t1+t2)}, A  ->  sched [1,0,2,0,3,0,1], raw {1,2,3}
  lin           A, e^{-iHt}, B, e^{iHt}                          ->  sched [1,0,2,0],     raw {1,2}
Queries Q = 2 (n_edges K + n_raw): J3 at K = 11 -> 74, lin at K = 11 -> 48.
Exact construction (design 5.2): d = 4, bits b(v=0) = 1111110, b(v=1) = 0111111, phases (-1, +1), s = 4.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import scipy.linalg as sla
import beat as B
from beat import ka, torch

T1, T2, T_LIN = 1.0, 0.5, 1.5
SCHED = {"J3": ([1, 0, 2, 0, 3, 0, 1], {1, 2, 3}), "lin": ([1, 0, 2, 0], {1, 2})}
EDGE_TIMES = {"J3": [-T1, -T2, T1 + T2], "lin": [-T_LIN, T_LIN]}   # exact edge = e^{i t x} at these t (slot order)


def heis(X, QH, lH, t):
    U = ka.fnc(QH, lH, lambda x: torch.exp(1j * t * x))
    return U @ X @ U.mH


def comm_i(T, X):  # i [T, X]
    return 1j * (T @ X - X @ T)


def target(kind, ins):
    (H, QH, lH), (A, _, _), (Bm, _, _) = ins[:3]
    if kind == "lin":
        return comm_i(heis(Bm, QH, lH, T_LIN), A)
    C = ins[3][0]
    return comm_i(comm_i(heis(C, QH, lH, T1 + T2), heis(Bm, QH, lH, T1)), A)


def target_sandwich(ins):
    """J3 = 2 Herm([A, M]) with M = C(t1+t2) B(t1) = E_{t1+t2} C E_{-t2} B E_{-t1} (design 2.1)."""
    (H, QH, lH), (A, _, _), (Bm, _, _), (C, _, _) = ins
    E = lambda t: ka.fnc(QH, lH, lambda x: torch.exp(1j * t * x))
    M = E(T1 + T2) @ C @ E(-T2) @ Bm @ E(-T1)
    K = A @ M - M @ A
    return K + K.mH


def make(kind, n, g, D=4):
    nin = 4 if kind == "J3" else 3
    ins = [ka.eig(ka.herm_ensemble(n, D, g)) for _ in range(nin)]
    return ins, target(kind, ins)


def datasets(kind, D=4, ntr=2000, nte=300, nva=300):
    """Generator seed 11, draws in the order train, test, validation (as tune.py)."""
    g = torch.Generator().manual_seed(11)
    return make(kind, ntr, g, D), make(kind, nte, g, D), make(kind, nva, g, D)


def queries(kind, K):
    sched, raw = SCHED[kind]
    return 2 * sum(1 if v in raw else K for v in sched)


# ------------------------------------------------------------------ exact construction (design 5.1, 5.2)
def had(n):
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2); out = np.eye(1)
    for _ in range(n):
        out = np.kron(out, h)
    return out


def branch_unitaries(bits, zeta):
    """Copied from the scratch check checks3.py. bits[l][v] = apply bit of slot l in branch v;
    levels a*r + v (a = apply qubit, most significant, as in ka_gpu.Reg)."""
    r = len(zeta); n = int(np.log2(r)); d = 2 * r

    def Pi(bl):
        M = np.eye(d)
        for v in range(r):
            if bl[v]:
                M[[v, r + v]] = M[[r + v, v]]
        return M
    Hm = np.kron(np.eye(2), had(n)); Phi = np.kron(np.eye(2), np.diag(zeta))
    L = len(bits); Us = [Pi(bits[0]) @ Hm]
    for l in range(1, L):
        Us.append(Pi(bits[l]) @ Pi(bits[l - 1]))
    Us.append(Hm @ Phi @ Pi(bits[-1]))
    return Us


J3_BITS = [[1, 0], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1], [0, 1]]
J3_ZETA = [-1, 1]


def set_reg_unitaries(reg, Us):
    """Write unitaries U_0..U_L into ka.Reg, whose unitaries are matrix_exp(i (G + G^dag)/2): use the Hermitian log
    G = Z diag(arg T) Z^dag from the complex Schur form U = Z T Z^dag (T diagonal for a normal U)."""
    with torch.no_grad():
        for k, U in enumerate(Us):
            T, Z = sla.schur(np.asarray(U, dtype=complex), output="complex")
            G = Z @ np.diag(np.angle(np.diag(T))) @ Z.conj().T
            G = (G + G.conj().T) / 2
            reg.H[k, :, :, 0] = torch.as_tensor(G.real); reg.H[k, :, :, 1] = torch.as_tensor(G.imag)


class ExactEdge(torch.nn.Module):
    """edge(x) = e^{i t x}, so fnc(H) = e^{iHt}."""
    def __init__(s, t):
        super().__init__(); s.t = t

    def forward(s, lam):
        return torch.exp(1j * s.t * lam)


def identity_start(net, sched, raw):
    """Data-free start of couplings.identity_start (fit every edge to the constant 1, 800 Adam steps, lr 0.05),
    restricted to the edges that are used (the H slots); KAG also holds unused edges on raw slots."""
    es = [net.edges[k] for k, v in enumerate(sched) if v not in raw]
    xg = torch.linspace(-1, 1, 129, dtype=torch.float64)
    opt = torch.optim.Adam([q for e in es for q in e.parameters()], lr=0.05)
    for _ in range(800):
        loss = sum((e(xg) - 1).abs().square().mean() for e in es); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float(sum((e(xg) - 1).abs().square().mean() for e in es))


# ------------------------------------------------------------------ memory floor (design 4.5) on actual inputs
def schmidt_sv(fun, D):
    G = np.zeros((D, D, D, D), complex)
    for b in range(D):
        for c in range(D):
            Eb = np.zeros((D, D), complex); Eb[b, c] = 1; G[:, :, b, c] = fun(Eb)
    M = G.transpose(0, 2, 3, 1).reshape(D * D, D * D)
    return np.linalg.svd(M, compute_uv=False)


def memory_floor(kind, ins, ds=(1, 2, 4)):
    """Eckart-Young floor sqrt(sum_{k>d} s_k^2 / sum_k s_k^2) of the map (innermost observable) -> target,
    pooled over the given tuples (isotropic-X proxy, as in the design's checks4.py). Also returns the ranks."""
    n, D = ins[0][0].shape[0], ins[0][0].shape[-1]
    tot = np.zeros(len(ds)); den = 0.; ranks = []
    for b in range(n):
        H, A, Bm = ins[0][0][b].numpy(), ins[1][0][b].numpy(), ins[2][0][b].numpy()
        w, V = np.linalg.eigh(H); E = lambda t: (V * np.exp(1j * t * w)) @ V.conj().T
        hz = lambda X, t: E(t) @ X @ E(-t)
        ci = lambda T, X: 1j * (T @ X - X @ T)
        if kind == "J3":
            f = lambda X: ci(ci(hz(X, T1 + T2), hz(Bm, T1)), A)
        else:
            f = lambda X: ci(hz(X, T_LIN), A)
        s = schmidt_sv(f, D); s2 = s ** 2
        den += s2.sum(); tot += np.array([s2[d:].sum() for d in ds]); ranks.append(int((s > 1e-9 * s[0]).sum()))
    return {d: float(np.sqrt(t / den)) for d, t in zip(ds, tot)}, ranks
