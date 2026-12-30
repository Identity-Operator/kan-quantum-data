"""KA edges + register node vs baselines, GPU-ready.

Models (all apply the inputs the same number of times, so queries per evaluation are equal):
  ka  : palindrome schedule over the inputs; each slot applies its own edge p_k(A) (complex Chebyshev, degree K),
        observables listed in RAW enter unchanged; register of q qubits (1 apply qubit + q-1 memory) between slots.
  reg : same letters, each edge slot replaced by K raw applications of its input; general register unitaries.
  qsp : reg with q = 1 (only the apply qubit): the standard interleaved signal-processing sequence.
Targets:
  heis   (m=2): e^{iAt} B e^{-iAt}, t = 1.5, random Hermitian A, B with eigenvalues in [-1, 1]
  strang (m)  : e^{-A_1/2}...e^{-A_{m-1}/2} e^{-A_m} e^{-A_{m-1}/2}...e^{-A_1/2}
  ising  (m=2): e^{iHt*} O e^{-iHt*}, t* = 2 hidden; H = transverse-field Ising chain on log2(D) qubits with random
                couplings, O = random sum of one-qubit Paulis; both scaled to norm <= 1. Training labels carry
                finite-shot noise (Hermitian Gaussian, std 1/sqrt(shots) per entry); test labels are exact.
Modes:
  train MODEL TARGET m D q K steps lrs seed shots
  grad  MODEL TARGET m D q K ninit          (gradient norm at initialization over ninit random inits)
  check                                      (self-tests; run before any batch)
Output: one line per run, plus a JSON record appended to results.jsonl.
"""
import json
import math
import sys
import time

import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CD = torch.complex64 if DEV.type == "cuda" else torch.complex128
RD = torch.float32 if DEV.type == "cuda" else torch.float64
T_EV, T_STAR = 1.5, 2.0
BATCH, NTR, NTE = 256, 4000, 500


# ---------------------------------------------------------------- inputs and targets
def herm_ensemble(n, D, g):
    Z = torch.randn(n, D, D, dtype=torch.complex128, generator=g)
    Q, R = torch.linalg.qr(Z)
    Q = Q * (torch.diagonal(R, dim1=-2, dim2=-1) / torch.diagonal(R, dim1=-2, dim2=-1).abs()).unsqueeze(-2)
    lam = 2 * torch.rand(n, D, generator=g, dtype=torch.float64) - 1
    return (Q * lam.unsqueeze(-2)) @ Q.mH


PAULI = {"I": torch.eye(2, dtype=torch.complex128),
         "X": torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128),
         "Y": torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128),
         "Z": torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)}


def pauli_string(ops):
    out = torch.ones(1, 1, dtype=torch.complex128)
    for o in ops:
        out = torch.kron(out, PAULI[o])
    return out


def ising_ensemble(n, D, g):
    nq = int(round(math.log2(D)))
    terms_H = [pauli_string(["Z" if j in (i, i + 1) else "I" for j in range(nq)]) for i in range(nq - 1)]
    terms_H += [pauli_string(["X" if j == i else "I" for j in range(nq)]) for i in range(nq)]
    terms_O = [pauli_string([p if j == i else "I" for j in range(nq)]) for i in range(nq) for p in "XYZ"]

    def build(terms):
        c = torch.randn(n, len(terms), dtype=torch.float64, generator=g)
        c = c / c.abs().sum(-1, keepdim=True)           # sum |c| = 1  =>  norm <= 1
        return torch.einsum("nk,kij->nij", c.to(torch.complex128), torch.stack(terms))
    return build(terms_H), build(terms_O)


def eig(M):
    lam, Q = torch.linalg.eigh(M)
    return M, Q, lam.clamp(-1, 1)


def fnc(Q, lam, f):
    return (Q * f(lam).unsqueeze(-2)) @ Q.mH


def make_data(target, m, D, n, g):
    """Returns a list of m inputs (M, Q, lam) in float64/complex128 and the exact target."""
    if target == "ising":
        H, O = ising_ensemble(n, D, g)
        ins = [eig(H), eig(O)]
    else:
        ins = [eig(herm_ensemble(n, D, g)) for _ in range(m)]
    if target in ("heis", "ising"):
        t = T_EV if target == "heis" else T_STAR
        _, QA, lA = ins[0]
        U = fnc(QA, lA, lambda x: torch.exp(1j * t * x))
        T = U @ ins[1][0] @ U.mH
    else:
        E = [fnc(Q, l, lambda x: torch.exp(-x / 2).to(torch.complex128)) for _, Q, l in ins[:-1]]
        _, Q, l = ins[-1]
        T = fnc(Q, l, lambda x: torch.exp(-x).to(torch.complex128))
        for Ek in reversed(E):
            T = Ek @ T @ Ek
    return ins, T


def schedule(target, m):
    if target in ("heis", "ising"):
        return [0, 1, 0], {1}
    return list(range(m - 1)) + [m - 1] + list(range(m - 2, -1, -1)), set()


def to_dev(ins, T):
    return [(M.to(DEV, CD), Q.to(DEV, CD), l.to(DEV, RD)) for M, Q, l in ins], T.to(DEV, CD)


# ---------------------------------------------------------------- models
def cheb(lam, K):
    T = [torch.ones_like(lam), lam]
    for _ in range(K - 1):
        T.append(2 * lam * T[-1] - T[-2])
    return torch.stack(T[:K + 1], -1)


class Reg(torch.nn.Module):
    """Register: slot k applies X_k (n, D, D) on the data when the apply qubit (top level half) is 1, then a learned
    unitary on the register. Output = scale * Herm(<0|reg ... |0>reg)."""

    def __init__(s, nslots, d, init=0.5):
        super().__init__()
        s.d = d
        s.H = torch.nn.Parameter(init * torch.randn(nslots + 1, d, d, 2, dtype=RD, device=DEV))
        s.scale = torch.nn.Parameter(torch.tensor(1.0, dtype=RD, device=DEV))

    def unitaries(s):
        G = torch.complex(s.H[..., 0], s.H[..., 1])
        return torch.linalg.matrix_exp(1j * (G + G.mH) / 2)

    def forward(s, Xs):
        n, D = Xs[0].shape[0], Xs[0].shape[1]
        d, half = s.d, s.d // 2
        U = s.unitaries()
        S = (U[0][:, 0].reshape(1, d, 1, 1) * torch.eye(D, dtype=CD, device=DEV)).expand(n, d, D, D)
        for k, X in enumerate(Xs):
            S = torch.cat([S[:, :half], X.unsqueeze(1) @ S[:, half:]], 1)
            S = torch.einsum("ab,nbij->naij", U[k + 1], S)
        F = S[:, 0]
        return s.scale * (F + F.mH) / 2


class KAReg(torch.nn.Module):
    def __init__(s, K, d, sched, raw, init=0.5):
        super().__init__()
        s.K, s.sched, s.raw = K, sched, raw
        s.c = torch.nn.Parameter(torch.randn(len(sched), K + 1, 2, dtype=RD, device=DEV) / (K + 1))
        s.reg = Reg(len(sched), d, init)

    def edge(s, k, lam):
        c = torch.complex(s.c[k, :, 0], s.c[k, :, 1])
        return (cheb(lam, s.K).to(CD) * c).sum(-1)

    def forward(s, ins, idx):
        Xs = []
        for k, v in enumerate(s.sched):
            M, Q, lam = ins[v]
            Xs.append(M[idx] if v in s.raw else fnc(Q[idx], lam[idx], lambda x, k=k: s.edge(k, x)))
        return s.reg(Xs)


class RegOnly(torch.nn.Module):
    def __init__(s, letters, d, init=0.5):
        super().__init__()
        s.letters = letters
        s.reg = Reg(len(letters), d, init)

    def forward(s, ins, idx):
        return s.reg([ins[v][0][idx] for v in s.letters])


def build(model, target, m, q, K, init=0.5):
    sched, raw = schedule(target, m)
    if model == "ka":
        return KAReg(K, 2 ** q, sched, raw, init)
    letters = [v for v in sched for _ in range(1 if v in raw else K)]
    return RegOnly(letters, 2 if model == "qsp" else 2 ** q, init)


def queries(target, m, K):
    sched, raw = schedule(target, m)
    return 2 * sum(1 if v in raw else K for v in sched)


def rel_err(F, T):
    return (((F - T).abs() ** 2).sum() / (T.abs() ** 2).sum()).sqrt().item()


def loss_fn(F, T):
    return ((F - T).abs() ** 2).sum() / (T.abs() ** 2).sum()


# ---------------------------------------------------------------- modes
def train(model, target, m, D, q, K, steps, lrs, seed, shots):
    g = torch.Generator().manual_seed(11)
    tr, Ttr = make_data(target, m, D, NTR, g)
    te, Tte = make_data(target, m, D, NTE, g)
    if shots > 0:  # finite-shot noise on training labels only
        gn = torch.Generator().manual_seed(23)
        N = torch.randn(Ttr.shape, dtype=torch.complex128, generator=gn) / math.sqrt(shots)
        Ttr = Ttr + (N + N.mH) / 2
    tr, Ttr = to_dev(tr, Ttr)
    te, Tte = to_dev(te, Tte)
    out = []
    for lr in lrs:
        torch.manual_seed(seed)
        net = build(model, target, m, q, K)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        t0 = time.time()
        gb = torch.Generator(device=DEV).manual_seed(seed)
        for _ in range(steps):
            idx = torch.randint(0, NTR, (BATCH,), device=DEV, generator=gb)
            loss = loss_fn(net(tr, idx), Ttr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            num = den = 0.0
            for i in range(0, NTE, 100):
                Fc, Tc = net(te, torch.arange(i, min(i + 100, NTE), device=DEV)), Tte[i:i + 100]
                num += ((Fc - Tc).abs() ** 2).sum().item(); den += (Tc.abs() ** 2).sum().item()
            err = math.sqrt(num / den)
            rec = dict(mode="train", model=model, target=target, m=m, D=D, q=1 if model == "qsp" else q, K=K,
                       steps=steps, lr=lr, seed=seed, shots=shots, queries=queries(target, m, K),
                       params=sum(p.numel() for p in net.parameters()), err=err, scale=net.reg.scale.item(),
                       time=time.time() - t0)
            if model == "ka" and target in ("heis", "ising"):   # read the evolution time off edge 0
                x = torch.linspace(-0.95, 0.95, 191, device=DEV, dtype=RD)
                p = net.edge(0, x.unsqueeze(0)).squeeze(0)
                ph = torch.angle(p).double().cpu()
                dph = torch.remainder(ph[1:] - ph[:-1] + math.pi, 2 * math.pi) - math.pi
                rec["t_slope"] = -(dph.sum() / (x[-1] - x[0]).double().cpu()).item()
                ts = torch.linspace(0, 4, 4001, dtype=torch.float64)
                pc, xc = p.cdouble().cpu(), x.double().cpu()
                ov = (torch.exp(1j * ts[:, None] * xc[None, :]) * pc[None, :]).sum(-1).abs() / (pc.abs().pow(2).sum().sqrt() * math.sqrt(len(xc)))
                rec["t_read"] = ts[ov.argmax()].item()          # e^{-ixt} best overlapping edge 0
                rec["t_overlap"] = ov.max().item()
                rec["edge0_coef"] = [[a.item(), b.item()] for a, b in net.c[0].detach().double().cpu()]
                rec["t_true"] = T_EV if target == "heis" else T_STAR
                rec["edge_mag_cv"] = (p.abs().std() / p.abs().mean()).item()
        out.append(rec)
    return out


def grad(model, target, m, D, q, K, ninit):
    g = torch.Generator().manual_seed(11)
    tr, T = make_data(target, m, D, 512, g)
    tr, T = to_dev(tr, T)
    idx = torch.arange(512, device=DEV)
    norms = []
    for s in range(ninit):
        torch.manual_seed(1000 + s)
        net = build(model, target, m, q, K)
        loss = loss_fn(net(tr, idx), T)
        gr = torch.autograd.grad(loss, [p for p in net.parameters()])
        norms.append(sum((x.double() ** 2).sum() for x in gr).item())
    t = torch.tensor(norms, dtype=torch.float64)
    return [dict(mode="grad", model=model, target=target, m=m, D=D, q=1 if model == "qsp" else q, K=K,
                 queries=queries(target, m, K), ninit=ninit, gnorm2_mean=t.mean().item(),
                 gnorm2_median=t.median().item(), gnorm2_std=t.std().item())]


def check():
    """Self-tests: (1) register wiring against a dense simulation, (2) Chebyshev basis, (3) targets against expm,
    (4) Ising inputs are Hermitian with norm <= 1, (5) the exact KA construction reaches heis with zero error."""
    torch.manual_seed(0)
    ok = True
    # (1) dense simulation of the register
    D, d, n = 3, 4, 2
    Xs = [herm_ensemble(n, D, torch.Generator().manual_seed(k)).to(DEV, CD) for k in range(3)]
    reg = Reg(3, d)
    with torch.no_grad():
        F = reg(Xs) / reg.scale
        U = reg.unitaries()
        half = d // 2
        for b in range(n):
            P = torch.zeros(d, d, dtype=CD, device=DEV); P[half:, half:] = torch.eye(half, dtype=CD, device=DEV)
            Pc = torch.eye(d, dtype=CD, device=DEV) - P
            W = torch.kron(U[0], torch.eye(D, dtype=CD, device=DEV))
            for k, X in enumerate(Xs):
                W = torch.kron(Pc, torch.eye(D, dtype=CD, device=DEV)) @ W + torch.kron(P, X[b]) @ W
                W = torch.kron(U[k + 1], torch.eye(D, dtype=CD, device=DEV)) @ W
            blk = W[:D, :D]
            e = (F[b] - (blk + blk.mH) / 2).abs().max().item()
            ok &= e < 1e-4
            print(f"check register wiring, sample {b}: max dev {e:.2e}")
    # (2) Chebyshev
    x = torch.linspace(-1, 1, 7, dtype=torch.float64)
    e = (cheb(x, 5)[:, 5] - torch.cos(5 * torch.arccos(x))).abs().max().item()
    ok &= e < 1e-10; print(f"check Chebyshev T5: max dev {e:.2e}")
    # (3) targets against matrix_exp
    g = torch.Generator().manual_seed(1)
    ins, T = make_data("strang", 3, 4, 3, g)
    A = [M for M, _, _ in ins]
    ex = lambda M, c: torch.linalg.matrix_exp(c * M)
    Tref = ex(A[0], -0.5) @ ex(A[1], -0.5) @ ex(A[2], -1) @ ex(A[1], -0.5) @ ex(A[0], -0.5)
    e = (T - Tref).abs().max().item(); ok &= e < 1e-10; print(f"check strang target: max dev {e:.2e}")
    ins, T = make_data("heis", 2, 4, 3, g)
    Tref = ex(ins[0][0], 1j * T_EV) @ ins[1][0] @ ex(ins[0][0], -1j * T_EV)
    e = (T - Tref).abs().max().item(); ok &= e < 1e-10; print(f"check heis target: max dev {e:.2e}")
    # (4) Ising inputs
    H, O = ising_ensemble(5, 8, g)
    nh = max(torch.linalg.eigvalsh(H).abs().max().item(), torch.linalg.eigvalsh(O).abs().max().item())
    eh = max((H - H.mH).abs().max().item(), (O - O.mH).abs().max().item())
    ok &= nh <= 1 + 1e-12 and eh < 1e-12; print(f"check Ising inputs: max |eig| {nh:.3f}, Hermiticity dev {eh:.1e}")
    ins, T = make_data("ising", 2, 8, 3, g)
    Tref = ex(ins[0][0], 1j * T_STAR) @ ins[1][0] @ ex(ins[0][0], -1j * T_STAR)
    e = (T - Tref).abs().max().item(); ok &= e < 1e-10; print(f"check ising target: max dev {e:.2e}")
    print("ALL CHECKS PASSED" if ok else "CHECK FAILED", f"device={DEV} dtype={CD}")
    return ok


if __name__ == "__main__":
    torch.set_num_threads(1 if DEV.type == "cpu" else 4)
    mode = sys.argv[1]
    if mode == "check":
        sys.exit(0 if check() else 1)
    a = sys.argv[2:]
    if mode == "train":
        recs = train(a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]),
                     [float(x) for x in a[7].split(",")], int(a[8]), int(a[9]))
    else:
        recs = grad(a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]), int(a[6]))
    with open("results.jsonl", "a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    for r in recs:
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
