"""Two further baselines for the time-evolved observable e^{iAt}Be^{-iAt} at D = 4 (2026-10-24).
  vqc     generic variational circuit: the letters A^K B A^K of coherent QSP as uncontrolled walks W(.) on
          (signal qubit x data), with a LEARNED unitary on signal + data between letters.
            variant 'full' : a general 8x8 unitary per position, exp(iH) of a learned Hermitian H
            variant 'hea'  : hardware-efficient, per position RY, RZ on each of the 3 qubits, then a CNOT ring
          Output s * Herm(<0|V|0>). The learned unitaries act on the data basis, so the model is not
          basis-covariant and only defined at D = 4.
  qkan    plain KA network in the style of QKAN (Ivashkov et al., arXiv:2410.04435): real Chebyshev edges applied
          through eigenvalues (QSVT, cosine readout), LCU sum nodes, depth 0 or 1:
            Y = c0 + phi0(A) + psi0(B) + sum_q Phi_q( N_q / r_q ),  N_q = c_q + phi_q(A) + psi_q(B)
          Applications of the input oracles: (K0A + K0B) + sum_q K2_q (K1A_q + K1B_q); reported Q = 2 x applications
          (the convention of tune.py and coherent_qsp.allocation, applied to every model).
Same data as tune.py: torch.Generator().manual_seed(11), train 2000, test 300, validation 300.
Usage: python baselines2.py vqc VARIANT TARGET Q SEED LR [save]
       python baselines2.py qkan CONFIG TARGET Q SEED LR [save]      (CONFIG: see QKAN_CONFIGS)
       python baselines2.py floor                                     (Jordan floor on the test sets)
Results: data/baselines2.jsonl; snapshots: data/snapshots/b2_<target>_<variant>.npz
"""
import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beat as B
from beat import ka, torch, signal_data, append, np

SNAP = Path(__file__).resolve().parents[1] / "data/snapshots"
T_TRUE = dict(heis=ka.T_EV, ising=ka.T_STAR)


def data(target, D=4):
    g = torch.Generator().manual_seed(11)
    tr, Ttr = ka.make_data(target, 2, D, 2000, g); te, Tte = ka.make_data(target, 2, D, 300, g)
    va, Tva = ka.make_data(target, 2, D, 300, g)
    return (tr, Ttr), (te, Tte), (va, Tva)


# ---------------------------------------------------------------- generic variational circuit
def su2_layer(th):          # th (3 qubits, 2): RY(a) then RZ(b) on each qubit -> 8x8 kron
    mats = []
    for a, b in th:
        ry = torch.stack([torch.stack([torch.cos(a / 2), -torch.sin(a / 2)]), torch.stack([torch.sin(a / 2), torch.cos(a / 2)])]).to(ka.CD)
        rz = torch.diag(torch.stack([torch.exp(-0.5j * b.to(ka.CD)), torch.exp(0.5j * b.to(ka.CD))]))
        mats.append(rz @ ry)
    return torch.kron(torch.kron(mats[0], mats[1]), mats[2])


def cnot(c, t, n=3):
    P = torch.zeros(2 ** n, 2 ** n, dtype=ka.CD)
    for i in range(2 ** n):
        bits = [(i >> (n - 1 - k)) & 1 for k in range(n)]
        if bits[c]:
            bits[t] ^= 1
        j = sum(b << (n - 1 - k) for k, b in enumerate(bits))
        P[j, i] = 1
    return P


RING = None


class VQC(torch.nn.Module):
    def __init__(s, letters, variant, D=4):
        super().__init__(); s.letters, s.variant, s.D = letters, variant, D
        n = len(letters) + 1; dim = 2 * D
        if variant == "full":
            s.H = torch.nn.Parameter(0.3 * torch.randn(n, dim, dim, 2))
        else:
            s.th = torch.nn.Parameter(0.5 * torch.randn(n, 3, 2))
        s.scale = torch.nn.Parameter(torch.tensor(1.))

    def unitaries(s):
        global RING
        if s.variant == "full":
            G = torch.complex(s.H[..., 0], s.H[..., 1]); return torch.linalg.matrix_exp(1j * (G + G.mH) / 2)
        if RING is None:
            RING = cnot(2, 0) @ cnot(1, 2) @ cnot(0, 1)
        return torch.stack([RING @ su2_layer(t) for t in s.th])

    def forward(s, ins, idx):
        U = s.unitaries(); n, D = len(idx), s.D
        S = U[0][:, :D].expand(n, 2 * D, D)                 # V|0>_signal (x) I on the data, first column block
        W = [x[2][idx] for x in ins]
        for l, v in enumerate(s.letters):
            S = U[l + 1] @ (W[v] @ S)
        F = S[:, :D]
        return s.scale * (F + F.mH) / 2


# ---------------------------------------------------------------- QKAN-style plain KA network
QKAN_CONFIGS = {   # name: (K0A, K0B, [(K2, K1A, K1B), ...]); applications = K0A + K0B + sum K2 (K1A + K1B)
    46: {"d0_a": (11, 12, []), "d0_b": (19, 4, []),
         "d1_w1": (5, 2, [(2, 5, 3)]), "d1_w2": (2, 1, [(2, 4, 1), (2, 4, 1)]), "d1_k3": (4, 1, [(3, 4, 2)])},
    30: {"d0_a": (7, 8, []), "d1_w1": (2, 1, [(2, 4, 2)])},
}


def apps(cfg):
    k0a, k0b, outer = cfg
    return k0a + k0b + sum(k2 * (a + b) for k2, a, b in outer)


def cheb_apply(Q, lam, coef):              # real Chebyshev series through eigenvalues
    return ka.fnc(Q, lam, lambda x: (ka.cheb(x, len(coef) - 1) * coef).sum(-1).to(ka.CD))


def kappa(coef):                           # gamma * sup_{[-1,1]} |sum a_j T_j|, gamma = 2 for mixed parity
    x = torch.linspace(-1, 1, 2001, dtype=torch.float64)
    sup = float((ka.cheb(x, len(coef) - 1) * coef.detach()).sum(-1).abs().max())
    c = coef.detach(); odd, even = c[1::2].abs().sum() > 1e-12, c[0::2].abs().sum() > 1e-12
    return (2.0 if (odd and even) else 1.0) * sup


class QKAN(torch.nn.Module):
    def __init__(s, cfg):
        super().__init__(); s.cfg = cfg; k0a, k0b, outer = cfg
        s.c0 = torch.nn.Parameter(torch.zeros(()))
        s.p0a = torch.nn.Parameter(0.3 * torch.randn(k0a + 1)); s.p0b = torch.nn.Parameter(0.3 * torch.randn(k0b + 1))
        s.cq = torch.nn.Parameter(torch.zeros(len(outer)))
        s.pa = torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(a + 1)) for _, a, _ in outer])
        s.pb = torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(b + 1)) for _, _, b in outer])
        s.po = torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(k2 + 1)) for k2, _, _ in outer])

    def r(s, q):                                         # node bound r_q >= ||N_q|| (sum of |coefficients|)
        return s.cq[q].abs() + s.pa[q].abs().sum() + s.pb[q].abs().sum() + 1e-9

    def forward(s, ins, idx):
        (MA, QA, lA), (MB, QB, lB) = [(M[idx], Q[idx], l[idx]) for M, Q, l in ins]
        I = torch.eye(MA.shape[-1], dtype=ka.CD)
        Y = s.c0 * I + cheb_apply(QA, lA, s.p0a) + cheb_apply(QB, lB, s.p0b)
        for q in range(len(s.po)):
            N = s.cq[q] * I + cheb_apply(QA, lA, s.pa[q]) + cheb_apply(QB, lB, s.pb[q])
            N = (N + N.mH) / 2 / s.r(q)
            lam, V = torch.linalg.eigh(N)
            Y = Y + cheb_apply(V, lam.clamp(-1, 1), s.po[q])
        return Y

    def alpha(s):                                        # certified subnormalization, math doc cost rules
        a = abs(float(s.c0)) + kappa(s.p0a) + kappa(s.p0b)
        for q in range(len(s.po)):
            a += kappa(s.po[q])                          # outer edge acts on N_q / r_q, r_q >= alpha_N
        return a


# ---------------------------------------------------------------- runner
def run(kind, variant, target, Q, seed, lr, steps=4000, save=False, save_name=None):
    (tr, Ttr), (te, Tte), (va, Tva) = data(target)
    torch.manual_seed(seed)
    if kind == "vqc":
        K = (Q // 2 - 1) // 2; assert 2 * (2 * K + 1) == Q
        net = VQC([0] * K + [1] + [0] * K, variant); tr, te, va = signal_data(tr), signal_data(te), signal_data(va)
        cfg = dict(K=K, letters="A^K B A^K")
    else:
        cfgt = QKAN_CONFIGS[Q][variant]; assert 2 * apps(cfgt) <= Q, (cfgt, apps(cfgt))
        net = QKAN(cfgt); cfg = dict(K0A=cfgt[0], K0B=cfgt[1], outer=cfgt[2], applications=apps(cfgt))
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed); t0 = time.time()
    for _ in range(steps):
        idx = torch.randint(2000, (256,), generator=rng)
        loss = ka.loss_fn(net(tr, idx), Ttr[idx]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        Y = net(te, torch.arange(300)); err = ka.rel_err(Y, Tte); verr = ka.rel_err(net(va, torch.arange(300)), Tva)
        alpha = abs(float(net.scale)) if kind == "vqc" else net.alpha()
    rec = dict(baseline=kind, variant=variant, target=target, Q=Q, seed=seed, lr=lr, steps=steps, test_error=err,
               val_error=verr, alpha=alpha, n_params=sum(p.numel() for p in net.parameters()),
               seconds=time.time() - t0, config=cfg)
    append("baselines2.jsonl", rec)
    print(kind, variant, target, Q, seed, lr, f"val={100*verr:.4g}% test={100*err:.4g}% alpha={alpha:.3g} "
          f"params={rec['n_params']} {rec['seconds']:.0f}s", flush=True)
    if save:
        SNAP.mkdir(parents=True, exist_ok=True)
        np.savez(SNAP / (save_name or f"b2_{target}_{kind}_{variant}.npz"), Y=Y.numpy(), T=Tte.numpy(), err=err, alpha=alpha, lr=lr, seed=seed)
    return rec


def floor():
    """Plain KA outputs are real-coefficient sums of (w + w^dagger)/2 (reversal-symmetric words); the target's
    reversal is e^{-iAt}Be^{iAt}, so in the norm on word coefficients the best plain KA output is the symmetric
    part T_s = (T(t) + T(-t))/2 and the floor is ||T - T_s|| / ||T||. Evaluated here as matrices on the test set."""
    for target in ("heis", "ising"):
        _, (te, Tte), _ = data(target); t = T_TRUE[target]
        _, QA, lA = te[0]; Um = ka.fnc(QA, lA, lambda x: torch.exp(-1j * t * x))
        Tm = Um @ te[1][0] @ Um.mH
        Ts = (Tte + Tm) / 2
        rec = dict(baseline="jordan_floor", target=target, t=t, rel_antisymmetric_part=ka.rel_err(Ts, Tte))
        append("baselines2.jsonl", rec); print(rec, flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "floor":
        floor()
    else:
        run(a[0], a[1], a[2], int(a[3]), int(a[4]), float(a[5]), save=(len(a) > 6 and a[6] == "save"))
