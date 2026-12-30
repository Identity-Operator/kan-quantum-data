"""Can KA + register beat coherent SU(2) QSP at equal queries AND comparable certified alpha?
Models (all on make_data seed 11, 2000/300, D=4, register d=4, 4000 Adam steps, cosine, batch 256):
  su2   coherent SU(2) QSP (coherent_qsp.CoherentQSP), alpha = |s|
  cheb  KA + register, Chebyshev edges degree K (ka_gpu.KAReg); K queries per edge
  gqsp  KA + register, GQSP edges: P(z) = <0|R_K D(z) ... D(z) R_0|0>, D(z)=diag(z,1), z = e^{i arccos x}
        (eigenvalue of the qubitized walk W(A)); the walk-ancilla |0> block gives p(x) = (P(z)+P(1/z))/2
        = sum_j a_j T_j(x). K controlled-W queries per edge, no parity constraint, |P| <= 1.
  qsp1  KA + register, single W-convention QSP edge (ka_qsp_edges.QSPEdge), parity K, K queries
  pen   cheb + penalty lam * alpha_gqsp^2 (lam fixed = 1e-3)
Certificate for cheb/gqsp/pen (same formula, K queries per edge, GQSP compilation):
  alpha = |s| * prod_l max(1, sup_theta |sum_j a_lj e^{i j theta}|)   (a_l = Chebyshev coefficients of edge l)
  also reported: alpha_L1 = |s| prod max(1, sum|a|) (old), alpha_sup = |s| prod sup_x |p_l| (2K-query symmetric GQSP).
Usage: python beat.py TARGET MODEL Q SEED LR
"""
import sys, time, math
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import *
from coherent_qsp import CoherentQSP, signal_data
import ka_qsp_edges as E

NG = 8192
TH = torch.linspace(0, 2 * math.pi, NG + 1, dtype=torch.float64)[:-1]
XG = torch.cos(torch.linspace(0, math.pi, 4097, dtype=torch.float64))


def circ_sup(a):  # a (K+1,) complex -> sup over unit circle of |sum a_j z^j|
    z = torch.exp(1j * TH[:, None] * torch.arange(a.shape[-1], dtype=torch.float64))
    return (z @ a).abs().max()


class GQSPEdge(torch.nn.Module):
    """offset m: the first m of the K queries are c_1-W^dagger = z^{-1} (c_0-W), so the edge Laurent polynomial is
    z^{-m} R(z) and p(x) = (z^{-m} R(z) + z^m R(1/z)) / 2; degree max(m, K-m) in x, still K queries, |R| <= 1."""
    def __init__(s, K, m=0, plus=False):
        super().__init__(); s.K, s.m, s.plus = K, m, plus
        s.ang = torch.nn.Parameter(0.3 * torch.randn(K + 1, 3))

    def P(s, z):  # z (...,) complex on unit circle
        R = E.su2(s.ang[:, 0].to(ka.CD), s.ang[:, 1].to(ka.CD), s.ang[:, 2].to(ka.CD))
        v = R[0][:, 0].expand(*z.shape, 2)
        for k in range(1, s.K + 1):
            v = torch.stack([z * v[..., 0], v[..., 1]], -1)
            v = (R[k] @ v.unsqueeze(-1)).squeeze(-1)
        return v[..., 0]

    def forward(s, lam):
        z = torch.complex(lam, torch.sqrt((1 - lam ** 2).clamp(min=0)))
        zc = z.conj()
        if s.plus:  # walk ancilla in |+>: W acts as e^{i arccos A}, edge = z^{-m} R(z), any frequencies in [-m, K-m]
            return zc ** s.m * s.P(z)
        return 0.5 * (zc ** s.m * s.P(z) + z ** s.m * s.P(zc))

    def rcoeffs(s):  # r_j, j = 0..K, of R(z) = P(z), from FFT on roots of unity
        N = 4 * (s.K + 1)
        w = torch.exp(2j * math.pi * torch.arange(N, dtype=torch.float64) / N)
        return (torch.fft.fft(s.P(w)) / N)[: s.K + 1]

    def coeffs(s):  # Chebyshev coefficients of p (offset 0 only; offset edges are certified by sup|R|)
        assert s.m == 0
        return s.rcoeffs()


class KAG(torch.nn.Module):
    def __init__(s, K, sched, raw, kind):
        super().__init__(); s.sched, s.raw = sched, raw
        s.edges = torch.nn.ModuleList([(GQSPEdge(K, K // 2 if kind in ("gqspm", "gqspp") else 0, kind == "gqspp")
                                         if kind.startswith("gqsp")
                                        else E.QSPEdge(K)) for _ in sched])
        s.reg = ka.Reg(len(sched), 4)

    def forward(s, ins, idx):
        return s.reg([ins[v][0][idx] if v in s.raw else ka.fnc(ins[v][1][idx], ins[v][2][idx], s.edges[k])
                      for k, v in enumerate(s.sched)])


def edge_coeffs(net):
    if isinstance(net, ka.KAReg):
        c = torch.complex(net.c[..., 0], net.c[..., 1])
        return [c[l] for l, v in enumerate(net.sched) if v not in net.raw]
    return [net.edges[l].coeffs() for l, v in enumerate(net.sched) if v not in net.raw]


def alpha_gqsp(net):
    a = net.reg.scale.abs()
    for c in edge_coeffs(net):
        a = a * circ_sup(c)
    return a


def certs(net, model):
    s = abs(float(net.reg.scale if hasattr(net, "reg") else net.scale))
    if model in ("su2", "qsp1"):
        return dict(alpha=s)
    if model in ("gqspm", "gqspp"):  # each slot P0(x)I + P1(x)p(A) is exactly a block of a unitary (|R| <= 1): alpha = |s|
        bg = [float(circ_sup(net.edges[l].rcoeffs())) for l, v in enumerate(net.sched) if v not in net.raw]
        return dict(alpha=s, alpha_old=s * np.prod(bg), beta_gqsp=bg, scale=s)
    cs = edge_coeffs(net)
    T = ka.cheb(XG, max(len(c) for c in cs) - 1).to(ka.CD)
    bg = [float(circ_sup(c)) for c in cs]
    bl = [max(1., float(c.abs().sum())) for c in cs]
    bs = [float((T[:, :len(c)] @ c).abs().max()) for c in cs]
    # the skip branch of a slot is I, so a slot cannot be shrunk below 1: beta_l = max(1, .) (audit_s3 G1, 2026-10-23)
    return dict(alpha=s * np.prod([max(1., x) for x in bg]), alpha_old=s * np.prod(bg), alpha_L1=s * np.prod(bl),
                alpha_sup2K=s * np.prod([max(1., x) for x in bs]),
                beta_gqsp=bg, beta_L1=bl, sup_p=bs, scale=s)


def run(target, model, Q, seed, lr, lam=1e-3, steps=4000):
    m = 3 if target == "strang" else 2; D = 4
    g = torch.Generator().manual_seed(11)
    tr, Ttr = ka.make_data(target, m, D, 2000, g); te, Tte = ka.make_data(target, m, D, 300, g)
    sched, raw = ka.schedule(target, m)
    nfree = len(sched) - len(raw); K = (Q // 2 - len(raw)) // nfree
    assert 2 * (nfree * K + len(raw)) == Q
    torch.manual_seed(seed)
    if model == "su2":
        L = [v for v in sched for _ in range(1 if v in raw else K)]
        net = CoherentQSP(L, "su2"); tr = signal_data(tr); te = signal_data(te)
    elif model in ("cheb", "pen"):
        net = ka.KAReg(K, 4, sched, raw)
    else:
        net = KAG(K, sched, raw, model)
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed); t0 = time.time()
    for _ in range(steps):
        idx = torch.randint(2000, (256,), generator=rng)
        loss = ka.loss_fn(net(tr, idx), Ttr[idx])
        if model == "pen":
            loss = loss + lam * alpha_gqsp(net) ** 2
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        err = ka.rel_err(net(te, torch.arange(300)), Tte)
        rec = dict(target=target, model=model, queries=Q, K=K, seed=seed, lr=lr, steps=steps,
                   test_error=err, **certs(net, model), seconds=time.time() - t0)
    append("beat_results.jsonl", rec)
    print(target, model, Q, seed, lr, f"err={100*err:.4g}% alpha={rec['alpha']:.3g}", flush=True)


def check():
    torch.manual_seed(3)
    # (1) GQSP edge: dense simulation with the walk W(A) = [[A, iS],[iS, A]] and a controlled-W GQSP qubit
    ins, _ = ka.make_data("heis", 2, 4, 3, torch.Generator().manual_seed(5))
    M, Q_, lam = ins[0]; e = GQSPEdge(5)
    with torch.no_grad():
        S = ka.fnc(Q_, lam, lambda x: (1 - x * x).clamp_min(0).sqrt().to(ka.CD))
        R = E.su2(e.ang[:, 0].to(ka.CD), e.ang[:, 1].to(ka.CD), e.ang[:, 2].to(ka.CD))
        I4, I8 = torch.eye(4, dtype=ka.CD), torch.eye(8, dtype=ka.CD)
        err = 0.
        for b in range(3):
            W = torch.cat([torch.cat([M[b], 1j * S[b]], 1), torch.cat([1j * S[b], M[b]], 1)], 0)
            cW = torch.block_diag(W, I8)  # GQSP qubit |0> -> apply W, |1> -> identity
            V = torch.kron(R[0], I8)
            for k in range(1, 6):
                V = torch.kron(R[k], I8) @ cW @ V
            err = max(err, float((V[:4, :4] - ka.fnc(Q_[b], lam[b], e)).abs().max()))
        print(f"GQSP edge dense check: {err:.2e}"); assert err < 1e-12
        a = e.coeffs(); p_cheb = ka.cheb(XG, 5).to(ka.CD) @ a
        err2 = float((p_cheb - e(XG)).abs().max()); print(f"GQSP coeffs vs edge: {err2:.2e}"); assert err2 < 1e-12
        sup = float(circ_sup(a)); print(f"sup|P| on circle (must be <=1): {sup:.6f}"); assert sup <= 1 + 1e-12
    # (1b) offset GQSP edge: m of the controlled-W letters replaced by c_1-W^dagger (|0>: I, |1>: W^dagger)
    e = GQSPEdge(7, 3)
    with torch.no_grad():
        R = E.su2(e.ang[:, 0].to(ka.CD), e.ang[:, 1].to(ka.CD), e.ang[:, 2].to(ka.CD))
        err = 0.
        for b in range(3):
            W = torch.cat([torch.cat([M[b], 1j * S[b]], 1), torch.cat([1j * S[b], M[b]], 1)], 0)
            cW, cWd = torch.block_diag(W, I8), torch.block_diag(I8, W.mH)
            V = torch.kron(R[0], I8)
            for k in range(1, 8):
                V = torch.kron(R[k], I8) @ (cWd if k <= 3 else cW) @ V
            err = max(err, float((V[:4, :4] - ka.fnc(Q_[b], lam[b], e)).abs().max()))
        print(f"offset GQSP edge dense check (7 queries, 3 of them c-W^dagger): {err:.2e}"); assert err < 1e-12
        print(f"offset edge sup|p| on [-1,1] grid: {float(e(XG).abs().max()):.6f} (<= 1)")
    # (1c) |+>-projected offset GQSP edge
    e = GQSPEdge(7, 3, True)
    with torch.no_grad():
        R = E.su2(e.ang[:, 0].to(ka.CD), e.ang[:, 1].to(ka.CD), e.ang[:, 2].to(ka.CD))
        Pp = torch.cat([torch.kron(torch.tensor([[1.], [1.]], dtype=ka.CD) / 2 ** .5, I4),
                        torch.zeros(8, 4, dtype=ka.CD)], 0)  # |0>_gqsp |+>_walk (x) I
        err = 0.
        for b in range(3):
            W = torch.cat([torch.cat([M[b], 1j * S[b]], 1), torch.cat([1j * S[b], M[b]], 1)], 0)
            cW, cWd = torch.block_diag(W, I8), torch.block_diag(I8, W.mH)
            V = torch.kron(R[0], I8)
            for k in range(1, 8):
                V = torch.kron(R[k], I8) @ (cWd if k <= 3 else cW) @ V
            err = max(err, float((Pp.mH @ V @ Pp - ka.fnc(Q_[b], lam[b], e)).abs().max()))
        print(f"|+> offset GQSP edge dense check: {err:.2e}"); assert err < 1e-12
    # (2) circle sup on a grid vs refined local maximization, random coefficients
    for K in (4, 7, 11):
        c = torch.randn(K + 1, dtype=ka.CD)
        g = float(circ_sup(c))
        th = TH[(torch.exp(1j * TH[:, None] * torch.arange(K + 1, dtype=torch.float64)) @ c).abs().argmax()]
        fine = torch.linspace(float(th) - 1e-3, float(th) + 1e-3, 200001, dtype=torch.float64)
        f = float((torch.exp(1j * fine[:, None] * torch.arange(K + 1, dtype=torch.float64)) @ c).abs().max())
        print(f"K={K}: grid sup {g:.8f}, refined {f:.8f}, L1 {float(c.abs().sum()):.4f}"); assert f - g < 1e-6 * f
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        run(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]),
            lam=float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3, steps=int(sys.argv[7]) if len(sys.argv) > 7 else 4000)
