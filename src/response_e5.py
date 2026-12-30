"""E5 of the response-function design: memory against queries for J3 (exact labels, random ensemble, D = 4).

Schedules (slot 1 acts first; input 0 = H, 1 = A, 2 = B, 3 = C; raw slots are the observables):
  sandwich (d = 4): A, E_{-t1}, B, E_{-t2}, C, E_{t1+t2}, A                     sched [1,0,2,0,3,0,1]
  doubled  (d = 2): [A, E_{-t1}, B, E_{-t2}, C, E_{t1+t2}] then [E_{-t1}, B, E_{-t2}, C, E_{t1+t2}, A]
                                                                                 sched [1,0,2,0,3,0, 0,2,0,3,0,1]
  E_t = e^{iHt}. Block 1 gives M A and block 2 gives A M, with M = C(t1+t2) B(t1) = E_{t1+t2} C E_{-t2} B E_{-t1}.
Doubled construction (design 5.5): d = 2, U_0 = Had, U_6 = X, U_12 = Had diag(-1, +1), identities elsewhere,
  so F = (A M - M A) / 2 and s = 4 gives 4 Herm(F) = 2 Herm([A, M]) = J3; certified alpha = |s| = 4.
Queries Q = 2 (n_edges K + n_raw): sandwich 2 (3K + 4), doubled 2 (6K + 6).
Modes:
  python response_e5.py check
  python response_e5.py train SCHED D K [INIT] [LR] [STEPS]      SCHED: sandwich | doubled;  INIT: random | identity
Same data and settings as E1 (response.datasets("J3"), generator seed 11, 2000/300/300; Adam lr 0.03, cosine,
4000 steps, batch 256, seed 0). Results appended to data/response_e5.jsonl; test predictions saved to
data/response_e5_pred_<sched>_d<D>_K<K>_<init>.npz.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import response as R
from beat import ka, torch, KAG, certs, append
from common import save, OUT

SCHEDS = {
    "sandwich": ([1, 0, 2, 0, 3, 0, 1], {1, 2, 3}, [-R.T1, -R.T2, R.T1 + R.T2]),
    "doubled": ([1, 0, 2, 0, 3, 0, 0, 2, 0, 3, 0, 1], {1, 2, 3},
                [-R.T1, -R.T2, R.T1 + R.T2, -R.T1, -R.T2, R.T1 + R.T2]),
}


def queries(name, K):
    sched, raw, _ = SCHEDS[name]
    return 2 * sum(1 if v in raw else K for v in sched)


def doubled_unitaries():
    Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2); X = np.array([[0, 1], [1, 0]]); I = np.eye(2)
    Us = [I] * 13
    Us[0] = Hd; Us[6] = X; Us[12] = Hd @ np.diag([-1, 1])
    return Us


def check():
    out = {}
    (tr, Ttr), (te, Tte), (va, Tva) = R.datasets("J3")
    sched, raw, times = SCHEDS["doubled"]
    torch.manual_seed(0)
    net = KAG(5, sched, raw, "gqspp"); net.reg = ka.Reg(len(sched), 2)
    Us = doubled_unitaries()
    R.set_reg_unitaries(net.reg, Us)
    ts = iter(times)
    net.edges = torch.nn.ModuleList([R.ExactEdge(next(ts)) if v not in raw else R.ExactEdge(0.) for v in sched])
    with torch.no_grad():
        net.reg.scale.fill_(4.)
        Uerr = float(max(np.abs(net.reg.unitaries()[k].numpy() - U).max() for k, U in enumerate(Us)))
        dmax = 0.
        for x, T in ((tr, Ttr), (te, Tte), (va, Tva)):
            dmax = max(dmax, float((net(x, torch.arange(T.shape[0])) - T).abs().max()))
        rel = ka.rel_err(net(te, torch.arange(300)), Tte)
        alpha = abs(float(net.reg.scale))   # certified alpha of a unitary-edge model = |s| (beat.certs)
    out.update(doubled_reg_unitary_write_error=Uerr, doubled_construction_max_abs_dev=dmax,
               doubled_construction_test_rel_err=rel, doubled_alpha=alpha,
               queries={f"{n}_K{K}": queries(n, K) for n in SCHEDS for K in (1, 2, 3, 5, 11)})
    print(f"register unitaries written to ka.Reg (d = 2, 13 unitaries): max dev {Uerr:.1e}")
    print(f"doubled construction through KAG/ka.Reg, train+test+val (2600 tuples): max |Y - J3| = {dmax:.2e}, "
          f"test rel err {rel:.2e}")
    print(f"certified alpha = |s| = {alpha:g} (exact edges are unitaries)")
    ok = dmax < 1e-12 and abs(alpha - 4) < 1e-12
    out["passed"] = ok
    save("response_e5_checks.json", out)
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


def train(name, d, K, init="random", lr=0.03, steps=4000, seed=0, batch=256):
    (tr, Ttr), (te, Tte), (va, Tva) = R.datasets("J3")
    sched, raw, _ = SCHEDS[name]; Q = queries(name, K)
    torch.manual_seed(seed)
    extra = {}
    net = KAG(K, sched, raw, "gqspp"); net.reg = ka.Reg(len(sched), d)
    if init == "identity":
        extra["identity_fit_residual"] = R.identity_start(net, sched, raw)
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed); t0 = time.time(); curve = []
    for step in range(steps):
        if step % 500 == 0:
            with torch.no_grad():
                curve.append((step, ka.rel_err(net(va, torch.arange(300)), Tva)))
        idx = torch.randint(Ttr.shape[0], (batch,), generator=rng)
        loss = ka.loss_fn(net(tr, idx), Ttr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    secs = time.time() - t0
    with torch.no_grad():
        Yte = net(te, torch.arange(300))
        err = ka.rel_err(Yte, Tte); verr = ka.rel_err(net(va, torch.arange(300)), Tva)
        curve.append((steps, verr))
        terr = ka.rel_err(net(tr, torch.arange(300)), Ttr[:300])
        c = certs(net, "gqspp"); extra["beta_gqsp"] = c["beta_gqsp"]; alpha = c["alpha"]
    tag = f"{name}_d{d}_K{K}_{init}"
    np.savez_compressed(OUT / f"response_e5_pred_{tag}.npz", pred=Yte.numpy(), true=Tte.numpy(),
                        test_error=err, alpha=alpha, queries=Q, K=K, d=d, sched=np.array(sched))
    rec = dict(experiment="E5", model="reg", target="J3", schedule=name, d=d, init=init, D=4, K=K, queries=Q,
               sched=sched, raw=sorted(raw), t1=R.T1, t2=R.T2, seed=seed, lr=lr, steps=steps, batch=batch,
               ntrain=Ttr.shape[0], ntest=300, test_error=err, val_error=verr, train_error_first300=terr,
               alpha=alpha, seconds=secs, val_curve=curve, pred_file=f"response_e5_pred_{tag}.npz", **extra)
    append("response_e5.jsonl", rec)
    print(f"reg J3 {name} d={d} K={K} init={init} Q={Q}: test={100*err:.4g}% val={100*verr:.4g}% "
          f"alpha={alpha:.4g} time={secs:.0f}s", flush=True)
    return rec


class TruncEdge(torch.nn.Module):
    """Jacobi-Anger truncation of e^{i t x}, x = cos(theta), z = e^{i theta}: sum_{n=-m}^{K-m} i^n J_n(t) z^n,
    divided by its maximum c on the unit circle (so |R| <= 1, a unitary block; design 5.6). Same frequency window
    [-m, K-m], m = K//2, as the trained |+>-readout GQSP edge."""
    def __init__(s, t, K):
        super().__init__()
        from scipy.special import jv
        s.n = np.arange(-(K // 2), K - K // 2 + 1)
        s.a = torch.as_tensor((1j) ** s.n * jv(s.n, t))
        th = np.linspace(0, 2 * np.pi, 8192, endpoint=False)
        s.c = float(np.abs(np.exp(1j * np.outer(th, s.n)) @ s.a.numpy()).max())

    def forward(s, lam):
        z = torch.complex(lam, torch.sqrt((1 - lam ** 2).clamp(min=0)))
        return (z.unsqueeze(-1) ** torch.as_tensor(s.n) * s.a).sum(-1) / s.c


def trunc_reference(Ks=(5, 11)):
    """Known-form compiled reference: the exact register construction with truncated, normalised edges,
    s = 4 prod c_l (no training). Gives the edge-truncation error of each schedule at each K."""
    (tr, Ttr), (te, Tte), _ = R.datasets("J3")
    out = []
    for name in SCHEDS:
        sched, raw, times = SCHEDS[name]
        d = 4 if name == "sandwich" else 2
        Us = R.branch_unitaries(R.J3_BITS, R.J3_ZETA) if name == "sandwich" else doubled_unitaries()
        for K in Ks:
            net = KAG(K, sched, raw, "gqspp"); net.reg = ka.Reg(len(sched), d); R.set_reg_unitaries(net.reg, Us)
            ts = iter(times)
            net.edges = torch.nn.ModuleList([TruncEdge(next(ts), K) if v not in raw else R.ExactEdge(0.)
                                             for v in sched])
            cs = [e.c for k, e in enumerate(net.edges) if sched[k] not in raw]
            with torch.no_grad():
                net.reg.scale.fill_(4. * float(np.prod(cs)))
                err = ka.rel_err(net(te, torch.arange(300)), Tte)
            rec = dict(schedule=name, d=d, K=K, queries=queries(name, K), test_error=err,
                       alpha=4. * float(np.prod(cs)), edge_norms=cs)
            out.append(rec)
            print(f"truncated-edge construction {name} d={d} K={K} Q={queries(name, K)}: "
                  f"test={100*err:.4g}% alpha={rec['alpha']:.4g}")
    save("response_e5_trunc_reference.json", out)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        sys.exit(0 if check() else 1)
    if sys.argv[1] == "trunc":
        trunc_reference(); sys.exit(0)
    a = sys.argv[2:]
    train(a[0], int(a[1]), int(a[2]), a[3] if len(a) > 3 else "random", float(a[4]) if len(a) > 4 else 0.03,
          int(a[5]) if len(a) > 5 else 4000)
