"""Stage A of the J3 batch (response_batch_report.md): firm up E1/E5 on exact labels, random ensemble, same data as E1.
Data: response.datasets("J3") (generator seed 11, 2000 train / 300 test / 300 validation), target
J3 = i^2 [[C(t1+t2), B(t1)], A], (t1, t2) = (1.0, 0.5).  Loss and errors as E1 (relative Frobenius).
Existing modules are imported, never edited.

Modes
  python response_batch.py reg SCHED D K LR STEPS [INIT] [SEED]
      RegKAN, GQSP |+>-readout edges (gqspp), schedule sandwich | doubled (response_e5.SCHEDS), register size D.
      INIT: random | construct (doubled d = 2 only: edge angles synthesised exactly (GQSP complementary
      polynomial + layer stripping) for the truncated Jacobi-Anger polynomials of response_e5.TruncEdge at the true times, register at the doubled construction, s = 4 prod c).
  python response_batch.py frozen D LR STEPS [RESTARTS] [SEED]
      Sandwich schedule with the three H-edges frozen at the exact e^{iHt} (as in E1's check); only the register
      (size D) and s are trained. RESTARTS random register starts (from the seed-SEED torch stream), each trained
      for STEPS steps; the restart with the lowest validation error is the final model.
  python response_batch.py base MODEL LR INIT STEPS [SEED]
      Baselines at Q = 74 on the sandwich letters: MODEL su2 (CoherentQSP(letters, "su2")) or cgqspp
      (cgqsp.build(sched, raw, 11, plus=True)). INIT rescales the initial angles (both use 0.5*randn; INIT = 0.5
      reproduces E1), as tune.py does for su2.
Every run appends one JSON line to data/response_batchA.jsonl and saves its test predictions to
data/response_batchA_pred_<tag>.npz (pred, true, metadata).
"""
import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import response as R
import response_e5 as R5
from beat import ka, torch, KAG, certs, CoherentQSP, signal_data, append
from common import OUT

RES = "response_batchA.jsonl"
SAND = R5.SCHEDS["sandwich"]


def fmt(x):
    return float(f"{x:.6g}")


def train_loop(net, data, lr, steps, seed, batch=256, every=500, params=None):
    (tr, Ttr), (te, Tte), (va, Tva) = data
    opt = torch.optim.Adam(params if params is not None else net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed); curve = []
    for step in range(steps):
        if step % every == 0:
            with torch.no_grad():
                curve.append((step, ka.rel_err(net(va, torch.arange(300)), Tva)))
        idx = torch.randint(Ttr.shape[0], (batch,), generator=rng)
        loss = ka.loss_fn(net(tr, idx), Ttr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        verr = ka.rel_err(net(va, torch.arange(300)), Tva); curve.append((steps, verr))
    return curve


def evaluate(net, data):
    (tr, Ttr), (te, Tte), (va, Tva) = data
    with torch.no_grad():
        Y = net(te, torch.arange(300))
        return (Y, ka.rel_err(Y, Tte), ka.rel_err(net(va, torch.arange(300)), Tva),
                ka.rel_err(net(tr, torch.arange(300)), Ttr[:300]))


def finish(part, tag, net, data, rec, t0):
    Y, err, verr, terr = evaluate(net, data)
    Tte = data[1][1]
    rec.update(test_error=err, val_error=verr, train_error_first300=terr, seconds=time.time() - t0,
               pred_file=f"response_batchA_pred_{tag}.npz")
    np.savez_compressed(OUT / rec["pred_file"], pred=Y.numpy(), true=Tte.numpy(), test_error=err,
                        val_error=verr, alpha=rec["alpha"], queries=rec["queries"], K=rec["K"], d=rec["d"],
                        sched=np.array(rec["sched"]), model=rec["model"], lr=rec["lr"], steps=rec["steps"],
                        seed=rec["seed"], init=rec["init"], part=part)
    append(RES, rec)
    print(f"[{part}] {tag}: test={100*err:.4g}% val={100*verr:.4g}% train300={100*terr:.4g}% "
          f"alpha={rec['alpha']:.4g} time={rec['seconds']:.0f}s", flush=True)
    return rec


# ------------------------------------------------------------------ construction start (A3 ii)
def gqsp_angles(p, delta=1e-9):
    """p: coefficients p_0..p_K of P(z) with max |P| <= 1 on the circle. Returns (K+1, 3) Euler angles for
    beat.GQSPEdge so that [R_K D(z) ... D(z) R_0]_{00} = P(z)/(1+delta)."""
    p = np.asarray(p, complex) / (1 + delta); K = len(p) - 1
    # g(z) z^K = z^K - P(z) z^K P*(1/z): coefficients of degree 0..2K
    conv = np.convolve(p, np.conj(p[::-1]))           # coefficient of z^{j} in P(z) * z^K P*(1/z)
    g = -conv; g[K] += 1.0
    r = np.roots(g[::-1])                              # np.roots wants highest degree first
    r = r[np.argsort(np.abs(r))][:K]                   # K roots inside (or on) the circle
    q = np.poly(r)[::-1]                               # monic, coeffs low->high
    zz = np.exp(2j * np.pi * np.arange(64) / 64)
    Pv = np.polyval(p[::-1], zz); Qv = np.polyval(q[::-1], zz)
    lam = np.sqrt(np.mean((1 - np.abs(Pv) ** 2) / np.abs(Qv) ** 2))
    q = lam * q
    P, Q = p.copy(), q.copy(); Rs = []
    for k in range(K, 0, -1):
        n = np.sqrt(abs(P[0]) ** 2 + abs(Q[0]) ** 2)
        a, b = (Q[0] / n, -P[0] / n) if n > 1e-14 else (1., 0.)
        Rd = np.array([[a, b], [-np.conj(b), np.conj(a)]])   # R_k^dagger
        top = Rd[0, 0] * P + Rd[0, 1] * Q; bot = Rd[1, 0] * P + Rd[1, 1] * Q
        Rs.append(Rd.conj().T)
        P, Q = top[1:], bot[:-1]                       # divide top by z, drop bottom z^K term
    u, v = P[0], Q[0]; nrm = np.sqrt(abs(u) ** 2 + abs(v) ** 2); u, v = u / nrm, v / nrm
    Rs.append(np.array([[u, -np.conj(v)], [v, np.conj(u)]]))
    Rs = Rs[::-1]                                       # R_0 .. R_K
    ang = []
    for M in Rs:
        u, v = M[0, 0], M[1, 0]
        b = 2 * np.arctan2(abs(v), abs(u)); a = np.angle(v) - np.angle(u); c = -np.angle(u) - np.angle(v)
        ang.append((a, b, c))
    return np.array(ang)


def construct_doubled(net, K, sched, raw, times):
    R.set_reg_unitaries(net.reg, R5.doubled_unitaries())
    ts = iter(times); res, cs = [], []
    for k, v in enumerate(sched):
        if v in raw:
            continue
        te = R5.TruncEdge(next(ts), K)
        with torch.no_grad():   # exact GQSP angle synthesis (complementary polynomial + layer stripping)
            net.edges[k].ang.copy_(torch.as_tensor(gqsp_angles(te.a.numpy() / te.c)))
            xf = torch.linspace(-1, 1, 2001, dtype=torch.float64)
            res.append(float((net.edges[k](xf) - te(xf)).abs().max()))
        cs.append(te.c)
    with torch.no_grad():
        net.reg.scale.fill_(4. * float(np.prod(cs)))
    return dict(edge_fit_max_residual=max(res), edge_fit_residuals=res, trunc_norms=cs,
                construct_scale=4. * float(np.prod(cs)))


# ------------------------------------------------------------------ modes
def run_reg(name, d, K, lr, steps, init="random", seed=0):
    data = R.datasets("J3")
    sched, raw, times = R5.SCHEDS[name]; Q = R5.queries(name, K)
    torch.manual_seed(seed); extra = {}
    net = KAG(K, sched, raw, "gqspp"); net.reg = ka.Reg(len(sched), d)
    if init == "construct":
        assert name == "doubled" and d == 2
        extra.update(construct_doubled(net, K, sched, raw, times))
        _, e0, v0, _ = evaluate(net, data); extra.update(construct_test_error_before=e0, construct_val_error_before=v0)
        print(f"construction start: edge fit residual {extra['edge_fit_max_residual']:.2e}, "
              f"test error before training {100*e0:.4g}%", flush=True)
    t0 = time.time()
    curve = train_loop(net, data, lr, steps, seed, every=500 if steps <= 4000 else 1000)
    with torch.no_grad():
        c = certs(net, "gqspp")
    rec = dict(stage="A", part="A1" if name == "sandwich" else "A3", model="reg", target="J3", schedule=name,
               d=d, init=init, D=4, K=K, queries=Q, sched=sched, raw=sorted(raw), t1=R.T1, t2=R.T2, seed=seed, lr=lr,
               steps=steps, batch=256, alpha=c["alpha"], beta_gqsp=c["beta_gqsp"], val_curve=curve, **extra)
    return finish(rec["part"], f"reg_{name}_d{d}_K{K}_{init}_lr{lr}_st{steps}_s{seed}", net, data, rec, t0)


def run_frozen(d, lr, steps, restarts=8, seed=0):
    data = R.datasets("J3")
    sched, raw, times = SAND; K = 11
    torch.manual_seed(seed)
    net = KAG(K, sched, raw, "gqspp")
    ts = iter(times)
    net.edges = torch.nn.ModuleList([R.ExactEdge(next(ts)) if v not in raw else R.ExactEdge(0.) for v in sched])
    t0 = time.time(); runs = []; best = None
    for r in range(restarts):
        net.reg = ka.Reg(len(sched), d)
        curve = train_loop(net, data, lr, steps, seed + 1000 * r, every=1000)
        runs.append(dict(restart=r, val_error=curve[-1][1], val_curve=curve))
        if best is None or curve[-1][1] < best[0]:
            best = (curve[-1][1], {k: v.detach().clone() for k, v in net.reg.state_dict().items()}, r)
    net.reg.load_state_dict(best[1])
    rec = dict(stage="A", part="A2", model="reg_frozen_exact_edges", target="J3", schedule="sandwich", d=d,
               init="random", D=4, K="exact", queries=None, sched=sched, raw=sorted(raw), t1=R.T1, t2=R.T2,
               seed=seed, lr=lr, steps=steps, batch=256, restarts=restarts, best_restart=best[2],
               restart_val_errors=[x["val_error"] for x in runs], alpha=abs(float(net.reg.scale)),
               val_curve=runs[best[2]]["val_curve"],
               floor_d2_test=0.509, note="edges frozen at exact e^{iHt}; only register + s trained")
    rec["K"] = 11; rec["queries"] = 74   # same slot structure as the K = 11 sandwich (exact edges in place of edges)
    return finish("A2", f"frozen_d{d}_lr{lr}_st{steps}_R{restarts}_s{seed}", net, data, rec, t0)


def run_base(model, lr, init, steps, seed=0):
    (tr, Ttr), (te, Tte), (va, Tva) = R.datasets("J3")
    sched, raw, _ = SAND; K = 11; Q = R5.queries("sandwich", K)
    torch.manual_seed(seed)
    if model == "su2":
        net = CoherentQSP([v for v in sched for _ in range(1 if v in raw else K)], "su2")
        with torch.no_grad():
            net.angles.mul_(init / 0.5)
    else:
        from cgqsp import build
        net = build(sched, raw, K, True)
        with torch.no_grad():
            net.ang.mul_(init / 0.5)
    data = ((signal_data(tr), Ttr), (signal_data(te), Tte), (signal_data(va), Tva))
    t0 = time.time()
    curve = train_loop(net, data, lr, steps, seed)
    rec = dict(stage="A", part="A4", model=model, target="J3", schedule="sandwich letters", d=2, init=init, D=4,
               K=K, queries=Q, sched=sched, raw=sorted(raw), t1=R.T1, t2=R.T2, seed=seed, lr=lr, steps=steps,
               batch=256, alpha=abs(float(net.scale)), val_curve=curve)
    return finish("A4", f"base_{model}_lr{lr}_init{init}_st{steps}_s{seed}", net, data, rec, t0)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "reg":
        run_reg(a[1], int(a[2]), int(a[3]), float(a[4]), int(a[5]), a[6] if len(a) > 6 else "random",
                int(a[7]) if len(a) > 7 else 0)
    elif a[0] == "frozen":
        run_frozen(int(a[1]), float(a[2]), int(a[3]), int(a[4]) if len(a) > 4 else 8, int(a[5]) if len(a) > 5 else 0)
    elif a[0] == "base":
        run_base(a[1], float(a[2]), float(a[3]), int(a[4]), int(a[5]) if len(a) > 5 else 0)
