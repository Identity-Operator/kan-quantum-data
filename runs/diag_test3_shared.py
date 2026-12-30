"""Diagnostic test 3 (2026-11-05): shared success qubits across slots.

Separate model (current simulation, tune.py / KAG): slot l applies the exact block X_l = <r|V_l|r> on the
apply half of the register; physically each slot owns its success qubits (walk, and for GQSP edges the GQSP
control qubit), post-selected separately.
Shared model (this file): ONE set of success qubits (c = GQSP control, w = walk) for all slots. Each slot applies the
full unitary V_l on (c, w, data), controlled by the apply qubit; the (c, w) state is carried from slot to slot WITHOUT
projection; at the end we take <0|_reg <r|_(c,w) ... |r>_(c,w) |0>_reg.
  GQSP |+>-readout edge (beat.GQSPEdge, plus=True, offset m): V = R_K L_K ... L_1 R_0 on c, with
      L_j = c1-W^dagger (c=1 applies W(A)^dagger) for j <= m, L_j = c0-W (c=0 applies W(A)) otherwise;
      reference r = |0>_c |+>_w, and <r|V|r> = p(A).
  raw slot: W(A) = [[A, i S], [i S, A]], S = sqrt(1 - A^2), on the walk qubit. If the reference walk state is |+>
      (any GQSP |+> edge present), the raw slot uses H_w W(A) H_w so that <+|H W H|+> = <0|W|0> = A.
      (Choice of dilation: other unitaries with the same block give different failure branches in the shared model.)
Modes
  python diag_test3_shared.py check                 sanity checks (projected shared == separate; dense unitary check)
  python diag_test3_shared.py train TASK VARIANT [STEPS LR]   TASK chain | heis, VARIANT sep | shared | sharedplus
     (sharedplus: chain with reference walk |+> and raw slots H W H; algebraically identical to shared, a control)
     chain: C_3 palindrome sched [2,1,0,1,2], all raw, d = 4, Q = 10, lr 0.03, 4000 steps (tune.py chain reg ... 4)
     heis : sched [0,1,0], edges on A (GQSP |+>, K = 11, offset 5), B raw, d = 4, Q = 46, lr 0.03, 4000 steps
  Same data (generator seed 11, 2000/300/300), same init (torch seed 0, built as tune.py), same optimizer.
Results: data/diag_test3_4.jsonl, snapshots data/snapshots/diag_test3_*.pt
"""
import sys, time, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import beat as B
from beat import ka, torch, KAG, E, signal_data, append

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / 'data/snapshots'
RES = 'diag_test3_4.jsonl'
HAD = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.complex128) / math.sqrt(2)


def with_walk(ins):
    """(M, Q, lam) -> (M, Q, lam, W) with W = W(M) the qubitized walk (walk qubit most significant)."""
    return [(M, Q, l, W) for (M, Q, l), (_, _, W) in zip(ins, signal_data(ins))]


def had_w(W):  # H_w W H_w, walk qubit = block index of the (2D, 2D) matrix
    D = W.shape[-1] // 2
    Hk = torch.kron(HAD, torch.eye(D, dtype=torch.complex128))
    return Hk @ W @ Hk


class Shared(torch.nn.Module):
    """Wraps a trained/initialised KAG (uses its parameters) with shared success qubits.
    project_each=True projects (c, w) onto the reference after every slot (must reproduce KAG exactly)."""

    def __init__(s, net, project_each=False, force_plus=False):
        super().__init__()
        s.net, s.project_each = net, project_each
        s.has_edge = any(v not in net.raw for v in net.sched)
        s.nc = 2 if s.has_edge else 1
        s.plus = force_plus or (s.has_edge and all(net.edges[k].plus for k, v in enumerate(net.sched) if v not in net.raw))
        assert s.plus or not s.has_edge, 'only |+>-readout GQSP edges are implemented'
        rc = torch.tensor([1., 0.], dtype=torch.complex128)[:s.nc]
        rw = (torch.tensor([1., 1.], dtype=torch.complex128) / math.sqrt(2)) if s.plus else torch.tensor([1., 0.], dtype=torch.complex128)
        s.r = torch.einsum('c,w->cw', rc, rw)   # (nc, 2)

    def ref_embed(s, D):  # (nc, 2D, D): |r> (x) I_D
        I = torch.eye(D, dtype=torch.complex128)
        return torch.stack([torch.cat([s.r[c, 0] * I, s.r[c, 1] * I], 0) for c in range(s.nc)], 0)

    def ref_amp(s, phi, D):  # <r| phi : phi (..., nc, 2D, Dc) -> (..., D, Dc)
        R = s.ref_embed(D).conj()  # (nc, 2D, D)
        return torch.einsum('cid,...cik->...dk', R, phi)

    def slot(s, k, v, ins, idx, phi):
        net = s.net
        W = ins[v][3][idx]                                  # (n, 2D, 2D)
        if v in net.raw:
            Wv = had_w(W) if s.plus else W
            return Wv[:, None, None] @ phi                  # acts on (w, data) for every c and register level
        e = net.edges[k]
        R = E.su2(e.ang[:, 0].to(ka.CD), e.ang[:, 1].to(ka.CD), e.ang[:, 2].to(ka.CD))
        phi = torch.einsum('ab,nhbij->nhaij', R[0], phi)
        Wd = W.mH
        for j in range(1, e.K + 1):
            if j <= e.m:
                phi = torch.stack([phi[:, :, 0], Wd[:, None] @ phi[:, :, 1]], 2)
            else:
                phi = torch.stack([W[:, None] @ phi[:, :, 0], phi[:, :, 1]], 2)
            phi = torch.einsum('ab,nhbij->nhaij', R[j], phi)
        return phi

    def raw_block(s, ins, idx):
        net, reg = s.net, s.net.reg
        n, D = len(idx), ins[0][0].shape[-1]
        d, h = reg.d, reg.d // 2
        U = reg.unitaries()
        base = s.ref_embed(D)                                               # (nc, 2D, D)
        psi = U[0][:, 0].reshape(1, d, 1, 1, 1) * base.reshape(1, 1, s.nc, 2 * D, D)
        psi = psi.expand(n, d, s.nc, 2 * D, D)
        for k, v in enumerate(net.sched):
            phi = s.slot(k, v, ins, idx, psi[:, h:])
            if s.project_each:
                a = s.ref_amp(phi, D)                                       # (n, h, D, D)
                phi = torch.einsum('cid,nhdk->nhcik', base, a)
            psi = torch.cat([psi[:, :h], phi], 1)
            psi = torch.einsum('ab,nb...->na...', U[k + 1], psi)
        return s.ref_amp(psi[:, 0], D)

    def forward(s, ins, idx):
        F = s.raw_block(ins, idx)
        return s.net.reg.scale * (F + F.mH) / 2


# ------------------------------------------------------------------ tasks (identical to tune.py)
def chain_data(m, D, n, g):
    ins = [ka.eig(ka.herm_ensemble(n, D, g)) for _ in range(m)]
    C = ins[0][0]
    for k in range(1, m):
        C = C @ ins[k][0] + ins[k][0] @ C
    return ins, C


def task(name, D=4):
    g = torch.Generator().manual_seed(11)
    if name == 'chain':
        m = 3
        data = [chain_data(m, D, n, g) for n in (2000, 300, 300)]
        sched = list(range(m - 1, 0, -1)) + list(range(m)); raw = set(range(m)); K = 0
    else:
        data = [ka.make_data('heis', 2, D, n, g) for n in (2000, 300, 300)]
        sched, raw = ka.schedule('heis', 2); K = 11
    return [(with_walk(i), T) for i, T in data], sched, raw, K


def build(name, sched, raw, K, seed=0):
    torch.manual_seed(seed)
    if name == 'chain':   # tune.py model 'reg' with INIT = 4
        net = KAG(max(K, 1), sched, raw, 'gqspp'); net.reg = ka.Reg(len(sched), 4)
    else:                 # tune.py model 'gqspp'
        net = KAG(K, sched, raw, 'gqspp')
    return net


def qubits(name, variant, D=4):
    """Extra qubits beyond the data (log2 D): register + success (+1 Hadamard-test ancilla not counted)."""
    reg = 2
    if name == 'chain':
        succ = 5 if variant == 'sep' else 1               # one walk qubit per raw slot / one shared walk qubit
    else:
        succ = (2 * 2 + 1) if variant == 'sep' else 2     # 2 GQSP edges x (walk + control) + raw walk / shared (walk, control)
    return dict(register=reg, success=succ, extra=reg + succ, data=int(math.log2(D)), total=reg + succ + int(math.log2(D)))


def train(name, variant, steps=4000, lr=0.03, seed=0):
    data, sched, raw, K = task(name)
    (tr, Ttr), (te, Tte), (va, Tva) = data
    net = build(name, sched, raw, K, seed)
    model = net if variant == 'sep' else Shared(net, force_plus=(variant == 'sharedplus'))
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed); t0 = time.time(); curve = []
    for step in range(steps):
        if step % 500 == 0:
            with torch.no_grad():
                curve.append((step, ka.rel_err(model(va, torch.arange(300)), Tva)))
        idx = torch.randint(2000, (256,), generator=rng)
        loss = ka.loss_fn(model(tr, idx), Ttr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        err = ka.rel_err(model(te, torch.arange(300)), Tte)
        verr = ka.rel_err(model(va, torch.arange(300)), Tva)
        terr = ka.rel_err(model(tr, torch.arange(300)), Ttr[:300])
        # cross-evaluation: the same parameters evaluated in the other wiring
        other = Shared(net) if variant == 'sep' else net
        xerr = ka.rel_err(other(te, torch.arange(300)), Tte)
    curve.append((steps, verr))
    snap = SNAP / f'diag_test3_{name}_{variant}_d4_lr{lr}_st{steps}_s{seed}.pt'
    torch.save(net.state_dict(), snap)
    Q = 2 * sum(1 if v in raw else K for v in sched)
    rec = dict(test='3', task=name, variant=variant, sched=sched, raw=sorted(raw), K=K, queries=Q, d=4, D=4, lr=lr,
               steps=steps, seed=seed, test_error=err, val_error=verr, train_error_first300=terr,
               cross_eval_error_other_wiring=xerr, scale=float(net.reg.scale), qubits=qubits(name, variant),
               curve=curve, snapshot=str(snap.relative_to(ROOT)), seconds=time.time() - t0)
    append(RES, rec)
    print(f'{name} {variant}: test={err:.4g} val={verr:.4g} train300={terr:.4g} other-wiring={xerr:.4g} '
          f'qubits={rec["qubits"]} time={rec["seconds"]:.0f}s', flush=True)


# ------------------------------------------------------------------ checks
def dense_shared(sh, ins, b):
    """Dense unitary on (register, c, w, data) for sample b; returns the block <0|<r| V |r>|0>."""
    net, reg = sh.net, sh.net.reg
    D = ins[0][0].shape[-1]; d, h = reg.d, reg.d // 2; nc = sh.nc
    U = reg.unitaries()
    Isys = torch.eye(nc * 2 * D, dtype=ka.CD)
    P = torch.zeros(d, d, dtype=ka.CD); P[h:, h:] = torch.eye(h, dtype=ka.CD); Pc = torch.eye(d, dtype=ka.CD) - P
    unit = 0.
    Vtot = torch.kron(U[0], Isys)
    for k, v in enumerate(net.sched):
        W = ins[v][3][b]
        if v in net.raw:
            Vs = torch.kron(torch.eye(nc, dtype=ka.CD), had_w(W) if sh.plus else W)
        else:
            e = net.edges[k]
            R = E.su2(e.ang[:, 0].to(ka.CD), e.ang[:, 1].to(ka.CD), e.ang[:, 2].to(ka.CD))
            I2D = torch.eye(2 * D, dtype=ka.CD)
            Vs = torch.kron(R[0], I2D)
            for j in range(1, e.K + 1):
                L = torch.block_diag(I2D, W.mH) if j <= e.m else torch.block_diag(W, I2D)
                Vs = torch.kron(R[j], I2D) @ L @ Vs
        unit = max(unit, float((Vs @ Vs.mH - Isys).abs().max()))
        Vtot = torch.kron(U[k + 1], Isys) @ (torch.kron(Pc, Isys) + torch.kron(P, Vs)) @ Vtot
    Rin = torch.kron(torch.eye(d, dtype=ka.CD)[:, :1], sh.ref_embed(D).reshape(nc * 2 * D, D))  # |0>_reg |r> (x) I
    return Rin.mH @ Vtot @ Rin, unit


def check():
    out = {}
    for name in ('chain', 'heis'):
        data, sched, raw, K = task(name)
        te, Tte = data[1]
        for seed in (0, 1):
            net = build(name, sched, raw, K, seed)
            with torch.no_grad():   # randomise the register more strongly than the init, so all branches matter
                net.reg.H.normal_(0, 1.0)
                idx = torch.arange(50)
                Fsep = net(te, idx)
                Fproj = Shared(net, project_each=True)(te, idx)
                dev = float((Fsep - Fproj).abs().max())
                sh = Shared(net)
                Fsh = sh.raw_block(te, idx)
                dd, uu = 0., 0.
                for b in range(3):
                    Bd, u = dense_shared(sh, te, b)
                    dd = max(dd, float((Bd - Fsh[b]).abs().max())); uu = max(uu, u)
                diff = float((sh(te, idx) - Fsep).abs().max()) / float(Fsep.abs().max())
            print(f'{name} seed {seed}: projected-shared vs separate max dev {dev:.2e}; shared vs dense unitary '
                  f'{dd:.2e} (slot unitarity {uu:.1e}); shared vs separate (no projection) rel max diff {diff:.3g}')
            out[f'{name}_s{seed}'] = dict(proj_vs_sep=dev, shared_vs_dense=dd, unitarity=uu, shared_vs_sep_relmax=diff)
            assert dev < 1e-12 and dd < 1e-12
    append(RES, dict(test='3', mode='check', **out))
    print('ALL CHECKS PASSED')


if __name__ == '__main__':
    if sys.argv[1] == 'check':
        check()
    else:
        train(sys.argv[2], sys.argv[3], steps=int(sys.argv[4]) if len(sys.argv) > 4 else 4000,
              lr=float(sys.argv[5]) if len(sys.argv) > 5 else 0.03)
