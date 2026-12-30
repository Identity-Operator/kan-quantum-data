"""Plain KA on the second-order response J_3 = i^2 [[C(t1+t2), B(t1)], A] at Q = 352, the Q of the structure-free
RegKAN (2026-11-18). Same data as structfree_final.py / sf_run.py
(response.datasets('J3'): D = 4, inputs H, A, B, C, generator seed 11, train 2000, test 300, validation 300), same loss
(ka.loss_fn) and the recipe of plainka_tevo.py:
  screen:  1000 Adam steps (cosine over 4000, batch 256) for every start, recorded with its validation error;
  finish:  4000 Adam steps, then 60 rounds of L-BFGS (20 iterations, strong Wolfe, loss rescaled by its start value, no
           stopping tolerances), with the NaN guard of plainka_tevo.py.
Network: QKANn, the plain KA network of baselines2.QKAN extended from two inputs to n: real Chebyshev edges through
eigenvalues, inner sums divided by the sum of the absolute values of their coefficients, edges straight from the inputs
to the output:
  Y = c0 + sum_v phi0_v(X_v) + sum_q Phi_q( N_q / r_q ),   N_q = c_q + sum_v phi_qv(X_v),   v in (H, A, B, C).
CONFIGS gives networks of depth 0 and 1, with one or two inner sums and outer edges of degree 2, 3, 4 or 6, all with
exactly 176 uses (Q = 352); |s| is QKANn.alpha(), the cost rule of baselines2.QKAN.alpha.
Floor (Eq. tevofloor with J_3): the network commutes with complex conjugation of its inputs and J_3(X*) = J_3(-t)*,
so its relative error on the test set is at least rho = ||J_3(t) - J_3(-t)|| / (2 ||J_3(t)||) = 0.6598.
Usage: python plainka_resp.py CONFIG LR screen A B | python plainka_resp.py CONFIG LR finish S
Results: data/plainka_resp.jsonl; models data/snapshots/plainka_resp_*.pt
"""
import sys, os, time, json, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch
from baselines2 import cheb_apply, kappa
import response as R

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'data/plainka_resp.jsonl'
SNAP = ROOT / 'data/snapshots'
CONFIGS = {   # name: (K0 per input, [(K2, K1 per input), ...]); uses = sum K0 + sum K2 * sum K1 = 176
    'd0':       ((44, 44, 44, 44), []),
    'd1_w1_k2': ((2, 2, 2, 2), [(2, (21, 21, 21, 21))]),
    'd1_w1_k3': ((2, 1, 1, 1), [(3, (15, 14, 14, 14))]),
    'd1_w1_k4': ((2, 2, 2, 2), [(4, (12, 10, 10, 10))]),
    'd1_w1_k6': ((2, 2, 2, 2), [(6, (7, 7, 7, 7))]),
    'd1_w2_k2': ((2, 2, 2, 2), [(2, (12, 10, 10, 10)), (2, (12, 10, 10, 10))]),
    'd1_w2_k3': ((2, 2, 2, 2), [(3, (7, 7, 7, 7)), (3, (7, 7, 7, 7))]),
}


def uses(cfg):
    k0, outer = cfg
    return sum(k0) + sum(k2 * sum(k1) for k2, k1 in outer)


class QKANn(torch.nn.Module):
    def __init__(s, cfg):
        super().__init__(); s.cfg = cfg; k0, outer = cfg
        s.c0 = torch.nn.Parameter(torch.zeros(()))
        s.p0 = torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(k + 1)) for k in k0])
        s.cq = torch.nn.Parameter(torch.zeros(len(outer)))
        s.p1 = torch.nn.ModuleList([torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(k + 1)) for k in k1])
                                    for _, k1 in outer])
        s.po = torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(k2 + 1)) for k2, _ in outer])

    def r(s, q):
        return s.cq[q].abs() + sum(p.abs().sum() for p in s.p1[q]) + 1e-9

    def forward(s, ins, idx):
        X = [(M[idx], Qv[idx], l[idx]) for M, Qv, l in ins]
        I = torch.eye(X[0][0].shape[-1], dtype=ka.CD)
        Y = s.c0 * I + sum(cheb_apply(Qv, lv, p) for (_, Qv, lv), p in zip(X, s.p0))
        for q in range(len(s.po)):
            N = s.cq[q] * I + sum(cheb_apply(Qv, lv, p) for (_, Qv, lv), p in zip(X, s.p1[q]))
            N = (N + N.mH) / 2 / s.r(q)
            lam, V = torch.linalg.eigh(N)
            Y = Y + cheb_apply(V, lam.clamp(-1, 1), s.po[q])
        return Y

    def alpha(s):
        return abs(float(s.c0)) + sum(kappa(p) for p in s.p0) + sum(kappa(p) for p in s.po)


SMOKE = os.environ.get('PT_SMOKE') == '1'
N1, N4, NR = (20, 40, 1) if SMOKE else (1000, 4000, 60)
if __name__ == '__main__':
    cname, LR, mode = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    cfg = CONFIGS[cname]; assert uses(cfg) == 176, (cname, uses(cfg)); Q = 2 * uses(cfg)
    (tr, Ttr), (te, Tte), (va, Tva) = R.datasets('J3')
    TAG = f'J3_D4_{cname}_lr{LR}'
    t_start = time.time()
    say = lambda s: print(f'[pka {TAG} +{time.time() - t_start:.0f}s] {s}', flush=True)
    err = lambda net, X, T: float(ka.rel_err(net(X, torch.arange(T.shape[0])), T))

    def log(rec):
        if SMOKE: return
        with open(RES, 'a') as fh:
            fh.write(json.dumps(dict(target='J3', D=4, model='plainka', config=cname, cfg=cfg, Q=Q, lr=LR, **rec)) + '\n')

    def start(seed):
        torch.manual_seed(seed); net = QKANn(cfg)
        opt = torch.optim.Adam(net.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
        return net, opt, sch, torch.Generator().manual_seed(seed)

    def adam(net, opt, sch, gen, n, seed):
        for s in range(1, n + 1):
            i = torch.randint(Ttr.shape[0], (256,), generator=gen)
            loss = ka.loss_fn(net(tr, i), Ttr[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            if s % 500 == 0 or (SMOKE and s % 10 == 0):
                say(f'start {seed} Adam {s}: batch loss {float(loss):.3g}, val {err(net, va, Tva):.3g}')

    if mode == 'screen':
        for seed in range(int(sys.argv[4]), int(sys.argv[5])):
            t0 = time.time(); net, opt, sch, gen = start(seed); adam(net, opt, sch, gen, N1, seed)
            v, t = err(net, va, Tva), err(net, te, Tte)
            log(dict(stage='screen', seed=seed, val_1k=v, test_1k=t, seconds=time.time() - t0))
            say(f'SCREEN start {seed}: val {v:.4g} test {t:.4g} ({time.time() - t0:.0f}s)')
    else:
        seed = int(sys.argv[4]); t0 = time.time(); net, opt, sch, gen = start(seed)
        adam(net, opt, sch, gen, N4, seed); va_a, te_a = err(net, va, Tva), err(net, te, Tte)
        say(f'start {seed} after {N4} Adam steps: val {va_a:.4g} test {te_a:.4g}')
        allidx = torch.arange(Ttr.shape[0]); L0 = float(ka.loss_fn(net(tr, allidx), Ttr)); nan_round = None
        if L0 > 1e-20:
            lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=20, history_size=100, line_search_fn='strong_wolfe',
                                   tolerance_grad=0, tolerance_change=0)
            def closure():
                lb.zero_grad(); l = ka.loss_fn(net(tr, allidx), Ttr) / L0; l.backward(); return l
            for k in range(1, NR + 1):
                keep = copy.deepcopy(net.state_dict()); lb.step(closure)
                with torch.no_grad(): lk = float(ka.loss_fn(net(tr, allidx), Ttr))
                if lk != lk:
                    net.load_state_dict(keep); nan_round = k; say(f'start {seed} L-BFGS {k}: NaN, restored and stopped'); break
                if k % 10 == 0 or SMOKE: say(f'start {seed} L-BFGS {k}/{NR}: val {err(net, va, Tva):.4g}')
        v, t = err(net, va, Tva), err(net, te, Tte)
        log(dict(stage='finish', seed=seed, val_adam=va_a, test_adam=te_a, val_final=v, test_final=t,
                 alpha=net.alpha(), nan_round=nan_round, seconds=time.time() - t0))
        if not SMOKE: torch.save(net.state_dict(), SNAP / f'plainka_resp_{TAG}_s{seed}.pt')
        say(f'FINAL start {seed}: val {v:.4g} test {t:.4g} |s| {net.alpha():.3f} Q={Q} ({time.time() - t0:.0f}s)')
