"""Structure-free RegKAN, final runs for the comparison with the structured schedules (2026-11-06).
Same model as generic_sched.py: the schedule cycles through all inputs, (0, ..., n-1)^r, every slot a GQSP |+>-readout
edge (K = 11, offset K//2), register ka.Reg with d levels.
  heis / ising: inputs A, B, cycle r = 2 (A, B, A, B), plain random start.
  J3:           inputs H, A, B, C, cycle r = 4, labelled-seat start of diag_resp_label.py (H slots at e^{itx} with
                t = -2, -0.67, 0.67, 2; observable slots at distinct mixes of 1 and x).
Starts are SELECTED BY VALIDATION ERROR (diag_resp_label.py used the test error; fixed here).
  screen: 1000 Adam steps (lr 0.03, cosine over 4000), print validation and test error per start.
  finish: rerun the start to 1000 steps, continue to 4000 Adam steps, then 60 rounds of L-BFGS (20 iterations each)
          with the loss rescaled by its starting value and no stopping tolerances (skipped if the loss is < 1e-20).
Usage: python structfree_final.py TARGET screen SEED_A SEED_B  |  python structfree_final.py TARGET finish SEED
Results: data/structfree_final.jsonl; finished models in data/snapshots.
"""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch, KAG
import response_e5 as R5, response_batch as RB
from generic_sched import data

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'data/structfree_final.jsonl'
SNAP = ROOT / 'data/snapshots'
K = 11; mu = K // 2
import os; DREG = int(os.environ.get('SF_D', 4)); DTAG = '' if DREG == 4 else f'_d{DREG}'   # register size (2026-11-18: q = 1 test)
target, mode = sys.argv[1], sys.argv[2]
((tr, Ttr), (te, Tte), (va, Tva)), n = data(target)
r = 4 if target == 'J3' else 2
cyc = [k for _ in range(r) for k in range(n)]
H_T = [-2.0, -0.67, 0.67, 2.0]; obs = [k for k, v in enumerate(cyc) if v != 0]; ALPHA = np.linspace(0.05, 0.95, len(obs))
err = lambda net, X, T: float(ka.rel_err(net(X, torch.arange(T.shape[0])), T))


def mix_angles(a, rng):
    p = np.zeros(K + 1, complex); p[mu] = a; p[mu + 1] = p[mu - 1] = (1 - a) / 2
    p = 0.999 * (p + 1e-6 * (rng.standard_normal(K + 1) + 1j * rng.standard_normal(K + 1)))
    return torch.as_tensor(RB.gqsp_angles(p))


def start(seed):
    torch.manual_seed(seed); net = KAG(K, cyc, set(), 'gqspp'); net.reg = ka.Reg(len(cyc), DREG)
    if target == 'J3':
        rng = np.random.default_rng(seed)
        with torch.no_grad():
            hi = 0
            for k, v in enumerate(cyc):
                if v == 0:
                    t_ = R5.TruncEdge(H_T[hi], K); net.edges[k].ang.copy_(torch.as_tensor(RB.gqsp_angles(t_.a.numpy() / t_.c))); hi += 1
                else:
                    net.edges[k].ang.copy_(mix_angles(ALPHA[obs.index(k)], rng))
    opt = torch.optim.Adam(net.parameters(), lr=0.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    return net, opt, sch, torch.Generator().manual_seed(seed)


def adam(net, opt, sch, g, steps):
    for _ in range(steps):
        i = torch.randint(Ttr.shape[0], (256,), generator=g)
        loss = ka.loss_fn(net(tr, i), Ttr[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()


def log(rec):
    with open(RES, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')


if mode == 'screen':
    for seed in range(int(sys.argv[3]), int(sys.argv[4])):
        t0 = time.time(); net, opt, sch, g = start(seed); adam(net, opt, sch, g, 1000)
        v, t = err(net, va, Tva), err(net, te, Tte)
        log(dict(target=target, stage='screen', d=DREG, seed=seed, val_1k=v, test_1k=t, seconds=time.time() - t0))
        print(f'[{target}{DTAG} screen] start {seed}: val {v:.3g} test {t:.3g} ({time.time()-t0:.0f}s)', flush=True)
else:
    seed = int(sys.argv[3]); t0 = time.time(); net, opt, sch, g = start(seed)
    adam(net, opt, sch, g, 1000); print(f'[{target}{DTAG} finish {seed}] 1000 steps: val {err(net, va, Tva):.3g}', flush=True)
    adam(net, opt, sch, g, 3000); va_a, te_a = err(net, va, Tva), err(net, te, Tte)
    print(f'[{target}{DTAG} finish {seed}] 4000 Adam steps: val {va_a:.3g} test {te_a:.3g}', flush=True)
    allidx = torch.arange(Ttr.shape[0]); L0 = float(ka.loss_fn(net(tr, allidx), Ttr))
    if L0 > 1e-20:
        lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=20, history_size=100, line_search_fn='strong_wolfe',
                               tolerance_grad=0, tolerance_change=0)
        def closure():
            lb.zero_grad(); l = ka.loss_fn(net(tr, allidx), Ttr) / L0; l.backward(); return l
        for k in range(1, 61):
            lb.step(closure)
            if k in (1, 5) or k % 10 == 0: print(f'[{target}{DTAG} finish {seed}] L-BFGS round {k}: val {err(net, va, Tva):.3g}', flush=True)
    v, t = err(net, va, Tva), err(net, te, Tte)
    Q = 2 * K * len(cyc)
    log(dict(target=target, stage='finish', seed=seed, cyc=cyc, d=DREG, K=K, queries=Q, val_adam=va_a, test_adam=te_a,
             val_final=v, test_final=t, alpha=abs(float(net.reg.scale)), seconds=time.time() - t0))
    torch.save(net.state_dict(), SNAP / f'{target}_structfree_final{DTAG}_s{seed}.pt')
    print(f'[{target}{DTAG} finish {seed}] FINAL val {v:.3g} test {t:.3g} Q={Q} ({time.time()-t0:.0f}s)', flush=True)
