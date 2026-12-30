"""Plain KA on the time evolution e^{iAt}Be^{-iAt} at Q = 88, the Q of the structure-free RegKAN.
Same data as sf_run.py (ka.make_data, generator seed 11, train 2000, test
300, validation 300; heis = random Hermitian inputs with t = 1.5, ising = transverse-field Ising chain with t = 2), same
loss (ka.loss_fn) and same recipe as the RegKAN runs of sf_run.py:
  screen:  1000 Adam steps (cosine over 4000, batch 256) for every start, recorded with its validation error;
  finish:  4000 Adam steps, then 60 rounds of L-BFGS (20 iterations, strong Wolfe, loss rescaled by its start value, no
           stopping tolerances). The parameters are saved before every round and restored if the round ends in NaN
           (eigh in the inner sums), and the run then stops and records it.
Network: baselines2.QKAN, the plain KA baseline of the paper (real Chebyshev edges through eigenvalues, inner sums divided
by the sum of the absolute values of their coefficients, edges straight from the inputs to the output). CONFIGS gives
networks of depth 0 and 1, with one or two inner sums and outer edges of degree 2 or 3, all with exactly 44 uses
(Q = 88); |s| is QKAN.alpha().
Usage: python plainka_tevo.py TARGET D CONFIG LR screen A B | python plainka_tevo.py TARGET D CONFIG LR finish S
Results: data/plainka_tevo.jsonl; models data/snapshots/plainka_tevo_*.pt
"""
import sys, os, time, json, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch
from baselines2 import QKAN, apps

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'data/plainka_tevo.jsonl'
SNAP = ROOT / 'data/snapshots'
CONFIGS = {   # name: (K0A, K0B, [(K2, K1A, K1B), ...]); uses = K0A + K0B + sum K2 (K1A + K1B) = 44
    'd0':        (22, 22, []),
    'd1_w1_k2':  (2, 2, [(2, 10, 10)]),
    'd1_w1_k3':  (1, 1, [(3, 7, 7)]),
    'd1_w1_k3b': (8, 6, [(3, 5, 5)]),
    'd1_w2_k2':  (2, 2, [(2, 5, 5), (2, 5, 5)]),
    'd1_w2_k3':  (1, 1, [(3, 4, 3), (3, 4, 3)]),
}
SMOKE = os.environ.get('PT_SMOKE') == '1'
N1, N4, NR = (20, 40, 1) if SMOKE else (1000, 4000, 60)
target, D, cname, LR, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5]
cfg = CONFIGS[cname]; assert apps(cfg) == 44, (cname, apps(cfg)); Q = 2 * apps(cfg)
g = torch.Generator().manual_seed(11)
(tr, Ttr), (te, Tte), (va, Tva) = [ka.make_data(target, 2, D, n, g) for n in (2000, 300, 300)]
TAG = f'{target}_D{D}_{cname}_lr{LR}'
t_start = time.time()
say = lambda s: print(f'[pka {TAG} +{time.time() - t_start:.0f}s] {s}', flush=True)
err = lambda net, X, T: float(ka.rel_err(net(X, torch.arange(T.shape[0])), T))


def log(rec):
    if SMOKE: return
    with open(RES, 'a') as fh:
        fh.write(json.dumps(dict(target=target, D=D, model='plainka', config=cname, cfg=cfg, Q=Q, lr=LR, **rec)) + '\n')


def start(seed):
    torch.manual_seed(seed); net = QKAN(cfg)
    opt = torch.optim.Adam(net.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    return net, opt, sch, torch.Generator().manual_seed(seed)


def adam(net, opt, sch, gen, n, seed):
    for s in range(1, n + 1):
        i = torch.randint(Ttr.shape[0], (256,), generator=gen)
        loss = ka.loss_fn(net(tr, i), Ttr[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 500 == 0 or (SMOKE and s % 10 == 0):
            say(f'start {seed} Adam {s}: batch loss {float(loss):.3g}, val {err(net, va, Tva):.3g}')


if mode == 'screen':
    for seed in range(int(sys.argv[6]), int(sys.argv[7])):
        t0 = time.time(); net, opt, sch, gen = start(seed); adam(net, opt, sch, gen, N1, seed)
        v, t = err(net, va, Tva), err(net, te, Tte)
        log(dict(stage='screen', seed=seed, val_1k=v, test_1k=t, seconds=time.time() - t0))
        say(f'SCREEN start {seed}: val {v:.4g} test {t:.4g} ({time.time() - t0:.0f}s)')
else:
    seed = int(sys.argv[6]); t0 = time.time(); net, opt, sch, gen = start(seed)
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
    if not SMOKE: torch.save(net.state_dict(), SNAP / f'plainka_tevo_{TAG}_s{seed}.pt')
    say(f'FINAL start {seed}: val {v:.4g} test {t:.4g} |s| {net.alpha():.3f} Q={Q} ({time.time() - t0:.0f}s)')
