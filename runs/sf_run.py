"""Scaling runs for the structure-free RegKAN (2026-11-06), generalizing structfree_final.py to any input size D,
the first- and third-order responses, and the structured time-evolution schedule as a comparison.
Models (K = 11 GQSP |+>-readout edges, offset K//2):
  heis / ising  free:   cycle (A, B)^2, an edge on every slot, d = 4, plain random start
                struct: the structured schedule A, B, A with B raw (as tune.py 'gqspp', Q = 46), d = 4, plain start
  lin  (first order,  i[B(t), A], t = 1.5):                       cycle (H, A, B)^3,       d = 4, labelled start
  J3   (second order, i^2[[C(t1+t2), B(t1)], A], t = 1, 0.5):     cycle (H, A, B, C)^4,    d = 4, labelled start
  J4   (third order,  i^3[[[E(t1+t2+t3), C(t1+t2)], B(t1)], A], t = 1, 0.5, 0.5):
                                                                   cycle (H, A, B, C, E)^5, d = 8, labelled start
Labelled start (diag_resp_label.py): the H-slot edges start at e^{itx} with t spread evenly over [-2, 2] (not the
true times), every observable slot at its own mix of 1 and x. Data: train 2000, test 300, validation 300, generator
seed 11 (as tune.py / response.py). Starts are SELECTED BY VALIDATION ERROR.
  screen A B: starts A..B-1, 1000 Adam steps (lr 0.03, cosine over 4000); prints every 250 steps
  finish S:   start S to 4000 Adam steps (prints every 250), then 60 rounds of L-BFGS (20 iterations each, loss rescaled
              by its start value, no stopping tolerances; prints every round); saves the model
Usage: python sf_run.py TARGET D VARIANT screen A B | python sf_run.py TARGET D VARIANT finish S   (VARIANT free|struct)
Results: data/sf_scaling.jsonl; models in data/snapshots/sf_*.pt
"""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch, KAG, CoherentQSP, signal_data
from cgqsp import build as cg_build
import response as R, response_e5 as R5, response_batch as RB

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]
RES = Path(__import__('os').environ.get('SF_RES', ROOT / 'data/sf_scaling.jsonl'))
SNAP = ROOT / 'data/snapshots'
K = 11; mu = K // 2; T3 = 0.5
import os; SMOKE = os.environ.get('SF_SMOKE') == '1'   # quick local test: 20/40 Adam steps, 2 L-BFGS rounds, no files
N1, N4, NR = (20, 40, 2) if SMOKE else (1000, 4000, 60)
target, D, variant, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
R_OVR = os.environ.get('SF_R')   # optional number of cycle repetitions (default per target)
TAG = f'{target}_D{D}_{variant}' + (f'_r{R_OVR}' if R_OVR else '')
t_start = time.time()
say = lambda s: print(f'[{TAG} {time.strftime("%H:%M:%S")} +{time.time() - t_start:.0f}s] {s}', flush=True)


def make_J4(n, g):
    ins = [ka.eig(ka.herm_ensemble(n, D, g)) for _ in range(5)]
    (H, QH, lH), (A, _, _), (Bm, _, _), (C, _, _), (E, _, _) = ins
    J = R.comm_i(R.heis(E, QH, lH, R.T1 + R.T2 + T3), R.heis(C, QH, lH, R.T1 + R.T2))
    return ins, R.comm_i(R.comm_i(J, R.heis(Bm, QH, lH, R.T1)), A)


# leak checks (2026-11-07): variant free-<mode> is the structure-free model with a modified labelled start
#   rev: the H-slot start times reversed; perm: randomly permuted (per start); narrow: spread over [-1, 1]; wide: [-4, 4];
#   mix: no time-evolution role, H slots start at mixes of 1 and x like the observable slots;
#   late: the usual start, but the response has delays (t1, t2) = (1.5, 1.0), so its times -1.5, -1.0, 2.5 leave [-2, 2]
MODE = variant.split('-', 1)[1] if variant.startswith('free-') else ''
if MODE == 'late':
    R.T1, R.T2 = 1.5, 1.0


def data():
    g = torch.Generator().manual_seed(11)
    if target in ('heis', 'ising'):
        return [ka.make_data(target, 2, D, n, g) for n in (2000, 300, 300)], 2
    if target == 'J4':
        return [make_J4(n, g) for n in (2000, 300, 300)], 5
    return list(R.datasets(target, D=D)), (4 if target == 'J3' else 3)


((tr, Ttr), (te, Tte), (va, Tva)), n_in = data()
BASE = variant in ('su2', 'cgqspp')   # baselines on the structure-free cycle, not told the structure either
PRUNED = variant.startswith('pruned-')   # retrain a schedule pruned from a trained structure-free model
if BASE:
    tr, te, va = signal_data(tr), signal_data(te), signal_data(va)
if PRUNED:
    spec = json.load(open(SNAP / f'{variant}.json')); sched, raw, d = spec['sched'], set(spec['raw']), spec['d']
elif variant == 'struct':   # the structured schedules of the paper (time evolution A,B,A; linear and sandwich responses)
    sched, raw = {'heis': ([0, 1, 0], {1}), 'ising': ([0, 1, 0], {1}), 'lin': (R.SCHED['lin'][0], set(R.SCHED['lin'][1])),
                  'J3': (R.SCHED['J3'][0], set(R.SCHED['J3'][1]))}[target]; d = 4
else:
    r = int(R_OVR) if R_OVR else {'heis': 2, 'ising': 2, 'lin': 3, 'J3': 4, 'J4': 5}[target]
    sched, raw, d = [k for _ in range(r) for k in range(n_in)], set(), (8 if target == 'J4' else 4)
LABELLED = variant.startswith('free') and target in ('lin', 'J3', 'J4')
hslots = [k for k, v in enumerate(sched) if v == 0]; obs = [k for k, v in enumerate(sched) if v != 0 and v not in raw]
H_T = np.linspace(*{'narrow': (-1, 1), 'wide': (-4, 4)}.get(MODE, (-2, 2)), len(hslots))
if MODE == 'rev': H_T = H_T[::-1]
ALPHA = np.linspace(0.05, 0.95, max(len(obs), 1))
Q = 2 * sum(1 if v in raw else K for v in sched)   # baselines: K uses per slot, the same Q
err = lambda net, X, T: float(ka.rel_err(net(X, torch.arange(T.shape[0])), T))


def mix_angles(a, rng):
    p = np.zeros(K + 1, complex); p[mu] = a; p[mu + 1] = p[mu - 1] = (1 - a) / 2
    p = 0.999 * (p + 1e-6 * (rng.standard_normal(K + 1) + 1j * rng.standard_normal(K + 1)))
    return torch.as_tensor(RB.gqsp_angles(p))


LR = 0.1 if variant == 'cgqspp' else 0.03   # baseline learning rates and initial scales as tuned in response_batch


def start(seed):
    torch.manual_seed(seed)
    if BASE:
        if variant == 'su2':
            net = CoherentQSP([v for v in sched for _ in range(K)], 'su2')
            with torch.no_grad(): net.angles.mul_(1.0)
        else:
            net = cg_build(sched, set(), K, True)
            with torch.no_grad(): net.ang.mul_(0.1 / 0.5)
        opt = torch.optim.Adam(net.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
        return net, opt, sch, torch.Generator().manual_seed(seed)
    net = KAG(K, sched, raw, 'gqspp'); net.reg = ka.Reg(len(sched), d)
    if PRUNED:   # warm edges from the trained model (slot map), register from a random start
        src = torch.load(SNAP / spec['source'])
        with torch.no_grad():
            for k, ok in enumerate(spec['slot_map']):
                if sched[k] not in raw: net.edges[k].ang.copy_(src[f'edges.{ok}.ang'])
    if LABELLED:
        rng = np.random.default_rng(seed)
        HT = rng.permutation(H_T) if MODE == 'perm' else H_T
        with torch.no_grad():
            for k in range(len(sched)):
                if MODE == 'mix':
                    net.edges[k].ang.copy_(mix_angles(np.linspace(0.05, 0.95, len(sched))[k], rng))
                elif k in hslots:
                    t_ = R5.TruncEdge(float(HT[hslots.index(k)]), K)
                    net.edges[k].ang.copy_(torch.as_tensor(RB.gqsp_angles(t_.a.numpy() / t_.c)))
                else:
                    net.edges[k].ang.copy_(mix_angles(ALPHA[obs.index(k)], rng))
    opt = torch.optim.Adam(net.parameters(), lr=LR); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    return net, opt, sch, torch.Generator().manual_seed(seed)


def adam(net, opt, sch, g, s0, s1, seed):
    for s in range(s0 + 1, s1 + 1):
        i = torch.randint(Ttr.shape[0], (256,), generator=g)
        loss = ka.loss_fn(net(tr, i), Ttr[i]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 250 == 0 or (SMOKE and s % 20 == 0):
            say(f'start {seed} Adam {s}: batch loss {float(loss):.3g}, val {err(net, va, Tva):.3g}')


def log(rec):
    if SMOKE and 'SF_RES' not in os.environ: return
    with open(RES, 'a') as fh:
        fh.write(json.dumps(dict(target=target, D=D, variant=variant, r=len(sched) // n_in, Q=Q, d=d, sched=sched, **rec)) + '\n')


say(f'{len(sched)} slots, Q = {Q}, d = {d}, labelled start: {LABELLED}, cuda: {torch.cuda.is_available()}')
if mode == 'screen':
    for seed in range(int(sys.argv[5]), int(sys.argv[6])):
        t0 = time.time(); net, opt, sch, g = start(seed); adam(net, opt, sch, g, 0, N1, seed)
        v, t = err(net, va, Tva), err(net, te, Tte)
        log(dict(stage='screen', seed=seed, val_1k=v, test_1k=t, seconds=time.time() - t0))
        say(f'SCREEN start {seed}: val {v:.3g} test {t:.3g} ({time.time() - t0:.0f}s)')
else:
    seed = int(sys.argv[5]); t0 = time.time(); net, opt, sch, g = start(seed)
    adam(net, opt, sch, g, 0, N4, seed); va_a, te_a = err(net, va, Tva), err(net, te, Tte)
    say(f'start {seed} after 4000 Adam steps: val {va_a:.3g} test {te_a:.3g}')
    allidx = torch.arange(Ttr.shape[0]); L0 = float(ka.loss_fn(net(tr, allidx), Ttr))
    if L0 > 1e-20:
        lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=20, history_size=100, line_search_fn='strong_wolfe',
                               tolerance_grad=0, tolerance_change=0)
        def closure():
            lb.zero_grad(); l = ka.loss_fn(net(tr, allidx), Ttr) / L0; l.backward(); return l
        for k in range(1, NR + 1):
            lb.step(closure); say(f'start {seed} L-BFGS round {k}/{NR}: val {err(net, va, Tva):.3g}')
    v, t = err(net, va, Tva), err(net, te, Tte)
    log(dict(stage='finish', seed=seed, val_adam=va_a, test_adam=te_a, val_final=v, test_final=t,
             alpha=abs(float(net.scale if BASE else net.reg.scale)), seconds=time.time() - t0))
    if not SMOKE: torch.save(net.state_dict(), SNAP / f'sf_{TAG}_s{seed}.pt')
    say(f'FINAL start {seed}: val {v:.3g} test {t:.3g} Q={Q} ({time.time() - t0:.0f}s)')
