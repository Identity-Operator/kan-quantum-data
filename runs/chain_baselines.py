"""The two QSP baselines on the chain C_m, on the structure-free cyclic schedule (2026-11-17).
Schedule: (1, ..., m)^m, the cycle of chain_scaling.py, one use of W(A_v) per slot, so Q = 2 m^2, the same Q as the
structure-free RegKAN on the chain. Neither model is told the words.
  su2:    M-QSP, CoherentQSP(sched, 'su2') as in sf_run.py: one signal qubit shared by all uses, an SU(2) rotation
          before, between and after the uses, output s Herm(<0|V|0>), learning rate 0.03.
  cgqspp: M-QSP with controlled uses, cgqsp.build(sched, {}, 1, plus=True) as in sf_run.py with K = 1: one control
          qubit, every use a forward use applied when the control is |0>, one shared ancilla of W in |+>, SU(2) on the
          control between all uses, learning rate 0.1, initial angles scaled by 0.2 as in sf_run.py.
Data: chain_data with generator seed 11, train 2000 and test 300 as in chain_scaling.py (identical sets), then a
validation set of 300. D = 4 for m <= 4 and 8 for m >= 5. Training: the chain recipe of chain_scaling.py, Adam 0.03
(0.1 for cgqspp) with cosine over 4000 steps (batch 256), then 10 rounds of L-BFGS (20 iterations, loss rescaled by its
start value, no tolerances). Every start is trained in full and reported, with its validation error.
Usage: python chain_baselines.py M VARIANT SEED     (CB_SMOKE=1: 20 Adam steps, 1 L-BFGS round, no files)
Results: data/chain_baselines.jsonl; models in data/snapshots.
"""
import sys, os, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch, CoherentQSP, signal_data
from cgqsp import build as cg_build
from plainka_chain import chain_data, ROOT

m, variant, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); D = 4 if m <= 4 else 8
SMOKE = os.environ.get('CB_SMOKE') == '1'
NA, NR = (20, 1) if SMOKE else (4000, 10)
g = torch.Generator().manual_seed(11)
(tr, Ttr), (te, Tte), (va, Tva) = chain_data(m, D, 2000, g), chain_data(m, D, 300, g), chain_data(m, D, 300, g)
tr, te, va = signal_data(tr), signal_data(te), signal_data(va)
sched = [k for _ in range(m) for k in range(m)]
torch.manual_seed(seed)
if variant == 'su2':
    net, lr = CoherentQSP(list(sched), 'su2'), 0.03
elif variant == 'cgqspp':
    net, lr = cg_build(sched, set(), 1, True), 0.1
    with torch.no_grad(): net.ang.mul_(0.1 / 0.5)
else:
    sys.exit('VARIANT must be su2 or cgqspp')
Q = 2 * len(sched)
err = lambda X, T: float(ka.rel_err(net(X, torch.arange(T.shape[0])), T))
loss_of = lambda idx: ((net(tr, idx) - Ttr[idx]).abs() ** 2).sum() / (Ttr[idx].abs() ** 2).sum()
tag = f'[cb m={m} {variant} s={seed}]'
t0 = time.time(); opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
rng = torch.Generator().manual_seed(seed); e1k = None
for s in range(1, NA + 1):
    i = torch.randint(2000, (256,), generator=rng)
    loss = loss_of(i); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s == 1000: e1k = err(te, Tte)
    if s % 500 == 0 or SMOKE and s % 10 == 0:
        print(f'{tag} Adam {s}: test {err(te, Tte):.3g} val {err(va, Tva):.3g} ({time.time() - t0:.0f}s)', flush=True)
e_adam, v_adam = err(te, Tte), err(va, Tva); allidx = torch.arange(2000); L0 = float(loss_of(allidx))
lb = torch.optim.LBFGS(net.parameters(), lr=1, max_iter=20, history_size=100, line_search_fn='strong_wolfe',
                       tolerance_grad=0, tolerance_change=0)
def closure():
    lb.zero_grad(); l = loss_of(allidx) / L0; l.backward(); return l
for k in range(1, NR + 1 if L0 > 1e-20 else 1):
    lb.step(closure); print(f'{tag} L-BFGS {k}: test {err(te, Tte):.3g} val {err(va, Tva):.3g} ({time.time() - t0:.0f}s)', flush=True)
ef, vf, sec = err(te, Tte), err(va, Tva), time.time() - t0
rec = dict(target='chain', study='baselines', schedule='cyclic', r=m, m=m, slots=len(sched), Q=Q, D=D, variant=variant,
           seed=seed, lr=lr, test_1k=e1k, test_adam=e_adam, val_adam=v_adam, test_final=ef, val_final=vf,
           scale=abs(float(net.scale)), seconds=sec)
print(f'{tag} FINAL: test {ef:.4g} val {vf:.4g} |s| {rec["scale"]:.3g} Q={Q} ({sec:.0f}s)', flush=True)
if not SMOKE:
    with open(ROOT / 'data/chain_baselines.jsonl', 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    torch.save(net.state_dict(), ROOT / f'data/snapshots/chain_baselines_m{m}_{variant}_s{seed}.pt')
