"""Plain KA on the chain C_m with the full chain recipe (2026-11-17).
The plain KA chain runs of plainka_chain.py used Adam alone (fixed lr 0.03, 4000 steps) and one start. Every
model gets the recipe of the structure-free RegKAN (chain_scaling.py), so this script trains the same networks
(plainka_chain.PlainKA: real Chebyshev edges through eigenvalues, hidden nodes normalized by the sum of |coefficients|,
no skip connections) with: Adam lr 0.03 with cosine over 4000 steps (batch 256, seeded), then 10 rounds of L-BFGS (20
iterations, strong Wolfe, loss rescaled by its start value, no tolerances). The hidden nodes are diagonalized with eigh,
whose gradient can blow up at degenerate eigenvalues, so the parameters are saved before every L-BFGS round and restored
if the round ends in NaN (the run then stops and records it). Data: chain_data with generator seed 11, train 2000, test
300, validation 300 (identical to plainka_chain.py, chain_scaling.py and chain_baselines.py). D = 4.
Usage: python plainka_chain_full.py M DEPTH WIDTH K SEED     (PKA_SMOKE=1: 20 Adam steps, 1 L-BFGS round, no files)
Results: data/plainka_chain_full.jsonl
"""
import sys, os, time, json, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch
from plainka_chain import chain_data, PlainKA, ROOT

m, depth, width, K, seed = (int(a) for a in sys.argv[1:6]); D = 4
SMOKE = os.environ.get('PKA_SMOKE') == '1'
NA, NR = (20, 1) if SMOKE else (4000, 10)
g = torch.Generator().manual_seed(11)
(tr, Ttr), (te, Tte), (va, Tva) = chain_data(m, D, 2000, g), chain_data(m, D, 300, g), chain_data(m, D, 300, g)
torch.manual_seed(seed)
net = PlainKA(m, depth, width, K); Q = 2 * net.applications()
err = lambda X, T: float(ka.rel_err(net(X, torch.arange(T.shape[0])), T))
loss_of = lambda idx: ((net(tr, idx) - Ttr[idx]).abs() ** 2).sum() / (Ttr[idx].abs() ** 2).sum()
tag = f'[pka m={m} L={depth} w={width} K={K} s={seed} Q={Q}]'
t0 = time.time(); opt = torch.optim.Adam(net.parameters(), lr=0.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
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
nan_round = None
for k in range(1, NR + 1 if L0 > 1e-20 else 1):
    keep = copy.deepcopy(net.state_dict())
    lb.step(closure)
    with torch.no_grad(): lk = float(loss_of(allidx))
    if lk != lk:
        net.load_state_dict(keep); nan_round = k
        print(f'{tag} L-BFGS {k}: NaN, restored the parameters before this round and stopped', flush=True); break
    print(f'{tag} L-BFGS {k}: test {err(te, Tte):.3g} val {err(va, Tva):.3g} ({time.time() - t0:.0f}s)', flush=True)
ef, vf, sec = err(te, Tte), err(va, Tva), time.time() - t0
rec = dict(target='chain', model='plainka', recipe='adam_cosine4000+lbfgs10', m=m, depth=depth, width=width, K=K, Q=Q,
           D=D, seed=seed, test_1k=e1k, test_adam=e_adam, val_adam=v_adam, test_final=ef, val_final=vf,
           nan_round=nan_round, seconds=sec)
print(f'{tag} FINAL: test {ef:.4g} val {vf:.4g} (Adam {e_adam:.4g}) ({sec:.0f}s)', flush=True)
if not SMOKE:
    with open(ROOT / 'data/plainka_chain_full.jsonl', 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    torch.save(net.state_dict(), ROOT / f'data/snapshots/plainka_chain_full_m{m}_L{depth}_w{width}_K{K}_s{seed}.pt')
