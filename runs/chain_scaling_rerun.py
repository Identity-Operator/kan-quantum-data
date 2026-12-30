"""RERUN COPY (2026-11-16): identical to chain_scaling.py, but writes chain_scaling_rerun.jsonl and records |s|.
Scaling study (2026-11-05): does structure-free learning of the chain C_m keep working as m grows?
Schedule: cyclic (A_1 ... A_m)^m of raw slots (m^2 slots; contains every ordering of the m letters as a subsequence),
register of d levels, random start SEED. Matrix size D = 4 for m <= 4 and D = 8 for m >= 5 (the memory bounds need
D >= m for matrix inputs). Training: Adam 0.03 + cosine over 4000 steps (batch 256), then L-BFGS with the loss rescaled
by its starting value and no stopping tolerances, 10 rounds of 20 iterations (2026-11-05 restart: was 30). Prints a
progress line every 1000 Adam steps and every L-BFGS round, and a final line with the test errors and wall time. Results: data/chain_scaling_rerun.jsonl.
Usage: python chain_scaling.py M D_REG SEED
"""
import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch
from plainka_chain import chain_data, ROOT

m, d, seed = (int(a) for a in sys.argv[1:4]); D = 4 if m <= 4 else 8
g = torch.Generator().manual_seed(11)
(tr, Ttr), (te, Tte) = chain_data(m, D, 2000, g), chain_data(m, D, 300, g)
sched = [k for _ in range(m) for k in range(m)]
torch.manual_seed(seed); reg = ka.Reg(len(sched), d)
f = lambda ins, idx: reg([ins[v][0][idx] for v in sched])
err = lambda: float(ka.rel_err(f(te, torch.arange(300)), Tte))
loss_of = lambda idx: ((f(tr, idx) - Ttr[idx]).abs() ** 2).sum() / (Ttr[idx].abs() ** 2).sum()
t0 = time.time(); opt = torch.optim.Adam(reg.parameters(), lr=0.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
rng = torch.Generator().manual_seed(seed); e1k = None
tag = f'[prog m={m} d={d} s={seed}]'
for s in range(1, 4001):
    i = torch.randint(2000, (256,), generator=rng)
    loss = loss_of(i); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s == 1000: e1k = err()
    if s % 250 == 0: print(f'{tag} Adam {s}: test {err():.3g} ({time.time() - t0:.0f}s)', flush=True)
e4k = err(); allidx = torch.arange(2000); L0 = float(loss_of(allidx))
lb = torch.optim.LBFGS(reg.parameters(), lr=1, max_iter=20, history_size=100, line_search_fn='strong_wolfe',
                       tolerance_grad=0, tolerance_change=0)
def closure():
    lb.zero_grad(); l = loss_of(allidx) / L0; l.backward(); return l
for k in range(1, 11 if L0 > 1e-20 else 1):   # skip when already exact: rescaling by L0 ~ 1e-30 overflowed to NaN (fixed 2026-11-05)
    lb.step(closure); print(f'{tag} L-BFGS {k}: test {err():.3g} ({time.time() - t0:.0f}s)', flush=True)
ef = err(); sec = time.time() - t0
torch.save(reg.state_dict(), ROOT / f'data/snapshots/chain_scaling_m{m}_d{d}_s{seed}.pt')
rec = dict(target='chain', study='scaling', schedule='cyclic', m=m, slots=len(sched), d=d, D=D, seed=seed,
           test_1k=e1k, test_adam=e4k, test_final=ef, scale=abs(float(reg.scale)), seconds=sec, rerun='2026-11-16 to record |s| and save the model')
with open(ROOT / 'data/chain_scaling_rerun.jsonl', 'a') as fh:
    fh.write(json.dumps(rec) + '\n')
print(f'[scale] m={m} slots={len(sched)} d={d} D={D} start {seed}: 1k {e1k:.3g}  Adam {e4k:.3g}  L-BFGS {ef:.3g}  ({sec:.0f}s)', flush=True)
