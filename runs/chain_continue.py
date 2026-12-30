"""Continue L-BFGS on a saved structure-free chain model (2026-11-17).
The m=6, q=5 (d=32) runs of chain_scaling.py stopped after 10 L-BFGS rounds with the test error still falling
(8.1% and 12.7%). This script rebuilds the same data and model as chain_scaling.py, loads the saved model, checks that
it reproduces the recorded test error, and runs more L-BFGS rounds with the same settings (loss rescaled by its value
at the restart, 20 iterations per round, no stopping tolerances). The L-BFGS curvature memory is not saved by
chain_scaling.py, so it restarts empty. After every round the model is saved to a separate snapshot (the original
snapshot is not touched) and a progress line is printed; at the end one record with the error after every round is
appended to data/chain_continue.jsonl.
Usage: python chain_continue.py M D_REG SEED ROUNDS   (resume: CC_RESUME=ROUNDS_DONE CC_EXPECT=TEST_ERROR_AT_THAT_ROUND)
"""
import sys, os, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch
from plainka_chain import chain_data, ROOT

m, d, seed, rounds = (int(a) for a in sys.argv[1:5]); D = 4 if m <= 4 else 8
g = torch.Generator().manual_seed(11)
(tr, Ttr), (te, Tte) = chain_data(m, D, 2000, g), chain_data(m, D, 300, g)
sched = [k for _ in range(m) for k in range(m)]
torch.manual_seed(seed); reg = ka.Reg(len(sched), d)
RESUME = os.environ.get('CC_RESUME')   # resume from a chain_continue snapshot: CC_RESUME=ROUNDS_DONE (total L-BFGS rounds so far)
src = f'data/snapshots/chain_continue_m{m}_d{d}_s{seed}.pt' if RESUME else f'data/snapshots/chain_scaling_m{m}_d{d}_s{seed}.pt'
reg.load_state_dict(torch.load(ROOT / src, map_location='cpu'))
f = lambda ins, idx: reg([ins[v][0][idx] for v in sched])
err = lambda: float(ka.rel_err(f(te, torch.arange(300)), Tte))
loss_of = lambda idx: ((f(tr, idx) - Ttr[idx]).abs() ** 2).sum() / (Ttr[idx].abs() ** 2).sum()

recorded = None
for line in open(ROOT / 'data/chain_scaling.jsonl'):
    r = json.loads(line)
    if (r.get('m'), r.get('d'), r.get('seed'), r.get('schedule')) == (m, d, seed, 'cyclic'):
        recorded = r['test_final']
e0 = err(); tag = f'[cont m={m} d={d} s={seed}]'
print(f'{tag} loaded: test {e0:.10g}, recorded {recorded}', flush=True)
if RESUME:   # check against the error the log printed for that round (4 significant digits)
    recorded = float(os.environ['CC_EXPECT'])
if recorded is None or abs(e0 - recorded) > (5e-4 * recorded if RESUME else 1e-8 * max(1.0, recorded)):
    sys.exit(f'{tag} MISMATCH: the loaded model does not reproduce the recorded test error')

t0 = time.time(); allidx = torch.arange(2000); L0 = float(loss_of(allidx))
lb = torch.optim.LBFGS(reg.parameters(), lr=1, max_iter=20, history_size=100, line_search_fn='strong_wolfe',
                       tolerance_grad=0, tolerance_change=0)
def closure():
    lb.zero_grad(); l = loss_of(allidx) / L0; l.backward(); return l
errs = []
snap = ROOT / (f'data/snapshots/chain_continue_m{m}_d{d}_s{seed}' + ('_resume.pt' if RESUME else '.pt'))
done_before = int(RESUME) if RESUME else 10
for k in range(1, rounds + 1):
    lb.step(closure); e = err(); errs.append(e)
    torch.save(reg.state_dict(), snap)
    print(f'{tag} L-BFGS {done_before + k}: test {e:.4g}  loss/L0 {float(closure()):.3g}  ({time.time() - t0:.0f}s)', flush=True)
    if e != e:
        print(f'{tag} NaN, stopping', flush=True); break
rec = dict(target='chain', study='scaling_continue', schedule='cyclic', m=m, slots=len(sched), d=d, D=D, seed=seed,
           test_start=e0, rounds_before=done_before, rounds_added=len(errs), test_per_round=errs, test_final=errs[-1],
           scale=abs(float(reg.scale)), seconds=time.time() - t0)
with open(ROOT / 'data/chain_continue.jsonl', 'a') as fh:
    fh.write(json.dumps(rec) + '\n')
print(f'{tag} DONE: {e0:.4g} -> {errs[-1]:.4g} after {len(errs)} more rounds, |s| {rec["scale"]:.4f}', flush=True)
