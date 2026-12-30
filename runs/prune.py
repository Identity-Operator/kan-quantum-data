"""Prune a trained structure-free model to the schedule it actually uses (2026-11-06).
From the word read-out (as readout_sf.py): a slot is dropped if its edge is a no-op (~ constant) or if the words that
apply it carry less than CUT of the total output weight (sum over the heaviest words of ||term|| on the test set).
Kept slots whose edge passes its input through (~ a + b x) become raw slots (one query instead of K) when every kept
slot of that input does; the others keep their edges and are warm-started from the trained angles by sf_run.py.
Writes data/snapshots/pruned-NAME.json for  sf_run.py TARGET D pruned-NAME finish S.
Changed 2026-11-17 (the test set is used only for the reported errors): the word weights are
computed on the VALIDATION inputs, and every edge is classified on the pooled eigenvalues of its input in the
validation set instead of a uniform grid on [-1, 1] (the grid had marked the Ising B edge, linear to 0.3% on the data,
as a full edge). PRUNE_OLD=1 restores the old behaviour (test inputs, uniform grid) for the records made before.
Usage: python prune.py NAME TARGET D R d SNAPSHOT [CUT=0.02]
"""
import sys, json, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from beat import ka, torch, KAG
import response as R

name, target, D, r, d, snap = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
CUT = float(sys.argv[7]) if len(sys.argv) > 7 else 0.02
SNAP = Path(__file__).resolve().parents[1] / 'data/snapshots'; K = 11
g = torch.Generator().manual_seed(11)
if target in ('heis', 'ising'):
    sets, n_in = [ka.make_data(target, 2, D, n, g) for n in (2000, 300, 300)], 2
else:
    sets, n_in = list(R.datasets(target, D=D)), (4 if target == 'J3' else 3)
OLD = os.environ.get('PRUNE_OLD') == '1'
te, Tte = sets[1] if OLD else sets[2]; T = Tte.numpy(); nT = np.linalg.norm(T)   # te = the inputs the weights are computed on
sched = [k for _ in range(r) for k in range(n_in)]; L = len(sched)
net = KAG(K, sched, set(), 'gqspp'); net.reg = ka.Reg(L, d); net.load_state_dict(torch.load(SNAP / snap)); net.eval()
kind, kappa = [], {}
for k in range(L):
    x = torch.linspace(-1, 1, 401, dtype=torch.float64) if OLD else te[sched[k]][2].flatten()
    X = x.numpy()
    with torch.no_grad(): e = net.edges[k](x).numpy()
    def res(F):
        F = np.atleast_2d(F).T.astype(complex); c, *_ = np.linalg.lstsq(F, e, rcond=None)
        return np.linalg.norm(e - F @ c) / np.linalg.norm(e), c
    r1, c1 = res(np.ones(len(X))); rl, _ = res(np.stack([np.ones(len(X)), X], 0))
    if r1 < 0.01: kind.append('noop'); kappa[k] = complex(c1[0])
    elif rl < 0.03: kind.append('pass')
    else: kind.append('edge')
act = [k for k in range(L) if kind[k] != 'noop']
with torch.no_grad():
    U = net.reg.unitaries().numpy(); s = complex(net.reg.scale); h = d // 2
P0 = np.diag([1.] * h + [0.] * h).astype(complex); P1 = np.diag([0.] * h + [1.] * h).astype(complex)
V = U[0][:, 0][None, :]
for k in range(L):
    V = (U[k + 1] @ ((P0 + kappa[k] * P1) @ V.T)).T if k in kappa else \
        np.concatenate([(U[k + 1] @ (P0 @ V.T)).T, (U[k + 1] @ (P1 @ V.T)).T], 0)
c = s * V[:, 0]
with torch.no_grad():
    E = {k: ka.fnc(te[sched[k]][1], te[sched[k]][2], lambda z, k=k: net.edges[k](z)).numpy() for k in act}
use = np.zeros(L); tot = 0.
for b in np.argsort(-np.abs(c))[:256]:
    F = np.broadcast_to(np.eye(D, dtype=complex), T.shape).copy()
    for i, k in enumerate(act):
        if (b >> i) & 1: F = E[k] @ F
    w = np.linalg.norm(c[b] * F) / nT; tot += w
    for i, k in enumerate(act):
        if (b >> i) & 1: use[k] += w
keep = [k for k in act if use[k] / tot >= CUT]
new = [sched[k] for k in keep]
raw = sorted({v for v in set(new) if all(kind[k] == 'pass' for k in keep if sched[k] == v)})
Q = 2 * sum(1 if v in raw else K for v in new)
spec = dict(source=snap, target=target, D=D, d=d, slot_map=keep, sched=new, raw=raw, Q=Q, Q_source=2 * K * L, cut=CUT,
            usage={str(k): round(use[k] / tot, 4) for k in range(L)}, kinds=kind,
            weights_on='test (old)' if OLD else 'validation', classify_on='uniform grid (old)' if OLD else 'validation eigenvalues')
json.dump(spec, open(SNAP / f'pruned-{name}.json', 'w'), indent=1)
print(f'{name}: slot kinds {kind}')
print(f'  usage share per slot: ' + ' '.join(f'{k}:{use[k] / tot:.3f}' for k in range(L)))
print(f'  kept slots {keep} -> schedule {new}, raw inputs {raw}, Q {2 * K * L} -> {Q}')
