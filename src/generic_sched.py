"""RegKAN with a structure-free schedule on time evolution (heis, ising) and the second-order response (J3).
The schedule cycles through all inputs, (0, 1, ..., n-1)^r, and EVERY slot carries a GQSP |+>-readout edge
(no raw slots), so neither the order of the inputs nor which input is the observable is given to the model.
Same data, edge kind (gqspp, offset K//2), register (ka.Reg) and optimizer (Adam + cosine) as tune.py / response_batch.py.
  time evolution: inputs A (0), B (1); the structured schedule is A, B, A with B raw.
  response J3:    inputs H (0), A, B, C (1-3); the structured schedule is the sandwich 1,0,2,0,3,0,1 with 1-3 raw.
Usage: python generic_sched.py TARGET R D_REG SEED [STEPS=4000] [K=11] [LR=0.03]
Results: data/generic_sched.jsonl; edges and predictions in data/snapshots.
"""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beat import ka, torch, KAG
import response as R

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'data/generic_sched.jsonl'
SNAP = ROOT / 'data/snapshots'


def data(target):
    if target == 'J3':
        return R.datasets('J3'), 4
    g = torch.Generator().manual_seed(11)
    tr = ka.make_data(target, 2, 4, 2000, g); te = ka.make_data(target, 2, 4, 300, g); va = ka.make_data(target, 2, 4, 300, g)
    return (tr, te, va), 2


def run(target, r, d, seed, steps=4000, K=11, lr=0.03):
    ((tr, Ttr), (te, Tte), (va, Tva)), n = data(target)
    sched = [k for _ in range(r) for k in range(n)]
    torch.manual_seed(seed)
    net = KAG(K, sched, set(), 'gqspp'); net.reg = ka.Reg(len(sched), d)
    opt = torch.optim.Adam(net.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = torch.Generator().manual_seed(seed); t0 = time.time()
    for step in range(steps):
        idx = torch.randint(Ttr.shape[0], (256,), generator=rng)
        loss = ka.loss_fn(net(tr, idx), Ttr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        Y = net(te, torch.arange(300)); err = ka.rel_err(Y, Tte); verr = ka.rel_err(net(va, torch.arange(300)), Tva)
        x = torch.linspace(-1, 1, 401, dtype=torch.float64)
        E = np.array([net.edges[k](x).numpy() for k in range(len(sched))])
    Q = 2 * K * len(sched)
    rec = dict(target=target, model='reg_cyclic_alledges', r=r, d=d, K=K, sched=sched, queries=Q, seed=seed, lr=lr,
               steps=steps, test_error=err, val_error=verr, alpha=abs(float(net.reg.scale)), seconds=time.time() - t0)
    with open(RES, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
    np.savez(SNAP / f'{target}_cyclic_r{r}_d{d}_st{steps}_lr{lr}_s{seed}.npz', Y=Y.numpy(), T=Tte.numpy(), err=err, x=x.numpy(),
             edges=E, sched=np.array(sched), Q=Q)
    print(f'{target} cyclic r={r} d={d} K={K} Q={Q} steps={steps} seed={seed} test={err:.3g} val={verr:.3g} '
          f'alpha={rec["alpha"]:.3g} {rec["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    kw = {}
    if len(a) > 4: kw['steps'] = int(a[4])
    if len(a) > 5: kw['K'] = int(a[5])
    if len(a) > 6: kw['lr'] = float(a[6])
    run(a[0], int(a[1]), int(a[2]), int(a[3]), **kw)
