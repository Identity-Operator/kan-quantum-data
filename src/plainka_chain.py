"""Plain KA (edges + summing nodes, no register) on the anticommutator chain C_m, same data as tune.py chain runs.
Network: m operator inputs -> L hidden layers of `width` summing nodes -> one output node. Every edge is a real
Chebyshev polynomial of degree K applied through eigenvalues; each hidden node is divided by the bound
r = sum |coefficients| of its incoming edges, so its eigenvalues stay in [-1, 1] (as QKAN4 in response_baselines.py).
Queries: applications(input) = 1, applications(node) = sum over incoming edges of degree * applications(source);
Q = 2 * applications(output), the convention of tune.py (Q = 10 for the C_3 register).
Usage: python plainka_chain.py M DEPTH WIDTH K SEED [STEPS=4000] [LR=0.03]
Results: data/plainka_chain.jsonl; test predictions in data/snapshots.
"""
import sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from beat import ka, torch
from baselines2 import cheb_apply

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'data/plainka_chain.jsonl'
SNAP = ROOT / 'data/snapshots'


def chain_data(m, D, n, g):                      # identical to tune.py (same generator, same draw order)
    ins = [ka.eig(ka.herm_ensemble(n, D, g)) for _ in range(m)]
    C = ins[0][0]
    for k in range(1, m):
        C = C @ ins[k][0] + ins[k][0] @ C
    return ins, C


class PlainKA(torch.nn.Module):
    def __init__(s, m, depth, width, K):
        super().__init__()
        sizes = [m] + [width] * depth + [1]
        s.W = torch.nn.ParameterList([torch.nn.Parameter(0.3 * torch.randn(a, b, K + 1, dtype=torch.float64))
                                      for b, a in zip(sizes[:-1], sizes[1:])])   # W[l][out, in, :]
        s.K, s.sizes = K, sizes

    def applications(s):
        app = [1] * s.sizes[0]
        for l in range(len(s.W)):
            app = [sum(s.K * a for a in app)] * s.sizes[l + 1]
        return app[0]

    def forward(s, ins, idx):
        X = [(Q[idx], lam[idx]) for M, Q, lam in ins]
        for l, W in enumerate(s.W):
            nodes = []
            for j in range(W.shape[0]):
                v = sum(cheb_apply(Qv, lv, W[j, i]) for i, (Qv, lv) in enumerate(X))
                if l < len(s.W) - 1:                                   # hidden node: normalize, diagonalize
                    v = (v + v.mH) / 2 / (W[j].abs().sum() + 1e-9)
                    lam, Q = torch.linalg.eigh(v); nodes.append((Q, lam.clamp(-1, 1)))
                else:
                    nodes.append(v)
            X = nodes
        return X[0]


def run(m, depth, width, K, seed, steps=4000, lr=0.03, D=4):
    g = torch.Generator().manual_seed(11)
    (tr, Ttr), (te, Tte), (va, Tva) = chain_data(m, D, 2000, g), chain_data(m, D, 300, g), chain_data(m, D, 300, g)
    torch.manual_seed(seed)
    net = PlainKA(m, depth, width, K); Q = 2 * net.applications()
    opt = torch.optim.Adam(net.parameters(), lr=lr); t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, 2000, (256,))
        loss = ((net(tr, idx) - Ttr[idx]).abs() ** 2).sum() / (Ttr[idx].abs() ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Y = net(te, torch.arange(300)); err = ka.rel_err(Y, Tte); verr = ka.rel_err(net(va, torch.arange(300)), Tva)
    rec = dict(target='chain', model='plainka', m=m, depth=depth, width=width, K=K, queries=Q, D=D, seed=seed, lr=lr,
               steps=steps, test_error=err, val_error=verr, seconds=time.time() - t0)
    with open(RES, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    np.savez(SNAP / f'chain{m}_plainka_L{depth}_w{width}_K{K}_s{seed}.npz', Y=Y.numpy(), T=Tte.numpy(), err=err, Q=Q)
    print(f'plainka m={m} depth={depth} width={width} K={K} Q={Q} seed={seed} test={err:.3g} val={verr:.3g} '
          f'{rec["seconds"]:.0f}s', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    run(int(a[0]), int(a[1]), int(a[2]), int(a[3]), int(a[4]), *(int(a[5]),) if len(a) > 5 else (),
        **(dict(lr=float(a[6])) if len(a) > 6 else {}))
