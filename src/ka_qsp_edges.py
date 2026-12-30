"""KA + register with bounded-by-construction edges: each edge is a QSP polynomial
p(x) = <0| R_K W(x) R_{K-1} ... W(x) R_0 |0>,  W(x) = [[x, i sqrt(1-x^2)], [i sqrt(1-x^2), x]],  R_k in SU(2),
so |p(x)| <= 1 on [-1, 1], each edge costs exactly K queries, and the certified normalization is alpha = |s|.
Usage: python ka_qsp_edges.py TARGET m D q K steps lr seed [alpha_penalty]
"""
import json
import math
import sys
import time

import torch

import ka_gpu as G


def su2(a, b, c):  # Rz(a) Ry(b) Rz(c), batched over the leading dimension
    ea, ec = torch.exp(-0.5j * a), torch.exp(-0.5j * c)
    cb, sb = torch.cos(b / 2).to(G.CD), torch.sin(b / 2).to(G.CD)
    return torch.stack([torch.stack([ea * cb * ec, -ea * sb * ec.conj()], -1),
                        torch.stack([ea.conj() * sb * ec, ea.conj() * cb * ec.conj()], -1)], -2)


class QSPEdge(torch.nn.Module):
    def __init__(s, K):
        super().__init__()
        s.K = K
        s.ang = torch.nn.Parameter(0.3 * torch.randn(K + 1, 3, dtype=G.RD))

    def forward(s, lam):  # lam (...,) real in [-1, 1] -> p(lam) complex, |p| <= 1
        x = lam.to(G.CD)
        sq = 1j * torch.sqrt((1 - lam ** 2).clamp(min=0)).to(G.CD)
        W = torch.stack([torch.stack([x, sq], -1), torch.stack([sq, x], -1)], -2)  # (..., 2, 2)
        R = su2(s.ang[:, 0].to(G.CD), s.ang[:, 1].to(G.CD), s.ang[:, 2].to(G.CD))
        M = R[0].expand(*lam.shape, 2, 2)
        for k in range(1, s.K + 1):
            M = R[k] @ (W @ M)
        return M[..., 0, 0]


class MixedEdge(torch.nn.Module):
    """(P_K + P_{K-1}) / 2: two QSP sequences of opposite parity combined by LCU; |p| <= 1, 2K-1 queries."""

    def __init__(s, K):
        super().__init__()
        s.a, s.b = QSPEdge(K), QSPEdge(K - 1)

    def forward(s, lam):
        return 0.5 * (s.a(lam) + s.b(lam))


class KAQSP(torch.nn.Module):
    def __init__(s, K, d, sched, raw, mixed=False):
        super().__init__()
        s.sched, s.raw = sched, raw
        s.edges = torch.nn.ModuleList([(MixedEdge(K) if mixed else QSPEdge(K)) for _ in sched])
        s.reg = G.Reg(len(sched), d)

    def forward(s, ins, idx):
        Xs = []
        for k, v in enumerate(s.sched):
            M, Q, lam = ins[v]
            Xs.append(M[idx] if v in s.raw else G.fnc(Q[idx], lam[idx], s.edges[k]))
        return s.reg(Xs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    tgt, m, D, q, K, steps, lr, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), \
        int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8])
    lam_pen = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
    mixed = len(sys.argv) > 10 and sys.argv[10] == "mixed"
    g = torch.Generator().manual_seed(11)
    tr, Ttr = G.to_dev(*G.make_data(tgt, m, D, 2000, g))
    te, Tte = G.to_dev(*G.make_data(tgt, m, D, 300, g))
    sched, raw = G.schedule(tgt, m)
    torch.manual_seed(seed)
    net = KAQSP(K, 2 ** q, sched, raw, mixed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    t0 = time.time()
    for _ in range(steps):
        idx = torch.randint(0, 2000, (256,))
        loss = G.loss_fn(net(tr, idx), Ttr[idx]) + lam_pen * net.reg.scale ** 2
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        err = G.rel_err(net(te, torch.arange(300)), Tte)
        x = torch.linspace(-1, 1, 401, dtype=G.RD)
        pmax = max(e(x).abs().max().item() for e in net.edges)
    rec = dict(model="ka_qsp", target=tgt, m=m, D=D, q=q, K=K, steps=steps, lr=lr, seed=seed, penalty=lam_pen,
               queries=(2 * sum(1 if v in raw else 2 * K - 1 for v in sched) if mixed else G.queries(tgt, m, K)),
               edge="mixed" if mixed else "single", err=err, alpha=abs(net.reg.scale.item()), max_edge_modulus=pmax,
               time=time.time() - t0)
    with open("qsp_edges_results.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{tgt} m={m} K={K} {rec['edge']} seed={seed} pen={lam_pen} Q={rec['queries']} err={err*100:.4g}% "
          f"alpha={rec['alpha']:.3g} max|p|={pmax:.4f} ({rec['time']:.0f}s)", flush=True)
