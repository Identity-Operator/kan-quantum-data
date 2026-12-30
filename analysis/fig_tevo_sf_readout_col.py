"""One-column read-out of the structure-free time-evolution model, random inputs, t = 1.5,
D = 8, start with the lowest validation error. (a) the learned edges of slots 1 and 3, divided by the constant of the best
fit c e^{-+it'x}, against the eigenvalue x of A (real solid, imaginary dashed; e^{-+itx} at the true t dotted);
(b) |c_b| of the 16 choices of which slots to apply, sorted; choices without slot 4 red, with slot 4 grey."""
import sys, json
import numpy as np
import torch
import paper_style as M
from paper_style import plt, COL, BLK, GRY, RED1, INK, label, panel, save, RES, ROOT

sys.path.insert(0, str(ROOT / 'src'))
from beat import ka, KAG

D = 8; SNAP = ROOT / 'data/snapshots'
sf = [json.loads(l) for l in open(RES / 'sf_scaling.jsonl')]


def best_exp(x, e, sign):
    ts = np.linspace(0.5, 3, 25001)
    r = [np.linalg.norm(e - (np.vdot(f, e) / np.vdot(f, f)) * f) for f in (np.exp(sign * 1j * t * x) for t in ts[::50])]
    t0 = ts[::50][int(np.argmin(r))]; ts = np.linspace(t0 - 0.01, t0 + 0.01, 2001)
    best = min(ts, key=lambda t: np.linalg.norm(e - (np.vdot(np.exp(sign * 1j * t * x), e) / len(x)) * np.exp(sign * 1j * t * x)))
    f = np.exp(sign * 1j * best * x); return best, np.vdot(f, e) / np.vdot(f, f)


target, t = 'heis', 1.5
rec = min((r for r in sf if r['target'] == target and r['D'] == D and r['variant'] == 'free' and r['stage'] == 'finish'), key=lambda r: r['val_final'])
g = torch.Generator().manual_seed(11); te, T = [ka.make_data(target, 2, D, n, g) for n in (2000, 300, 300)][1]
net = KAG(11, [0, 1, 0, 1], set(), 'gqspp'); net.reg = ka.Reg(4, 4)
net.load_state_dict(torch.load(SNAP / f"sf_{target}_D{D}_free_s{rec['seed']}.pt")); net.eval()
lamA = te[0][2].flatten().numpy(); xg = np.linspace(-1, 1, 801)
fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 4.6), gridspec_kw=dict(hspace=0.55))
with torch.no_grad():
    for k, sign, c_ in ((0, -1, RED1), (2, +1, BLK)):
        e_data = net.edges[k](torch.tensor(lamA)).numpy(); tfit, cfit = best_exp(lamA, e_data, sign)
        eg = net.edges[k](torch.tensor(xg)).numpy() / cfit
        a.plot(xg, eg.real, color=c_, lw=1.1); a.plot(xg, eg.imag, color=c_, lw=1.1, ls='--')
        print('slot', k + 1, "t'", round(tfit, 4))
    for sign in (-1, 1):
        a.plot(xg, np.cos(t * xg), color=GRY, lw=0.8, ls=':'); a.plot(xg, sign * np.sin(t * xg), color=GRY, lw=0.8, ls=':')
a.set(xlabel='eigenvalue $x$ of $A$', ylabel='edge divided by $c$', xlim=(-1, 1), ylim=(-1.15, 1.85), xticks=[-1, -0.5, 0, 0.5, 1])
from matplotlib.lines import Line2D
a.legend(handles=[Line2D([], [], color=RED1, lw=1.1, label='slot 1, learned'), Line2D([], [], color=BLK, lw=1.1, label='slot 3, learned'),
                  Line2D([], [], color=INK, lw=1.1, label='real part'), Line2D([], [], color=INK, lw=1.1, ls='--', label='imaginary part'),
                  Line2D([], [], color=GRY, lw=0.8, ls=':', label='$e^{\\mp itx}$, true $t$')], loc='upper center', ncol=3, fontsize=5.5, frameon=False, handlelength=1.8, columnspacing=0.8, borderaxespad=0.1)
panel(a, '(a)')
with torch.no_grad():
    U = net.reg.unitaries().numpy(); s = complex(net.reg.scale); d = U.shape[-1]; h = d // 2
P = [np.diag([1.] * h + [0.] * h).astype(complex), np.diag([0.] * h + [1.] * h).astype(complex)]
V = U[0][:, 0][None, :]
for k in range(4):
    V = np.concatenate([(U[k + 1] @ (P[0] @ V.T)).T, (U[k + 1] @ (P[1] @ V.T)).T], 0)
c = np.abs(s * V[:, 0]); order = np.argsort(-c)
names = [''.join(str(k + 1) for k in range(4) if (j >> k) & 1) or '--' for j in order]
cols = [GRY if (j >> 3) & 1 else RED1 for j in order]
b.bar(range(16), np.maximum(c[order], 1e-9), color=cols, width=0.7)
b.set(yscale='log', ylim=(1e-7, 5), xticks=range(16), ylabel='$|c_b|$', xlabel='slots applied by the choice $b$')
b.set_xticklabels(names, rotation=90, fontsize=5.5); b.minorticks_off(); b.grid(axis='x', visible=False)
label(b, 9.0, 0.3, 'with slot 4', GRY, dx=0, ha='left'); label(b, 1.0, 1.5, 'slots 1, 2, 3', RED1, dx=0, ha='left')
panel(b, '(b)')
save(fig, 'fig_tevo_sf_readout_col')
