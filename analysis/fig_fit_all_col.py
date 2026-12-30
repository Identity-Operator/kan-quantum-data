"""One fit figure per case study with every model in it, one column, panels stacked: the structure-free RegKAN, the
ceiling, plain KA, M-QSP and M-QSP with controlled uses, on the 300 test tuples.
fig_chain_fit_col: chain C_4, D = 4. Ceiling: construction on the shorter schedule. Plain KA: depth three (more queries than RegKAN).
fig_tevo_fit_col:  time evolution, t = 1.5, D = 8. Ceiling: trained structured model.
fig_resp_fit_col:  second-order response, D = 4. Ceiling: construction with truncated Jacobi-Anger edges.
Every trained model is shown at its start with the lowest validation error, as in the separate figures that these replace
(fig_*_sf_fit_col, fig_*_plainka*_col, fig_*_qsp*_col).
(a) one test example; (b) predicted against true entry; (c) predicted against true eigenvalue; (d) |eigenvalue error|
against the true eigenvalue, log axis, a random subset that is the same for every model, dashed: median of each model over
all eigenvalues (left out for the chain, where RegKAN and the ceiling are exact up to rounding).
Usage: fig_fit_all_col.py [chain] [tevo] [resp]   (default: all three)"""
import sys, json
import numpy as np
import torch
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import paper_style as M
from paper_style import plt, COL, BLK, RED1, INK, save, RES, ROOT
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'runs'))
from beat import ka, KAG, CoherentQSP, signal_data
from cgqsp import build as cg_build
SNAP = ROOT / 'data/snapshots'; K = 11; idx = torch.arange(300)
LGR, BLU, ORG = '#a9a8a4', '#2f74b5', '#ee6a2c'
herm = lambda X: 0.5 * (X + np.conj(np.swapaxes(X, -1, -2)))
best = lambda rs: min(rs, key=lambda r: r['val_final'])
read = lambda f: [json.loads(l) for l in open(RES / f)]
rel = lambda Y, T: float(np.sqrt((np.abs(Y - T) ** 2).sum() / (np.abs(T) ** 2).sum()))


def chain():
    from plainka_chain import chain_data, PlainKA
    m, D = 4, 4
    g = torch.Generator().manual_seed(11); chain_data(m, D, 2000, g); te, T = chain_data(m, D, 300, g); Tn = T.numpy()
    sched = [k for _ in range(m) for k in range(m)]; Y = {}
    reg = ka.Reg(len(sched), 4); reg.load_state_dict(torch.load(SNAP / 'chain_scaling_m4_d4_s0.pt')); Y['reg'] = reg([te[v][0][idx] for v in sched]).numpy()
    A = [te[k][0].numpy() for k in range(m)]; W = {(1,)}
    for k in range(2, m): W = {x for w in W for x in (w + (k,), (k,) + w)}
    F = np.zeros_like(Tn)
    for w in W:
        P = np.broadcast_to(np.eye(D, dtype=complex), Tn.shape).copy()
        for v in w + (m,): P = A[v - 1] @ P
        F = F + P
    Y['ceil'] = 2 ** (m - 1) * herm(F / 2 ** (m - 2))
    pk = best([r for r in read('plainka_chain_full.jsonl') if r['m'] == 4 and r['depth'] == 3])
    net = PlainKA(m, 3, pk['width'], pk['K']); net.load_state_dict(torch.load(SNAP / f"plainka_chain_full_m4_L3_w{pk['width']}_K{pk['K']}_s{pk['seed']}.pt")); Y['pka'] = net(te, idx).numpy()
    base = read('chain_baselines.jsonl'); sig = signal_data(te)
    for v, key in (('su2', 'mqsp'), ('cgqspp', 'ctrl')):
        r = best([r for r in base if r['m'] == m and r['variant'] == v])
        net = CoherentQSP(list(sched), 'su2') if v == 'su2' else cg_build(sched, set(), 1, True)
        net.load_state_dict(torch.load(SNAP / f"chain_baselines_m{m}_{v}_s{r['seed']}.pt")); Y[key] = net(sig, idx).numpy()
    return [(a, f'input {k + 1}') for k, a in enumerate(A)], Tn, Y


def tevo():
    from baselines2 import QKAN
    D = 8; sf = read('sf_scaling.jsonl'); fin = lambda v: best([r for r in sf if r['target'] == 'heis' and r['D'] == D and r['variant'] == v and r['stage'] == 'finish'])
    C = {'d0': (22, 22, []), 'd1_w1_k2': (2, 2, [(2, 10, 10)]), 'd1_w1_k3': (1, 1, [(3, 7, 7)]),
         'd1_w1_k3b': (8, 6, [(3, 5, 5)]), 'd1_w2_k2': (2, 2, [(2, 5, 5), (2, 5, 5)]), 'd1_w2_k3': (1, 1, [(3, 4, 3), (3, 4, 3)])}
    g = torch.Generator().manual_seed(11); te, T = [ka.make_data('heis', 2, D, n, g) for n in (2000, 300, 300)][1]; sig = signal_data(te); Y = {}
    net = KAG(K, [0, 1, 0, 1], set(), 'gqspp'); net.reg = ka.Reg(4, 4); net.load_state_dict(torch.load(SNAP / f"sf_heis_D8_free_s{fin('free')['seed']}.pt")); Y['reg'] = net(te, idx).numpy()
    net = KAG(K, [0, 1, 0], {1}, 'gqspp'); net.reg = ka.Reg(3, 4); net.load_state_dict(torch.load(SNAP / f"sf_heis_D8_struct_s{fin('struct')['seed']}.pt")); Y['ceil'] = net(te, idx).numpy()
    r = best([r for r in read('plainka_tevo.jsonl') if r['target'] == 'heis' and r['stage'] == 'finish'])
    net = QKAN(C[r['config']]); net.load_state_dict(torch.load(SNAP / f"plainka_tevo_heis_D8_{r['config']}_lr{r['lr']}_s{r['seed']}.pt")); Y['pka'] = net(te, idx).numpy()
    net = CoherentQSP([v for v in [0, 1, 0, 1] for _ in range(K)], 'su2'); net.load_state_dict(torch.load(SNAP / f"sf_heis_D8_su2_s{fin('su2')['seed']}.pt")); Y['mqsp'] = net(sig, idx).numpy()
    net = cg_build([0, 1, 0, 1], set(), K, True); net.load_state_dict(torch.load(SNAP / f"sf_heis_D8_cgqspp_s{fin('cgqspp')['seed']}.pt")); Y['ctrl'] = net(sig, idx).numpy()
    return [(te[0][0].numpy(), 'input $A$'), (te[1][0].numpy(), 'input $B$')], T.numpy(), Y


def resp():
    import response as R
    from scipy.special import jv
    from plainka_resp import QKANn, CONFIGS
    _, (te, T), _ = R.datasets('J3'); Tn = T.numpy(); cyc = [k for _ in range(4) for k in range(4)]; sig = signal_data(te); Y = {}
    net = KAG(K, cyc, set(), 'gqspp'); net.reg = ka.Reg(len(cyc), 4); net.load_state_dict(torch.load(SNAP / 'J3_structfree_final_s9.pt')); Y['reg'] = net(te, idx).numpy()
    n = np.arange(-5, 6)
    def pf(h, tau):
        lam, V = np.linalg.eigh(h); z = lam + 1j * np.sqrt(np.clip(1 - lam ** 2, 0, None))
        return V @ np.diag((z[:, None] ** n * ((1j) ** n * jv(n, tau))).sum(1)) @ V.conj().T
    H, A, B, C = [x[0].numpy() for x in te]; Yc = np.zeros_like(Tn)
    for k in range(len(Tn)):
        Mt = pf(H[k], R.T1 + R.T2) @ C[k] @ pf(H[k], -R.T2) @ B[k] @ pf(H[k], -R.T1); X = A[k] @ Mt - Mt @ A[k]; Yc[k] = X + X.conj().T
    Y['ceil'] = Yc
    r = best([r for r in read('plainka_resp.jsonl') if r['stage'] == 'finish'])
    net = QKANn(CONFIGS[r['config']]); net.load_state_dict(torch.load(SNAP / f"plainka_resp_J3_D4_{r['config']}_lr{r['lr']}_s{r['seed']}.pt")); Y['pka'] = net(te, idx).numpy()
    sf = read('sf_scaling.jsonl')
    for v, key in (('su2', 'mqsp'), ('cgqspp', 'ctrl')):
        r = best([r for r in sf if r['target'] == 'J3' and r['D'] == 4 and r['variant'] == v and r['stage'] == 'finish'])
        net = CoherentQSP([v_ for v_ in cyc for _ in range(K)], 'su2') if v == 'su2' else cg_build(cyc, set(), K, True)
        net.load_state_dict(torch.load(SNAP / f"sf_J3_D4_{v}_s{r['seed']}.pt")); Y[key] = net(sig, idx).numpy()
        print(key, 'recorded test error', r['test_final'], 'recomputed', rel(Y[key], Tn))
    return [(X, f'input ${s}$') for X, s in zip((H, A, B, C), 'HABC')], Tn, Y


NAME = dict(reg='RegKAN', ceil='ceiling', pka='plain KA', mqsp='M-QSP', ctrl='controlled')
STY = dict(pka=dict(marker='^', color=LGR, s=3.5, linewidths=0, alpha=0.7, zorder=2),
           ctrl=dict(marker='s', color=BLU, s=2.4, linewidths=0, alpha=0.7, zorder=3),
           mqsp=dict(marker='o', color=BLK, s=1.8, linewidths=0, alpha=0.7, zorder=4),
           reg=dict(marker='o', facecolors='none', edgecolors=RED1, linewidths=0.45, s=6, alpha=0.8, zorder=5),
           ceil=dict(marker='o', color=ORG, s=2.2, linewidths=0, alpha=0.9, zorder=6))
LINE = dict(pka='#8a8985', ctrl=BLU, mqsp=BLK, reg=RED1, ceil='#c94f16')


def draw(name, ins, Tn, Y, ylim=None, ticks=None):
    """ylim: range of the error axis; None leaves panel (d) out (the chain, where RegKAN and the ceiling are exact up to rounding)."""
    ev = lambda X: np.linalg.eigvalsh(herm(X)); eT = ev(Tn); D = Tn.shape[-1]
    print(name, {k: f'{rel(v, Tn):.3g}' for k, v in Y.items()})
    n = 2 if ylim is None else 3; Ha, Hp, gap = 1.42, 1.18 if n == 2 else 1.10, 0.46; H = Ha + 0.42 + n * Hp + (n - 1) * gap   # inches
    fig = plt.figure(figsize=(COL, H)); x0, x1 = 0.15, 0.995
    sub = gs.GridSpec(2, 10, figure=fig, left=0.03, right=0.995, top=1 - 0.14 / H, bottom=1 - Ha / H, wspace=0.22, hspace=0.27)
    top = [(X[0], s) for X, s in ins] + [(Tn[0], 'target')]
    bot = [(Y[k][0], NAME[k]) for k in ('reg', 'ceil', 'pka', 'mqsp', 'ctrl')]
    vmax = max(np.abs(x).max() for x, _ in [top[-1]] + bot)
    for rr, row in enumerate((top, bot)):
        off = 5 - len(row)
        for k, (X, s) in enumerate(row):
            h = fig.add_subplot(sub[rr, 2 * k + off:2 * k + off + 2]); vm = vmax if rr == 1 or s == 'target' else np.abs(X).max()
            h.imshow(np.abs(X), cmap='Reds', vmin=0, vmax=vm); h.set_xticks([]); h.set_yticks([]); h.grid(False)
            if D == 4:
                for i in range(D):
                    for j in range(D):
                        v = abs(X[i, j]); h.text(j, i, f'{v:.2f}'.lstrip('0') if v < 0.995 else f'{v:.1f}', ha='center', va='center', fontsize=4.6, color='white' if v > 0.6 * vm else INK)
            for sp in h.spines.values(): sp.set_visible(True); sp.set_color(INK); sp.set_linewidth(0.4)
            h.set_title(s, fontsize=6, pad=2, color=RED1 if s == 'RegKAN' else INK)
    y = 1 - (Ha + 0.42 + Hp) / H; axs = []
    for i in range(n):
        axs.append(fig.add_axes([x0, y - i * (Hp + gap) / H, x1 - x0, Hp / H]))
    b, c = axs[:2]; vec = lambda X: np.concatenate([X.real.ravel(), X.imag.ravel()])
    for k in ('pka', 'ctrl', 'mqsp', 'reg'):
        b.scatter(vec(Tn), vec(Y[k]), rasterized=True, **STY[k]); c.scatter(eT.ravel(), ev(Y[k]).ravel(), rasterized=True, **STY[k])
    for ax, xl, yl in ((b, 'true entry', 'predicted entry'), (c, 'true eigenvalue', 'predicted eigenvalue')):
        lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], color=INK, lw=0.6, ls=(0, (4, 3)), zorder=7); ax.set(xlabel=xl, ylabel=yl, xlim=(lo, hi))
    if ylim is not None:
        d = axs[2]; pick = np.random.default_rng(0).choice(eT.size, min(800, eT.size), replace=False)   # the same subset for every model
        for k in ('pka', 'ctrl', 'mqsp', 'reg', 'ceil'):
            e = np.abs(ev(Y[k]) - eT).ravel(); print('  ', k, 'median |eigenvalue error|', f'{np.median(e):.2g}', 'below the axis:', int((e[pick] < ylim[0]).sum()))
            d.scatter(eT.ravel()[pick], e[pick], rasterized=True, **STY[k]); d.axhline(np.median(e), color=LINE[k], ls='--', lw=0.8, zorder=8)
        d.set(yscale='log', xlabel='true eigenvalue', ylabel='eigenvalue error', ylim=ylim, xlim=c.get_xlim()); d.minorticks_off(); d.set_yticks(ticks)
    for ax, s in zip(axs, ('(b)', '(c)', '(d)')):
        ax.xaxis.set_major_locator(MaxNLocator(7)); ax.xaxis.label.set_size(7); ax.yaxis.label.set_size(7); ax.tick_params(labelsize=6.5)
        ax.xaxis.labelpad = 1.5; ax.yaxis.set_label_coords(-0.13, 0.5); ax.text(-0.17, 1.02, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    mk = lambda k, m, **kw: Line2D([], [], ls='none', marker=m, label=NAME[k], **kw)
    hs = [mk('reg', 'o', mfc='none', mec=RED1, ms=4), mk('pka', '^', color=LGR, ms=4), mk('mqsp', 'o', color=BLK, ms=2.8), mk('ctrl', 's', color=BLU, ms=3)]
    if ylim is not None: hs.insert(1, mk('ceil', 'o', color=ORG, ms=3))
    b.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.98), fontsize=6.3, frameon=False, ncol=5, columnspacing=1.0, handletextpad=0.1, borderpad=0.1)
    fig.text(x0 - 0.17 * (x1 - x0), 1 - 0.10 / H, '(a)', fontsize=8, fontweight='bold', va='bottom')
    save(fig, name)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['chain', 'tevo', 'resp']
    with torch.no_grad():
        if 'chain' in todo: draw('fig_chain_fit_col', *chain())
        if 'tevo' in todo: draw('fig_tevo_fit_col', *tevo(), ylim=(1e-8, 3), ticks=[1e-8, 1e-6, 1e-4, 1e-2, 1])
        if 'resp' in todo: draw('fig_resp_fit_col', *resp(), ylim=(1e-8, 5), ticks=[1e-8, 1e-6, 1e-4, 1e-2, 1])
