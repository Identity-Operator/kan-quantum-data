"""One-column response figures, J_3, D = 4, 300 test tuples.
fig_resp_sf_fit_col: structure-free RegKAN (cycle (H,A,B,C)^4, start 9, Q = 352) next to the construction (truncated
  Jacobi-Anger edges, Q = 74): (a) one example, inputs on top, target / RegKAN / construction centred below; (b) entry
  error; (c) eigenvalue error.
fig_resp_sf_readout_col: (a) the three H-slot edges that are time evolutions with their fitted times; (b) output
  coefficient of every ordering of A, B, C.
fig_resp_plainka_col: RegKAN against plain KA at Q = 352 (plainka_resp.jsonl, finished start with the lowest validation
  error): (a) one example, (b) predicted against true entry, (c) predicted against true eigenvalue."""
import sys, json
import numpy as np
import torch
import matplotlib.gridspec as gs
import paper_style as M
from paper_style import plt, COL, BLK, GRY, RED1, RED2, RED3, INK, panel, save, RES, ROOT
from matplotlib.lines import Line2D
sys.path.insert(0, str(ROOT / 'src'))
from beat import ka, KAG
import response as R
K = 11; SNAP = ROOT / 'data/snapshots'
sf = [json.loads(l) for l in open(RES / 'sf_scaling.jsonl')]
r_st = min((r for r in sf if r['target'] == 'J3' and r['D'] == 4 and r['variant'] == 'struct' and r['stage'] == 'finish'), key=lambda r: r['val_final'])
(tr, Ttr), (te, T), (va, Tva) = R.datasets('J3'); Tn = T.numpy(); idx = torch.arange(300)
cyc = [k for _ in range(4) for k in range(4)]
with torch.no_grad():
    net = KAG(K, cyc, set(), 'gqspp'); net.reg = ka.Reg(len(cyc), 4); net.load_state_dict(torch.load(SNAP / 'J3_structfree_final_s9.pt'))
    Y_sf = net(te, idx).numpy()
    sched, raw = R.SCHED['J3']; net = KAG(K, sched, set(raw), 'gqspp'); net.reg = ka.Reg(len(sched), 4)
    net.load_state_dict(torch.load(SNAP / f"sf_J3_D4_struct_s{r_st['seed']}.pt")); Y_st = net(te, idx).numpy()
from scipy.special import jv
_n = np.arange(-5, 6)
def _pf(h, tau):
    lam, V = np.linalg.eigh(h); z = lam + 1j * np.sqrt(np.clip(1 - lam ** 2, 0, None))
    return V @ np.diag((z[:, None] ** _n * ((1j) ** _n * jv(_n, tau))).sum(1)) @ V.conj().T
_H, _A, _B, _C = [x[0].numpy() for x in te]; Y_st = np.zeros_like(Tn)
for _k in range(len(Tn)):
    _Mt = _pf(_H[_k], R.T1 + R.T2) @ _C[_k] @ _pf(_H[_k], -R.T2) @ _B[_k] @ _pf(_H[_k], -R.T1)
    _K = _A[_k] @ _Mt - _Mt @ _A[_k]; Y_st[_k] = _K + _K.conj().T
herm = lambda X: 0.5 * (X + np.conj(np.swapaxes(X, -1, -2))); ev_t = np.linalg.eigvalsh(herm(Tn)); sample = 0
rel = lambda Y: float(np.sqrt((np.abs(Y - Tn) ** 2).sum() / (np.abs(Tn) ** 2).sum()))


def maps(fig, cell, bottom):
    sub = gs.GridSpecFromSubplotSpec(2, 8, subplot_spec=cell, wspace=0.2, hspace=0.35)
    top = [(np.asarray(te[k][0])[sample], nm) for k, nm in enumerate(('input $H$', 'input $A$', 'input $B$', 'input $C$'))]
    vmax = max(np.abs(x).max() for x, _ in bottom)
    for rr, row in enumerate((top, bottom)):
        for k, (Mx, nm) in enumerate(row):
            h = fig.add_subplot(sub[rr, 2 * k + rr:2 * k + rr + 2]); vm = vmax if rr == 1 else np.abs(Mx).max()
            h.imshow(np.abs(Mx), cmap='Reds', vmin=0, vmax=vm); h.set_xticks([]); h.set_yticks([]); h.grid(False)
            for i_ in range(4):
                for j_ in range(4):
                    v_ = abs(Mx[i_, j_]); h.text(j_, i_, f'{v_:.2f}', ha='center', va='center', fontsize=4.2, color='white' if v_ > 0.6 * vm else INK)
            for sp in h.spines.values(): sp.set_visible(True); sp.set_color(INK); sp.set_linewidth(0.4)
            h.set_title(nm, fontsize=6, pad=2, color=RED1 if nm == 'RegKAN' else INK)
            if rr == 0 and k == 0: h.text(-0.25, 1.22, '(a)', transform=h.transAxes, fontsize=8, fontweight='bold', va='bottom')


# fit against the construction
fig = plt.figure(figsize=(COL, 6.6)); G = gs.GridSpec(3, 1, figure=fig, hspace=0.45, height_ratios=(1.25, 1, 1))
maps(fig, G[0], [(Tn[sample], 'target'), (Y_sf[sample], 'RegKAN'), (Y_st[sample], 'ceiling')])
a, b = fig.add_subplot(G[1]), fig.add_subplot(G[2]); rows = []
for name, Y, c, mk, ms, z in (('RegKAN', Y_sf, RED1, 'o', 2.6, 2), ('ceiling', Y_st, BLK, '.', 1.4, 3)):
    t_ = np.concatenate([Tn.real.ravel(), Tn.imag.ravel()]); d_ = np.concatenate([(Y - Tn).real.ravel(), (Y - Tn).imag.ravel()])
    kw = dict(mfc='none', mec=c, mew=0.4) if mk == 'o' else dict(color=c)
    a.plot(t_, d_, ls='none', marker=mk, ms=ms, alpha=0.5, rasterized=True, zorder=z, **kw)
    de = (np.linalg.eigvalsh(herm(Y)) - ev_t).ravel()
    b.plot(ev_t.ravel(), de, ls='none', marker=mk, ms=ms, alpha=0.6, rasterized=True, zorder=z, **kw)
    rows.append((name, c, np.sqrt(np.mean(d_ ** 2)), np.sqrt(np.mean(de ** 2)), np.abs(d_).max(), np.abs(de).max()))
for ax_, j, xl, yl, tag in ((a, 2, 'true entry', 'entry error', '(b)'), (b, 3, 'true eigenvalue', 'eigenvalue error', '(c)')):
    lim = max(r_[j + 2] for r_ in rows) * 1.08
    ax_.axhline(0, color=GRY, ls='--', lw=0.7); ax_.set(xlabel=xl, ylabel=yl, ylim=(-lim, lim))
    ax_.ticklabel_format(axis='y', style='sci', scilimits=(-2, 2)); panel(ax_, tag)
    for k, r_ in enumerate(rows):
        ax_.text(0.02, 0.95 - 0.1 * k, f'{r_[0]}: rms {r_[j]:.1e}', transform=ax_.transAxes, fontsize=6, color=r_[1], va='top')
save(fig, 'fig_resp_sf_fit_col')

# what the model builds
cyc = [k for _ in range(4) for k in range(4)]; L = 16; LET = {1: 'A', 2: 'B', 3: 'C'}

net = KAG(K, cyc, set(), 'gqspp'); net.reg = ka.Reg(L, 4); net.load_state_dict(torch.load(ROOT / 'data/snapshots/J3_structfree_final_s9.pt'))
with torch.no_grad():
    U = net.reg.unitaries(); sc = net.reg.scale.to(ka.CD)
    P = [torch.diag(torch.tensor([1., 1, 0, 0], dtype=ka.CD)), torch.diag(torch.tensor([0., 0, 1, 1], dtype=ka.CD))]
    V = U[0][:, 0].unsqueeze(0)
    for k in range(L): V = torch.cat([(U[k + 1] @ (P[0] @ V.T)).T, (U[k + 1] @ (P[1] @ V.T)).T], 0)
    c = (sc * V[:, 0]).numpy()
    Em = [ka.fnc(te[v][1], te[v][2], lambda z, k=k: net.edges[k](z)).numpy() for k, v in enumerate(cyc)]
# classify the observable-slot edges on the eigenvalues of their input in the test set: a constant edge (relative residual
# of the best constant below 1%) only rescales the term, like a skipped slot, so it does not count as a use of its input
NOOP = set(); kinds = {}
for k, v in enumerate(cyc):
    if v == 0: continue
    lam = te[v][2].flatten(); e = net.edges[k](lam).detach().numpy(); one = np.ones_like(e)
    r1 = np.linalg.norm(e - np.vdot(one, e) / np.vdot(one, one) * one) / np.linalg.norm(e)
    Fm = np.stack([one, lam.numpy()], 1).astype(complex); cl, *_ = np.linalg.lstsq(Fm, e, rcond=None); rl = np.linalg.norm(e - Fm @ cl) / np.linalg.norm(e)
    kinds[k] = (round(r1, 4), round(rl, 4))
    if r1 < 0.01: NOOP.add(k)
print('observable slots (1-based) with a constant edge:', sorted(k + 1 for k in NOOP), ' residuals (const, linear):', {k + 1: kinds[k] for k in kinds})
G = {}; other = 0
for bb in range(2 ** L):
    if abs(c[bb]) < 1e-12: continue
    applied = [k for k in range(L) if (bb >> k) & 1]
    word = tuple(LET[cyc[k]] for k in applied if cyc[k] != 0 and k not in NOOP)
    F = np.broadcast_to(np.eye(4), Tn.shape).astype(complex)
    for k in applied: F = Em[k] @ F
    if sorted(word) == ['A', 'B', 'C']: G[word] = G.get(word, 0) + c[bb] * F
    else: other = other + c[bb] * F
dag = lambda X: np.conj(np.swapaxes(X, -1, -2)); nT = np.linalg.norm(Tn)
QH, lH = te[0][1], te[0][2]; A_, B_, C_ = (te[i][0].numpy() for i in (1, 2, 3))
Ex = lambda t: ka.fnc(QH, lH, lambda z: torch.exp(1j * t * z)).numpy()
Mm = Ex(R.T1 + R.T2) @ C_ @ Ex(-R.T2) @ B_ @ Ex(-R.T1)
TW = {('B', 'C', 'A'): (A_ @ Mm, +1, '$AM$'), ('A', 'B', 'C'): (Mm @ A_, -1, '$MA$'), ('A', 'C', 'B'): (dag(Mm) @ A_, +1, '$M^\\dagger A$'),
      ('C', 'B', 'A'): (A_ @ dag(Mm), -1, '$AM^\\dagger$')}
order = [('B', 'C', 'A'), ('A', 'B', 'C'), ('A', 'C', 'B'), ('C', 'B', 'A'), ('B', 'A', 'C'), ('C', 'A', 'B')]
vals, res = {}, {}
for w in order:
    Yw = 0.5 * (G.get(w, 0) + dag(G.get(tuple(reversed(w)), np.zeros_like(Tn))))
    if w in TW:
        Tw = TW[w][0]; coef = np.vdot(Tw.ravel(), np.asarray(Yw).ravel()) / np.vdot(Tw.ravel(), Tw.ravel())
        vals[w] = coef.real; res[w] = np.linalg.norm(np.asarray(Yw) - coef * Tw) / np.linalg.norm(Tw)
    else:
        vals[w] = np.linalg.norm(Yw) / nT
oth = 0.5 * (other + dag(other)); size_other = np.linalg.norm(oth) / nT
fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 5.0), gridspec_kw=dict(hspace=0.55))
x = torch.linspace(-1, 1, 401, dtype=torch.float64); X = x.numpy(); ts = np.linspace(-3, 3, 1201)
for j, (k, tt) in enumerate(((0, -1.5), (4, 0.5), (12, 1.5))):
    with torch.no_grad(): e = net.edges[k](x).numpy()
    rr = [np.linalg.norm(e - np.vdot(np.exp(1j * t * X), e) / 401 * np.exp(1j * t * X)) / np.linalg.norm(e) for t in ts]
    t_ = ts[int(np.argmin(rr))]; r_ = np.exp(1j * t_ * X); c_ = np.vdot(r_, e) / 401; col = (RED1, RED2, RED3)[j]
    a.plot(X, e.real, color=col); a.plot(X, e.imag, color=col, ls=(0, (4, 2)))
    a.plot(X, (c_ * r_).real, color=INK, lw=0.6, ls=':'); a.plot(X, (c_ * r_).imag, color=INK, lw=0.6, ls=':')
    a.text(0.02, 0.97 - 0.09 * j, f'slot {k + 1}: $t={t_:+.2f}$ (true ${tt:+.1f}$)', transform=a.transAxes, fontsize=5.8, color=col, va='top')
a.set(xlabel='eigenvalue $x$ of $H$', ylabel='learned edge', xticks=[-1, -0.5, 0, 0.5, 1]); lo, hi = a.get_ylim(); a.set_ylim(lo, hi + 0.6 * (hi - lo)); panel(a, '(a)')
a.legend(handles=[Line2D([], [], color=INK, lw=1.1, label='real part'), Line2D([], [], color=INK, lw=1.1, ls=(0, (4, 2)), label='imaginary part'), Line2D([], [], color=INK, lw=0.6, ls=':', label='best fit $c\\,e^{itx}$')], loc='upper right', fontsize=5.8, frameon=False, handlelength=1.8, borderaxespad=0.2)
for v in (1, 0, -1): b.axhline(v, color=GRY, ls=':', lw=0.7)
for i, w in enumerate(order):
    cl = RED1 if w in TW else GRY
    b.plot([i, i], [0, vals[w]], color=cl, lw=1.6); b.plot(i, vals[w], 'o', ms=3.4, color=cl)
    if w in TW: b.plot(i, TW[w][1], marker='_', ms=10, mew=1.2, color=INK)
b.axvline(3.5, color=GRY, ls='--', lw=0.6)
b.set_xticks(range(6)); b.set_xticklabels([''.join(w) + ('\n' + TW[w][2] if w in TW else '') for w in order], fontsize=6)
b.set(ylabel='output coefficient $y_w$', xlabel='ordering $w$ (order in which $A$, $B$, $C$ act)', ylim=(-1.45, 1.45), xlim=(-0.6, 5.6))
b.text(1.5, 1.27, 'the 4 words of $J_3$', ha='center', fontsize=6.5, color=RED1); b.text(4.5, 0.32, 'the 2 others\n(size)', ha='center', fontsize=6.2, color=GRY)
b.minorticks_off(); panel(b, '(b)')
save(fig, 'fig_resp_sf_readout_col')

# plain KA
sys.path.insert(0, str(ROOT / 'runs'))
from plainka_resp import QKANn, CONFIGS
pk = [json.loads(l) for l in open(RES / 'plainka_resp.jsonl')]
r = min((r for r in pk if r['stage'] == 'finish'), key=lambda r: r['val_final'])
net = QKANn(CONFIGS[r['config']]); net.load_state_dict(torch.load(SNAP / f"plainka_resp_J3_D4_{r['config']}_lr{r['lr']}_s{r['seed']}.pt"))
with torch.no_grad(): Ypk = net(te, idx).numpy()
fig = plt.figure(figsize=(COL, 6.6)); G = gs.GridSpec(3, 1, figure=fig, hspace=0.45, height_ratios=(1.25, 1.1, 1.1))
maps(fig, G[0], [(Tn[sample], 'target'), (Y_sf[sample], 'RegKAN'), (Ypk[sample], 'plain KA')])
b, c = fig.add_subplot(G[1]), fig.add_subplot(G[2])
for Y, sty in ((Ypk, dict(marker='^', color='#a9a8a4', s=3, linewidths=0, alpha=0.6, zorder=2)),
               (Y_sf, dict(marker='o', facecolors='none', edgecolors=RED1, linewidths=0.45, s=6, alpha=0.8, zorder=4))):
    b.scatter(np.concatenate([Tn.real.ravel(), Tn.imag.ravel()]), np.concatenate([Y.real.ravel(), Y.imag.ravel()]), rasterized=True, **sty)
    c.scatter(ev_t.ravel(), np.linalg.eigvalsh(herm(Y)).ravel(), rasterized=True, **sty)
for ax_, xl, yl, tag in ((b, 'true entry', 'predicted entry', '(b)'), (c, 'true eigenvalue', 'predicted eigenvalue', '(c)')):
    lo, hi = ax_.get_xlim(); ax_.plot([lo, hi], [lo, hi], color=INK, lw=0.6, ls=(0, (4, 3)), zorder=5); ax_.set(xlabel=xl, ylabel=yl); panel(ax_, tag)
b.legend(handles=[Line2D([], [], ls='none', marker='o', mfc='none', mec=RED1, ms=4, label='RegKAN'),
                  Line2D([], [], ls='none', marker='^', color='#a9a8a4', ms=4, label='plain KA')], loc='upper left', fontsize=6, frameon=False)
save(fig, 'fig_resp_plainka_col')
