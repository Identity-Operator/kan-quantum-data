"""Memory on the response, one column: the structure-free RegKAN on (H,A,B,C)^4 with a
register of two qubits (start 9) and of one qubit (finished start with the lowest validation error), same schedule, start
and training. (a) entry error against the true entry; (b) eigenvalue error against the true eigenvalue; rms printed."""
import sys, json
import numpy as np
import torch
import paper_style as M
from paper_style import plt, COL, GRY, RED1, panel, save, RES, ROOT
sys.path.insert(0, str(ROOT / 'src'))
from beat import ka, KAG
import response as R
K = 11; SNAP = ROOT / 'data/snapshots'; cyc = [k for _ in range(4) for k in range(4)]
(tr, Ttr), (te, T), _ = R.datasets('J3'); Tn = T.numpy(); idx = torch.arange(300)
sfin = [json.loads(l) for l in open(RES / 'structfree_final.jsonl')]
def regkan(d, seed):
    net = KAG(K, cyc, set(), 'gqspp'); net.reg = ka.Reg(len(cyc), d)
    net.load_state_dict(torch.load(SNAP / (f'J3_structfree_final_s{seed}.pt' if d == 4 else f'J3_structfree_final_d{d}_s{seed}.pt')))
    with torch.no_grad(): return net(te, idx).numpy()
r1 = min((r for r in sfin if r['target'] == 'J3' and r['stage'] == 'finish' and r.get('d') == 2), key=lambda r: r['val_final'])
Y2, Y1 = regkan(4, 9), regkan(2, r1['seed'])
herm = lambda X: 0.5 * (X + np.conj(np.swapaxes(X, -1, -2))); ev_t = np.linalg.eigvalsh(herm(Tn))
fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 4.4), gridspec_kw=dict(hspace=0.5))
for name, Y, c, mk, ms, z in (('RegKAN, $q=1$ (no auxiliary qubit)', Y1, GRY, '^', 1.8, 2), ('RegKAN, $q=2$ (one auxiliary qubit)', Y2, RED1, 'o', 2.4, 3)):
    t_ = np.concatenate([Tn.real.ravel(), Tn.imag.ravel()]); d_ = np.concatenate([(Y - Tn).real.ravel(), (Y - Tn).imag.ravel()])
    kw = dict(mfc='none', mec=c, mew=0.4) if mk == 'o' else dict(color=c, mew=0)
    a.plot(t_, d_, ls='none', marker=mk, ms=ms, alpha=0.6, rasterized=True, zorder=z, **kw)
    de = (np.linalg.eigvalsh(herm(Y)) - ev_t).ravel()
    b.plot(ev_t.ravel(), de, ls='none', marker=mk, ms=ms, alpha=0.6, rasterized=True, zorder=z, **kw)
    k = 0 if '$q=2$' in name else 1
    a.text(0.02, 0.95 - 0.1 * k, f'{name}: rms {np.sqrt(np.mean(d_ ** 2)):.1e}', transform=a.transAxes, fontsize=6, color=c, va='top')
    b.text(0.02, 0.95 - 0.1 * k, f'{name}: rms {np.sqrt(np.mean(de ** 2)):.1e}', transform=b.transAxes, fontsize=6, color=c, va='top')
for ax_, xl, yl, tag in ((a, 'true entry', 'entry error', '(a)'), (b, 'true eigenvalue', 'eigenvalue error', '(b)')):
    ax_.axhline(0, color=GRY, ls='--', lw=0.7); ax_.set(xlabel=xl, ylabel=yl); panel(ax_, tag)
save(fig, 'fig_resp_memory_col')
