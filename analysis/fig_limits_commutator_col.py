"""One-column Fig. limcomm for the paper.
Limits section (the reachable set): no plain KA network outputs a commutator. Exact, no training.
Targets T_phi = cos(phi) {A,B} + sin(phi) i[A,B], which mix the anticommutator (reachable) and the commutator.
On a conjugation-closed set of input pairs (every pair together with its complex conjugate), the conjugation floor
eps_floor = (sum ||T(A,B) - T(A*,B*)^*||^2 / 4 sum ||T||^2)^{1/2}, the form of Eq. tevofloor, bounds every plain KA
network from below, and the depth-one network cos(phi)((A+B)^2 - A^2 - B^2), built and not trained, attains it.
(a) heat maps of the sizes |M_ij| for one pair at phi = pi/4 and pi/2, target and best plain KA output, D = 4.
panel (a) of candidate A with the missed-part column removed, nothing else changed.
(b) eps_floor against phi, closed form and the built network evaluated on the data, 300 pairs and their conjugates."""
import json
import numpy as np
import matplotlib.gridspec as gs
from paper_style import plt, WIDE, ROW, COL, BLK, GRY, RED1, INK, MUTED, label, panel, save, OUT
from limits_common import herm_contraction, heat

rng = np.random.default_rng(2)
D, N = 4, 300
A, _ = herm_contraction(rng, D, N); B, _ = herm_contraction(rng, D, N)
A = np.concatenate([A, A.conj()]); B = np.concatenate([B, B.conj()])        # conjugation-closed set
anti = A @ B + B @ A; comm = 1j * (A @ B - B @ A)
T = lambda phi: np.cos(phi) * anti + np.sin(phi) * comm
best = lambda phi: np.cos(phi) * ((A + B) @ (A + B) - A @ A - B @ B)          # depth one, (A+B)^2 - A^2 - B^2 = {A,B}
rel = lambda Y, X: np.sqrt((np.abs(Y - X) ** 2).sum() / (np.abs(X) ** 2).sum())
Sa, Sc = (np.abs(anti) ** 2).sum(), (np.abs(comm) ** 2).sum()
floor_closed = lambda phi: np.sqrt(np.sin(phi) ** 2 * Sc / (np.cos(phi) ** 2 * Sa + np.sin(phi) ** 2 * Sc))


def floor_data(phi):
    """Eq. tevofloor form: the target on the conjugated pair, conjugated back, differs from the target."""
    Tp = T(phi); n = N
    Tc = np.concatenate([Tp[n:], Tp[:n]]).conj()                                # T(A*,B*)^* paired with T(A,B)
    return np.sqrt((np.abs(Tp - Tc) ** 2).sum() / (4 * (np.abs(Tp) ** 2).sum()))


ortho = np.abs(np.einsum('nij,nji->n', anti, comm)).max()                       # Tr({A,B} i[A,B]) = 0
phis = np.linspace(0, np.pi / 2, 91); pts = np.linspace(0, np.pi / 2, 7)
built = [float(rel(best(p), T(p))) for p in pts]
info = dict(max_trace_anti_comm=float(ortho), floor_closed_vs_data=float(max(abs(floor_closed(p) - floor_data(p)) for p in phis)),
            built_vs_floor=float(max(abs(b - floor_closed(p)) for b, p in zip(built, pts))),
            floor_pi4=float(floor_closed(np.pi / 4)), floor_pi2=float(floor_closed(np.pi / 2)), built=built, Sc_over_Sa=float(Sc / Sa))
print(info)
# (numbers are written by fig_limits_commutator.py)


fig = plt.figure(figsize=(COL, 4.5))
G0 = gs.GridSpec(2, 1, figure=fig, height_ratios=(1.45, 1), hspace=0.3, left=0.15, right=0.98, top=0.955, bottom=0.115)
sub = gs.GridSpecFromSubplotSpec(2, 2, subplot_spec=G0[0], wspace=0.06, hspace=0.28)
k0 = 0
for r, (phi, nm) in enumerate(((np.pi / 4, r'$\varphi=\pi/4$'), (np.pi / 2, r'$\varphi=\pi/2$'))):
    Tg, Y = T(phi)[k0], best(phi)[k0]
    vm = max(np.abs(Tg).max(), np.abs(Y).max())
    for k, (M, t) in enumerate(((Tg, 'target'), (Y, 'best plain KA'))):
        h = fig.add_subplot(sub[r, k]); heat(h, M, vm, t, fs=5.0)
        if k == 0:
            h.set_ylabel(nm, fontsize=7, color=INK, labelpad=3)
        if r == 0 and k == 0:
            h.text(-0.42, 1.12, '(a)', transform=h.transAxes, fontsize=8, fontweight='bold', va='bottom')
b = fig.add_subplot(G0[1])
fl = 100 * floor_closed(phis)
b.fill_between(phis, 0, fl, facecolor='#ecebe7', edgecolor='#c9c8c3', hatch='////', lw=0, zorder=1)
b.plot(phis, fl, color=BLK, lw=1.4, zorder=3)
b.text(1.12, 14, 'no plain KA network\ncan get here', fontsize=6.5, color=INK, ha='center', va='center', zorder=4,
       bbox=dict(facecolor='white', edgecolor='none', pad=1.2))
box = dict(facecolor='white', edgecolor='none', pad=1.0)
arr = lambda c: dict(arrowstyle='-', color=c, lw=0.6, shrinkA=0, shrinkB=3)
x0 = 0.42; b.annotate('error of the best\nplain KA network', (x0, 100 * floor_closed(x0)), xytext=(0.36, 78), fontsize=6.5, color=INK,
                      ha='center', va='center', bbox=box, arrowprops=arr(INK), zorder=6)
b.plot([np.pi / 4, np.pi / 2], [100 * floor_closed(np.pi / 4), 100.0], ls='none', marker='o', ms=5, color=RED1, mec='white', mew=0.8, zorder=5)
b.annotate('top row of (a), 54%', (np.pi / 4, 100 * floor_closed(np.pi / 4)), xytext=(1.2, 40), fontsize=6.5, color=RED1,
           ha='center', va='center', bbox=box, arrowprops=arr(RED1), zorder=6)
b.annotate('bottom row of (a), 100%', (np.pi / 2, 100.0), xytext=(0.95, 101), fontsize=6.5, color=RED1,
           ha='center', va='center', bbox=box, arrowprops=arr(RED1), zorder=6)
b.set(xlabel=r'mixing angle $\varphi$ of the target', ylabel='relative error (%)',
      xlim=(0, np.pi / 2 * 1.02), ylim=(0, 110), xticks=[0, np.pi / 4, np.pi / 2],
      xticklabels=['0\nanticommutator', r'$\pi/4$', r'$\pi/2$' + '\ncommutator'])
b.text(-0.17, 1.02, '(b)', transform=b.transAxes, fontsize=8, fontweight='bold', va='bottom')
save(fig, 'fig_limits_commutator_col')
