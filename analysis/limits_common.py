"""Shared helpers for the exact figures of the limits section (fig_limits_*.py): random Hermitian contractions as in
the chain data (eigenvalues uniform on [-1, 1], Haar eigenvectors) and heat maps in the style of the fit figures."""
import numpy as np
from paper_style import INK, MUTED, RED1


def herm_contraction(rng, D, n=None, lam=None, V=None):
    """Random Hermitian D x D contraction(s). lam, V fix the eigenvalues or eigenvectors when given."""
    shape = (D, D) if n is None else (n, D, D)
    if V is None:
        Z = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        V, R = np.linalg.qr(Z)
        ph = np.diagonal(R, axis1=-2, axis2=-1); V = V * (ph / np.abs(ph))[..., None, :]
    if lam is None:
        lam = rng.uniform(-1, 1, size=shape[:-1])
    return np.einsum('...ij,...j,...kj->...ik', V, lam, V.conj()), V


def heat(ax, M, vmax, title, title_col=INK, fs=5.2, show_vals=True):
    ax.imshow(np.abs(M), cmap='Reds', vmin=0, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    if show_vals and M.shape[-1] <= 4:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = abs(M[i, j])
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=fs, color='white' if v > 0.6 * vmax else INK)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(MUTED); sp.set_linewidth(0.4)
    ax.set_title(title, fontsize=6.5, pad=2, color=title_col)
