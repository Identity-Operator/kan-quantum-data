"""Shared plotting style and paths for the figure scripts in this directory.

Serif 8/7 pt, no top or right spines, light grid, one-column width COL = 3.4 in. Our models in a red family,
baselines in near-black and grey. Every figure script imports its colours, helpers and paths from here.
"""
import json, math, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]                      # repository root
RES = ROOT / 'data'
OUT = ROOT / 'paper/figures'                                            # the figures of the paper
OUT.mkdir(parents=True, exist_ok=True)

INK, MUTED = '#0b0b0b', '#8a8985'
RED1, RED2, RED3 = '#99000d', '#e0301e', '#fb8f67'      # ours: main, variant, second variant
BLK, GRY = '#252525', '#8a8985'                         # baselines
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.edgecolor': INK, 'axes.linewidth': 0.6, 'xtick.color': INK, 'ytick.color': INK,
    'axes.labelcolor': INK, 'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'both',
    'grid.color': '#e6e5e1', 'grid.linewidth': 0.5,
    'savefig.bbox': 'tight', 'savefig.dpi': 300, 'lines.linewidth': 1.4})
WIDE, ROW = 7.0, 2.4
COL = 3.4  # one-column width of the paper


def load(p):
    return [json.loads(l) for l in open(p)] if pathlib.Path(p).exists() else []


def panel(ax, tag):
    ax.text(-0.16, 1.02, tag, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')


def label(ax, x, y, txt, col, dx=4, dy=0, ha='left'):
    ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords='offset points', color=col, fontsize=7,
                va='center', ha=ha)


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', metadata={'CreationDate': None})   # no timestamp, so reruns give identical files
    fig.savefig(OUT / f'{name}.png', dpi=200); plt.close(fig)            # PNG for previews


EXACT = dict(   # exact ranks over Q, used as cross-checks by fig_limits_onelayer_col.py (and runs/limits_depthlaw.py)
    L=[4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
    ceil=[10, 20, 36, 72, 136, 272, 528, 1056, 2080, 4160],
    h1=[10, 18, 29, 48, 75, 118, 179, 272, 403, 596],
    h2=[10, 20, 36, 72, 136, 272, 528, 1056, 2080, 4158],
    depth={3: [1, 3], 4: [1, 8, 11], 5: [1, 29, 51, 55], 6: [1, 122, 287, 325, 330]},
    ceilm={3: 3, 4: 11, 5: 55, 6: 330})
