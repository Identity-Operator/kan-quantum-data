# Kolmogorov–Arnold networks on quantum data

Code and data for *Kolmogorov–Arnold networks on quantum data*.
We show that plain Kolmogorov–Arnold (KA) networks, whose nodes add, cannot keep track of the order of non-commuting operator inputs, and we replace the node by a small quantum register that applies the edges one after another (RegKAN).
We compare RegKAN with plain KA networks and with multivariable quantum signal processing (M-QSP) circuits on the chain of nested anticommutators, the time-evolved observable and the second-order response function, in exact simulations at equal numbers of queries.
The repository holds the Python simulation code, the run scripts that produced every data set, the run records and trained models, the scripts that make the paper figures, and the validation checks.

**Paper:** V.-Q.-M. Nguyen, T.-V. Truong, T.-L. Nguyen, V.-T. Tran, N.-N. Do and H.-L. Nguyen, *Kolmogorov–Arnold networks on quantum data*, arXiv preprint (2026).

## Requirements

- **Python** 3.11 with `numpy`, `scipy`, `matplotlib` and `torch` (versions in `requirements.txt`): `pip install -r requirements.txt`. Everything runs on a CPU; the models are simulated exactly, in double precision.

## Layout

```
src/             models and shared code
  ka_gpu.py           the register (Reg), the random input ensembles, the targets and the loss
  beat.py             RegKAN with GQSP edges (GQSPEdge, KAG)
  cgqsp.py            M-QSP with controlled uses
  coherent_qsp.py     M-QSP (one signal qubit)
  baselines2.py       plain KA network on two inputs
  plainka_chain.py    plain KA network on the chain, and the chain data
  response.py         response-function targets, data and schedules
  limits_trees.py     grouping trees and the exact ranks of the depth-h outputs
runs/            production runs; each appends one record per run to data/*.jsonl and saves the model to data/snapshots/
analysis/        figure scripts (read data/, write paper/figures/); paper_style.py is the shared figure style
validation/      checks of the constructions and memory counts of the paper
data/            run records (*.jsonl), exact results (limits_*.json) and trained models (snapshots/*.pt)
paper/figures/   the figures of the paper (PDF and PNG)
```

All scripts locate `src/`, `data/` and `paper/figures/` relative to their own file, so they can be run from any directory.

## Figures and tables

| Paper | Figure file | Analysis script | Data (`data/`) | Run script(s) (`runs/`) |
|---|---|---|---|---|
| Fig. 3 | `fig_limits_commutator_col` | `fig_limits_commutator_col.py` | exact, computed in the script | – |
| Fig. 5, Table II | `fig_limits_depthlaw_col` | `fig_limits_depthlaw_col.py` | `limits_depthlaw.json` | `limits_depthlaw.py` |
| Fig. 10 | `fig_chain_fit_col` | `fig_fit_all_col.py chain` | `plainka_chain_full.jsonl`, `chain_baselines.jsonl` | `chain_scaling.py`, `plainka_chain_full.py`, `chain_baselines.py` |
| Fig. 11 | `fig_chain_sf_words_col` | `fig_chain_sf_words_col.py` | `snapshots/chain_scaling_*` | `chain_scaling.py` |
| Fig. 12 | `fig_chain_cost_col` | `fig_chain_cost_col.py` | `chain_scaling.jsonl`, `chain_scaling_rerun.jsonl` | `chain_scaling.py`, `chain_scaling_rerun.py` |
| Fig. 13 | `fig_tevo_fit_col` | `fig_fit_all_col.py tevo` | `sf_scaling.jsonl`, `plainka_tevo.jsonl` | `sf_run.py heis 8 {free,struct,su2,cgqspp}`, `plainka_tevo.py` |
| Fig. 14 | `fig_tevo_sf_readout_col` | `fig_tevo_sf_readout_col.py` | `sf_scaling.jsonl` | `sf_run.py heis 8 free` |
| Fig. 16 | `fig_resp_fit_col` | `fig_fit_all_col.py resp` | `sf_scaling.jsonl`, `plainka_resp.jsonl` | `structfree_final.py J3`, `sf_run.py J3 4 {su2,cgqspp}`, `plainka_resp.py` |
| Fig. 17 | `fig_resp_sf_readout_col` | `fig_resp_col.py` | `sf_scaling.jsonl`, `snapshots/J3_structfree_final_*` | `structfree_final.py J3` |
| Fig. 18 | `fig_resp_memory_col` | `fig_resp_memory_col.py` | `structfree_final.jsonl` | `structfree_final.py J3` |
| Fig. 19 | `fig_limits_tetrad_col` | `fig_limits_tetrad_col.py` | exact, computed in the script | – |
| Fig. 20 | `fig_limits_onelayer_col` | `fig_limits_onelayer_col.py` | `limits_onelayer.json` | `limits_onelayer.py` |

`fig_resp_col.py` also draws the fits of the response model and of plain KA as separate figures, which the paper shows together in Fig. 16.

The other records back numbers quoted in the text:
- `chain_continue.jsonl` holds the further L-BFGS rounds of the chain at m = 6, from `chain_continue.py`.
- `diag_test3_4.jsonl` holds the comparison of separate and shared ancillas, from `diag_test3_shared.py`.
- The pruned models in `sf_scaling.jsonl` come from `prune.py`, then `sf_run.py ... pruned-NAME`.

## Reproducing

Figures from the stored data and models (seconds each):

```bash
for s in analysis/fig_*_col.py; do python3 $s; done
```

Data from scratch:

```bash
python3 runs/chain_scaling.py 4 4 0        # any script in runs/; arguments are listed in each file's header
python3 runs/sf_pipeline.py heis 8 free 5 2 5 logs   # screen 5 starts, finish the 2 best, 5 processes
python3 runs/limits_onelayer.py            # exact, about 5 minutes
```

Each run script trains one model from one random start and appends its record to `data/`, next to the published ones. The data sets are generated from fixed seeds (2000 training, 300 validation and 300 test tuples of random Hermitian contractions), and the starts are selected on the validation tuples only.

## Validation

- `validation/check_memory.py` covers three things:
  - it checks the branch-recipe constructions of the chain on both structured schedules;
  - it checks that the map from the observable to the second-order response has operator-Schmidt rank four;
  - it checks the rank bound on the output table of random registers.
- `runs/limits_depthlaw.py` and `analysis/fig_limits_onelayer_col.py` assert that the exact ranks they compute agree with Table II and with the one-layer counts of the paper.

## How to cite

Please cite the paper (above) and the archived code and data on Zenodo, where every release of this repository has its own DOI.

License: MIT (see LICENSE).
