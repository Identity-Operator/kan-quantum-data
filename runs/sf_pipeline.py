"""Driver for sf_run.py (2026-11-06): screen NSCREEN starts in NPROC parallel processes, pick the NFINISH starts with
the lowest validation error, finish them in parallel, print a summary. With NSCREEN = 0 it finishes starts
0..NFINISH-1 directly (structured schedule). Every process writes its own log in LOGDIR; this driver prints when
each stage starts and ends. Usage: python sf_pipeline.py TARGET D VARIANT NSCREEN NFINISH NPROC LOGDIR
"""
import sys, json, subprocess, time
from pathlib import Path

target, D, variant, nscreen, nfinish, nproc, logdir = sys.argv[1:8]
D, nscreen, nfinish, nproc = int(D), int(nscreen), int(nfinish), int(nproc)
HERE = Path(__file__).resolve().parent; LOG = Path(logdir); LOG.mkdir(parents=True, exist_ok=True)
RES = Path(__import__('os').environ.get('SF_RES', HERE.parent / 'data/sf_scaling.jsonl'))
import os; R_OVR = os.environ.get('SF_R')
TAG = f'{target}_D{D}_{variant}' + (f'_r{R_OVR}' if R_OVR else '')
say = lambda s: print(f'[pipeline {TAG} {time.strftime("%H:%M:%S")}] {s}', flush=True)


def run_all(jobs):
    ps = [subprocess.Popen([sys.executable, str(HERE / 'sf_run.py'), target, str(D), variant] + a,
                           stdout=open(LOG / f'{TAG}_{name}.log', 'w'), stderr=subprocess.STDOUT) for name, a in jobs]
    codes = [p.wait() for p in ps]
    if any(codes): say(f'WARNING exit codes {codes}')


def records(stage):
    if not RES.exists(): return []
    rows = [json.loads(l) for l in open(RES)]
    return [r for r in rows if r.get('stage') == stage and r['target'] == target and r['D'] == D and r['variant'] == variant
            and (R_OVR is None or r.get('r') == int(R_OVR))]


if nscreen:
    s0 = int(os.environ.get('SF_SEED0', 0))   # first start of the screen (to screen new starts after an earlier batch)
    cuts = [s0 + round(i * nscreen / nproc) for i in range(nproc + 1)]
    jobs = [(f'screen_{a}-{b - 1}', ['screen', str(a), str(b)]) for a, b in zip(cuts, cuts[1:]) if b > a]
    say(f'screening {nscreen} starts in {len(jobs)} processes'); run_all(jobs)
    scr = sorted(records('screen'), key=lambda r: r['val_1k'])
    say('screen ranking (seed, val): ' + ', '.join(f'{r["seed"]}:{r["val_1k"]:.3g}' for r in scr))
    picks = [r['seed'] for r in scr[:nfinish]]
else:
    picks = list(range(nfinish))
say(f'finishing starts {picks}'); run_all([(f'finish_{s}', ['finish', str(s)]) for s in picks])
fin = sorted([r for r in records('finish') if r['seed'] in picks], key=lambda r: r['val_final'])
for r in fin:
    say(f'FINAL start {r["seed"]}: val {r["val_final"]:.3g} test {r["test_final"]:.3g} Q={r["Q"]}')
if fin: say(f'SELECTED by validation: start {fin[0]["seed"]}, test {fin[0]["test_final"]:.3g}')
say('DONE')
