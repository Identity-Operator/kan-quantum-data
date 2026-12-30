"""CPU/double precision adapter; the original model classes are unchanged."""
import os
for _thread_var in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[_thread_var]="1"
import sys
from pathlib import Path
import json
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ka_gpu as ka
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
ka.DEV, ka.CD, ka.RD = torch.device("cpu"), torch.complex128, torch.float64
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)

def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def append(name, obj):
    with (OUT / name).open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")

def expectation(F, psi):
    return torch.einsum("bi,bij,bj->b", psi.conj(), F, psi).real

def summary(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                std=float(x.std(ddof=1)) if len(x) > 1 else 0.)

def certified_cost(net):
    """Whole-slot L1 certificate; never normalize only the active branch."""
    scale=float(net.reg.scale) if hasattr(net,"reg") else float(net.scale)
    betas=[]
    if hasattr(net,"c"):
        c=torch.complex(net.c[...,0],net.c[...,1]).detach()
        raw=getattr(net,"raw",set())
        for ell,letter in enumerate(net.sched):
            betas.append(1. if letter in raw else max(1.,float(c[ell].abs().sum())))
    alpha=abs(scale)*float(np.prod(betas))
    return dict(alpha=alpha,beta=betas,shots_rms_eps001=int(np.ceil(alpha**2/.01**2)))
