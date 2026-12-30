"""Coherent QSP and multivariate ordered signal processing with ONE signal ancilla.
The signal W(A)=[[A,i sqrt(I-A²)],[i sqrt(I-A²),A]] is never projected mid-sequence.
Run --check to verify T_k(A), unitarity, dense wiring, and a finite-difference gradient.
Train phase-only standard QSP, its SU(2)-processing extension, and matched KA budgets.
"""
import argparse
import math
import time
from common import *

def signal_data(ins):
    out=[]
    for M,Q,lam in ins:
        S=ka.fnc(Q,lam,lambda x:(1-x*x).clamp_min(0).sqrt().to(ka.CD))
        W=torch.cat([torch.cat([M,1j*S],-1),torch.cat([1j*S,M],-1)],-2)
        out.append((M,S,W))
    return out

class CoherentQSP(torch.nn.Module):
    def __init__(self,letters,processing="phase"):
        super().__init__();self.letters=letters;self.processing=processing
        self.angles=torch.nn.Parameter(.5*torch.randn(len(letters)+1,1 if processing=="phase" else 3))
        self.scale=torch.nn.Parameter(torch.tensor(1.))

    def rotations(self):
        a=self.angles
        if self.processing=="phase":
            z=torch.zeros(len(a),dtype=ka.CD);u=torch.exp(1j*a[:,0])
            return torch.stack([u,z,z,u.conj()],-1).reshape(-1,2,2)
        x,y,z=a.unbind(-1);c=torch.cos(y/2);s=torch.sin(y/2)
        return torch.stack([c*torch.exp(-.5j*(x+z)),-s*torch.exp(-.5j*(x-z)),
                            s*torch.exp(.5j*(x-z)),c*torch.exp(.5j*(x+z))],-1).reshape(-1,2,2)

    def raw(self,ins,idx):
        n,D=len(idx),ins[0][0].shape[-1];U=self.rotations();I=torch.eye(D,dtype=ka.CD)
        S=(U[0,:,0,None,None]*I).reshape(1,2*D,D).expand(n,2*D,D)
        signals=[x[2][idx] for x in ins]
        for ell,v in enumerate(self.letters):
            S=signals[v]@S
            S=(U[ell+1]@S.reshape(n,2,D*D)).reshape(n,2*D,D)
        return S[:,:D]

    def forward(self,ins,idx):
        F=self.raw(ins,idx);return self.scale*(F+F.mH)/2

class BudgetKA(ka.KAReg):
    def __init__(self,sched,raw,degrees):
        super().__init__(max(degrees),4,sched,raw)
        self.degrees=degrees
        with torch.no_grad():
            for ell,k in enumerate(degrees):
                self.c[ell,:k+1]*=(self.K+1)/(k+1)
                self.c[ell,k+1:]=0

    def edge(self,k,lam):
        degree=self.degrees[k]
        c=torch.complex(self.c[k,:degree+1,0],self.c[k,:degree+1,1])
        return (ka.cheb(lam,degree).to(ka.CD)*c).sum(-1)

def allocation(target,queries):
    # queries is the legacy 2 x applications convention, applied to EVERY model.
    if target in ["heis","ising"]:
        k=(queries-2)//4;return [0,1,0],{1},[k,1,k]
    # Symmetric, fixed a priori, center gets the full-time factor's larger degree.
    degrees={18:[2,1,3,1,2],26:[2,2,5,2,2],34:[3,3,5,3,3]}[queries]
    return [0,1,2,1,0],set(),degrees

def check():
    ins,_=ka.make_data("heis",2,4,7,torch.Generator().manual_seed(121))
    sig=signal_data(ins);idx=torch.arange(7);rows=[]
    for k in [0,1,2,3,4,8,17]:
        net=CoherentQSP([0]*k)
        with torch.no_grad():net.angles.zero_()
        F=net.raw(sig,idx);_,Q,lam=ins[0]
        ref=ka.fnc(Q,lam,lambda x:ka.cheb(x,k)[...,k].to(ka.CD))
        error=float((F-ref).abs().max());assert error<1e-11
        rows.append(dict(k=k,max_error=error))
    torch.manual_seed(123);net=CoherentQSP([0,1,0,1],"su2");U=net.rotations().detach()
    F=net.raw(sig,idx).detach();err=0.;unit=0.
    for sample in range(7):
        V=torch.kron(U[0].contiguous(),torch.eye(4,dtype=ka.CD))
        for k,v in enumerate(net.letters):
            A,S=sig[v][0][sample],sig[v][1][sample]
            W=torch.cat([torch.cat([A,1j*S],1),torch.cat([1j*S,A],1)],0)
            unit=max(unit,float((W.mH@W-torch.eye(8)).abs().max()))
            V=torch.kron(U[k+1].contiguous(),torch.eye(4,dtype=ka.CD))@W@V
        err=max(err,float((F[sample]-V[:4,:4]).abs().max()))
    assert err<1e-12 and unit<1e-12
    loss=net(sig,idx).abs().square().sum();loss.backward();analytic=float(net.angles.grad[1,0])
    with torch.no_grad():
        old=float(net.angles[1,0]);eps=1e-6
        net.angles[1,0]=old+eps;lp=float(net(sig,idx).abs().square().sum())
        net.angles[1,0]=old-eps;lm=float(net(sig,idx).abs().square().sum())
        net.angles[1,0]=old
    fd=(lp-lm)/(2*eps);assert abs(fd-analytic)<1e-7
    save("coherent_qsp_checks.json",dict(Chebyshev=rows,dense_error=err,unitarity_error=unit,
                                       gradient_analytic=analytic,gradient_finite_difference=fd))
    print("Coherent QSP checks passed",rows,flush=True)

def train_case(target,queries,model,seed,steps,ntrain,ntest,batch,lr):
    m=3 if target=="strang" else 2;D=4
    g=torch.Generator().manual_seed(11)
    tr,Ttr=ka.make_data(target,m,D,ntrain,g);te,Tte=ka.make_data(target,m,D,ntest,g)
    sched,raw,degrees=allocation(target,queries)
    letters=[v for v,k in zip(sched,degrees) for _ in range(k)]
    assert 2*len(letters)==queries
    torch.manual_seed(seed)
    if model=="ka":net=BudgetKA(sched,raw,degrees)
    else:net=CoherentQSP(letters,model);tr=signal_data(tr);te=signal_data(te)
    opt=torch.optim.Adam(net.parameters(),lr=lr);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    rng=torch.Generator().manual_seed(seed);start=time.time()
    checkpoints=[]
    for step in range(steps):
        idx=torch.randint(ntrain,(batch,),generator=rng)
        loss=ka.loss_fn(net(tr,idx),Ttr[idx]);opt.zero_grad();loss.backward();opt.step();sch.step()
        if step+1 in [500,1000,2000,3000,4000]:
            with torch.no_grad():
                pred=net(te,torch.arange(ntest));error=ka.rel_err(pred,Tte)
                checkpoints.append(dict(step=step+1,error=error,**certified_cost(net)))
    with torch.no_grad():error=ka.rel_err(net(te,torch.arange(ntest)),Tte)
    rec=dict(target=target,D=D,m=m,model=model,seed=seed,queries=queries,
             actual_controlled_signal_queries=len(letters),degrees=degrees,letters=letters,
             steps=steps,ntrain=ntrain,ntest=ntest,batch=batch,lr=lr,test_error=error,
             parameters=sum(p.numel() for p in net.parameters()),seconds=time.time()-start,
             checkpoints=checkpoints,**certified_cost(net))
    cp=OUT/"checkpoints";cp.mkdir(exist_ok=True)
    torch.save(dict(state=net.state_dict(),record=rec),cp/f"coherent_{target}_{model}_Q{queries}_s{seed}.pt")
    return rec

def main():
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true")
    p.add_argument("--steps",type=int,default=3000);p.add_argument("--ntrain",type=int,default=2000)
    p.add_argument("--ntest",type=int,default=300);p.add_argument("--batch",type=int,default=256)
    p.add_argument("--lr",type=float,default=.03);p.add_argument("--targets",nargs="+",default=["heis","strang","ising"])
    p.add_argument("--models",nargs="+",default=["ka","phase","su2"])
    p.add_argument("--queries",nargs="+",type=int,default=[18,26,34]);p.add_argument("--seeds",nargs="+",type=int,default=[0,1])
    a=p.parse_args()
    if a.check:check();return
    name="coherent_qsp.jsonl"
    rows=[json.loads(s) for s in (OUT/name).read_text().splitlines()] if (OUT/name).exists() else []
    for target in a.targets:
        for Q in a.queries:
            for seed in a.seeds:
                for model in a.models:
                    if any(r["target"]==target and r["queries"]==Q and r["seed"]==seed and r["model"]==model
                           and r["steps"]==a.steps and r["ntrain"]==a.ntrain and r["ntest"]==a.ntest
                           and r["batch"]==a.batch and r["lr"]==a.lr for r in rows):continue
                    rec=train_case(target,Q,model,seed,a.steps,a.ntrain,a.ntest,a.batch,a.lr)
                    append(name,rec);print(json.dumps(rec),flush=True)

if __name__=="__main__":main()
