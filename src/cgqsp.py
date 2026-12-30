"""Coherent multivariate GQSP baseline: one control qubit, controlled walks, one shared walk qubit.
Letters follow the same schedule as SU(2) QSP (A^K B A^K, or the Trotter palindrome), one query per letter.
Between letters, a learned SU(2) rotation acts on the control qubit.
  cgqsp : every letter is c0-W(A_v) (control |0> applies W, |1> identity); walk qubit in |0> at start and end.
  cgqspp: as in the gqspp edge, the first K//2 letters of each block are c1-W^dagger (|1> applies W^dagger),
          and the walk qubit is in |+> at start and end, so each block can make any frequencies in [-K//2, K - K//2].
The circuit is unitary, so the block <0_c, w0| V |0_c, w0> is a contraction and alpha = |s|.
Extra qubits: control + walk = 2 (SU(2) QSP: 1; KA + register: 7).
Run `python cgqsp.py check` for the dense-unitary check.
"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import beat as B
from beat import ka, torch, signal_data, E


class CGQSP(torch.nn.Module):
    def __init__(s, letters, kinds, plus):
        """letters: input index per query; kinds: +1 for c0-W, -1 for c1-W^dagger; plus: walk qubit in |+>."""
        super().__init__(); s.letters, s.kinds, s.plus = letters, kinds, plus
        s.ang = torch.nn.Parameter(0.5 * torch.randn(len(letters) + 1, 3))
        s.scale = torch.nn.Parameter(torch.tensor(1.))

    def raw(s, ins, idx):
        n, D = len(idx), ins[0][0].shape[-1]
        R = E.su2(s.ang[:, 0].to(ka.CD), s.ang[:, 1].to(ka.CD), s.ang[:, 2].to(ka.CD))
        I = torch.eye(D, dtype=ka.CD)
        w0 = (torch.cat([I, I], 0) / math.sqrt(2)) if s.plus else torch.cat([I, torch.zeros_like(I)], 0)  # (2D, D)
        S = R[0][:, 0].reshape(1, 2, 1, 1) * w0.reshape(1, 1, 2 * D, D)                                    # (1, 2, 2D, D)
        S = S.expand(n, 2, 2 * D, D)
        Ws = [x[2][idx] for x in ins]
        for l, (v, k) in enumerate(zip(s.letters, s.kinds)):
            if k > 0:
                S = torch.stack([Ws[v] @ S[:, 0], S[:, 1]], 1)
            else:
                S = torch.stack([S[:, 0], Ws[v].mH @ S[:, 1]], 1)
            S = torch.einsum("ab,nbij->naij", R[l + 1], S)
        return w0.mH @ S[:, 0]

    def forward(s, ins, idx):
        F = s.raw(ins, idx)
        return s.scale * (F + F.mH) / 2


def build(sched, raw, K, plus):
    letters, kinds = [], []
    for v in sched:
        k = 1 if v in raw else K
        h = k // 2 if (plus and k > 1) else 0
        letters += [v] * k; kinds += [-1] * h + [1] * (k - h)
    return CGQSP(letters, kinds, plus)


def check():
    torch.manual_seed(3)
    ins, _ = ka.make_data("heis", 2, 4, 3, torch.Generator().manual_seed(5))
    sig = signal_data(ins)
    for plus in (False, True):
        net = build([0, 1, 0], {1}, 3, plus)
        with torch.no_grad():
            F = net.raw(sig, torch.arange(3))
            R = E.su2(net.ang[:, 0].to(ka.CD), net.ang[:, 1].to(ka.CD), net.ang[:, 2].to(ka.CD))
            I4, I8 = torch.eye(4, dtype=ka.CD), torch.eye(8, dtype=ka.CD)
            err = 0.
            for b in range(3):
                V = torch.kron(R[0], I8)
                for l, (v, k) in enumerate(zip(net.letters, net.kinds)):
                    W = sig[v][2][b]
                    cW = torch.block_diag(W, I8) if k > 0 else torch.block_diag(I8, W.mH)
                    assert torch.allclose(cW @ cW.mH, torch.eye(16, dtype=ka.CD), atol=1e-12)
                    V = torch.kron(R[l + 1], I8) @ cW @ V
                assert torch.allclose(V @ V.mH, torch.eye(16, dtype=ka.CD), atol=1e-12)
                wc = (torch.tensor([[1.], [1.]], dtype=ka.CD) / 2 ** .5) if plus else torch.tensor([[1.], [0.]], dtype=ka.CD)
                Pin = torch.cat([torch.kron(wc, I4), torch.zeros(8, 4, dtype=ka.CD)], 0)  # |0>_control |w0>_walk (x) I
                err = max(err, float((Pin.mH @ V @ Pin - F[b]).abs().max()))
            print(f"cgqsp{'p' if plus else ''} dense check: {err:.2e}  (letters {net.letters}, kinds {net.kinds})")
            assert err < 1e-12
    print("ALL CHECKS PASSED")


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    check()
