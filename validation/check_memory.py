"""Checks of the memory results of the paper (the appendix on the memory of the chain and the response).

1. The branch-recipe constructions of the chain C_m are exact: on the palindrome (m, ..., 2, 1, 2, ..., m) and on the
   shorter schedule, the block F of the recipe gives 2^(m-1) Herm(F) = C_m, for m = 3, 4, 5 on random 5x5 inputs.
2. The map Phi from the observable C to the second-order response J_3 on the sandwich, written as the four products
   A E1 X E2 - E1 X E2 A + E2^dag X E1^dag A - A E2^dag X E1^dag with any matrix X in place of C, agrees with the
   definition J_3 = i^2 [[C(t1+t2), B(t1)], A] for Hermitian C and has operator-Schmidt rank 4 (D = 4).
3. On the shorter schedule of C_4, the table of output coefficients across the slot of A_1 has rank at most d = 2^q
   for random register unitaries, q = 2, 3.
Prints the largest deviation or the rank of each check. No training.
Usage: python validation/check_memory.py
"""
import itertools
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(1)


def herm(D):
    X = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D)); H = (X + X.conj().T) / 2
    return H / np.linalg.norm(H, 2)


def chain(As):                      # C_1 = A_1, C_k = A_k C_{k-1} + C_{k-1} A_k
    C = As[0]
    for A in As[1:]:
        C = A @ C + C @ A
    return C


def branch_block(sched, As, branches):
    """F = (1/r) sum over branches of the product of the slots the branch applies (earliest slot on the right)."""
    D = As[0].shape[0]; F = np.zeros((D, D), complex)
    for b in branches:
        P = np.eye(D, dtype=complex)
        for v, bit in zip(sched, b):
            if bit:
                P = As[v - 1] @ P
        F += P
    return F / len(branches)


print('1. chain constructions, max |2^(m-1) Herm(F) - C_m|')
for m in (3, 4, 5):
    As = [herm(5) for _ in range(m)]
    # palindrome: slot of A_k on the left at m-k, A_1 at m-1, A_k on the right at m-2+k
    pal = list(range(m, 0, -1)) + list(range(2, m + 1)); brs = []
    for choice in itertools.product([0, 1], repeat=m - 2):
        b = [0] * (2 * m - 1); b[m - 1] = 1; b[m - 2] = 1          # every branch applies A_1 and the left A_2
        for i, k in enumerate(range(3, m + 1)):
            b[m - k if choice[i] == 0 else m - 2 + k] = 1
        brs.append(b)
    F = branch_block(pal, As, brs); Y = 2 ** (m - 1) * (F + F.conj().T) / 2
    print(f'   palindrome m = {m}: {np.abs(Y - chain(As)).max():.1e}')
    # shorter schedule (m-1, ..., 2, 1, 2, ..., m-1, m): every branch applies A_1 and the last slot, A_m;
    # one auxiliary qubit per input A_2, ..., A_(m-1) chooses its slot before or after A_1
    mm = m - 1; sh = list(range(mm, 0, -1)) + list(range(2, mm + 1)) + [m]; brs = []
    for choice in itertools.product([0, 1], repeat=m - 2):
        b = [0] * (2 * m - 2); b[mm - 1] = 1; b[-1] = 1
        for i, k in enumerate(range(2, m)):
            b[mm - k if choice[i] == 0 else mm - 2 + k] = 1
        brs.append(b)
    F = branch_block(sh, As, brs); Y = 2 ** (m - 1) * (F + F.conj().T) / 2
    print(f'   shorter schedule m = {m}: {np.abs(Y - chain(As)).max():.1e}')

print('2. the map C -> J_3 on the sandwich, D = 4, t1 = 1, t2 = 0.5')
D, t1, t2 = 4, 1.0, 0.5
for trial in range(3):
    H, A, B = herm(D), herm(D), herm(D)
    E1 = expm(1j * H * (t1 + t2)); E2 = expm(-1j * H * t2) @ B @ expm(-1j * H * t1)

    def Phi(X):
        return A @ E1 @ X @ E2 - E1 @ X @ E2 @ A + E2.conj().T @ X @ E1.conj().T @ A - A @ E2.conj().T @ X @ E1.conj().T

    C = herm(D)
    Ct = expm(1j * H * (t1 + t2)) @ C @ expm(-1j * H * (t1 + t2)); Bt = expm(1j * H * t1) @ B @ expm(-1j * H * t1)
    J3 = -((Ct @ Bt - Bt @ Ct) @ A - A @ (Ct @ Bt - Bt @ Ct))          # i^2 [[C(t1+t2), B(t1)], A]
    R = np.zeros((D * D, D * D), complex)                              # row (a, b), column (c, e): <a|Phi(|b><c|)|e>
    for b in range(D):
        for c in range(D):
            E = np.zeros((D, D)); E[b, c] = 1; out = Phi(E)
            for a in range(D):
                for e in range(D):
                    R[a * D + b, c * D + e] = out[a, e]
    print(f'   trial {trial}: max |Phi(C) - J_3| = {np.abs(Phi(C) - J3).max():.1e}, '
          f'operator-Schmidt rank = {np.linalg.matrix_rank(R, tol=1e-9)}')


def rand_unitary(n):
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); Q, _ = np.linalg.qr(X); return Q


print('3. random registers on the shorter schedule of C_4, rank of the output table across the slot of A_1')
m = 4
for q in (2, 3):
    d = 2 ** q; P = [np.diag([1 if (x >> (q - 1)) == bb else 0 for x in range(d)]) for bb in (0, 1)]
    sh = list(range(m - 1, 0, -1)) + list(range(2, m)) + [m]; L = len(sh)
    Us = [rand_unitary(d) for _ in range(L + 1)]
    coef = {}
    for b in itertools.product([0, 1], repeat=L):
        M = Us[0]
        for l in range(L):
            M = Us[l + 1] @ P[b[l]] @ M
        w = tuple(sh[l] for l in range(L) if b[l]); coef[w] = coef.get(w, 0) + M[0, 0]
    c = lambda w: coef.get(tuple(w), 0)
    subsets = [S for r in range(m) for S in itertools.combinations(range(2, m + 1), r)]
    Yt = np.zeros((len(subsets), len(subsets)), complex)
    for i, S in enumerate(subsets):
        for j, Sp in enumerate(subsets):
            w = sorted(S, reverse=True) + [1] + sorted(Sp)              # acting order
            Yt[i, j] = 0.5 * (c(w) + np.conj(c(w[::-1])))
    print(f'   q = {q}: rank {np.linalg.matrix_rank(Yt, tol=1e-10)} <= d = {d}')
