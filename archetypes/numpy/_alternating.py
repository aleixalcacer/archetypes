"""
The alternating algorithm of archetypal analysis, for the solvers `nnls` and `active_set`.

Cutler and Breiman (1994), https://doi.org/10.2307/1269949
It is the algorithm 1 of the survey, https://doi.org/10.48550/arXiv.2504.12392

Each iteration solves S for the current archetypes, and then each archetype with S and the others
fixed. Both are convex problems: to find the mixture of some points that is the closest to another.
The two solvers only differ in how they solve them.
"""

import numpy as np

from ._pgd import iterate


def fit_alternating(X, S, C, solve_S, solve_c, *, max_iter, tol, verbose=False):
    """
    Archetypal analysis of centered X. Returns S, C, the losses and whether they converged.

    `solve_S(A, S)` returns the S that minimises ``||X - S @ A||^2``, and `solve_c(target, c)` the c
    that minimises ``||target - c @ X||^2``. They take the current S and c to start from them, or None.
    """
    C = C.copy()
    A = C @ X

    def update():
        nonlocal S
        S, R = _solve_used(X, S, C, A, solve_S)
        for k, s in enumerate(S.T):
            sq_norm = s @ s
            if sq_norm == 0:
                continue
            # with the others fixed, the loss is ||X_k - outer(s, C[k] @ X)||^2, where
            # X_k = R + outer(s, A[k]), which is sq_norm * ||target - C[k] @ X||^2 + constant
            target = A[k] + s @ R / sq_norm
            C[k] = solve_c(target, C[k])
            new = C[k] @ X
            R += np.outer(s, A[k] - new)
            A[k] = new
        return float(np.sum(R**2))

    loss = float(np.sum((X - S @ A) ** 2))
    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve S for the final archetypes, so that fit_transform and transform agree
    S = solve_S(A, None)
    losses[-1] = float(np.sum((X - S @ A) ** 2))
    return S, C, losses, converged


def _solve_used(X, S, C, A, solve_S):
    """
    S for the archetypes A = C @ X, and the residual.

    The loss does not depend on an archetype that no sample uses, so it would never move. It is
    replaced, in place, by the sample with the largest residual. They are replaced one by one, so
    that two of them do not become the same sample.
    """
    scale = np.sum(X**2) / len(X)
    for attempt in range(len(A) + 1):
        S = solve_S(A, S)
        R = X - S @ A
        unused = np.flatnonzero(~S.any(axis=0))
        sq_residuals = np.sum(R**2, axis=1)
        worst = sq_residuals.argmax()
        if attempt == len(A) or unused.size == 0 or sq_residuals[worst] <= 1e-12 * scale:
            return S, R
        C[unused[0]] = 0
        C[unused[0], worst] = 1
        A[unused[0]] = X[worst]
