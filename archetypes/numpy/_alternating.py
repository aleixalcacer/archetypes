"""
The alternating algorithm of archetypal analysis, for the solvers `nnls` and `active_set`.

Cutler and Breiman (1994), https://doi.org/10.2307/1269949
It is the algorithm 1 of the survey, https://doi.org/10.48550/arXiv.2504.12392

Each iteration solves S for the current archetypes, and then each archetype with S and the others
fixed. Both are convex problems: to find the mixture of some points that is the closest to another.
The two solvers only differ in how they solve them.
"""

import numpy as np

from ._pgd import iterate, quadratic_loss, sq_norm


def fit_alternating(X, S, C, solve_S, solve_c, *, max_iter, tol, verbose=False):
    """
    Archetypal analysis of centered X. Returns S, C, the losses and whether they converged.

    `solve_S(A, S)` returns the S that minimises ``||X - S @ A||^2``, and `solve_c(target, c)` the c
    that minimises ``||target - c @ X||^2``. They take the current S and c to start from them, or None.
    """
    C = C.copy()
    A = C @ X
    X_norm = sq_norm(X)

    def update():
        nonlocal S
        S = _solve_used(X, S, C, A, solve_S)
        # all that the archetypes need from the samples, so that the residual is never computed
        StX, StS = S.T @ X, S.T @ S
        for k in np.flatnonzero(np.diag(StS)):
            # with the others fixed, the loss is StS[k, k] * ||target - C[k] @ X||^2 + constant
            target = A[k] + (StX[k] - StS[k] @ A) / StS[k, k]
            C[k] = solve_c(target, C[k])
            A[k] = C[k] @ X
        return quadratic_loss(X_norm, StX, A, StS, A @ A.T)

    loss = float(np.sum((X - S @ A) ** 2))
    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve S for the final archetypes, so that fit_transform and transform agree
    S = solve_S(A, None)
    losses[-1] = float(np.sum((X - S @ A) ** 2))
    return S, C, losses, converged


def _solve_used(X, S, C, A, solve_S):
    """
    S for the archetypes A = C @ X.

    The loss does not depend on an archetype that no sample uses, so it would never move. It is
    replaced, in place, by the sample with the largest residual. They are replaced one by one, so
    that two of them do not become the same sample.
    """
    S = solve_S(A, S)
    for _ in range(len(A)):
        unused = np.flatnonzero(~S.any(axis=0))
        if unused.size == 0:
            break
        sq_residuals = np.sum((X - S @ A) ** 2, axis=1)
        worst = sq_residuals.argmax()
        if sq_residuals[worst] <= 1e-12 * sq_norm(X) / len(X):
            break
        C[unused[0]] = 0
        C[unused[0], worst] = 1
        A[unused[0]] = X[worst]
        S = solve_S(A, S)
    return S
