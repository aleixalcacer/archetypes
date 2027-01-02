"""
Active set method for archetypal analysis.

Chen, Mairal and Harchaoui (2014), https://doi.org/10.1109/CVPR.2014.192

Each iteration solves S exactly, and then each archetype exactly with the others fixed. An archetype
is a mixture of a few samples, so its problem is solved only on them, adding and dropping samples
until no other one helps.
"""

import numpy as np

from ._pgd import iterate
from ._swap import solve_simplex


def fit_active_set(X, S, C, *, max_iter, tol, verbose=False):
    """Archetypal analysis of centered X. Returns S, C, the losses and whether they converged."""
    C = C.copy()
    A = C @ X
    scale = np.sum(X**2) / len(X) or 1.0

    def update():
        nonlocal S
        S, R = _solve_S(X, C, A, scale)
        for k, s in enumerate(S.T):
            sq_norm = s @ s
            if sq_norm == 0:
                continue
            C[k] = closest_mixture(X, A[k] + s @ R / sq_norm, C[k], scale)
            new = C[k] @ X
            R += np.outer(s, A[k] - new)
            A[k] = new
        return float(np.sum(R**2))

    loss = float(np.sum((X - S @ A) ** 2))
    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve S for the final archetypes, so that fit_transform and transform agree
    S = solve_simplex(X @ A.T, A @ A.T)
    losses[-1] = float(np.sum((X - S @ A) ** 2))
    return S, C, losses, converged


def _solve_S(X, C, A, scale):
    """
    S for the archetypes A = C @ X, and the residual.

    The loss does not depend on an archetype that no sample uses, so it would never move. It is
    replaced, in place, by the sample with the largest residual.
    """
    for attempt in range(len(A) + 1):
        S = solve_simplex(X @ A.T, A @ A.T)
        R = X - S @ A
        unused = np.flatnonzero(~S.any(axis=0))
        sq_residuals = np.sum(R**2, axis=1)
        worst = sq_residuals.argmax()
        if attempt == len(A) or unused.size == 0 or sq_residuals[worst] <= 1e-12 * scale:
            return S, R
        C[unused[0]] = 0
        C[unused[0], worst] = 1
        A[unused[0]] = X[worst]


def closest_mixture(X, target, c, scale):
    """
    Minimise ``||target - c @ X||^2`` with c on the simplex, starting from c.

    `scale` is the mean squared norm of the rows of X, which should be centered.
    """
    b = X @ target
    active = np.flatnonzero(c)
    z = c[active]
    last = np.inf
    while True:
        slope = b - X @ (z @ X[active])
        gain = slope - z @ slope[active]
        best = gain.argmax()
        loss = -z @ (slope[active] + b[active])  # up to a constant
        # the gain bounds how far the loss is from the minimum; the second condition is for rounding
        if gain[best] <= 1e-10 * scale or loss >= last:
            break
        last = loss

        if best not in active:
            active, z = np.append(active, best), np.append(z, 0.0)
        active, z = _solve_active(X, b, active, z, scale)

    c = np.zeros_like(c)
    c[active] = z
    return c


def _solve_active(X, b, active, z, scale):
    """Solve the problem on the active samples, dropping those that become negative."""
    while True:
        n = len(active)
        system = np.full((n + 1, n + 1), scale)
        # the ridge is for samples that are affinely dependent
        system[:n, :n] = X[active] @ X[active].T + 1e-12 * scale * np.eye(n)
        system[n, n] = 0
        new = np.linalg.solve(system, np.append(b[active], scale))[:n]

        negative = new <= 1e-14
        if not negative.any():
            return active, new / new.sum()

        # move towards the solution until a coefficient reaches zero
        ratio = np.zeros(n)
        np.divide(z, z - new, out=ratio, where=z > new)
        ratio[~negative] = np.inf
        keep = ratio > ratio.min()  # it always drops one, so this ends
        step = min(ratio.min(), 1)
        active, z = active[keep], np.maximum(z + step * (new - z), 0)[keep]
        z = z / z.sum()
