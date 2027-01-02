"""
Active set solver, `method="active_set"`.

Chen, Mairal and Harchaoui (2014), https://doi.org/10.1109/CVPR.2014.192

It solves exactly the problems of the alternating algorithm. An archetype is a mixture of a few
samples, so its problem is solved only on them, adding and dropping samples until no other one helps.
"""

import numpy as np

from ._alternating import fit_alternating
from ._projection import active_set_rows


def fit_active_set(X, S, C, **params):
    """Archetypal analysis of centered X. Returns S, C, the losses and whether they converged."""
    scale = np.sum(X**2) / len(X) or 1.0
    return fit_alternating(
        X,
        S,
        C,
        solve_S=lambda A, S: solve_simplex(X @ A.T, A @ A.T, S),
        solve_c=lambda target, c: closest_mixture(X, target, c, scale),
        **params,
    )


def solve_simplex(XAt, gram, S=None):
    """
    Exact minimum of ``||X - S @ A||^2`` with the rows of S on the simplex, starting from S.

    Given XAt = X @ A.T and gram = A @ A.T.
    """
    if S is None:  # closest archetype
        S = np.eye(len(gram))[np.argmax(2 * XAt - np.diag(gram), axis=1)]
    XAt, gram = (np.ascontiguousarray(M, dtype=np.float64) for M in (XAt, gram))
    S = np.array(S, dtype=np.float64, order="C")
    active_set_rows(XAt, gram, S, np.trace(gram) / len(gram) or 1.0)
    return S


def closest_mixture(X, target, c, scale):
    """
    Minimise ``||target - c @ X||^2`` with c on the simplex, starting from c.

    It solves the problem on the active samples, those with a positive coefficient, and then adds the
    sample that helps the most, until none does. `scale` is the mean squared norm of the rows of X,
    which should be centered.
    """
    b = X @ target
    active = np.flatnonzero(c)
    z = c[active]
    last = np.inf
    while True:
        slope = b - X @ (z @ X[active])  # minus half the gradient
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
        # optimality conditions: zero gradient, up to the multiplier of the last row, and sum one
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
