"""
BUILD and SWAP phases of archetypoid analysis.

Vinué, Epifanio and Alemany (2015), https://doi.org/10.1016/j.csda.2015.01.018

SWAP takes the best of the exchanges between an archetypoid and another sample until none lowers
the loss. Solving all of them is slow, so each one first gets a lower bound of its loss, and only
those that could win are solved.

The bound: let y be the best approximation of x with some archetypoids, f = ||x - y||^2 and g the
largest (x - y) @ (v - y) over the archetypoids v and a new one. Then no mixture of them gets
closer to x than (f - g)^2 / f. It also holds if y is not the best approximation.
"""

import numpy as np
from sklearn.utils import gen_batches

from ._pgd import accelerated_steps, iterate


def solve_simplex(XAt, gram, S=None):
    """
    Exact minimum of ``||X - S @ A||^2`` with the rows of S on the simplex.

    It is an active set method on all the rows at once. Each round solves, for every row, the
    problem without the sign constraints on its active archetypes, and then drops those that
    became negative or adds the one that helps the most.
    """
    n, k = XAt.shape
    if k == 1:
        return np.ones((n, 1))
    diag = np.arange(k)
    if S is None:  # closest archetype
        S = np.zeros((n, k))
        S[np.arange(n), np.argmax(2 * XAt - np.diag(gram), axis=1)] = 1
    S = S.copy()
    active = S > 0
    scale = np.trace(gram) / k or 1.0
    ridge = gram + 1e-12 * scale * np.eye(k)  # archetypes may be affinely dependent

    rows = np.arange(n)
    for _ in range(50 * k):  # a few rounds are enough; this only guards against cycling
        on, s, xa = active[rows], S[rows], XAt[rows]

        # optimality conditions; inactive coefficients are fixed to zero
        system = np.zeros((len(rows), k + 1, k + 1))
        system[:, :k, :k] = ridge * (on[:, :, None] & on[:, None, :])
        system[:, diag, diag] += np.where(on, 0, scale)
        system[:, :k, k] = system[:, k, :k] = on * scale
        target = np.column_stack([xa * on, np.full(len(rows), scale)])
        z = np.linalg.solve(system, target[:, :, None])[:, :k, 0] * on

        # move towards z until a coefficient reaches zero
        negative = on & (z <= 1e-14)
        blocked = negative.any(axis=1)
        ratio = np.full_like(z, np.inf)
        np.divide(s, s - z, out=ratio, where=negative & (s > z))
        step = np.minimum(ratio.min(axis=1), 1)[:, None]
        z = np.where(blocked[:, None], np.maximum(s + step * (z - s), 0), z)
        dropped = negative & (ratio <= step)
        z[dropped] = 0
        S[rows], active[rows] = z, on & ~dropped

        # where nothing was blocked, add the archetype that helps the most
        free = np.flatnonzero(~blocked)
        slope = xa[free] - z[free] @ gram
        gain = slope - np.sum(z[free] * slope, axis=1, keepdims=True)
        gain[on[free]] = -np.inf
        best = gain.argmax(axis=1)
        helps = gain[np.arange(len(free)), best] > 1e-10 * scale
        active[rows[free[helps]], best[helps]] = True

        rows = np.concatenate([rows[blocked], rows[free[helps]]])
        if rows.size == 0:
            break

    # rounding spoils the sum if the archetypes are almost at the origin, compared with X
    total = S.sum(axis=1, keepdims=True)
    return np.divide(S, total, out=S, where=np.abs(total - 1) > 1e-9)


def _residuals(S, XAt, gram, sq_norms):
    """For each row: f and g of the bound above, and the inner product of y and x - y."""
    slope = XAt - S @ gram
    offset = np.sum(S * slope, axis=1)
    f = np.maximum(sq_norms - np.sum(S * XAt, axis=1) - offset, 0)
    return f, np.maximum(slope.max(axis=1) - offset, 0), offset


def _lower_bound(f, g):
    return np.maximum(f - g, 0) ** 2 / np.where(f > 0, f, 1)


def build(X, S, C):
    """
    Initial archetypoids, given the solution of archetypal analysis.

    There are three candidate sets: for each archetype, the closest sample, the sample with the
    largest coefficient and the sample that contributes the most to it.
    """
    A = C @ X
    distance = np.sum(A**2, axis=1)[:, None] - 2 * A @ X.T + np.sum(X**2, axis=1)

    candidates = []
    for score in (-distance, S.T.copy(), C.copy()):
        indices = []
        for row in score:
            row[indices] = -np.inf  # do not repeat samples
            indices.append(int(np.argmax(row)))
        candidates.append(np.array(indices))

    return min(candidates, key=lambda indices: assign(X, indices)[1])


def assign(X, indices):
    """Coefficients of X for the given archetypoids, and the loss."""
    A = X[indices]
    S = solve_simplex(X @ A.T, A @ A.T)
    return S, float(np.sum((X - S @ A) ** 2))


def swap(X, indices, *, max_iter, tol, verbose=False):
    """Exchange archetypoids until none lowers the loss by more than `tol`, relative to it."""
    sq_norms = np.sum(X**2, axis=1)
    loss = assign(X, indices)[1]

    def update():
        nonlocal indices, loss
        new = _best_swap(X, sq_norms, indices, loss * (1 - tol))
        if new is not None:
            indices, loss = new, assign(X, new)[1]
        return loss

    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)
    return indices, losses, converged


def _best_swap(X, sq_norms, indices, target):
    """The exchange with the lowest loss, or None if no loss is below `target`."""
    n, k = X.shape[0], len(indices)
    if k == 1:
        return None  # BUILD takes the sample closest to the mean, which is the solution

    bounds = np.zeros((k, n))
    without = []
    for j in range(k):
        rest = np.delete(indices, j)
        A = X[rest]
        XAt, gram = X @ A.T, A @ A.T
        S = solve_simplex(XAt, gram)
        f, g, offset = _residuals(S, XAt, gram, sq_norms)
        R = X - S @ A
        for batch in gen_batches(n, max(1, 4_000_000 // n)):
            g_new = np.maximum(R[batch] @ X.T - offset[batch, None], g[batch, None])
            bounds[j] += _lower_bound(f[batch, None], g_new).sum(axis=0)
        bounds[j, indices] = np.inf
        without.append((rest, XAt, S, f, offset))

    best = None
    for candidate in np.argsort(bounds, axis=None):
        j, i = divmod(candidate, n)
        if bounds[j, i] >= target:
            break
        rest, XAt, S, f, offset = without[j]

        # the new archetypoid only changes the samples on its side
        Xx = X @ X[i]
        rows = np.flatnonzero(Xx - S @ XAt[i] - offset > 0)
        new = np.append(rest, i)
        A = X[new]
        unchanged = f.sum() - f[rows].sum()
        loss = _loss_below(
            np.column_stack([S[rows], np.zeros(len(rows))]),
            np.column_stack([XAt[rows], Xx[rows]]),
            A @ A.T,
            sq_norms[rows],
            target - unchanged,
        )
        if loss is not None:
            best, target = new, loss + unchanged

    return best


def _loss_below(S, XAt, gram, sq_norms, target):
    """Lowest loss from S if it is below `target`, otherwise None."""
    for _ in range(2):  # a few cheap steps usually tighten the bound enough to discard it
        S = accelerated_steps(S, XAt, gram, 10)
        f, g, _ = _residuals(S, XAt, gram, sq_norms)
        if _lower_bound(f, g).sum() >= target:
            return None

    f = _residuals(solve_simplex(XAt, gram, S), XAt, gram, sq_norms)[0]
    return f.sum() if f.sum() < target else None
