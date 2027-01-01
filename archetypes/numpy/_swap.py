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


def solve_simplex(XDt, gram, A=None):
    """
    Exact minimum of ``||X - A @ D||^2`` with the rows of A on the simplex.

    It is an active set method on all the rows at once. Each round solves, for every row, the
    problem without the sign constraints on its active archetypes, and then drops those that
    became negative or adds the one that helps the most.
    """
    n, k = XDt.shape
    diag = np.arange(k)
    if A is None:  # closest archetype
        A = np.zeros((n, k))
        A[np.arange(n), np.argmax(2 * XDt - np.diag(gram), axis=1)] = 1
    A = A.copy()
    active = A > 0
    scale = np.trace(gram) / k or 1.0
    ridge = gram + 1e-12 * scale * np.eye(k)  # archetypes may be affinely dependent

    rows = np.arange(n)
    for _ in range(50 * k):  # a few rounds are enough; this only guards against cycling
        on, a, c = active[rows], A[rows], XDt[rows]

        # optimality conditions; inactive coefficients are fixed to zero
        system = np.zeros((len(rows), k + 1, k + 1))
        system[:, :k, :k] = ridge * (on[:, :, None] & on[:, None, :])
        system[:, diag, diag] += np.where(on, 0, scale)
        system[:, :k, k] = system[:, k, :k] = on * scale
        target = np.column_stack([c * on, np.full(len(rows), scale)])
        z = np.linalg.solve(system, target[:, :, None])[:, :k, 0] * on

        # move towards z until a coefficient reaches zero
        negative = on & (z <= 1e-14)
        blocked = negative.any(axis=1)
        ratio = np.full_like(z, np.inf)
        np.divide(a, a - z, out=ratio, where=negative & (a > z))
        step = np.minimum(ratio.min(axis=1), 1)[:, None]
        z = np.where(blocked[:, None], np.maximum(a + step * (z - a), 0), z)
        dropped = negative & (ratio <= step)
        z[dropped] = 0
        A[rows], active[rows] = z, on & ~dropped

        # where nothing was blocked, add the archetype that helps the most
        free = np.flatnonzero(~blocked)
        slope = c[free] - z[free] @ gram
        gain = slope - np.sum(z[free] * slope, axis=1, keepdims=True)
        gain[on[free]] = -np.inf
        best = gain.argmax(axis=1)
        helps = gain[np.arange(len(free)), best] > 1e-10 * scale
        active[rows[free[helps]], best[helps]] = True

        rows = np.concatenate([rows[blocked], rows[free[helps]]])
        if rows.size == 0:
            break

    return A


def _residuals(A, XDt, gram, sq_norms):
    """For each row: f and g of the bound above, and the inner product of y and x - y."""
    slope = XDt - A @ gram
    offset = np.sum(A * slope, axis=1)
    f = np.maximum(sq_norms - np.sum(A * XDt, axis=1) - offset, 0)
    return f, np.maximum(slope.max(axis=1) - offset, 0), offset


def _lower_bound(f, g):
    return np.maximum(f - g, 0) ** 2 / np.where(f > 0, f, 1)


def build(X, A, B):
    """
    Initial archetypoids, given the solution of archetypal analysis.

    There are three candidate sets: for each archetype, the closest sample, the sample with the
    largest coefficient and the sample that contributes the most to it.
    """
    D = B @ X
    distance = np.sum(D**2, axis=1)[:, None] - 2 * D @ X.T + np.sum(X**2, axis=1)

    candidates = []
    for score in (-distance, A.T.copy(), B.copy()):
        indices = []
        for row in score:
            row[indices] = -np.inf  # do not repeat samples
            indices.append(int(np.argmax(row)))
        candidates.append(np.array(indices))

    return min(candidates, key=lambda indices: assign(X, indices)[1])


def assign(X, indices):
    """Coefficients of X for the given archetypoids, and the loss."""
    D = X[indices]
    A = solve_simplex(X @ D.T, D @ D.T)
    return A, float(np.sum((X - A @ D) ** 2))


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
        D = X[rest]
        XDt, gram = X @ D.T, D @ D.T
        A = solve_simplex(XDt, gram)
        f, g, offset = _residuals(A, XDt, gram, sq_norms)
        R = X - A @ D
        for batch in gen_batches(n, max(1, 4_000_000 // n)):
            g_new = np.maximum(R[batch] @ X.T - offset[batch, None], g[batch, None])
            bounds[j] += _lower_bound(f[batch, None], g_new).sum(axis=0)
        bounds[j, indices] = np.inf
        without.append((rest, XDt, A, f, offset))

    best = None
    for candidate in np.argsort(bounds, axis=None):
        j, i = divmod(candidate, n)
        if bounds[j, i] >= target:
            break
        rest, XDt, A, f, offset = without[j]

        # the new archetypoid only changes the samples on its side
        Xx = X @ X[i]
        rows = np.flatnonzero(Xx - A @ XDt[i] - offset > 0)
        new = np.append(rest, i)
        D = X[new]
        unchanged = f.sum() - f[rows].sum()
        loss = _loss_below(
            np.column_stack([A[rows], np.zeros(len(rows))]),
            np.column_stack([XDt[rows], Xx[rows]]),
            D @ D.T,
            sq_norms[rows],
            target - unchanged,
        )
        if loss is not None:
            best, target = new, loss + unchanged

    return best


def _loss_below(A, XDt, gram, sq_norms, target):
    """Lowest loss from A if it is below `target`, otherwise None."""
    for _ in range(2):  # a few cheap steps usually tighten the bound enough to discard it
        A = accelerated_steps(A, XDt, gram, 10)
        f, g, _ = _residuals(A, XDt, gram, sq_norms)
        if _lower_bound(f, g).sum() >= target:
            return None

    f = _residuals(solve_simplex(XDt, gram, A), XDt, gram, sq_norms)[0]
    return f.sum() if f.sum() < target else None
