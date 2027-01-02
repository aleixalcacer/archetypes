"""
Active set solver, `method="active_set"`.

Chen, Mairal and Harchaoui (2014), https://doi.org/10.1109/CVPR.2014.192

Each iteration solves S exactly, and then each archetype exactly with the others fixed. An archetype
is a mixture of a few samples, so its problem is solved only on them, adding and dropping samples
until no other one helps.
"""

import numpy as np

from ._pgd import iterate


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
            # with the others fixed, the loss is sq_norm * ||target - C[k] @ X||^2 + constant
            target = A[k] + s @ R / sq_norm
            C[k] = closest_mixture(X, target, C[k], scale)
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
    replaced, in place, by the sample with the largest residual. They are replaced one by one, so
    that two of them do not become the same sample.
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


def solve_simplex(XAt, gram, S=None):
    """
    Exact minimum of ``||X - S @ A||^2`` with the rows of S on the simplex.

    It is the active set method on all the rows at once, for few archetypes. Each round solves, for
    every row, the problem without the sign constraints on its active archetypes, and then drops
    those that became negative or adds the one that helps the most.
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
