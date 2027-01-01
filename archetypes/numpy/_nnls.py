import numpy as np
from sklearn.utils.extmath import squared_norm

from ..utils import nnls
from ._pgd import iterate


def fit_nnls(X, A, B, *, max_iter, tol, verbose, **params):
    """Alternate the NNLS solutions for A and B. Returns A, B, the losses and whether they converged."""
    archetypes = B @ X

    def update():
        nonlocal A, B, archetypes
        A = nnls(X, archetypes, **params)
        B = nnls(np.linalg.pinv(A) @ X, X, **params)
        archetypes = B @ X
        return squared_norm(X - A @ archetypes)

    loss = squared_norm(X - A @ archetypes)
    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve A for the final archetypes, so that fit_transform and transform agree
    A = nnls(X, archetypes, **params)
    losses[-1] = squared_norm(X - A @ archetypes)
    return A, B, losses, converged
