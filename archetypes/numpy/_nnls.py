import numpy as np
from sklearn.utils.extmath import squared_norm

from ..utils import nnls
from ._pgd import iterate


def fit_nnls(X, S, C, *, method_params, max_iter, tol, verbose):
    """Alternate the NNLS solutions for S and C. Returns S, C, the losses and whether they converged."""
    A = C @ X

    def update():
        nonlocal S, C, A
        S = nnls(X, A, **method_params)
        C = nnls(np.linalg.pinv(S) @ X, X, **method_params)
        A = C @ X
        return squared_norm(X - S @ A)

    loss = squared_norm(X - S @ A)
    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve S for the final archetypes, so that fit_transform and transform agree
    S = nnls(X, A, **method_params)
    losses[-1] = squared_norm(X - S @ A)
    return S, C, losses, converged
