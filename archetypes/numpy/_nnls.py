from sklearn.utils.extmath import squared_norm

from ..utils import nnls
from ._pgd import iterate


def fit_nnls(X, A, B, update_B, *, max_iter, tol, verbose, **params):
    """Alternate the NNLS solution for A with update_B(A, B). Returns A, B and the losses."""
    archetypes = B @ X

    def update():
        nonlocal A, B, archetypes
        A = nnls(X, archetypes, **params)
        B = update_B(A, B, **params)
        archetypes = B @ X
        return squared_norm(X - A @ archetypes)

    loss = squared_norm(X - A @ archetypes)
    losses = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)
    return A, B, losses
