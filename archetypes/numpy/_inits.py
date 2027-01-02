"""
Initialization methods: each one returns the indices of k different samples.

They were derived from
https://github.com/smair/archetypalanalysis-initialization/blob/main/code/baselines.py
"""

import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import euclidean_distances

from ._pgd import solve_coefficients


def uniform(X, k, random_state):
    """Random samples."""
    return random_state.choice(X.shape[0], k, replace=False)


def furthest_first(X, k, random_state):
    """
    Each sample is the furthest from the closest of the previous ones.

    Gonzalez (1985), https://doi.org/10.1016/0304-3975(85)90224-5
    """
    ind = [random_state.choice(X.shape[0])]
    closest = _distances(X, ind[0])
    for _ in range(k - 1):
        ind.append(_argmax_new(closest, ind))
        closest = np.minimum(closest, _distances(X, ind[-1]))
    return ind


def furthest_sum(X, k, random_state):
    """Furthest sum in the space of X."""
    return _furthest_sum(X.shape[0], k, lambda i: _distances(X, i), random_state)


def furthest_sum_kernel(K, k, random_state):
    """Furthest sum in the feature space, given the kernel matrix K."""
    diag = np.diag(K)
    return _furthest_sum(
        K.shape[0], k, lambda i: np.sqrt(np.maximum(diag + diag[i] - 2 * K[i], 0)), random_state
    )


def _furthest_sum(n, k, distances, random_state):
    """
    Each sample has the largest sum of distances to the previous ones.

    Mørup and Hansen (2012), https://doi.org/10.1016/j.neucom.2011.06.033
    """
    first = random_state.choice(n)
    ind = [first]
    total = distances(first)
    for _ in range(k - 1):
        ind.append(_argmax_new(total, ind))
        total = total + distances(ind[-1])

    # the first one was random, so choose it again
    ind = ind[1:]
    return [*ind, _argmax_new(total - distances(first), ind)]


def aa_plus_plus(X, k, random_state):
    """AA++ in the space of X."""
    return _aa_plus_plus(X.shape[0], k, lambda ind: _sq_distances_to_hull(X, X[ind]), random_state)


def aa_plus_plus_kernel(K, k, random_state):
    """AA++ in the feature space, given the kernel matrix K."""

    def sq_distances(ind):
        XAt, gram = K[:, ind], K[np.ix_(ind, ind)]
        S = solve_coefficients(XAt, gram)
        return np.maximum(np.diag(K) - np.sum(S * (2 * XAt - S @ gram), axis=1), 0)

    return _aa_plus_plus(K.shape[0], k, sq_distances, random_state)


def _aa_plus_plus(n, k, sq_distances, random_state):
    """
    Each sample is random, with probability proportional to its squared distance to the convex hull of
    the previous ones.

    Mair and Sjölund (2024), https://doi.org/10.48550/arXiv.2301.13748
    """
    ind = [random_state.choice(n)]
    for _ in range(k - 1):
        p = sq_distances(ind)
        p[ind] = 0
        if p.sum() == 0:  # the archetypes already explain all the samples
            p[:] = 1
            p[ind] = 0
        ind.append(random_state.choice(n, p=p / p.sum()))
    return ind


def _distances(X, i):
    if sp.issparse(X):
        return euclidean_distances(X, X[[i]]).ravel()
    return np.linalg.norm(X - X[i], axis=1)


def _argmax_new(score, ind):
    score = score.copy()
    score[ind] = -np.inf
    return score.argmax()


def _sq_distances_to_hull(X, A):
    """Squared distance from each sample to the closest mixture of the rows of A."""
    A = A.toarray() if sp.issparse(A) else A
    origin = A.mean(axis=0, dtype=np.float64)
    A = A - origin
    XAt, gram = X @ A.T - origin @ A.T, A @ A.T
    S = solve_coefficients(XAt, gram)
    if sp.issparse(X):
        sq_norms = np.asarray(X.power(2).sum(axis=1)).ravel() - 2 * (X @ origin) + origin @ origin
        return np.maximum(sq_norms - np.sum(S * (2 * XAt - S @ gram), axis=1), 0)
    return np.sum((X - origin - S @ A) ** 2, axis=1)
