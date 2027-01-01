# This code was derived from
# https://github.com/smair/archetypalanalysis-initialization/blob/main/code/baselines.py

import numpy as np

from ..utils import nnls


def uniform(X, k, random_state=None, **params):
    # sample all points uniformly at random
    return random_state.choice(X.shape[0], k, replace=False)


def furthest_first(X, k, random_state=None, **params):
    n = X.shape[0]
    ind = []

    # sample first point uniformly at random
    i = random_state.choice(n, 1).item()
    ind.append(i)

    # sample remaining points
    for _ in range(k - 1):
        dist = np.array([np.linalg.norm(X - X[i], ord=2, axis=1) for i in ind])
        closest_cluster_id = dist.argmin(0)
        dist = dist[closest_cluster_id, np.arange(n)]
        # choose the point that is furthest away
        # from the points already chosen
        i = dist.argmax()
        ind.append(i)

    return ind


def furthest_sum(X, k, random_state=None, **params):
    return _furthest_sum(
        X.shape[0], k, lambda i: np.linalg.norm(X - X[i], ord=2, axis=1), random_state
    )


def furthest_sum_kernel(K, k, random_state=None, **params):
    """Furthest sum in the feature space, given the kernel matrix K."""
    diag = np.diag(K)
    return _furthest_sum(
        K.shape[0], k, lambda i: np.sqrt(np.maximum(diag + diag[i] - 2 * K[i], 0)), random_state
    )


def _furthest_sum(n, k, distance_to, random_state):
    # Archetypal Analysis for Machine Learning
    # Morten Mørup and Lars Kai Hansen, 2010

    # sample first point uniformly at random
    i = random_state.choice(n, 1).item()
    ind = [i]

    # compute the (sum) of distances to the chosen point(s)
    dist = distance_to(i)
    initial_dist = dist.copy()

    # chose k-1 points
    for _ in range(k - 1):
        # don't choose a chosen point again
        dist[ind] = 0.0
        # choose the point that is furthest away
        # to the sum of distances of points
        i = dist.argmax()
        ind.append(i)
        # add the distances to the new point to the current distances
        dist = dist + distance_to(i)

    # forget the first point chosen
    dist = dist - initial_dist
    ind = ind[1:]
    # don't choose a chosen point again
    dist[ind] = 0.0
    # chose another one
    ind.append(dist.argmax())

    return ind


def aa_plus_plus(X, k, random_state=None, const=1_000):
    n = X.shape[0]

    # sample first point uniformly at random
    ind = [random_state.choice(n, 1).item()]

    # sample remaining points
    for _ in range(k - 1):
        A = nnls(X, X[ind], const=const)
        dist = np.sum((X - A @ X[ind]) ** 2, axis=1)
        ind.append(random_state.choice(n, 1, p=dist / dist.sum()).item())

    return ind
