import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from ..utils import arch_einsum, partial_arch_einsum, unfold
from ._base import BaseAA
from ._pgd import (
    ProjectedGradientStep,
    iterate,
    quadratic_loss,
    sq_norm,
    update_C,
    update_S,
)


class NAA(BaseAA):
    """
    N-dimensional Archetypal Analysis.

    Archetypal analysis along all the dimensions of the data at the same time. With two dimensions it
    is biarchetype analysis [1]_, which finds archetypes of the rows and of the columns, and
    minimises::

        ||X - S[0] @ C[0] @ X @ C[1].T @ S[1].T||^2

    where the rows of each S (`coefficients_`) and C (`arch_coefficients_`) are non-negative and sum
    to one. More dimensions add their own pair of matrices.

    Parameters
    ----------
    n_archetypes: tuple
        The number of archetypes to compute along each dimension.
    max_iter : int, default=5000
        Maximum number of iterations of the algorithm
        for a single run.
    tol : float, default=1e-6
        Relative tolerance of two consecutive iterations to declare convergence.
    init : str, default='aa_plus_plus'
        Method used to initialize the archetypes, must be one of
        the following: 'uniform', 'furthest_sum', 'furthest_first' or 'aa_plus_plus'.
        See :ref:`initialization-methods`.
    n_init : int, default=3
        Number of times the algorithm will be run with different
        initializations. The final results will be the best output of n_init consecutive runs.
    save_init : bool, default=False
        If True, save the initial archetypes in `archetypes_init_` and `arch_coefficients_init_`.
    method: str, default='pgd'
        The optimization method to use for the archetypes and the coefficients,
        must be one of the following: 'pgd', 'normalized_pgd'.
        See :ref:`optimization-methods`.
    method_params : dict, default=None
        Additional arguments to pass to the optimization method. See :ref:`optimization-methods`.
    verbose : bool, default=False
        Verbosity mode.
    random_state : int, RandomState instance or None, default=None
        Determines random number generation of coefficients in initialization.
        Use an int to make the randomness reproducible.

    Attributes
    ----------
    archetypes_: np.ndarray
        The computed archetypes.
        It has shape `n_archetypes`.
    n_archetypes_: tuple
        The number of archetypes after fitting.
    archetypes_init_ : np.ndarray
        The initial archetypes. It is only available if `save_init=True`.
    arch_coefficients_init_ : list of np.ndarray
        The initial `arch_coefficients_`. It is only available if `save_init=True`.
    coefficients_ : list of np.ndarray
        The similarity degree of each sample to each archetype. Also available as `S_`.
    arch_coefficients_ : list of np.ndarray
        The similarity degree of each archetype to each sample. Also available as `C_`.
    labels_ : list of np.ndarray
        The label of each sample, one array per dimension. It is the archetype with the largest coefficient.
    loss_ : list
        The loss at each iteration.
    rss_ : float
        The residual sum of squares of the fitted data.
    n_iter_ : int
        The number of iterations of the best run.
    n_features_in_ : int
        The size of the second dimension of the fitted data.

    References
    ----------
    .. [1] Alcacer, A., Epifanio, I. and Gual-Arnau, X. (2024). Biarchetype analysis: Simultaneous
           learning of observations and features based on extremes. IEEE Transactions on Pattern
           Analysis and Machine Intelligence, 46(12), 8228-8239.
           https://doi.org/10.1109/TPAMI.2024.3400730

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from archetypes import NAA
    >>> X = load_iris().data

    Three archetypes of the samples and two of the features:

    >>> model = NAA(n_archetypes=(3, 2), random_state=0).fit(X)
    >>> model.archetypes_.shape
    (3, 2)
    >>> [S.shape for S in model.coefficients_]
    [(150, 3), (4, 2)]
    """

    _parameter_constraints: dict = {
        **BaseAA._parameter_constraints,
        "n_archetypes": [tuple, list],
    }

    def _validate_data(self, X, reset=True):
        return validate_data(
            self, X, dtype=[np.float64, np.float32], order="C", allow_nd=True, reset=reset
        )

    def _check_params_vs_data(self, X):
        if len(self.n_archetypes) != X.ndim:
            raise ValueError(
                f"n_archetypes={self.n_archetypes} should have one value for each of the "
                f"{X.ndim} dimensions of X."
            )
        for i, (n_samples, n_archetypes) in enumerate(zip(X.shape, self.n_archetypes)):
            if not 1 <= n_archetypes <= n_samples:
                raise ValueError(
                    f"n_archetypes[{i}]={n_archetypes} should be between 1 and {n_samples}."
                )

    def _init_coefficients(self, X, rng):
        modes = [self._init_one(unfold(X, i), k, rng) for i, k in enumerate(self.n_archetypes)]
        S, C = zip(*modes)
        return list(S), list(C)

    def _archetypes(self, X, C):
        return arch_einsum(C, X)

    def _labels(self, S):
        return [np.argmax(s, axis=1) for s in S]

    def _fit(self, X):
        S = super()._fit(X)
        self.n_archetypes_ = self.archetypes_.shape
        return S

    def inverse_transform(self, coefficients):
        """
        Reconstruct data from its coefficients.

        Parameters
        ----------
        coefficients : list of array-like
            The coefficients along each dimension, as in the attribute `coefficients_`.

        Returns
        -------
        X_original : ndarray
            The mixtures of the archetypes given by the coefficients.
        """
        check_is_fitted(self)
        return arch_einsum(coefficients, self.archetypes_)

    def _solve(self, X, S, C, rng):
        # the origin does not change the loss, which is more accurate around the mean
        X = X.astype(np.float64)
        X -= X.mean()
        return S, C, *_fit_modes(X, S, C, **self._solver_params())


def _fit_modes(X, S, C, *, method, method_params, max_iter, tol, verbose):
    """Update S and C in place, one dimension at a time."""
    modes = range(X.ndim)
    unfolded = [unfold(X, i) for i in modes]
    steps = [[ProjectedGradientStep(method, **method_params) for _ in ("S", "C")] for _ in modes]
    X_norm = sq_norm(unfolded[0])

    def dictionary(i):
        """E such that, along dimension i, X is approximated by S[i] @ C[i] @ E."""
        E = partial_arch_einsum([c for j, c in enumerate(C) if j != i], X, index=[i])
        E = partial_arch_einsum([s for j, s in enumerate(S) if j != i], E, index=[i])
        return unfold(E, i)

    def update():
        nonlocal loss
        for i, (step_S, step_C) in enumerate(steps):
            E = dictionary(i)
            A = C[i] @ E
            EAt = E @ A.T
            loss = update_S(step_S, S[i], unfolded[i] @ A.T, C[i] @ EAt, X_norm, loss)
            loss, _ = update_C(
                step_C,
                S[i],
                C[i],
                (S[i].T @ unfolded[i]) @ E.T,
                EAt,
                lambda V, E=E: E @ (E.T @ V),
                sq_norm(E),
                X_norm,
                loss,
            )
        return loss

    A = C[0] @ dictionary(0)
    loss = quadratic_loss(X_norm, S[0], unfolded[0] @ A.T, S[0].T @ S[0], A @ A.T)
    return iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)
