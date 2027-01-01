import numpy as np
from sklearn.utils.validation import check_is_fitted, validate_data

from ..utils import arch_einsum, partial_arch_einsum, unfold
from ._base import BaseAA
from ._pgd import (
    ProjectedGradientStep,
    iterate,
    quadratic_loss,
    sq_norm,
    update_A,
    update_B,
)


class NAA(BaseAA):
    """
    N-dimensional archetype Analysis.

    With two dimensions, it is biarchetype analysis (https://doi.org/10.1109/tpami.2024.3400730).

    Parameters
    ----------
    n_archetypes: tuple
        The number of archetypes to compute along each dimension.
    max_iter : int, default=5000
        Maximum number of iterations of the archetype analysis algorithm
        for a single run.
    tol : float, default=1e-6
        Relative tolerance of two consecutive iterations to declare convergence.
    init : str, default='aa_plus_plus'
        Method used to initialize the archetypes, must be one of
        the following: 'uniform', 'furthest_sum', 'furthest_first' or 'aa_plus_plus'.
        See :ref:`initialization-methods`.
    n_init : int, default=3
        Number of times the archetype analysis algorithm will be run with different
        initializations. The final results will be the best output of n_init consecutive runs.
    save_init : bool, default=False
        If True, save the initial archetypes in the attribute `archetypes_init_`,
    method: str, default='pgd'
        The optimization method to use for the archetypes and the coefficients,
        must be one of the following: 'pgd', 'pseudo_pgd'. See :ref:`optimization-methods`.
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
    coefficients_ : list of np.ndarray
        The similarity degree of each sample to each archetype.
    arch_coefficients_ : list of np.ndarray
        The similarity degree of each archetype to each sample.
    labels_ : list of np.ndarray
        The label of each sample, one array per dimension. It is the index of the closest archetype.
    loss_ : list
        The loss at each iteration.
    rss_ : float
        The residual sum of squares of the fitted data.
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
        A, B = zip(*modes)
        return list(A), list(B)

    def _archetypes(self, X, B):
        return arch_einsum(B, X)

    def _labels(self, A):
        return [np.argmax(a, axis=1) for a in A]

    def _fit(self, X):
        A = super()._fit(X)
        self.n_archetypes_ = self.archetypes_.shape
        return A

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

    def _solve(self, X, A, B, rng):
        # the origin does not change the loss, which is more accurate around the mean
        X = X.astype(np.float64)
        X -= X.mean()
        return A, B, *_fit_modes(X, A, B, method=self.method, **self._solver_params())


def _fit_modes(X, A, B, *, method, max_iter, tol, verbose, **params):
    """Update A and B in place, one dimension at a time."""
    modes = range(X.ndim)
    unfolded = [unfold(X, i) for i in modes]
    steps = [
        (ProjectedGradientStep(method, **params), ProjectedGradientStep(method, **params))
        for _ in modes
    ]
    X_norm = sq_norm(unfolded[0])

    def dictionary(i):
        """E such that, along dimension i, X is approximated by A[i] @ B[i] @ E."""
        E = partial_arch_einsum([b for j, b in enumerate(B) if j != i], X, index=[i])
        E = partial_arch_einsum([a for j, a in enumerate(A) if j != i], E, index=[i])
        return unfold(E, i)

    def update():
        nonlocal loss
        for i, (step_A, step_B) in enumerate(steps):
            E = dictionary(i)
            D = B[i] @ E
            EDt = E @ D.T
            loss = update_A(step_A, A[i], unfolded[i] @ D.T, B[i] @ EDt, X_norm, loss)
            loss, _ = update_B(
                step_B,
                A[i],
                B[i],
                (A[i].T @ unfolded[i]) @ E.T,
                EDt,
                lambda V, E=E: E @ (E.T @ V),
                sq_norm(E),
                X_norm,
                loss,
            )
        return loss

    D = B[0] @ dictionary(0)
    loss = quadratic_loss(X_norm, A[0], unfolded[0] @ D.T, A[0].T @ A[0], D @ D.T)
    return iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)
