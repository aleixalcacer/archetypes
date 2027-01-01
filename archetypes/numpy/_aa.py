import numpy as np
import scipy.sparse as sp
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.validation import validate_data

from ..utils import nnls
from ._base import BaseAA
from ._nnls import fit_nnls
from ._pgd import centered_gram, fit_gram, solve_coefficients


class AA(BaseAA):
    """
    Archetype Analysis.

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
    max_iter : int, default=300
        Maximum number of iterations of the archetype analysis algorithm
        for a single run.
    tol : float, default=1e-6
        Relative tolerance of two consecutive iterations to declare convergence.
    init : str, default='uniform'
        Method used to initialize the archetypes, must be one of
        the following: 'uniform', 'furthest_sum', 'furthest_first' or 'aa_plus_plus'.
        See :ref:`initialization-methods`.
    n_init : int, default=1
        Number of time the archetype analysis algorithm will be run with different
        initializations. The final results will be the best output of n_init consecutive runs.
    init_params : dict, default=None
        Additional keyword arguments to pass to the initialization method.
    save_init : bool, default=False
        If True, save the initial archetypes in the attribute `archetypes_init_`,
    method: str, default='pgd'
        The optimization method to use for the archetypes and the coefficients,
        must be one of the following: 'nnls', 'pgd', 'pseudo_pgd'. See :ref:`optimization-methods`.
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
        It has shape `(n_archetypes, n_features)`.
    n_archetypes_: int
        The number of archetypes after fitting.
    archetypes_init_ : np.ndarray
        The initial archetypes. It is only available if `save_init=True`.
    coefficients_, A_ : np.ndarray
        The similarity degree of each sample to each archetype.
        It has shape `(n_samples, n_archetypes)`.
    arch_coefficients_, B_ : np.ndarray
        The similarity degree of each archetype to each sample.
        It has shape `(n_archetypes, n_samples)`.
    labels_ : np.ndarray
        The label of each sample. It is the index of the closest archetype.
        It has shape `(n_samples,)`.
    loss_ : list
        The loss at each iteration.
    rss_, reconstruction_error_ : float
        The residual sum of squares of the fitted data.
    """

    _parameter_constraints: dict = {
        **BaseAA._parameter_constraints,
        "method": [StrOptions({"nnls", "pgd", "pseudo_pgd"})],
    }

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.method != "nnls"
        return tags

    def _validate_data(self, X, reset=True):
        if self.method == "nnls" and sp.issparse(X):
            raise ValueError("NNLS method does not support sparse input.")
        return validate_data(
            self, X, dtype=[np.float64, np.float32], order="C", accept_sparse="csr", reset=reset
        )

    def _solve(self, X, A, B, rng):
        return fit_aa(X, A, B, self.method, **self._solver_params())

    def _transform(self, X):
        if self.method == "nnls":
            return nnls(X, self.archetypes_, **(self.method_params or {}))
        origin = self.archetypes_.mean(axis=0, dtype=np.float64)
        D = self.archetypes_ - origin
        return solve_coefficients(X @ D.T - origin @ D.T, D @ D.T)


def fit_aa(X, A, B, method, **params):
    """Archetypal analysis from A and B. Returns A, B, the losses and whether they converged."""
    if method == "nnls":
        X = X.astype(np.float64)
        return fit_nnls(X - X.mean(axis=0), A, B, **params)

    return A, B, *fit_gram(A, B, *centered_gram(X), method=method, **params)
