import numpy as np
import scipy.sparse as sp
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.validation import validate_data

from ..utils import nnls
from ._active_set import fit_active_set
from ._base import SamplesAA
from ._nnls import fit_nnls
from ._pgd import centered_gram, fit_gram, solve_coefficients
from ._swap import solve_simplex

DENSE_METHODS = ("nnls", "active_set")


class AA(SamplesAA):
    """
    Archetype Analysis.

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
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
        Number of time the archetype analysis algorithm will be run with different
        initializations. The final results will be the best output of n_init consecutive runs.
    save_init : bool, default=False
        If True, save the initial archetypes in the attribute `archetypes_init_`,
    method: str, default='pgd'
        The optimization method to use for the archetypes and the coefficients,
        must be one of the following: 'nnls', 'pgd', 'normalized_pgd', 'active_set'. See :ref:`optimization-methods`.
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
    arch_coefficients_init_ : np.ndarray
        The initial `arch_coefficients_`. It is only available if `save_init=True`.
    coefficients_ : np.ndarray
        The similarity degree of each sample to each archetype. Also available as `S_`.
        It has shape `(n_samples, n_archetypes)`.
    arch_coefficients_ : np.ndarray
        The similarity degree of each archetype to each sample. Also available as `C_`.
        It has shape `(n_archetypes, n_samples)`.
    labels_ : np.ndarray
        The label of each sample. It is the index of the closest archetype.
        It has shape `(n_samples,)`.
    loss_ : list
        The loss at each iteration.
    rss_ : float
        The residual sum of squares of the fitted data.
    """

    _parameter_constraints: dict = {
        **SamplesAA._parameter_constraints,
        "method": [
            StrOptions(
                {"nnls", "pgd", "normalized_pgd", "active_set", "pseudo_pgd"},
                deprecated={"pseudo_pgd"},
            )
        ],
    }

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = self.method not in DENSE_METHODS
        return tags

    def _validate_data(self, X, reset=True):
        if self.method in DENSE_METHODS and sp.issparse(X):
            raise ValueError(f"method={self.method!r} does not support sparse input.")
        return validate_data(
            self, X, dtype=[np.float64, np.float32], order="C", accept_sparse="csr", reset=reset
        )

    def _solve(self, X, S, C, rng):
        return fit_aa(X, S, C, **self._solver_params())

    def _transform(self, X):
        if self.method == "nnls":
            return nnls(X, self.archetypes_, **self._method_params())
        origin = self.archetypes_.mean(axis=0, dtype=np.float64)
        A = self.archetypes_ - origin
        solve = solve_simplex if self.method == "active_set" else solve_coefficients
        return solve(X @ A.T - origin @ A.T, A @ A.T)


def fit_aa(X, S, C, *, method, **params):
    """Archetypal analysis from S and C. Returns S, C, the losses and whether they converged."""
    if method in DENSE_METHODS:
        X = X.astype(np.float64)
        X -= X.mean(axis=0)
        if method == "nnls":
            return fit_nnls(X, S, C, **params)
        return fit_active_set(X, S, C, **params.pop("method_params"), **params)

    return S, C, *fit_gram(S, C, *centered_gram(X), method=method, **params)
