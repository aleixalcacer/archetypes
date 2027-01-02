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
    Archetypal Analysis.

    Each sample is approximated by a mixture of a few archetypes, and each archetype is in turn a
    mixture of samples [1]_. The archetypes are therefore extreme, but realistic, samples. It
    minimises::

        ||X - S @ C @ X||^2

    where the rows of S (`coefficients_`) and C (`arch_coefficients_`) are non-negative and sum to
    one, and ``A = C @ X`` are the archetypes (`archetypes_`).

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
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
    method: str, default='auto'
        The optimization method to use for the archetypes and the coefficients,
        must be one of the following: 'auto', 'nnls', 'pgd', 'normalized_pgd', 'active_set'.
        'auto' is 'active_set', or 'pgd' if the data is sparse or `method_params` is given.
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
        The label of each sample. It is the archetype with the largest coefficient.
        It has shape `(n_samples,)`.
    loss_ : list
        The loss at each iteration.
    rss_ : float
        The residual sum of squares of the fitted data.
    n_iter_ : int
        The number of iterations of the best run.
    n_features_in_ : int
        The number of features of the fitted data.

    References
    ----------
    .. [1] Cutler, A. and Breiman, L. (1994). Archetypal analysis. Technometrics, 36(4), 338-347.
           https://doi.org/10.2307/1269949

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from archetypes import AA
    >>> X = load_iris().data
    >>> model = AA(n_archetypes=3, random_state=0).fit(X)
    >>> model.archetypes_.shape
    (3, 4)
    >>> model.coefficients_.shape
    (150, 3)
    >>> round(model.score(X), 2)
    0.96
    """

    _parameter_constraints: dict = {
        **SamplesAA._parameter_constraints,
        "method": [
            StrOptions(
                {"auto", "nnls", "pgd", "normalized_pgd", "active_set", "pseudo_pgd"},
                deprecated={"pseudo_pgd"},
            )
        ],
    }

    def __init__(
        self,
        n_archetypes,
        *,
        max_iter=5000,
        tol=1e-6,
        init="aa_plus_plus",
        n_init=3,
        save_init=False,
        method="auto",
        method_params=None,
        verbose=False,
        random_state=None,
    ):
        super().__init__(
            n_archetypes,
            max_iter=max_iter,
            tol=tol,
            init=init,
            n_init=n_init,
            save_init=save_init,
            method=method,
            method_params=method_params,
            verbose=verbose,
            random_state=random_state,
        )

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
        method = choose_method(self.method, self.method_params, X)
        if method == "nnls":
            return nnls(X, self.archetypes_, **self._method_params())
        origin = self.archetypes_.mean(axis=0, dtype=np.float64)
        A = self.archetypes_ - origin
        solve = solve_simplex if method == "active_set" else solve_coefficients
        return solve(X @ A.T - origin @ A.T, A @ A.T)


def choose_method(method, method_params, X):
    """The solver that `method` means for X, which is only different for "auto"."""
    if method != "auto":
        return method
    # the active set has no parameters, so they are for pgd
    return "pgd" if sp.issparse(X) or method_params else "active_set"


def fit_aa(X, S, C, *, method, **params):
    """Archetypal analysis from S and C. Returns S, C, the losses and whether they converged."""
    method = choose_method(method, params["method_params"], X)
    if method in DENSE_METHODS:
        X = X.astype(np.float64)
        X -= X.mean(axis=0)
        if method == "nnls":
            return fit_nnls(X, S, C, **params)
        return fit_active_set(X, S, C, **params.pop("method_params"), **params)

    return S, C, *fit_gram(S, C, *centered_gram(X), method=method, **params)
