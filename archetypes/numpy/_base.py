import warnings
from copy import deepcopy
from numbers import Integral, Real

import numpy as np
import scipy.sparse as sp
from sklearn.base import (
    BaseEstimator,
    ClassNamePrefixFeaturesOutMixin,
    TransformerMixin,
    _fit_context,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_array, check_random_state, deprecated, gen_batches
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from ._inits import aa_plus_plus, furthest_first, furthest_sum, uniform

INITS = {
    "uniform": uniform,
    "furthest_sum": furthest_sum,
    "furthest_first": furthest_first,
    "aa_plus_plus": aa_plus_plus,
}

# names of `method_params` before 0.15
RENAMED_PARAMS = {
    "pgd": {"max_iter_optimizer": "max_step_reductions", "beta": "step_shrinkage"},
    "nnls": {"max_iter_optimizer": "max_iter", "const": "sum_to_one_weight"},
}


def warn_renamed(old, new):
    warnings.warn(
        f"`{old}` was renamed to `{new}` in 0.15, and the old name will be removed in 0.17.",
        FutureWarning,
        stacklevel=3,
    )


def as_type(V, dtype):
    """V is an array, or a list of them in the estimators with several dimensions."""
    return [v.astype(dtype) for v in V] if isinstance(V, list) else V.astype(dtype)


class BaseAA(TransformerMixin, BaseEstimator):
    """
    Everything the estimators share: parameters, initialization, restarts and attributes.

    A subclass must define `_solve`.
    """

    _parameter_constraints: dict = {
        "n_archetypes": [Interval(Integral, 1, None, closed="left")],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "init": [StrOptions(set(INITS))],
        "n_init": [Interval(Integral, 1, None, closed="left")],
        "save_init": [bool],
        "method": [StrOptions({"pgd", "normalized_pgd", "pseudo_pgd"}, deprecated={"pseudo_pgd"})],
        "method_params": [dict, None],
        "random_state": ["random_state"],
        "verbose": ["verbose"],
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
        method="pgd",
        method_params=None,
        verbose=False,
        random_state=None,
    ):
        self.n_archetypes = n_archetypes
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.n_init = n_init
        self.save_init = save_init
        self.method = method
        self.method_params = method_params
        self.verbose = verbose
        self.random_state = random_state

    def _solve(self, X, S, C, rng, **data):
        """Optimise from S and C. Returns S, C, the losses and whether they converged."""
        raise NotImplementedError

    def _validate_data(self, X, reset=True):
        return validate_data(self, X, dtype=[np.float64, np.float32], order="C", reset=reset)

    def _check_params_vs_data(self, X):
        if X.shape[0] < self.n_archetypes:
            raise ValueError(
                f"n_samples={X.shape[0]} should be >= n_archetypes={self.n_archetypes}."
            )

    def _init_archetypes(self, X, n_archetypes, rng, **data):
        """Indices of the samples used as initial archetypes."""
        return INITS[self.init](X, n_archetypes, random_state=rng)

    def _init_one(self, X, n_archetypes, rng, **data):
        """Initial S and C for the rows of X."""
        n_samples = X.shape[0]
        if n_archetypes == 1:  # the mean is the solution
            return np.ones((n_samples, 1)), np.full((1, n_samples), 1 / n_samples)

        C = np.zeros((n_archetypes, n_samples))
        C[np.arange(n_archetypes), self._init_archetypes(X, n_archetypes, rng, **data)] = 1
        S = np.zeros((n_samples, n_archetypes))
        S[np.arange(n_samples), rng.choice(n_archetypes, n_samples, replace=True)] = 1
        return S, C

    def _init_coefficients(self, X, rng, **data):
        return self._init_one(X, self.n_archetypes, rng, **data)

    def _archetypes(self, X, C):
        return C @ X

    def _labels(self, S):
        return np.argmax(S, axis=1)

    def _rss(self, X, S, C, loss):
        """Residual sum of squares, for estimators whose loss has other terms."""
        return max(loss, 0.0)  # rounding can make a perfect fit slightly negative

    def _renamed_params(self):
        return RENAMED_PARAMS["nnls" if self.method == "nnls" else "pgd"]

    def _warn_renamed(self):
        if self.method == "pseudo_pgd":
            warn_renamed("pseudo_pgd", "normalized_pgd")
        for old, new in self._renamed_params().items():
            if old in (self.method_params or {}):
                warn_renamed(old, new)

    def _method_params(self):
        renamed = self._renamed_params()
        return {renamed.get(name, name): v for name, v in (self.method_params or {}).items()}

    def _solver_params(self):
        return {
            "method": "normalized_pgd" if self.method == "pseudo_pgd" else self.method,
            "method_params": self._method_params(),
            "max_iter": self.max_iter,
            "tol": self.tol,
            "verbose": self.verbose,
        }

    def fit(self, X, y=None):
        """
        Compute the archetypes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to compute the archetypes.
        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        self.fit_transform(X, y)
        return self

    @_fit_context(prefer_skip_nested_validation=True)
    def fit_transform(self, X, y=None):
        """
        Compute the archetypes and return the coefficients of X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to compute the archetypes.
        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        S : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        X = self._validate_data(X)
        self._check_params_vs_data(X)
        return self._fit(X)

    def _fit(self, X, **data):
        """Fit validated X. Subclasses can pass extra data to the initialization and the solver."""
        self._warn_renamed()
        rng = check_random_state(self.random_state)

        best = None
        for _ in range(self.n_init):
            S, C = self._init_coefficients(X, rng, **data)
            C_init = deepcopy(C) if self.save_init else None  # the solvers update C in place

            result = self._solve(X, S, C, rng, **data)
            if best is None or result[2][-1] < best[2][-1]:
                best, best_C_init = result, C_init

        if self.save_init:
            self.arch_coefficients_init_ = best_C_init
            self.archetypes_init_ = self._archetypes(X, best_C_init).astype(X.dtype)

        S, C, self.loss_, converged = best
        self.rss_ = self._rss(X, S, C, self.loss_[-1])
        # everything is computed in float64
        self.coefficients_ = as_type(S, X.dtype)
        self.arch_coefficients_ = as_type(C, X.dtype)
        self.archetypes_ = self._archetypes(X, C).astype(X.dtype)
        self.n_iter_ = len(self.loss_) - 1
        if not converged:
            warnings.warn(
                f"{type(self).__name__} stopped at max_iter={self.max_iter} before converging. "
                "Increase max_iter or, if the features have very different scales, standardize "
                "them.",
                ConvergenceWarning,
                stacklevel=2,
            )
        self.labels_ = self._labels(self.coefficients_)
        self.n_archetypes_ = self.archetypes_.shape[0]

        return self.coefficients_

    @property
    def S_(self):
        """Alias of `coefficients_`, as in the notation ``X = S @ C @ X``."""
        return self.coefficients_

    @property
    def C_(self):
        """Alias of `arch_coefficients_`, as in the notation ``X = S @ C @ X``."""
        return self.arch_coefficients_

    @deprecated("`A_` will be removed in 0.17. Use `coefficients_` or `S_`.")
    @property
    def A_(self):
        return self.coefficients_

    @deprecated("`B_` will be removed in 0.17. Use `arch_coefficients_` or `C_`.")
    @property
    def B_(self):
        return self.arch_coefficients_

    @deprecated("`B_init_` will be removed in 0.17. Use `arch_coefficients_init_`.")
    @property
    def B_init_(self):
        return self.arch_coefficients_init_

    @deprecated("`reconstruction_error_` will be removed in 0.17. Use `rss_`.")
    @property
    def reconstruction_error_(self):
        return self.rss_


class SamplesAA(ClassNamePrefixFeaturesOutMixin, BaseAA):
    """
    What the estimators of samples share: everything but NAA, whose samples are not the rows.

    A subclass must also define `_transform`.
    """

    @property
    def _n_features_out(self):
        return self.n_archetypes_

    def transform(self, X):
        """
        Approximate X with the fitted archetypes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to transform.

        Returns
        -------
        S : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        check_is_fitted(self)
        X = self._validate_data(X, reset=False)
        return self._transform(X).astype(X.dtype)

    def inverse_transform(self, X):
        """
        Reconstruct samples from their coefficients.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_archetypes)
            The coefficients, as `transform` returns them.

        Returns
        -------
        X_original : ndarray of shape (n_samples, n_features)
            The mixtures of the archetypes given by the coefficients.
        """
        check_is_fitted(self)
        X = check_array(X, dtype=[np.float64, np.float32])
        return X @ self.archetypes_

    def score(self, X, y=None):
        """
        Proportion of the variance of X explained by the archetypes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data to approximate with the fitted archetypes.
        y : Ignored
            Not used, present here for API consistency by convention.

        Returns
        -------
        score : float
            One minus the residual sum of squares over the total one. The best value is 1.
        """
        check_is_fitted(self)
        X = self._validate_data(X, reset=False)
        return self._score(X, self._transform(X))

    def _score(self, X, S):
        A = self.archetypes_.astype(np.float64)
        # by batches, because the residual of sparse data is dense
        mean = np.asarray(X.mean(axis=0, dtype=np.float64)).ravel()
        residual = total = 0.0
        for batch in gen_batches(X.shape[0], 1000):
            rows = X[batch].toarray() if sp.issparse(X) else X[batch]
            residual += np.sum((rows - S[batch] @ A) ** 2)
            total += np.sum((rows - mean) ** 2)
        return explained_variance(residual, total)


def explained_variance(residual, total):
    if total == 0:  # constant data, as in r2_score
        return float(residual == 0)
    return float(1 - residual / total)
