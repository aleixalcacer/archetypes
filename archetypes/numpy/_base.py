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
from sklearn.utils import check_array, check_random_state, gen_batches
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.validation import check_is_fitted, validate_data

from ._inits import aa_plus_plus, furthest_first, furthest_sum, uniform

INITS = {
    "uniform": uniform,
    "furthest_sum": furthest_sum,
    "furthest_first": furthest_first,
    "aa_plus_plus": aa_plus_plus,
}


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
        "method": [StrOptions({"pgd", "pseudo_pgd"})],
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

    def _solve(self, X, A, B, rng, **data):
        """Optimise from A and B. Returns A, B, the losses and whether they converged."""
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
        """Initial A and B for the rows of X."""
        n_samples = X.shape[0]
        if n_archetypes == 1:  # the mean is the solution
            return np.ones((n_samples, 1)), np.full((1, n_samples), 1 / n_samples)

        B = np.zeros((n_archetypes, n_samples))
        B[np.arange(n_archetypes), self._init_archetypes(X, n_archetypes, rng, **data)] = 1
        A = np.zeros((n_samples, n_archetypes))
        A[np.arange(n_samples), rng.choice(n_archetypes, n_samples, replace=True)] = 1
        return A, B

    def _init_coefficients(self, X, rng, **data):
        return self._init_one(X, self.n_archetypes, rng, **data)

    def _archetypes(self, X, B):
        return B @ X

    def _labels(self, A):
        return np.argmax(A, axis=1)

    def _rss(self, X, A, B, loss):
        """Residual sum of squares, for estimators whose loss has other terms."""
        return max(loss, 0.0)  # rounding can make a perfect fit slightly negative

    def _solver_params(self):
        return {
            "max_iter": self.max_iter,
            "tol": self.tol,
            "verbose": self.verbose,
            **(self.method_params or {}),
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
        A : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        X = self._validate_data(X)
        self._check_params_vs_data(X)
        return self._fit(X)

    def _fit(self, X, **data):
        """Fit validated X. Subclasses can pass extra data to the initialization and the solver."""
        rng = check_random_state(self.random_state)

        best = None
        for _ in range(self.n_init):
            A, B = self._init_coefficients(X, rng, **data)
            B_init = deepcopy(B) if self.save_init else None  # the solvers update B in place

            result = self._solve(X, A, B, rng, **data)
            if best is None or result[2][-1] < best[2][-1]:
                best, best_B_init = result, B_init

        if self.save_init:
            self.B_init_ = best_B_init
            self.archetypes_init_ = self._archetypes(X, best_B_init).astype(X.dtype)

        A, B, self.loss_, converged = best
        self.rss_ = self._rss(X, A, B, self.loss_[-1])
        # everything is computed in float64
        self.A_, self.B_ = as_type(A, X.dtype), as_type(B, X.dtype)
        self.archetypes_ = self._archetypes(X, B).astype(X.dtype)
        self.n_iter_ = len(self.loss_) - 1
        if not converged:
            warnings.warn(
                f"{type(self).__name__} stopped at max_iter={self.max_iter} before converging. "
                "Increase max_iter or, if the features have very different scales, standardize "
                "them.",
                ConvergenceWarning,
                stacklevel=2,
            )
        self.labels_ = self._labels(self.A_)
        self.n_archetypes_ = self.archetypes_.shape[0]

        # aliases
        self.coefficients_ = self.A_
        self.arch_coefficients_ = self.B_
        self.reconstruction_error_ = self.rss_

        return self.A_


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
        A : ndarray of shape (n_samples, n_archetypes)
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

    def _score(self, X, A):
        D = self.archetypes_.astype(np.float64)
        # by batches, because the residual of sparse data is dense
        mean = np.asarray(X.mean(axis=0, dtype=np.float64)).ravel()
        residual = total = 0.0
        for batch in gen_batches(X.shape[0], 1000):
            rows = X[batch].toarray() if sp.issparse(X) else X[batch]
            residual += np.sum((rows - A[batch] @ D) ** 2)
            total += np.sum((rows - mean) ** 2)
        return explained_variance(residual, total)


def explained_variance(residual, total):
    if total == 0:  # constant data, as in r2_score
        return float(residual == 0)
    return float(1 - residual / total)
