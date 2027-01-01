from numbers import Real

import numpy as np
from sklearn.base import _fit_context
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils._param_validation import Interval
from sklearn.utils.extmath import squared_norm
from sklearn.utils.validation import check_is_fitted

from ._base import BaseAA
from ._pgd import (
    ProjectedGradientStep,
    fit_gram,
    initial_coefficients,
    iterate,
    make_gram_dot,
    penalty,
    quadratic_loss,
    sq_norm,
    update_A,
)


class FairAA(BaseAA):
    """
    Fair Archetype Analysis.

    This class implements the Fair Archetype Analysis algorithm, which is a variant of the
    archetype analysis that incorporates fairness constraints.

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
    fairness_const: float, default=200.0
        Weight of the fairness penalty, `fairness_const * ||Z.T @ A||^2`.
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
        The loss at each iteration, including the fairness penalty.
    rss_, reconstruction_error_ : float
        The residual sum of squares of the fitted data, without the penalty.
    """

    _parameter_constraints: dict = {
        **BaseAA._parameter_constraints,
        "fairness_const": [Interval(Real, 0, None, closed="left")],
    }

    def __init__(
        self,
        n_archetypes,
        *,
        fairness_const=200,
        max_iter=300,
        tol=1e-6,
        init="uniform",
        n_init=1,
        init_params=None,
        save_init=False,
        method="pgd",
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
            init_params=init_params,
            save_init=save_init,
            method=method,
            method_params=method_params,
            verbose=verbose,
            random_state=random_state,
        )
        self.fairness_const = fairness_const

    def _scaled_Z(self, X, Z):
        """Z such that the penalty is ``||Z.T @ A||^2``."""
        if Z is None:
            raise ValueError("FairAA needs the sensitive features Z.")
        Z = check_array(Z, dtype=X.dtype, input_name="Z")
        check_consistent_length(X, Z)
        return np.sqrt(self.fairness_const).astype(X.dtype) * Z

    def fit(self, X, y=None, Z=None):
        """
        Compute the archetypes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to compute the archetypes.
        y : Ignored
            Not used, present here for API consistency by convention.
        Z : array-like of shape (n_samples, n_sensitive_features)
            Sensitive features. Center them, so that the penalty measures how much the
            coefficients depend on them.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        self.fit_transform(X, y, Z)
        return self

    @_fit_context(prefer_skip_nested_validation=True)
    def fit_transform(self, X, y=None, Z=None):
        """
        Compute the archetypes and return the coefficients of X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to compute the archetypes.
        y : Ignored
            Not used, present here for API consistency by convention.
        Z : array-like of shape (n_samples, n_sensitive_features)
            Sensitive features. Center them, so that the penalty measures how much the
            coefficients depend on them.

        Returns
        -------
        A : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        X = self._validate_data(X)
        self._check_params_vs_data(X)
        return self._fit(X, Z=self._scaled_Z(X, Z))

    def _solve(self, X, A, B, rng, Z):
        loss = fit_gram(
            A, B, make_gram_dot(X), sq_norm(X), method=self.method, Z=Z, **self._solver_params()
        )
        return A, B, loss

    def _rss(self, X, A, loss):
        return squared_norm(X - A @ self.archetypes_)

    def transform(self, X, Z):
        """
        Approximate X with the fitted archetypes, under the same fairness penalty.

        The penalty depends on all the samples, so the result depends on the whole batch.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to transform.
        Z : array-like of shape (n_samples, n_sensitive_features)
            Sensitive features. Center them, so that the penalty measures how much the
            coefficients depend on them.

        Returns
        -------
        A : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        check_is_fitted(self)
        X = self._validate_data(X, reset=False)
        Z = self._scaled_Z(X, Z)

        D = self.archetypes_
        XDt, gram, X_norm = X @ D.T, D @ D.T, sq_norm(X)
        A = initial_coefficients(XDt, gram)
        loss = quadratic_loss(X_norm, A, XDt, A.T @ A, gram) + penalty(Z, A)
        step = ProjectedGradientStep(self.method, **(self.method_params or {}))

        def update():
            nonlocal loss
            loss = update_A(step, A, XDt, gram, X_norm, loss, Z)
            return loss

        iterate(update, loss, max_iter=self.max_iter, tol=self.tol)
        return A
