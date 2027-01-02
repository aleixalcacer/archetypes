from numbers import Real

import numpy as np
from sklearn.base import _fit_context
from sklearn.utils import check_array, check_consistent_length
from sklearn.utils._param_validation import Hidden, Interval, StrOptions
from sklearn.utils.extmath import squared_norm
from sklearn.utils.validation import check_is_fitted

from ._base import SamplesAA, warn_renamed
from ._pgd import centered_gram, fit_gram, solve_coefficients


class FairAA(SamplesAA):
    """
    Fair Archetypal Analysis.

    Archetypal analysis whose coefficients depend as little as possible on some sensitive features Z
    [1]_, such as the sex or the age. It minimises::

        ||X - S @ C @ X||^2 + fairness_weight * ||Z.T @ S||^2

    where the rows of S (`coefficients_`) and C (`arch_coefficients_`) are non-negative and sum to
    one. If the features of Z are centered, the penalty is zero when they are not correlated with the
    coefficients.

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
    fairness_weight: float, default=200.0
        Weight of the fairness penalty, `fairness_weight * ||Z.T @ S||^2`.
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
    fairness_const : float
        Old name of `fairness_weight`.

        .. deprecated:: 0.15.0
            It will be removed in 0.17.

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
        The loss at each iteration, including the fairness penalty.
    rss_ : float
        The residual sum of squares of the fitted data, without the penalty.
    n_iter_ : int
        The number of iterations of the best run.
    n_features_in_ : int
        The number of features of the fitted data.

    References
    ----------
    .. [1] Alcacer, A. and Epifanio, I. (2025). Incorporating fairness constraints into archetypal
           analysis. arXiv:2507.12021. https://doi.org/10.48550/arXiv.2507.12021

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from archetypes import FairAA
    >>> X = load_iris().data
    >>> Z = X[:, [1]] > 3  # the sensitive feature, here if the sepal is wide
    >>> Z = Z - Z.mean()
    >>> model = FairAA(n_archetypes=3, random_state=0).fit(X, Z=Z)

    The coefficients hardly depend on it:

    >>> covariance = Z.T @ model.coefficients_ / len(X)
    >>> bool(abs(covariance).max() < 0.01)
    True
    """

    _parameter_constraints: dict = {
        **SamplesAA._parameter_constraints,
        "fairness_weight": [Interval(Real, 0, None, closed="left")],
        "fairness_const": [
            Interval(Real, 0, None, closed="left"),
            Hidden(StrOptions({"deprecated"})),
        ],
    }

    def __init__(
        self,
        n_archetypes,
        *,
        fairness_weight=200,
        max_iter=5000,
        tol=1e-6,
        init="aa_plus_plus",
        n_init=3,
        save_init=False,
        method="pgd",
        method_params=None,
        verbose=False,
        random_state=None,
        fairness_const="deprecated",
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
        self.fairness_weight = fairness_weight
        self.fairness_const = fairness_const

    def _scaled_Z(self, X, Z):
        """Z such that the penalty is ``||Z.T @ S||^2``."""
        if Z is None:
            raise ValueError("FairAA needs the sensitive features Z.")
        Z = check_array(Z, dtype=np.float64, input_name="Z")
        check_consistent_length(X, Z)
        old = self.fairness_const
        return np.sqrt(self.fairness_weight if old == "deprecated" else old) * Z

    def _warn_renamed(self):
        super()._warn_renamed()
        if self.fairness_const != "deprecated":
            warn_renamed("fairness_const", "fairness_weight")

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
        S : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        X = self._validate_data(X)
        self._check_params_vs_data(X)
        return self._fit(X, Z=self._scaled_Z(X, Z))

    def _solve(self, X, S, C, rng, Z):
        params, gram = self._solver_params(), centered_gram(X)
        # a large penalty only allows tiny steps, and the solver would stop far from the minimum, so
        # start from the solution without it
        if Z.any():
            fit_gram(S, C, *gram, **params)
        return S, C, *fit_gram(S, C, *gram, Z=Z, **params)

    def _rss(self, X, S, C, loss):
        X = X.astype(np.float64)
        return squared_norm(X - S @ (C @ X))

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
        S : ndarray of shape (n_samples, n_archetypes)
            The convex combination of archetypes that approximates each sample.
        """
        check_is_fitted(self)
        X = self._validate_data(X, reset=False)
        return self._transform(X, Z).astype(X.dtype)

    def _transform(self, X, Z):
        origin = self.archetypes_.mean(axis=0, dtype=np.float64)
        A = self.archetypes_ - origin
        return solve_coefficients(X @ A.T - origin @ A.T, A @ A.T, self._scaled_Z(X, Z))

    def score(self, X, y=None, Z=None):
        """
        Proportion of the variance of X explained by the archetypes, without the penalty.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The data to approximate with the fitted archetypes.
        y : Ignored
            Not used, present here for API consistency by convention.
        Z : array-like of shape (n_samples, n_sensitive_features)
            Sensitive features, as in `transform`.

        Returns
        -------
        score : float
            One minus the residual sum of squares over the total one. The best value is 1.
        """
        check_is_fitted(self)
        X = self._validate_data(X, reset=False)
        return self._score(X, self._transform(X, Z))
