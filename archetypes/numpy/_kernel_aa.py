import numpy as np
from sklearn.metrics.pairwise import pairwise_kernels
from sklearn.utils._param_validation import StrOptions

from ._base import SamplesAA, explained_variance
from ._inits import aa_plus_plus_kernel, furthest_sum_kernel, uniform
from ._pgd import fit_gram, solve_coefficients


class KernelAA(SamplesAA):
    """
    Kernel Archetypal Analysis.

    Archetypal analysis in the feature space of a kernel [1]_, which finds archetypes of data that is
    not linear in the original variables. With ``phi`` the map to that space, it minimises::

        ||phi(X) - S @ C @ phi(X)||^2

    where the rows of S (`coefficients_`) and C (`arch_coefficients_`) are non-negative and sum to
    one. Only the kernel matrix is needed, whose size is `(n_samples, n_samples)`.

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
    kernel : str, default='rbf'
        The kernel to use for the archetype analysis, must be one of
        the following: 'linear', 'poly', 'rbf', 'sigmoid'.
    kernel_params : dict, default=None
        Additional keyword arguments to pass to the kernel function.
    max_iter : int, default=5000
        Maximum number of iterations of the algorithm
        for a single run.
    tol : float, default=1e-6
        Relative tolerance of two consecutive iterations to declare convergence.
    init : str, default='aa_plus_plus'
        Method used to initialize the archetypes, must be one of
        the following: 'uniform', 'furthest_sum' or 'aa_plus_plus'.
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
        The mixtures of samples given by `arch_coefficients_`, in the original variables.
        The actual archetypes lie in the feature space and, unless the kernel is linear,
        these are not their preimages.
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
        The residual sum of squares of the fitted data, in the feature space.
    n_iter_ : int
        The number of iterations of the best run.
    n_features_in_ : int
        The number of features of the fitted data.
    X_ : np.ndarray
        The fitted data, which `transform` needs to compute the kernel.

    References
    ----------
    .. [1] Mørup, M. and Hansen, L. K. (2012). Archetypal analysis for machine learning and data
           mining. Neurocomputing, 80, 54-63. https://doi.org/10.1016/j.neucom.2011.06.033

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from archetypes import KernelAA
    >>> X = load_iris().data
    >>> model = KernelAA(n_archetypes=3, kernel="rbf", kernel_params={"gamma": 0.1}, random_state=0)
    >>> model.fit_transform(X).shape
    (150, 3)
    """

    _parameter_constraints: dict = {
        **SamplesAA._parameter_constraints,
        "kernel": [StrOptions({"linear", "poly", "rbf", "sigmoid"})],
        "kernel_params": [dict, None],
        "init": [StrOptions({"uniform", "furthest_sum", "aa_plus_plus"})],
    }

    def __init__(
        self,
        n_archetypes,
        *,
        kernel="rbf",
        kernel_params=None,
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
        self.kernel = kernel
        self.kernel_params = kernel_params

    def _kernel(self, X, Y=None):
        Y = None if Y is None else Y.astype(np.float64)
        return pairwise_kernels(
            X.astype(np.float64), Y, metric=self.kernel, **(self.kernel_params or {})
        )

    def _init_archetypes(self, X, n_archetypes, rng, K):
        init = {
            "uniform": uniform,
            "furthest_sum": furthest_sum_kernel,
            "aa_plus_plus": aa_plus_plus_kernel,
        }[self.init]
        return init(K, n_archetypes, random_state=rng)

    def _fit(self, X):
        self.X_ = X.copy()  # transform needs the kernel between the new and the original data
        K = self._kernel(X)
        # center it in the feature space, which does not change the solution and is more accurate
        mean = K.mean(axis=0)
        K += mean.mean() - mean - mean[:, None]
        return super()._fit(X, K=K)

    def _solve(self, X, S, C, rng, K):
        params = self._solver_params()
        return S, C, *fit_gram(S, C, K.__matmul__, np.trace(K), **params)

    def _transform(self, X):
        return solve_coefficients(*self._inner_products(X))

    def _inner_products(self, X):
        """Inner products, in the feature space, of the archetypes with X and with themselves."""
        # the archetypes are mixtures of a few samples, so the kernel of the others is not needed
        used = np.flatnonzero(self.arch_coefficients_.any(axis=0))
        C, X_used = self.arch_coefficients_[:, used].astype(np.float64), self.X_[used]
        return self._kernel(X, X_used) @ C.T, C @ self._kernel(X_used) @ C.T

    def _score(self, X, S):
        XAt, gram = self._inner_products(X)
        K = self._kernel(X)
        residual = np.trace(K) - 2 * np.sum(S * XAt) + np.sum((S @ gram) * S)
        return explained_variance(residual, np.trace(K) - K.mean() * len(K))
