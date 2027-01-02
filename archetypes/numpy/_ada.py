from numbers import Integral

import numpy as np
from sklearn.utils._param_validation import Interval, StrOptions

from ._aa import fit_aa
from ._base import SamplesAA
from ._swap import assign, build, solve_simplex, swap


class ADA(SamplesAA):
    """
    Archetypoid Analysis.

    Like archetypal analysis, but the archetypes are samples of the data, the archetypoids [1]_. It
    minimises ``||X - S @ C @ X||^2``, where each row of C has a single one and the rest are zeros.

    Archetypal analysis gives the initial archetypoids (BUILD), and then they are exchanged for other
    samples while that lowers the loss (SWAP). The time of SWAP grows with the square of the number of
    samples. For large data, use `subsample_size` to run it only on subsamples, as in the ADALARA
    algorithm [2]_.

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
    max_iter : int, default=5000
        Maximum number of iterations of archetypal analysis, and of exchanges, for a single run.
    tol : float, default=1e-6
        Relative tolerance of two consecutive iterations to declare convergence.
    init : str, default='aa_plus_plus'
        Method used to initialize the archetypes, must be one of
        the following: 'uniform', 'furthest_sum', 'furthest_first' or 'aa_plus_plus'.
        See :ref:`initialization-methods`.
    n_init : int, default=1
        Number of times the algorithm will be run with different
        initializations. The final results will be the best output of n_init consecutive runs.
    save_init : bool, default=False
        If True, save the initial archetypes in `archetypes_init_` and `arch_coefficients_init_`.
    method: str, default='auto'
        The optimization method of the archetypal analysis that gives the initial archetypoids,
        must be one of the following: 'auto', 'nnls', 'pgd', 'normalized_pgd', 'active_set'.
        'auto' is 'active_set', or 'pgd' if `method_params` is given.
        See :ref:`optimization-methods`.
    method_params : dict, default=None
        Additional arguments to pass to the optimization method. See :ref:`optimization-methods`.
    subsample_size : int, default=None
        Number of samples in each subsample. If None, or if there are no more samples than this,
        all the data is used at once.
    n_subsamples : int, default=10
        Number of subsamples. Each one also includes the best archetypoids so far, and the ones
        with the lowest loss on all the data are kept.
    verbose : bool, default=False
        Verbosity mode.
    random_state : int, RandomState instance or None, default=None
        Determines random number generation of coefficients in initialization.
        Use an int to make the randomness reproducible.

    Attributes
    ----------
    archetypes_: np.ndarray
        The archetypoids.
        It has shape `(n_archetypes, n_features)`.
    n_archetypes_: int
        The number of archetypes after fitting.
    archetypes_init_ : np.ndarray
        The initial archetypes of archetypal analysis. It is only available if `save_init=True`.
        With `subsample_size`, each subsample has its own and these are not used.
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
        The loss after each exchange or, with `subsample_size`, after each subsample.
    rss_ : float
        The residual sum of squares of the fitted data.
    n_iter_ : int
        The number of elements of `loss_` after the initial one.
    n_features_in_ : int
        The number of features of the fitted data.

    References
    ----------
    .. [1] Vinué, G., Epifanio, I. and Alemany, S. (2015). Archetypoids: A new approach to define
           representative archetypal data. Computational Statistics & Data Analysis, 87, 102-115.
           https://doi.org/10.1016/j.csda.2015.01.018
    .. [2] Vinué, G. and Epifanio, I. (2021). Robust archetypoids for anomaly detection in big
           functional data. Advances in Data Analysis and Classification, 15(2), 437-462.
           https://doi.org/10.1007/s11634-020-00412-9

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from archetypes import ADA
    >>> X = load_iris().data
    >>> model = ADA(n_archetypes=3, random_state=0).fit(X)

    The archetypes are samples of the data. To find which ones:

    >>> samples = model.arch_coefficients_.argmax(axis=1)
    >>> bool((X[samples] == model.archetypes_).all())
    True
    """

    _parameter_constraints: dict = {
        **SamplesAA._parameter_constraints,
        "method": [
            StrOptions(
                {"auto", "nnls", "pgd", "normalized_pgd", "active_set", "pseudo_pgd"},
                deprecated={"pseudo_pgd"},
            )
        ],
        "subsample_size": [Interval(Integral, 1, None, closed="left"), None],
        "n_subsamples": [Interval(Integral, 1, None, closed="left")],
    }

    def __init__(
        self,
        n_archetypes,
        *,
        max_iter=5000,
        tol=1e-6,
        init="aa_plus_plus",
        n_init=1,
        save_init=False,
        method="auto",
        method_params=None,
        subsample_size=None,
        n_subsamples=10,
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
        self.subsample_size = subsample_size
        self.n_subsamples = n_subsamples

    def _check_params_vs_data(self, X):
        super()._check_params_vs_data(X)
        if self.subsample_size is not None and self.subsample_size < self.n_archetypes:
            raise ValueError(
                f"subsample_size={self.subsample_size} should be "
                f">= n_archetypes={self.n_archetypes}."
            )

    def _solve(self, X, S, C, rng):
        # coefficients do not change with the origin, and the mean is the most accurate one
        X_centered = X.astype(np.float64)
        X_centered -= X_centered.mean(axis=0)

        if self.subsample_size is None or self.subsample_size >= X.shape[0]:
            indices, losses, converged = self._find(X_centered, S, C)
        else:
            indices, losses, converged = self._find_in_subsamples(X_centered, rng)

        C = np.zeros_like(C)
        C[np.arange(len(indices)), indices] = 1
        return assign(X_centered, indices)[0], C, losses, converged

    def _find(self, X, S, C):
        S, C, *_ = fit_aa(X, S, C, **self._solver_params())
        return swap(X, build(X, S, C), max_iter=self.max_iter, tol=self.tol, verbose=self.verbose)

    def _find_in_subsamples(self, X, rng):
        indices, losses, all_converged = np.array([], dtype=int), [np.inf], True
        for _ in range(self.n_subsamples):
            sample = rng.choice(X.shape[0], self.subsample_size, replace=False)
            sample = np.union1d(sample, indices)
            S, C = self._init_one(X[sample], self.n_archetypes, rng)
            found, _, converged = self._find(X[sample], S, C)
            all_converged &= converged

            loss = assign(X, sample[found])[1]
            if loss < losses[-1]:
                indices = sample[found]
            losses.append(min(loss, losses[-1]))
        return indices, losses[1:], all_converged

    def _transform(self, X):
        origin = self.archetypes_.mean(axis=0, dtype=np.float64)
        X, A = X - origin, self.archetypes_ - origin
        return solve_simplex(X @ A.T, A @ A.T)
