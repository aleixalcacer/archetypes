from numbers import Integral

import numpy as np
from sklearn.utils._param_validation import Interval, StrOptions

from ._aa import fit_aa
from ._base import BaseAA
from ._swap import assign, build, solve_simplex, swap


class ADA(BaseAA):
    """
    Archetypoid Analysis.

    Archetypoids are samples of the data. They are found as in Vinué, Epifanio and Alemany (2015,
    https://doi.org/10.1016/j.csda.2015.01.018): archetypal analysis gives the initial ones
    (BUILD), and then they are exchanged for other samples while that lowers the loss (SWAP).

    The time of SWAP grows with the square of the number of samples. For large data, use
    `subsample_size` to run it only on subsamples, as in the ADALARA algorithm of Vinué and
    Epifanio (2021, https://doi.org/10.1007/s11634-020-00412-9).

    Parameters
    ----------
    n_archetypes: int
        The number of archetypes to compute.
    max_iter : int, default=300
        Maximum number of iterations of archetypal analysis, and of exchanges, for a single run.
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
        The optimization method of the archetypal analysis that gives the initial archetypoids,
        must be one of the following: 'nnls', 'pgd', 'pseudo_pgd'. See :ref:`optimization-methods`.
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
        The loss after each exchange or, with `subsample_size`, after each subsample.
    rss_, reconstruction_error_ : float
        The residual sum of squares of the fitted data.
    """

    _parameter_constraints: dict = {
        **BaseAA._parameter_constraints,
        "method": [StrOptions({"nnls", "pgd", "pseudo_pgd"})],
        "subsample_size": [Interval(Integral, 1, None, closed="left"), None],
        "n_subsamples": [Interval(Integral, 1, None, closed="left")],
    }

    def __init__(
        self,
        n_archetypes,
        *,
        max_iter=300,
        tol=1e-6,
        init="uniform",
        n_init=1,
        init_params=None,
        save_init=False,
        method="pgd",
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
            init_params=init_params,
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

    def _solve(self, X, A, B, rng):
        # coefficients do not change with the origin, and the mean is the most accurate one
        X_centered = X.astype(np.float64)
        X_centered -= X_centered.mean(axis=0)

        if self.subsample_size is None or self.subsample_size >= X.shape[0]:
            indices, losses, converged = self._find(X_centered, A, B)
        else:
            indices, losses, converged = self._find_in_subsamples(X_centered, rng)

        B = np.zeros_like(B)
        B[np.arange(len(indices)), indices] = 1
        return assign(X_centered, indices)[0], B, losses, converged

    def _find(self, X, A, B):
        A, B, *_ = fit_aa(X, A, B, self.method, **self._solver_params())
        return swap(X, build(X, A, B), max_iter=self.max_iter, tol=self.tol, verbose=self.verbose)

    def _find_in_subsamples(self, X, rng):
        indices, losses, all_converged = np.array([], dtype=int), [np.inf], True
        for _ in range(self.n_subsamples):
            sample = rng.choice(X.shape[0], self.subsample_size, replace=False)
            sample = np.union1d(sample, indices)
            A, B = self._init_one(X[sample], self.n_archetypes, rng)
            found, _, converged = self._find(X[sample], A, B)
            all_converged &= converged

            loss = assign(X, sample[found])[1]
            if loss < losses[-1]:
                indices = sample[found]
            losses.append(min(loss, losses[-1]))
        return indices, losses[1:], all_converged

    def _transform(self, X):
        origin = self.archetypes_.mean(axis=0, dtype=np.float64)
        X, D = X - origin, self.archetypes_ - origin
        return solve_simplex(X @ D.T, D @ D.T)
