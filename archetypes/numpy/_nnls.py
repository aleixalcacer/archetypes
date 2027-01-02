"""
Non-negative least squares solver, `method="nnls"`.

It is the original algorithm of Cutler and Breiman (1994), https://doi.org/10.2307/1269949
"""

from ..utils import nnls
from ._alternating import fit_alternating


def fit_nnls(X, S, C, *, method_params, **params):
    """Archetypal analysis of centered X. Returns S, C, the losses and whether they converged."""
    return fit_alternating(
        X,
        S,
        C,
        solve_S=lambda A, S: nnls(X, A, **method_params),
        solve_c=lambda target, c: nnls(target[None], X, **method_params)[0],
        **params,
    )
