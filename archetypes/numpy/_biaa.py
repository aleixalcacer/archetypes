import scipy.sparse as sp
from sklearn.utils import deprecated

from ._naa import NAA


@deprecated("Use `NAA` instead, which generalizes it to any number of dimensions.")
class BiAA(NAA):
    """
    Biarchetype Analysis.

    .. deprecated:: 0.13.0
        Use :class:`NAA` instead. The 'nnls' method is no longer available.
    """

    def fit_transform(self, X, y=None):
        # NAA only takes dense arrays; BiAA used to accept sparse ones.
        return super().fit_transform(X.toarray() if sp.issparse(X) else X, y)
