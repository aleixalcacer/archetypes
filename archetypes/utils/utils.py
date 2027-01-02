import numpy as np
import scipy


def nnls(X, A, max_iter=None, sum_to_one_weight=100.0):
    """
    Minimise ``||X - S @ A||^2`` with the rows of S non-negative and with sum one.

    Each row of S is a non-negative least squares problem. An extra column, equal to
    `sum_to_one_weight` in X and A, penalises the rows that do not sum to one, as proposed by Cutler
    and Breiman (1994), https://doi.org/10.2307/1269949

    Parameters
    ----------
    X: np.ndarray
        The matrix to decompose.
    A: np.ndarray
        The matrix to decompose with.
    max_iter: int, default=None
        The maximum number of iterations of each problem.
    sum_to_one_weight: float, default=100.0
        The weight of the penalty, relative to the typical norm of the rows of A.

    Returns
    -------
    S: np.ndarray
        The coefficients matrix.
    """
    # the rows of S sum to one, so the origin does not change the solution. Far from it, the
    # penalty would be too small
    origin = A.mean(axis=0, dtype=np.float64)
    X, A = X - origin, A - origin

    weight = sum_to_one_weight * (np.sqrt(np.sum(A**2) / len(A)) or 1.0)
    X = np.column_stack([X, np.full(len(X), weight)])
    A = np.column_stack([A, np.full(len(A), weight)])

    S = np.array([scipy.optimize.nnls(A.T, x, maxiter=max_iter)[0] for x in X])
    S[~S.any(axis=1)] = 1  # only with a very small weight
    return S / S.sum(axis=1, keepdims=True)


def arch_einsum(param_tensors, tensor):
    """
    Multiply each of the first dimensions of the tensor by a matrix.

    With two matrices P and Q, and a matrix X, it is ``P @ X @ Q.T``.
    """
    n = len(param_tensors)
    diff = tensor.ndim - n

    letters = [chr(i) for i in range(97, 97 + 2 * n + diff)]
    inner_symbols = letters[:n] + letters[2 * n :]
    outer_symbols = letters[n : 2 * n] + letters[2 * n :]

    equation = [f"{o}{i}," for o, i in zip(outer_symbols[:n], inner_symbols[:n])]
    equation = "".join(equation) + "".join(inner_symbols) + "->" + "".join(outer_symbols)

    return np.einsum(equation, *param_tensors, tensor, optimize=True)


def partial_arch_einsum(param_tensors, tensor, index: []):
    """
    Like `arch_einsum`, but the dimensions in `index` do not change, and have no matrix.

    With a matrix P, a matrix X and ``index=[0]``, it is ``X @ P.T``.
    """
    n = len(param_tensors) + len(index)
    diff = tensor.ndim - n

    letters = [chr(i) for i in range(97, 97 + 2 * n + diff)]
    inner_symbols = letters[:n] + letters[2 * n :]
    outer_symbols = letters[n : 2 * n] + letters[2 * n :]
    res_equation = [
        f"{o}" if ind not in index else f"{i}"
        for ind, (o, i) in enumerate(zip(outer_symbols[:n], inner_symbols[:n]))
    ] + letters[2 * n :]

    equation = [
        f"{o}{i},"
        for ind, (o, i) in enumerate(zip(outer_symbols[:n], inner_symbols[:n]))
        if ind not in index
    ]
    equation = "".join(equation) + "".join(inner_symbols) + "->" + "".join(res_equation)

    return np.einsum(equation, *param_tensors, tensor, optimize=True)


def unfold(X, mode):
    """Matrix with the dimension `mode` of X as rows, and the others as columns."""
    return np.reshape(np.moveaxis(X, mode, 0), (X.shape[mode], -1))
