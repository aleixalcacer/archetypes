import numpy as np
import scipy


def nnls(X, A, max_iter=None, sum_to_one_weight=100.0):
    """
    Non-negative Least Squares optimization.
    X = S @ A

    Parameters
    ----------
    X: np.ndarray
        The matrix to decompose.
    A: np.ndarray
        The matrix to decompose with.

    Returns
    -------
    S: np.ndarray
        The coefficients matrix.
    """
    # the rows of S sum to one, so the origin does not change the solution. Far from it,
    # `sum_to_one_weight` would be too small to enforce that
    origin = A.mean(axis=0, dtype=np.float64)
    X, A = X - origin, A - origin

    X = np.hstack([X, sum_to_one_weight * np.ones((X.shape[0], 1))])
    A = np.hstack([A, sum_to_one_weight * np.ones((A.shape[0], 1))])

    S = np.zeros((X.shape[0], A.shape[0]))
    for i in range(X.shape[0]):
        S[i, :] = scipy.optimize.nnls(A.T, X[i, :], maxiter=max_iter)[0]

    S = np.maximum(S, 1e-8)
    S = S / np.sum(S, axis=1)[:, None]

    return S


def arch_einsum(param_tensors, tensor):
    n = len(param_tensors)
    diff = tensor.ndim - n

    letters = [chr(i) for i in range(97, 97 + 2 * n + diff)]
    inner_symbols = letters[:n] + letters[2 * n :]
    outer_symbols = letters[n : 2 * n] + letters[2 * n :]

    equation = [f"{o}{i}," for o, i in zip(outer_symbols[:n], inner_symbols[:n])]
    equation = "".join(equation) + "".join(inner_symbols) + "->" + "".join(outer_symbols)

    return np.einsum(equation, *param_tensors, tensor, optimize=True)


def partial_arch_einsum(param_tensors, tensor, index: []):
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
