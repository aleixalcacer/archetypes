import numpy as np
import scipy


def nnls(B, A, max_iter_optimizer=None, const=100.0):
    """
    Non-negative Least Squares optimization.
    B = A @ X

    Parameters
    ----------
    B: np.ndarray
        The matrix to decompose.
    X: np.ndarray
        The matrix to decompose with.

    Returns
    -------
    A: np.ndarray
        The coefficients matrix.
    """
    # the rows of X sum to one, so the origin does not change the solution. Far from it, `const`
    # would be too small to enforce that
    origin = A.mean(axis=0, dtype=np.float64)
    B, A = B - origin, A - origin

    B = np.hstack([B, const * np.ones((B.shape[0], 1))])
    A = np.hstack([A, const * np.ones((A.shape[0], 1))])

    X = np.zeros((B.shape[0], A.shape[0]))
    for i in range(B.shape[0]):
        X[i, :] = scipy.optimize.nnls(A.T, B[i, :], maxiter=max_iter_optimizer)[0]

    X = np.maximum(X, 1e-8)
    X = X / np.sum(X, axis=1)[:, None]

    return X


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
