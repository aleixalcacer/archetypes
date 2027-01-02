# cython: infer_types=True
import numpy as np

cimport cython
from cpython.mem cimport PyMem_Free, PyMem_Malloc
from cython cimport floating
from libc.math cimport fmax, fmin, sqrt


def l1_normalize_proj(floating[:,::1] X not None):
    """
    Set the negative values of each row to zero, and divide it by its sum, in place.

    It is the normalization of PCHA: Mørup and Hansen (2012),
    https://doi.org/10.1016/j.neucom.2011.06.033
    """
    cdef:
        floating row_sum
        Py_ssize_t i, j

    for i in range(X.shape[0]):
        row_sum = 0.
        for j in range(X.shape[1]):
            X[i, j] = fmax(X[i, j], 0.)
            row_sum += X[i, j]
        for j in range(X.shape[1]):
            # a row without positive values has no direction to keep
            X[i, j] = X[i, j] / row_sum if row_sum > 0 else 1. / X.shape[1]

    return

def unit_simplex_proj(floating[:,::1] X not None):
    """
    Move each row to the closest point of the unit simplex, in place.

    Condat (2016), https://doi.org/10.1007/s10107-015-0946-6
    """

    cdef:
        Py_ssize_t m = X.shape[0], n = X.shape[1]
        floating *aux = <floating *> PyMem_Malloc(n * sizeof(floating))
        floating *aux0 = aux
        floating tau = 0.
        Py_ssize_t auxlength = 1, auxlengthold = -1, i = 1, j = 0

    for j in range(m):
        auxlength = 1
        auxlengthold = -1
        aux = aux0
        aux[0] = X[j, 0]
        tau = aux[0] - 1.

        for i in range(1, n):
            if X[j, i] > tau:
                aux[auxlength] = X[j, i]
                tau += (aux[auxlength] - tau) / (auxlength - auxlengthold)
                if tau <= X[j, i] - 1.:
                    tau = X[j, i] - 1.
                    auxlengthold = auxlength - 1
                auxlength += 1

        if auxlengthold >= 0:
            auxlengthold += 1
            auxlength -= auxlengthold
            aux += auxlengthold
            while auxlengthold >= 1:
                auxlengthold -= 1
                if aux0[auxlengthold] > tau:
                    aux -= 1
                    aux[0] = aux0[auxlengthold]
                    auxlength += 1
                    tau += (aux[0] - tau) / auxlength
            auxlengthold -= 1

        auxlengthold = auxlength + 1
        while auxlength <= auxlengthold:
            auxlengthold = auxlength - 1
            auxlength = 0
            for i in range(auxlengthold + 1):
                if aux[i] > tau:
                    aux[auxlength] = aux[i]
                    auxlength += 1
                else:
                    tau += (tau - aux[i]) / (auxlengthold - i + auxlength)

        for i in range(n):
            X[j, i] = fmax(X[j, i] - tau, 0.0)

    PyMem_Free(aux0)

    return


def active_set_rows(
    const double[:, ::1] XAt not None,
    const double[:, ::1] gram not None,
    double[:, ::1] S not None,
    double scale,
):
    """
    Minimise ``||X - S @ A||^2`` with each row of S on the unit simplex, in place, starting from S.

    Given XAt = X @ A.T and gram = A @ A.T. `scale` is the mean squared norm of the archetypes.
    Returns the largest number of rounds that a row needed.

    It is the active set method, row by row. Each round solves the problem without the sign
    constraints on the active archetypes, those with a positive coefficient. Then, it drops the ones
    that became negative, or adds the one that helps the most, until none does.
    """
    cdef:
        Py_ssize_t k = gram.shape[0], row, a, b, c, i, ref, n_active, kept, best
        Py_ssize_t rounds, max_rounds = 0
        double ridge = 1e-12 * scale  # archetypes may be affinely dependent
        double total, step, ratio, offset, gain, best_gain
        bint blocked
        double *L = <double *> PyMem_Malloc(k * k * sizeof(double))
        double *z = <double *> PyMem_Malloc(k * sizeof(double))
        double *slope = <double *> PyMem_Malloc(k * sizeof(double))
        Py_ssize_t *active = <Py_ssize_t *> PyMem_Malloc(k * sizeof(Py_ssize_t))

    if not (L and z and slope and active):
        PyMem_Free(L)
        PyMem_Free(z)
        PyMem_Free(slope)
        PyMem_Free(active)
        raise MemoryError

    for row in range(XAt.shape[0]):
        n_active = 0
        for i in range(k):
            if S[row, i] > 0:
                active[n_active] = i
                n_active += 1
        if n_active == 0:  # the rest needs one
            active[0] = 0
            n_active = 1

        for rounds in range(1, 50 * k + 1):  # a few are enough; it only guards against cycling
            # The coefficients sum to one, so the first active archetype takes what the others
            # leave, and can be the origin. The system for the others is solved with Cholesky.
            ref = active[0]
            total = 0.
            for a in range(1, n_active):
                i = active[a]
                z[a] = XAt[row, i] - XAt[row, ref] - gram[i, ref] + gram[ref, ref]
                for b in range(1, a + 1):
                    L[a * k + b] = (
                        gram[i, active[b]] - gram[i, ref] - gram[ref, active[b]] + gram[ref, ref]
                    )
                    if a == b:
                        L[a * k + a] += ridge
                    for c in range(1, b):
                        L[a * k + b] -= L[a * k + c] * L[b * k + c]
                    if a == b:
                        L[a * k + a] = sqrt(fmax(L[a * k + a], ridge))
                    else:
                        L[a * k + b] /= L[b * k + b]
                for c in range(1, a):
                    z[a] -= L[a * k + c] * z[c]
                z[a] /= L[a * k + a]
            for a in range(n_active - 1, 0, -1):
                for c in range(a + 1, n_active):
                    z[a] -= L[c * k + a] * z[c]
                z[a] /= L[a * k + a]
                total += z[a]
            z[0] = 1. - total

            # move towards z until a coefficient reaches zero
            blocked = False
            step = 1.
            for a in range(n_active):
                if z[a] <= 1e-14:
                    blocked = True
                    if S[row, active[a]] > z[a]:
                        step = fmin(step, S[row, active[a]] / (S[row, active[a]] - z[a]))

            if blocked:
                kept = 0
                for a in range(n_active):
                    i = active[a]
                    ratio = S[row, i] / (S[row, i] - z[a]) if S[row, i] > z[a] else 1.
                    if z[a] <= 1e-14 and ratio <= step:  # true for one at least, so this ends
                        S[row, i] = 0.
                    else:
                        S[row, i] = fmax(S[row, i] + step * (z[a] - S[row, i]), 0.)
                        active[kept] = i
                        kept += 1
                n_active = kept
                continue

            for a in range(n_active):
                S[row, active[a]] = z[a]

            # add the archetype that helps the most
            offset = 0.
            for i in range(k):
                slope[i] = XAt[row, i]
                for a in range(n_active):
                    slope[i] -= z[a] * gram[active[a], i]
            for a in range(n_active):
                offset += z[a] * slope[active[a]]
            best = -1
            best_gain = 1e-10 * scale
            for i in range(k):
                gain = slope[i] - offset
                if S[row, i] == 0 and gain > best_gain:
                    best, best_gain = i, gain
            if best < 0:
                break
            active[n_active] = best
            n_active += 1

        max_rounds = max(max_rounds, rounds)

    PyMem_Free(L)
    PyMem_Free(z)
    PyMem_Free(slope)
    PyMem_Free(active)

    return max_rounds
