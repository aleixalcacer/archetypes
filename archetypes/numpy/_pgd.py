"""Projected gradient solvers shared by the estimators.

They minimise ``||X - A @ B @ E||^2`` with the rows of A and B on the simplex. E is X itself in
AA, X in the feature space in KernelAA and X seen through the other modes in NAA. The solvers
only need inner products, so each estimator computes them in the cheapest order for its data.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.utils.extmath import row_norms

from ._projection import l1_normalize_proj, unit_simplex_proj


def iterate(update, loss, *, max_iter, tol, verbose=False):
    """
    Call `update`, which returns the new loss, until the loss settles.

    Returns the losses, and whether it settled within `max_iter` calls.
    """
    losses = [loss]
    for i in range(1, max_iter + 1):
        loss = update()
        losses.append(loss)
        if verbose and i % 10 == 0:
            print(f"Iteration {i}/{max_iter}: loss = {loss}")
        if abs(losses[-2] - loss) <= tol * abs(losses[-2]):
            return losses, True
    return losses, False


def sq_norm(X):
    return float(row_norms(X, squared=True).sum())


def centered_gram(X):
    """
    Function that multiplies X @ X.T by a matrix, and the squared norm of X, for centered X.

    The rows of A and B sum to one, so the origin does not change the loss. Far from it, the loss
    is a small difference of large numbers and would be lost to rounding, hence also the float64.
    """
    X = X.astype(np.float64)
    mean = np.asarray(X.mean(axis=0)).ravel()
    if sp.issparse(X):  # centering X would fill it

        def gram_dot(V):
            XtV = X.T @ V - np.outer(mean, V.sum(axis=0))
            return X @ XtV - mean @ XtV

        return gram_dot, sq_norm(X) - X.shape[0] * float(mean @ mean)

    X -= mean
    # X @ X.T is only formed when it is smaller than X
    if X.shape[0] <= X.shape[1]:
        return (X @ X.T).__matmul__, sq_norm(X)
    return lambda V: X @ (X.T @ V), sq_norm(X)


class ProjectedGradientStep:
    """Projected gradient step on one matrix, with a step size that adapts between calls."""

    def __init__(self, method, *, step_size=1.0, max_iter_optimizer=10, beta=0.5):
        self.pseudo = method == "pseudo_pgd"
        self.project = l1_normalize_proj if self.pseudo else unit_simplex_proj
        self.step_size = step_size
        self.max_iter_optimizer = max_iter_optimizer
        self.beta = beta

    def __call__(self, V, grad, curvature, evaluate, loss):
        """
        Update V in place if that lowers the loss.

        `evaluate(V)` returns the loss at V and anything worth reusing if V is accepted.
        Returns the loss and that extra value, or None if V did not change.
        """
        # steps are relative to the curvature, so they do not depend on the units of X
        grad /= curvature or 1.0
        if self.pseudo:
            grad -= np.einsum("ij,ij->i", V, grad)[:, None]

        V_new = np.empty_like(V)
        for _ in range(self.max_iter_optimizer):
            np.multiply(grad, -self.step_size, out=V_new)
            V_new += V
            self.project(V_new)

            new_loss, extra = evaluate(V_new)
            if new_loss < loss:
                np.copyto(V, V_new)
                self.step_size /= self.beta  # leave some room for step size shrinkage
                return new_loss, extra
            self.step_size *= self.beta

        return loss, None


def quadratic_loss(X_norm, L, R, AtA, gram):
    """||X - A @ D||^2, where gram = D @ D.T and sum(L * R) is the inner product of X and A @ D."""
    return float(X_norm - 2 * np.vdot(L, R) + np.vdot(AtA, gram))


def update_A(step, A, XDt, gram, X_norm, loss, Z=None):
    """Update A in ``||X - A @ D||^2 + ||Z.T @ A||^2``, where gram = D @ D.T."""
    grad = A @ gram - XDt
    curvature = np.linalg.norm(gram, 2)
    if Z is not None:
        grad += Z @ (Z.T @ A)
        curvature += np.linalg.norm(Z.T @ Z, 2)

    def evaluate(A):
        return quadratic_loss(X_norm, A, XDt, A.T @ A, gram) + penalty(Z, A), None

    return step(A, grad, curvature, evaluate, loss)[0]


def update_B(step, A, B, AtXEt, EDt, gram_dot, E_norm, X_norm, loss, constant=0.0):
    """
    Update B in ``||X - A @ B @ E||^2 + constant``, where gram_dot(V) = E @ (E.T @ V).

    Returns the loss and E @ D.T for the new D = B @ E.
    """
    AtA = A.T @ A
    grad = AtA @ EDt.T - AtXEt

    def evaluate(B):
        EDt = gram_dot(B.T)
        return quadratic_loss(X_norm, AtXEt, B, AtA, B @ EDt) + constant, EDt

    loss, EDt_new = step(B, grad, np.linalg.norm(AtA, 2) * E_norm, evaluate, loss)
    return loss, EDt if EDt_new is None else EDt_new


def penalty(Z, A):
    return 0.0 if Z is None else float(np.sum((Z.T @ A) ** 2))


def fit_gram(A, B, gram_dot, X_norm, *, method, max_iter, tol, verbose=False, Z=None, **params):
    """
    Minimise ``||X - A @ B @ X||^2 + ||Z.T @ A||^2``, updating A and B in place.

    X is only used through gram_dot(V) = X @ X.T @ V and its squared norm. Returns the losses and
    whether they converged.
    """
    step_A = ProjectedGradientStep(method, **params)
    step_B = ProjectedGradientStep(method, **params)
    XDt = gram_dot(B.T)
    loss = quadratic_loss(X_norm, A, XDt, A.T @ A, B @ XDt) + penalty(Z, A)

    def update():
        nonlocal XDt, loss
        loss = update_A(step_A, A, XDt, B @ XDt, X_norm, loss, Z)
        loss, XDt = update_B(
            step_B, A, B, gram_dot(A).T, XDt, gram_dot, X_norm, X_norm, loss, penalty(Z, A)
        )
        return loss

    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve A for the final archetypes, so that fit_transform and transform agree
    gram = B @ XDt
    A[:] = solve_coefficients(XDt, gram, Z)
    losses[-1] = quadratic_loss(X_norm, A, XDt, A.T @ A, gram) + penalty(Z, A)
    return losses, converged


def simplex_curvature(gram):
    # rows sum to one, so only the curvature between archetypes matters, not their offset
    centered = gram - gram.mean(axis=0)
    centered -= centered.mean(axis=1, keepdims=True)
    return np.linalg.norm(centered, 2) or 1.0


def accelerated_steps(A, XDt, gram, n_steps):
    """A few steps towards the minimum of ``||X - A @ D||^2``, without checking convergence."""
    curvature = simplex_curvature(gram)
    V = A
    t = 1.0
    for _ in range(n_steps):
        A_new = V - (V @ gram - XDt) / curvature
        unit_simplex_proj(A_new)
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        V = A_new + (t - 1) / t_new * (A_new - A)
        A, t = A_new, t_new
    return A


def solve_coefficients(XDt, gram, Z=None):
    """
    Minimise ``||X - A @ D||^2 + ||Z.T @ A||^2`` over A, given X @ D.T and gram = D @ D.T.

    It is accelerated projected gradient. Without Z each row stops on its own, so the result does
    not depend on the other rows. It always runs until convergence, whatever `max_iter` and `tol`
    the estimator has, so that it does not worsen coefficients that are already good.
    """
    # Move the origin to the mean of the archetypes, which does not change the solution: fit and
    # transform then start from the same point, and nothing is lost if X is far from the origin
    XDt = XDt - XDt.mean(axis=1, keepdims=True) - gram.mean(axis=0) + gram.mean()
    gram = gram - gram.mean(axis=0) - gram.mean(axis=1, keepdims=True) + gram.mean()

    # unconstrained least squares solution, projected onto the simplex
    A = np.ascontiguousarray(XDt @ np.linalg.pinv(gram, hermitian=True))
    unit_simplex_proj(A)

    curvature, tol = np.linalg.norm(gram, 2), 1e-8
    if Z is not None:  # a large penalty makes it slow, and more precision barely lowers the loss
        curvature, tol = curvature + np.linalg.norm(Z.T @ Z, 2), 1e-6
    curvature = curvature or 1.0

    V = A.copy()
    t = np.ones((A.shape[0], 1))
    active = np.arange(A.shape[0])
    for _ in range(10_000):  # far more than usual; only very ill-conditioned problems need them
        V_active = V[active]
        grad = V_active @ gram - XDt[active]
        if Z is not None:
            grad += Z @ (Z.T @ V_active)
        A_new = V_active - grad / curvature
        unit_simplex_proj(A_new)
        change = A_new - A[active]

        # restart the momentum where it points uphill
        uphill = np.sum((V_active - A_new) * change, axis=1, keepdims=True)
        if Z is not None:
            uphill[:] = uphill.sum()
        t_old = np.where(uphill > 0, 1, t[active])
        t_new = (1 + np.sqrt(1 + 4 * t_old**2)) / 2
        V[active] = A_new + (t_old - 1) / t_new * change
        A[active], t[active] = A_new, t_new

        moving = np.abs(change).max(axis=1) > tol
        if Z is not None:  # the penalty ties all the rows
            moving[:] = moving.any()
        active = active[moving]
        if active.size == 0:
            break

    return A
