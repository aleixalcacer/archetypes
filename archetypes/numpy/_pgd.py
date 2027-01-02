"""
Projected gradient solvers, `method="pgd"` and `method="normalized_pgd"`.

- `pgd` moves each row to the closest point of the simplex: Wang and Wen (2025),
  https://doi.org/10.1029/2024JH000540
- `normalized_pgd` divides each row by its sum, as PCHA: Mørup and Hansen (2012),
  https://doi.org/10.1016/j.neucom.2011.06.033

They minimise ``||X - S @ C @ E||^2`` with the rows of S and C on the simplex. E is X itself in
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
    """Squared Frobenius norm of X, dense or sparse."""
    return float(row_norms(X, squared=True).sum())


def centered_gram(X):
    """
    Function that multiplies X @ X.T by a matrix, and the squared norm of X, for centered X.

    The rows of S and C sum to one, so the origin does not change the loss. Far from it, the loss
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

    def __init__(self, method, *, step_size=1.0, max_step_reductions=10, step_shrinkage=0.5):
        self.normalize = method == "normalized_pgd"
        self.project = l1_normalize_proj if self.normalize else unit_simplex_proj
        self.step_size = step_size
        self.max_step_reductions = max_step_reductions
        self.step_shrinkage = step_shrinkage

    def __call__(self, V, grad, curvature, evaluate, loss):
        """
        Update V in place if that lowers the loss.

        `evaluate(V)` returns the loss at V and anything worth reusing if V is accepted.
        Returns the loss and that extra value, or None if V did not change.
        """
        # steps are relative to the curvature, so they do not depend on the units of X
        grad /= curvature or 1.0
        if self.normalize:
            # the gradient of the loss as a function of V before dividing it by its sum
            grad -= np.einsum("ij,ij->i", V, grad)[:, None]

        V_new = np.empty_like(V)
        for _ in range(self.max_step_reductions):
            np.multiply(grad, -self.step_size, out=V_new)
            V_new += V
            self.project(V_new)

            new_loss, extra = evaluate(V_new)
            if new_loss < loss:
                np.copyto(V, V_new)
                self.step_size /= self.step_shrinkage  # leave some room for step size shrinkage
                return new_loss, extra
            self.step_size *= self.step_shrinkage

        return loss, None


def quadratic_loss(X_norm, L, R, StS, gram):
    """||X - S @ A||^2, where gram = A @ A.T and sum(L * R) is the inner product of X and S @ A."""
    return float(X_norm - 2 * np.vdot(L, R) + np.vdot(StS, gram))


def update_S(step, S, XAt, gram, X_norm, loss, Z=None):
    """Update S in ``||X - S @ A||^2 + ||Z.T @ S||^2``, where gram = A @ A.T."""
    grad = S @ gram - XAt
    curvature = np.linalg.norm(gram, 2)
    if Z is not None:
        grad += Z @ (Z.T @ S)
        curvature += np.linalg.norm(Z.T @ Z, 2)

    def evaluate(S):
        return quadratic_loss(X_norm, S, XAt, S.T @ S, gram) + penalty(Z, S), None

    return step(S, grad, curvature, evaluate, loss)[0]


def update_C(step, S, C, StXEt, EAt, gram_dot, E_norm, X_norm, loss, constant=0.0):
    """
    Update C in ``||X - S @ C @ E||^2 + constant``, where gram_dot(V) = E @ (E.T @ V).

    Returns the loss and E @ A.T for the new A = C @ E.
    """
    StS = S.T @ S
    grad = StS @ EAt.T - StXEt

    def evaluate(C):
        EAt = gram_dot(C.T)
        return quadratic_loss(X_norm, StXEt, C, StS, C @ EAt) + constant, EAt

    loss, EAt_new = step(C, grad, np.linalg.norm(StS, 2) * E_norm, evaluate, loss)
    return loss, EAt if EAt_new is None else EAt_new


def penalty(Z, S):
    """The fairness penalty ``||Z.T @ S||^2``, or zero without Z."""
    return 0.0 if Z is None else float(np.sum((Z.T @ S) ** 2))


def fit_gram(
    S, C, gram_dot, X_norm, *, method, method_params, max_iter, tol, verbose=False, Z=None
):
    """
    Minimise ``||X - S @ C @ X||^2 + ||Z.T @ S||^2``, updating S and C in place.

    X is only used through gram_dot(V) = X @ X.T @ V and its squared norm. Returns the losses and
    whether they converged.
    """
    step_S = ProjectedGradientStep(method, **method_params)
    step_C = ProjectedGradientStep(method, **method_params)
    XAt = gram_dot(C.T)
    loss = quadratic_loss(X_norm, S, XAt, S.T @ S, C @ XAt) + penalty(Z, S)

    def update():
        nonlocal XAt, loss
        loss = update_S(step_S, S, XAt, C @ XAt, X_norm, loss, Z)
        loss, XAt = update_C(
            step_C, S, C, gram_dot(S).T, XAt, gram_dot, X_norm, X_norm, loss, penalty(Z, S)
        )
        return loss

    losses, converged = iterate(update, loss, max_iter=max_iter, tol=tol, verbose=verbose)

    # solve S for the final archetypes, so that fit_transform and transform agree
    gram = C @ XAt
    S[:] = solve_coefficients(XAt, gram, Z)
    losses[-1] = quadratic_loss(X_norm, S, XAt, S.T @ S, gram) + penalty(Z, S)
    return losses, converged


def simplex_curvature(gram):
    # rows sum to one, so only the curvature between archetypes matters, not their offset
    centered = gram - gram.mean(axis=0)
    centered -= centered.mean(axis=1, keepdims=True)
    return np.linalg.norm(centered, 2) or 1.0


def accelerated_steps(S, XAt, gram, n_steps):
    """A few steps towards the minimum of ``||X - S @ A||^2``, without checking convergence."""
    curvature = simplex_curvature(gram)
    V = S
    t = 1.0
    for _ in range(n_steps):
        S_new = V - (V @ gram - XAt) / curvature
        unit_simplex_proj(S_new)
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        V = S_new + (t - 1) / t_new * (S_new - S)
        S, t = S_new, t_new
    return S


def solve_coefficients(XAt, gram, Z=None):
    """
    Minimise ``||X - S @ A||^2 + ||Z.T @ S||^2`` over S, given X @ A.T and gram = A @ A.T.

    It is accelerated projected gradient, by Beck and Teboulle (2009),
    https://doi.org/10.1137/080716542, with the restarts of O'Donoghue and Candès (2015),
    https://doi.org/10.1007/s10208-013-9150-3. Without Z each row stops on its own, so the result does
    not depend on the other rows. It always runs until convergence, whatever `max_iter` and `tol`
    the estimator has, so that it does not worsen coefficients that are already good.
    """
    # Move the origin to the mean of the archetypes, which does not change the solution: fit and
    # transform then start from the same point, and nothing is lost if X is far from the origin
    XAt = XAt - XAt.mean(axis=1, keepdims=True) - gram.mean(axis=0) + gram.mean()
    gram = gram - gram.mean(axis=0) - gram.mean(axis=1, keepdims=True) + gram.mean()

    # unconstrained least squares solution, projected onto the simplex
    S = np.ascontiguousarray(XAt @ np.linalg.pinv(gram, hermitian=True))
    unit_simplex_proj(S)

    curvature, tol = np.linalg.norm(gram, 2), 1e-8
    if Z is not None:  # a large penalty makes it slow, and more precision barely lowers the loss
        curvature, tol = curvature + np.linalg.norm(Z.T @ Z, 2), 1e-6
    curvature = curvature or 1.0

    V = S.copy()
    t = np.ones((S.shape[0], 1))
    active = np.arange(S.shape[0])
    for _ in range(10_000):  # far more than usual; only very ill-conditioned problems need them
        V_active = V[active]
        grad = V_active @ gram - XAt[active]
        if Z is not None:
            grad += Z @ (Z.T @ V_active)
        S_new = V_active - grad / curvature
        unit_simplex_proj(S_new)
        change = S_new - S[active]

        # restart the momentum where it points uphill
        uphill = np.sum((V_active - S_new) * change, axis=1, keepdims=True)
        if Z is not None:
            uphill[:] = uphill.sum()
        t_old = np.where(uphill > 0, 1, t[active])
        t_new = (1 + np.sqrt(1 + 4 * t_old**2)) / 2
        V[active] = S_new + (t_old - 1) / t_new * change
        S[active], t[active] = S_new, t_new

        moving = np.abs(change).max(axis=1) > tol
        if Z is not None:  # the penalty ties all the rows
            moving[:] = moving.any()
        active = active[moving]
        if active.size == 0:
            break

    return S
