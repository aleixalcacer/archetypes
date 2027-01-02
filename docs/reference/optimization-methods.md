(optimization-methods)=

# Optimization Methods

Archetypal analysis {cite:p}`cutler_archetypal_1994` approximates the data $X$ by mixtures of archetypes, which are in
turn mixtures of the samples:

$$
\min_{S, C} \lVert X - S C X \rVert^2
$$

where the rows of $S$ and $C$ are non-negative and sum to one, and $A = C X$ are the archetypes. This is the notation of
{cite:t}`alcacer_survey_2025`. In a fitted model:

| Notation | Attribute                    | Shape                        |
|----------|------------------------------|------------------------------|
| $S$      | `coefficients_` or `S_`      | `(n_samples, n_archetypes)`  |
| $C$      | `arch_coefficients_` or `C_` | `(n_archetypes, n_samples)`  |
| $A$      | `archetypes_`                | `(n_archetypes, n_features)` |

All the methods alternate between improving $S$ with $C$ fixed and improving $C$ with $S$ fixed, until the relative
change of the loss is below `tol` or after `max_iter` iterations. At the end, $S$ is solved once more for the final
archetypes. The methods differ in how they improve each matrix. The problem is not convex, so the result can depend on
the {ref}`initialization <initialization-methods>`.

| Method           | Proposed by                                                            | Available in   | Sparse data |
|------------------|------------------------------------------------------------------------|----------------|-------------|
| `pgd`            | {cite:t}`wang2025`                                                     | All the models | `AA`        |
| `normalized_pgd` | {cite:t}`morup_archetypal_2012`                                        | All the models | `AA`        |
| `active_set`     | {cite:t}`chen_fast_2014`                                               | `AA` and `ADA` | No          |
| `nnls`           | {cite:t}`cutler_archetypal_1994`                                       | `AA` and `ADA` | No          |

The default of `AA` and `ADA` is `method="auto"`: `active_set`, or `pgd` if the data is sparse or `method_params` is given.
The other models use `pgd`. `active_set` is usually the fastest, above all with many samples. With many archetypes, try
also `pgd`, because they can find different solutions. `nnls` is the original algorithm, and `active_set` solves the same
problems exactly.

Select the method with `method`, and pass its parameters as a dictionary in `method_params`:

```python
AA(n_archetypes=3, method="pgd", method_params={"step_shrinkage": 0.8})
```

In `ADA`, the method is the one of the archetypal analysis that gives the initial archetypoids.

:::{tip}
The data is used as given. If the features have very different scales, the ones with the largest values dominate the loss
and convergence can be much slower. Consider standardizing them first, for example with
{class}`sklearn.preprocessing.StandardScaler`.
:::

## Projected Gradient Descent

`method="pgd"`, proposed for archetypal analysis by {cite:t}`wang2025`. Each matrix takes a step against its gradient,

$$
S \leftarrow P\left(S - \eta_S (S A A^\top - X A^\top)\right), \qquad
C \leftarrow P\left(C - \eta_C (S^\top S C X X^\top - S^\top X X^\top)\right)
$$

where $P$ moves each row to the closest point of the simplex, with the algorithm of {cite:t}`condat2016`. The step sizes
$\eta_S$ and $\eta_C$ adapt: they shrink until the loss decreases, and then grow for the next iteration.

| Parameter             | Type  | Default | Description                                                                                 |
|-----------------------|-------|---------|---------------------------------------------------------------------------------------------|
| `step_size`           | float | 1.0     | The initial step size, relative to the curvature of the loss, so it does not depend on the units of the data. |
| `step_shrinkage`      | float | 0.5     | The factor that reduces the step size when a step does not lower the loss.                  |
| `max_step_reductions` | int   | 10      | The maximum number of step sizes to try in each update.                                     |

## Normalized Projected Gradient Descent

`method="normalized_pgd"`. It uses the updates of PCHA (principal convex hull analysis), by
{cite:t}`morup_archetypal_2012`. Instead of the exact projection, each row is made feasible by setting its negative
values to zero and dividing it by its sum. The gradient $G$ takes that division into account:

$$
S \leftarrow N\left(S - \eta_S (G - \operatorname{diag}(G S^\top) 1^\top)\right)
$$

where $N$ is the normalization, and likewise for $C$. Each iteration takes one step on each matrix, and the relaxation of
the constraints of the original method ($\delta$) is not available.

It takes the same parameters as `pgd`.

## Non-Negative Least Squares

`method="nnls"`, the original algorithm of {cite:t}`cutler_archetypal_1994`, which is the algorithm 1 of
{cite:t}`alcacer_survey_2025`. Each iteration solves each row of $S$ for the current archetypes, and then each row of $C$
with $S$ and the other archetypes fixed:

$$
\min_{s_n} \lVert x_n - A^\top s_n \rVert^2, \qquad
\min_{c_k} \Big\lVert \tilde X - s_k c_k^\top X \Big\rVert^2
\quad \text{with} \quad \tilde X = X - \sum_{k' \neq k} s_{k'} c_{k'}^\top X
$$

The second problem is to find where the archetype should be, $\tilde X^\top s_k / \lVert s_k \rVert^2$, and then the closest
mixture of samples. Each one is a non-negative least squares problem, with a penalty that makes the coefficients sum to
one.

An archetype that no sample uses would never move, so it is replaced by the sample with the largest residual.

| Parameter           | Type  | Default | Description                                                                        |
|---------------------|-------|---------|------------------------------------------------------------------------------------|
| `sum_to_one_weight` | float | 100.0   | The weight of the penalty, relative to the typical norm of the samples.            |
| `max_iter`          | int   | None    | The maximum number of iterations of each problem, see {func}`scipy.optimize.nnls`. |

## Active Set

`method="active_set"`, by {cite:t}`chen_fast_2014`. It is the same algorithm as `nnls`, but it solves each problem
exactly, without the penalty, and takes advantage of the archetypes being mixtures of a few samples: it solves their
problems only on those samples, the active set, adding and dropping samples until no other one helps. Each problem starts
from its solution in the previous iteration, which is usually close.

It needs fewer iterations than the gradient methods, but each one is slower, because finding the sample to add takes a
pass over all of them. It has no parameters.
