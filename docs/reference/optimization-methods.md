(optimization-methods)=

# Optimization Methods

Archetypal analysis approximates the data $X$ by mixtures of archetypes, which are in turn mixtures of the samples:

$$
\min_{S, C} \lVert X - S C X \rVert^2
$$

where the rows of $S$ and $C$ are non-negative and sum to one, and $A = C X$ are the archetypes. This is the notation of
{cite:t}`alcacer_survey_2025`. All the methods alternate between improving $S$ with $C$ fixed and improving $C$ with $S$
fixed, until the relative change of the loss is below `tol` or after `max_iter`
iterations. They differ in how they improve each matrix. The problem is not convex, so the result can depend on the
{ref}`initialization <initialization-methods>`.

Select the method with `method`, and pass its parameters as a dictionary in `method_params`:

```python
AA(n_archetypes=3, method="pgd", method_params={"step_shrinkage": 0.8})
```

| Method           | Available in   |
|------------------|----------------|
| `pgd`            | All the models |
| `normalized_pgd` | All the models |
| `nnls`           | `AA` and `ADA` |
| `active_set`     | `AA` and `ADA` |

In a fitted model:

| Notation | Attribute                      | Shape                       |
|----------|--------------------------------|-----------------------------|
| $S$      | `coefficients_` or `S_`        | `(n_samples, n_archetypes)` |
| $C$      | `arch_coefficients_` or `C_`   | `(n_archetypes, n_samples)` |
| $A$      | `archetypes_`                  | `(n_archetypes, n_features)` |

In `ADA`, the method is the one of the archetypal analysis that gives the initial archetypoids.

:::{tip}
The data is used as given. If the features have very different scales, the ones with the largest values dominate the loss
and convergence can be much slower. Consider standardizing them first, for example with
{class}`sklearn.preprocessing.StandardScaler`.
:::

## Projected Gradient Descent

`method="pgd"`, the default. Each matrix takes a gradient step, and then each of its rows is moved to the closest point
of the unit simplex {cite:p}`condat2016`. {cite:t}`wang2025` proposed this method for archetypal analysis.

## Normalized Projected Gradient Descent

`method="normalized_pgd"`. It uses the updates of PCHA {cite:p}`morup_archetypal_2012`: the rows are made feasible after
each step by setting the negative values to zero and dividing by the sum, instead of by an exact projection, and the
gradient takes that normalization into account.

Both gradient methods take the same parameters:

| Parameter            | Type  | Default | Description                                                                                             |
|----------------------|-------|---------|---------------------------------------------------------------------------------------------------------|
| `step_size`          | float | 1.0     | The initial step size. It is relative to the curvature of the loss, so it does not depend on the units of the data. |
| `step_shrinkage`     | float | 0.5     | The factor that reduces the step size when a step does not lower the loss.                              |
| `max_step_reductions` | int   | 10      | The maximum number of step sizes to try in each update.                                                 |

## Non-Negative Least Squares

`method="nnls"`. The original algorithm of {cite:t}`cutler_archetypal_1994`. Each row is the solution of a non-negative
least squares problem, with an extra equation that makes it sum to one. It does not support sparse data.

| Parameter            | Type  | Default | Description                                                                      |
|----------------------|-------|---------|----------------------------------------------------------------------------------|
| `sum_to_one_weight`  | float | 100.0   | The weight of the equation that makes the rows sum to one.                       |
| `max_iter`           | int   | None    | The maximum number of iterations of each problem, see {func}`scipy.optimize.nnls`. |

## Active Set

`method="active_set"`. The algorithm of {cite:t}`chen_fast_2014`. Each iteration solves $S$ exactly, and then each
archetype exactly with the others fixed. An archetype is a mixture of a few samples, so the problem is solved only on
them, adding and dropping samples until no other one helps. An archetype that no sample uses is replaced by the sample
with the largest residual.

It needs fewer iterations than the gradient methods and is more precise, but each iteration is slower. It has no
parameters and does not support sparse data.
