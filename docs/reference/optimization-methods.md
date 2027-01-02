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
AA(n_archetypes=3, method="pgd", method_params={"beta": 0.8})
```

| Method       | Available in        |
|--------------|---------------------|
| `pgd`        | All the models      |
| `pseudo_pgd` | All the models      |
| `nnls`       | `AA` and `ADA`      |

In `ADA`, the method is the one of the archetypal analysis that gives the initial archetypoids.

:::{tip}
The data is used as given. If the features have very different scales, the ones with the largest values dominate the loss
and convergence can be much slower. Consider standardizing them first, for example with
{class}`sklearn.preprocessing.StandardScaler`.
:::

## Projected Gradient Descent

`method="pgd"`, the default. Each matrix takes a gradient step, and then each of its rows is moved to the closest point
of the unit simplex {cite:p}`condat2016`. {cite:t}`wang2025` proposed this method for archetypal analysis.

## Pseudo Projected Gradient Descent

`method="pseudo_pgd"`. As proposed by {cite:t}`morup_archetypal_2012`, the rows are made feasible after each step by
setting the negative values to zero and dividing by the sum, instead of by an exact projection.

Both gradient methods take the same parameters:

| Parameter            | Type  | Default | Description                                                                                             |
|----------------------|-------|---------|---------------------------------------------------------------------------------------------------------|
| `step_size`          | float | 1.0     | The initial step size. It is relative to the curvature of the loss, so it does not depend on the units of the data. |
| `beta`               | float | 0.5     | The factor that reduces the step size when a step does not lower the loss.                              |
| `max_iter_optimizer` | int   | 10      | The maximum number of step sizes to try in each update.                                                 |

## Non-Negative Least Squares

`method="nnls"`. The original algorithm of {cite:t}`cutler_archetypal_1994`. Each row is the solution of a non-negative
least squares problem, with an extra equation that makes it sum to one. It does not support sparse data.

| Parameter            | Type  | Default | Description                                                                      |
|----------------------|-------|---------|----------------------------------------------------------------------------------|
| `const`              | float | 100.0   | The weight of the equation that makes the rows sum to one.                       |
| `max_iter_optimizer` | int   | None    | The maximum number of iterations of each problem, see {func}`scipy.optimize.nnls`. |
