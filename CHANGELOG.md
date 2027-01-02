# Changelog

## 0.16.0

### Changes to take into account

- **The default of `AA` and `ADA` is `method="auto"`**, instead of `"pgd"`. It is `active_set`, which is usually faster, or
  `pgd` if the data is sparse or `method_params` is given. The results can differ. Pass `method="pgd"` to get the old ones.
- The old names that changed in 0.15 still work, and will be removed in 0.17 instead of 0.16.

### New

- `archetypes.metrics.normalized_mutual_info` tells if two models found the same archetypes. It helps to choose the number
  of archetypes.

### Faster

- `method="active_set"` is faster in `AA` with many samples, because the coefficients are now computed in Cython and
  the residuals are not computed in each iteration. The results are the same up to rounding.

## 0.15.0

### New

- `method="active_set"` in `AA` and `ADA`, the algorithm of [Chen et al. (2014)](https://doi.org/10.1109/CVPR.2014.192).
  It is more precise than the gradient methods. It only takes dense data.

### Names that change

The old names still work, with a `FutureWarning`, and will be removed in 0.16.

| Where                          | Old                     | New                            |
|--------------------------------|-------------------------|--------------------------------|
| `method`                       | `"pseudo_pgd"`          | `"normalized_pgd"`             |
| `FairAA`                       | `fairness_const`        | `fairness_weight`              |
| `method_params` of `pgd` and `normalized_pgd` | `beta`   | `step_shrinkage`               |
| `method_params` of `pgd` and `normalized_pgd` | `max_iter_optimizer` | `max_step_reductions` |
| `method_params` of `nnls`      | `const`                 | `sum_to_one_weight`            |
| `method_params` of `nnls`      | `max_iter_optimizer`    | `max_iter`                     |
| Attributes                     | `A_`                    | `coefficients_` or `S_`        |
| Attributes                     | `B_`                    | `arch_coefficients_` or `C_`   |
| Attributes                     | `B_init_`               | `arch_coefficients_init_`      |
| Attributes                     | `reconstruction_error_` | `rss_`                         |

`S_` and `C_` follow the notation of [the survey](https://doi.org/10.48550/arXiv.2504.12392), where $A$ are the archetypes.

`max_iter`, `tol` and `verbose` in `method_params` no longer replace the ones of the model.

### Fixed

- `save_init=True` saves the initial archetypes of the best run, instead of the ones of the last run.
- `normalized_pgd` and `nnls` gave a small weight to all the samples in each archetype, which moved the archetypes towards
  the mean in data with many samples. Their results change slightly.
- `nnls` is now the original algorithm of Cutler and Breiman (1994): it updates the archetypes one by one, instead of
  all at once with a pseudoinverse, so it finds better solutions.
- `nnls` no longer depends on the units of the data: `sum_to_one_weight` is relative to the norm of the samples.
- The coefficients of `ADA` sum to one also when the archetypoids are almost equal to the mean of the data.
- `FairAA` stopped far from the minimum with a large `fairness_weight`, as the default one. It now starts from the solution
  without the penalty, and explains much more variance with the same fairness.
- `ADA` could leave some coefficients half solved when one of them was positive but almost zero.

## 0.14.0

### Changes to take into account

- **The default values find better solutions**: `init="aa_plus_plus"`, `n_init=3` (1 in `ADA`) and `max_iter=5000`, instead
  of `"uniform"`, 1 and 300. Fitting takes longer, and the results differ. Pass the old values to get the old behavior.
- `init_params` is removed, because no initialization method has parameters. Before, wrong names were ignored.
- Python 3.9 and 3.10 are no longer supported.

### New

- `score` returns the proportion of variance explained by the archetypes, so the models work with `GridSearchCV`.
- `inverse_transform` reconstructs the data from the coefficients.
- `get_feature_names_out`, and with it `set_output(transform="pandas")`.
- All the initialization methods take sparse data, and `KernelAA` has `aa_plus_plus`.
- Wheels for Linux on ARM and macOS on Intel.

### Fixed

- `method="nnls"` no longer fails with "Maximum number of iterations reached" on data with many samples.
- `aa_plus_plus` and `furthest_sum` work if the data has repeated samples.
- `transform` of `KernelAA` only computes the kernel with the samples that form the archetypes, so it is much faster.

### Removed

- `opt_einsum` is no longer a dependency.

## 0.13.1

- The macOS wheels install on macOS 11 and later. The ones of 0.13.0 need macOS 26.
- The package has a DOI, and the README lists the models and their papers.

## 0.13.0

This version keeps the methods used in the literature, puts them on one solver and simplifies the plots. Some code
written for 0.12 needs changes, and the fitted values differ.

### Models that change or disappear

- `SymmetricBiAA` and `FairKernelAA` are removed.
- `BiAA` is deprecated and runs `NAA`, without the `nnls` method. Use `NAA(n_archetypes=(k1, k2))`.
- The `coreset` initialization is removed.
- The constant of the `aa_plus_plus` initialization is now passed as `init_params={"const": ...}`.

### Results that change

- **`FairAA`**: the gradient of the fairness penalty was multiplied by `fairness_const` twice, so the penalty was
  stronger than requested. It is now applied once. Check `fairness_const` if you chose its value with 0.12.
- **`tol`** is now relative to the loss, as documented, and its default is `1e-6` instead of `1e-4`.
- **`step_size`** is now relative to the curvature of the loss, so the solver no longer depends on the units of the data.
- **`ADA`** follows the original algorithm: archetypal analysis gives the initial archetypoids, which are then exchanged
  for other samples while that lowers the loss. Its `method` is the one of that archetypal analysis.
- The default `method` of `ADA`, `KernelAA` and `FairAA` is now `pgd` instead of `nnls`.
- `fit_transform` now returns the same coefficients as `transform` on the same data. They are always solved until
  convergence, whatever `max_iter` and `tol` are.
- The models compute in `float64` and around the mean of the data, so the results no longer depend on the origin. The data
  is not scaled, and the archetypes keep its units and its type.
- `make_archetypal_dataset` and `sort_by_coefficients` return 1D labels that match the sorted data.

### Plots

- `simplex`, `stacked_bar`, `heatmap` and `percentile_bar` share `ax`, `colors`, `labels` and `legend`.
- `stacked_bar`: `color` and `cmap` are now `colors`. The bars are sorted by default, use `sort=False` to keep the order.
- `simplex`: `axis_params` is now `edges_kw` and `vertices_params` is now `vertices_kw`. `show_axis`, `show_vertices`,
  `origin` and `return_vertices` are removed.
- `heatmap`: `n` is removed, select the samples first with `archetypes.processing.get_closest_n`.
- `bisimplex`, `circular_bar`, `network`, `set_cmap` and `get_cmap` are removed.

### New

- `ADA` can fit large datasets on subsamples, with `subsample_size` and `n_subsamples`.
- `percentile_bar` shows the archetypes as percentiles of each feature.
- Models raise a `ConvergenceWarning` when they stop at `max_iter`.
- Wheels for Python 3.13 and 3.14.
- `pykronecker` and `networkx` are no longer dependencies.
