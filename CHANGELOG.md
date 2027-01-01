# Changelog

## 0.13.1

- The macOS wheels install on macOS 11 and later. The ones of 0.13.0 need macOS 26.
- The README explains the models with an example, and the package has a DOI.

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
