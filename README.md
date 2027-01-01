# Archetypes
![PyPI](https://img.shields.io/pypi/v/archetypes)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/archetypes)
[![Python package](https://github.com/aleixalcacer/archetypes/actions/workflows/python-package.yml/badge.svg)](https://github.com/aleixalcacer/archetypes/actions/workflows/python-package.yml)
![PyPI - License](https://img.shields.io/pypi/l/archetypes)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25882111.svg)](https://doi.org/10.5281/zenodo.25882111)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.0-4baaaa.svg)](https://github.com/aleixalcacer/archetypes/blob/main/CODE_OF_CONDUCT.md)

**archetypes** is a [scikit-learn](https://scikit-learn.org) compatible Python package for archetypal analysis.

Archetypal analysis describes each observation as a mixture of a few extreme, easy to interpret profiles: the archetypes.
Where clustering looks for typical cases, archetypal analysis looks for the pure types at the boundary of the data.

![Iris flowers as mixtures of three archetypes, and the profile of each archetype](https://raw.githubusercontent.com/aleixalcacer/archetypes/main/docs/_static/readme.png)

**[Documentation](https://archetypes.readthedocs.io)** ·
**[Tutorials](https://archetypes.readthedocs.io/en/latest/getting_started/tutorial.html)** ·
**[Changelog](https://github.com/aleixalcacer/archetypes/blob/main/CHANGELOG.md)**

## Installation

```bash
pip install archetypes
```

To install the development version, which needs a C compiler:

```bash
pip install git+https://github.com/aleixalcacer/archetypes.git
```

## Usage

The models follow the scikit-learn API:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

from archetypes import AA
from archetypes.visualization import percentile_bar, simplex

iris = load_iris()
X = iris.data

model = AA(n_archetypes=3, max_iter=2000, random_state=0)
A = model.fit_transform(X)  # how much of each archetype there is in each flower

model.archetypes_  # the archetypes, in the units of X

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
simplex(A, ax=left, legend=False)
percentile_bar(model.archetypes_, X, feature_names=iris.feature_names, ax=right)
plt.show()
```

The data is used as given. If the features have different units or scales, consider standardizing them first.

## Models

| Model      | Use it when                                                                        |
|------------|------------------------------------------------------------------------------------|
| `AA`       | You want the standard archetypal analysis. It also takes sparse data.              |
| `ADA`      | The archetypes must be real observations (archetypoids).                           |
| `KernelAA` | The structure of the data is not linear.                                           |
| `FairAA`   | The result should not depend on a sensitive feature.                               |
| `NAA`      | You want archetypes of the rows and the columns at once, or of any other dimension. |

The package also has functions to plot the results, sort the data by archetype and generate synthetic data.

## Citation

If you use archetypes in your research, please cite it:

```bibtex
@software{archetypes,
  author = {Alcacer, Aleix and Wang, Zanchenling},
  title = {archetypes: A scikit-learn compatible Python package for archetypal analysis},
  year = {2027},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.25882111},
  url = {https://github.com/aleixalcacer/archetypes},
}
```

This DOI always points to the latest version. To cite the exact one you used, take its DOI from
[Zenodo](https://doi.org/10.5281/zenodo.25882111).

Please also cite the paper of the model you use. They are listed in the
[references](https://archetypes.readthedocs.io/en/latest/reference/references.html).

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change. See
the [contributing guide](https://github.com/aleixalcacer/archetypes/blob/main/CONTRIBUTING.md).

## License

Distributed under the BSD 3-Clause License. See [LICENSE](https://github.com/aleixalcacer/archetypes/blob/main/LICENSE) for more information.
