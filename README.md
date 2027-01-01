# Archetypes
![PyPI](https://img.shields.io/pypi/v/archetypes)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/archetypes)
[![Python package](https://github.com/aleixalcacer/archetypes/actions/workflows/python-package.yml/badge.svg)](https://github.com/aleixalcacer/archetypes/actions/workflows/python-package.yml)
![PyPI - License](https://img.shields.io/pypi/l/archetypes)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25882111.svg)](https://doi.org/10.5281/zenodo.25882111)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.0-4baaaa.svg)](https://github.com/aleixalcacer/archetypes/blob/main/CODE_OF_CONDUCT.md)

**archetypes** is a [scikit-learn](https://scikit-learn.org) compatible Python package for archetypal analysis. See the
[documentation](https://archetypes.readthedocs.io) for the tutorials and the API reference.

## Installation

```bash
pip install archetypes
```

## Usage

```python
from sklearn.datasets import load_iris

from archetypes import AA

X = load_iris().data

model = AA(n_archetypes=3, random_state=0).fit(X)

model.archetypes_  # the archetypes
model.coefficients_  # each sample as a mixture of the archetypes
model.score(X)  # proportion of variance explained
```

## Models

- `AA`: archetypal analysis ([Cutler and Breiman, 1994](https://doi.org/10.2307/1269949))
- `KernelAA`: kernel archetypal analysis ([Mørup and Hansen, 2012](https://doi.org/10.1016/j.neucom.2011.06.033))
- `ADA`: archetypoid analysis ([Vinué et al., 2015](https://doi.org/10.1016/j.csda.2015.01.018))
- `FairAA`: fair archetypal analysis ([Alcacer and Epifanio, 2025](https://doi.org/10.48550/arXiv.2507.12021))
- `NAA`: archetypal analysis along several dimensions; with two, it is biarchetype analysis
  ([Alcacer et al., 2024](https://doi.org/10.1109/TPAMI.2024.3400730))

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

Please also cite the paper of the model you use.

## Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you would like to change. See
the [contributing guide](https://github.com/aleixalcacer/archetypes/blob/main/CONTRIBUTING.md).

## License

Distributed under the BSD 3-Clause License. See [LICENSE](https://github.com/aleixalcacer/archetypes/blob/main/LICENSE) for more information.
