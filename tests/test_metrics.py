import numpy as np
import pytest
from sklearn.metrics import normalized_mutual_info_score

from archetypes import AA
from archetypes.metrics import normalized_mutual_info

RNG = np.random.default_rng(0)
S = RNG.dirichlet(np.full(4, 0.3), 500)


def test_same_coefficients_in_any_order():
    np.testing.assert_allclose(normalized_mutual_info(S, S), 1)
    np.testing.assert_allclose(normalized_mutual_info(S, S[:, [2, 0, 3, 1]]), 1)


def test_unrelated_coefficients():
    assert 0 <= normalized_mutual_info(S, RNG.permutation(S)) < 0.05


def test_is_the_one_of_clustering_for_pure_samples():
    a, b = RNG.integers(0, 3, 200), RNG.integers(0, 5, 200)
    b[:120] = a[:120]

    np.testing.assert_allclose(
        normalized_mutual_info(np.eye(3)[a], np.eye(5)[b]), normalized_mutual_info_score(a, b)
    )


def test_one_archetype():
    one = np.ones((500, 1))
    assert normalized_mutual_info(one, one) == 1
    np.testing.assert_allclose(normalized_mutual_info(one, S), 0, atol=1e-12)


def test_finds_the_number_of_archetypes():
    X = S @ (3 * RNG.normal(size=(4, 8))) + RNG.normal(scale=0.2, size=(500, 8))

    def stability(k):
        return normalized_mutual_info(
            *(AA(k, random_state=seed).fit(X).coefficients_ for seed in (0, 1))
        )

    assert stability(4) > 0.99
    assert stability(6) < 0.97


def test_wrong_input():
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        normalized_mutual_info(S, S[:10])
    with pytest.raises(ValueError, match="Negative"):
        normalized_mutual_info(S, -S)
