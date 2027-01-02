"""Checks that every estimator must pass."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.datasets import load_breast_cancer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from archetypes import AA, ADA, NAA, FairAA, KernelAA
from archetypes.numpy._pgd import solve_coefficients

X = np.random.default_rng(0).uniform(size=(30, 5))
Z = np.where(np.arange(30) < 10, 2.0, -1.0)[:, None]  # centered

ESTIMATORS = {
    "AA": (AA, 3, {}),
    "ADA": (ADA, 3, {}),
    "KernelAA": (KernelAA, 3, {}),
    "FairAA": (FairAA, 3, {"Z": Z}),
    "NAA": (NAA, (3, 2), {}),
}
GRADIENT = ["AA", "KernelAA", "FairAA", "NAA"]


def as_list(A):
    return A if isinstance(A, list) else [A]


@parametrize_with_checks(
    [AA(2), AA(2, method="nnls"), AA(2, method="active_set"), ADA(2), KernelAA(2)]
)
def test_scikit_learn_api(estimator, check):
    check(estimator)


@pytest.mark.parametrize("name", ESTIMATORS)
def test_defaults(name):
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator(k, random_state=0).fit(X, **data)

    for V in as_list(model.coefficients_) + as_list(model.arch_coefficients_):
        assert V.min() >= 0
        np.testing.assert_allclose(V.sum(axis=1), 1)
    for A, labels in zip(as_list(model.coefficients_), as_list(model.labels_)):
        np.testing.assert_array_equal(labels, A.argmax(axis=1))
    assert model.n_iter_ == len(model.loss_) - 1


@pytest.mark.parametrize("name", ["AA", "ADA", "FairAA", "NAA"])
def test_rss_is_the_residual_sum_of_squares(name):
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator(k, random_state=0).fit(X, **data)

    if name == "NAA":
        approximation = model.S_[0] @ model.archetypes_ @ model.S_[1].T
    else:
        approximation = model.S_ @ model.archetypes_
    np.testing.assert_allclose(model.rss_, np.sum((X - approximation) ** 2))


@pytest.mark.parametrize("name", ["AA", "ADA", "KernelAA", "FairAA", "NAA"])
def test_one_archetype(name):
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator((1, 1) if name == "NAA" else 1, random_state=0).fit(X, **data)

    mean = X.mean() if name == "NAA" else X.mean(axis=0)
    if name == "ADA":  # archetypoids are samples
        mean = X[np.argmin(np.sum((X - mean) ** 2, axis=1))]
    np.testing.assert_allclose(model.archetypes_.squeeze(), mean)


@pytest.mark.parametrize("name", GRADIENT)
def test_warns_if_it_does_not_converge(name):
    Estimator, k, data = ESTIMATORS[name]

    with pytest.warns(ConvergenceWarning, match="max_iter=2"):
        Estimator(k, max_iter=2, random_state=0).fit(X, **data)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        Estimator(k, max_iter=5000, tol=1e-4, random_state=0).fit(X, **data)


def test_does_not_warn_if_it_converges_in_the_last_iteration():
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        AA(1, max_iter=1).fit(X)
        ADA(3, max_iter=20, subsample_size=15, n_subsamples=21, random_state=0).fit(X)


@pytest.mark.parametrize("method", ["pgd", "normalized_pgd"])
@pytest.mark.parametrize("name", GRADIENT)
def test_loss_never_increases(name, method):
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator(k, method=method, random_state=0).fit(X, **data)

    assert model.n_iter_ > 2
    assert np.all(np.diff(model.loss_) <= 0)


@pytest.mark.parametrize("method", ["pgd", "normalized_pgd"])
@pytest.mark.parametrize("scale", [2.0**-10, 2.0**10])
@pytest.mark.parametrize("name", ESTIMATORS)
def test_does_not_depend_on_units(name, scale, method):
    Estimator, k, data = ESTIMATORS[name]
    params = {"method": method, "random_state": 0}
    if name == "KernelAA":
        params["kernel"] = "linear"
    scaled_data = {"Z": Z * scale} if data else {}

    model = Estimator(k, **params).fit(X, **data)
    scaled = Estimator(k, **params).fit(X * scale, **scaled_data)

    for A, A_scaled in zip(as_list(model.coefficients_), as_list(scaled.coefficients_)):
        np.testing.assert_allclose(A_scaled, A)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("name", [*ESTIMATORS, "AA-nnls", "AA-pgd"])
def test_does_not_depend_on_the_origin(name, dtype):
    name, *method = name.split("-")
    Estimator, k, data = ESTIMATORS[name]
    # several starts can reach the same minimum, and rounding would choose the order of the archetypes
    params = {"random_state": 0, "n_init": 1}
    if method:
        params["method"] = method[0]
    if name == "KernelAA":
        params["kernel"] = "linear"
    grid = np.round(X * 64) / 64  # float32 represents it exactly, also when shifted

    model = Estimator(k, **params).fit(grid, **data)
    shifted = Estimator(k, **params).fit((grid + 10_000).astype(dtype), **data)

    np.testing.assert_allclose(shifted.rss_, model.rss_, rtol=1e-3)
    for A, A_shifted in zip(as_list(model.coefficients_), as_list(shifted.coefficients_)):
        assert A_shifted.dtype == dtype
        np.testing.assert_allclose(A_shifted, A, atol=1e-2)


def test_sparse_data_does_not_depend_on_the_origin():
    dense = AA(3, random_state=0).fit(X + 100)
    sparse = AA(3, random_state=0).fit(csr_matrix(X + 100))

    np.testing.assert_allclose(sparse.rss_, dense.rss_, rtol=1e-6)
    np.testing.assert_allclose(sparse.transform(csr_matrix(X + 100)), sparse.S_, atol=1e-6)


@pytest.mark.parametrize(
    "data,params,expected",
    [
        (X, {}, "active_set"),
        (csr_matrix(X), {}, "pgd"),
        (X, {"method_params": {"step_size": 2.0}}, "pgd"),
    ],
)
def test_auto_method(data, params, expected):
    model = AA(3, random_state=0, **params).fit(data)
    same = AA(3, method=expected, random_state=0, **params).fit(data)

    np.testing.assert_array_equal(model.coefficients_, same.coefficients_)
    np.testing.assert_array_equal(model.transform(data), same.transform(data))


@pytest.mark.parametrize("max_iter", [1, 300])
@pytest.mark.parametrize("name", ["AA", "AA-nnls", "AA-pgd", "ADA", "KernelAA", "FairAA"])
def test_fit_transform_is_transform(name, max_iter):
    name, *method = name.split("-")
    Estimator, k, data = ESTIMATORS[name]
    params = {"method": method[0]} if method else {}
    model = Estimator(k, max_iter=max_iter, random_state=0, **params)

    A = model.fit_transform(X, **data)

    np.testing.assert_allclose(model.transform(X, **data), A, atol=1e-6)


def test_solving_the_coefficients_keeps_a_perfect_fit():
    D = np.array([[-1.0], [0.0], [1.0]])
    A = solve_coefficients(D @ D.T, D @ D.T)
    np.testing.assert_allclose(A @ D, D, atol=1e-6)


@pytest.mark.parametrize("init", ["uniform", "furthest_sum", "furthest_first", "aa_plus_plus"])
@pytest.mark.parametrize("name", ESTIMATORS)
def test_init(name, init):
    if name == "KernelAA" and init == "furthest_first":
        pytest.skip("not available in the feature space")
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator(k, init=init, n_init=2, save_init=True, random_state=0).fit(X, **data)

    for B in as_list(model.arch_coefficients_init_):
        assert len(set(B.argmax(axis=1))) == len(B)
    assert model.archetypes_init_.shape == model.archetypes_.shape


@pytest.mark.parametrize("name", ESTIMATORS)
def test_save_init_is_the_one_of_the_best_run(name, monkeypatch):
    Estimator, k, data = ESTIMATORS[name]
    solve = Estimator._solve
    runs = []

    def spy(self, X, A, B, rng, **kwargs):
        B_init = [b.copy() for b in as_list(B)]
        result = solve(self, X, A, B, rng, **kwargs)
        runs.append((result[2][-1], B_init))
        return result

    monkeypatch.setattr(Estimator, "_solve", spy)
    for seed in range(20):
        runs.clear()
        model = Estimator(k, n_init=3, save_init=True, random_state=seed).fit(X, **data)
        best = int(np.argmin([loss for loss, _ in runs]))
        if best != 2:
            break
    assert best != 2  # otherwise the last run is the best one, and the test checks nothing

    for B, expected in zip(as_list(model.arch_coefficients_init_), runs[best][1]):
        np.testing.assert_array_equal(B, expected)


@pytest.mark.parametrize("init", ["uniform", "furthest_sum", "furthest_first", "aa_plus_plus"])
def test_init_with_sparse_data(init):
    dense, sparse = (
        AA(4, init=init, method="pgd", save_init=True, random_state=0).fit(data)
        for data in (X, csr_matrix(X))
    )
    np.testing.assert_allclose(sparse.archetypes_init_, dense.archetypes_init_)


@pytest.mark.parametrize("init", ["uniform", "furthest_sum", "furthest_first", "aa_plus_plus"])
def test_init_with_repeated_samples(init):
    model = AA(3, init=init, save_init=True, random_state=0).fit(np.ones((5, 2)))
    assert len(set(model.arch_coefficients_init_.argmax(axis=1))) == 3
    np.testing.assert_allclose(model.archetypes_, 1)


def test_nnls_has_no_low_limit_of_iterations():
    data = StandardScaler().fit_transform(load_breast_cancer().data)
    assert AA(3, method="nnls", max_iter=2, random_state=0).fit(data).score(data) > 0


@pytest.mark.parametrize("name", ["AA", "ADA", "KernelAA", "FairAA"])
def test_score_is_the_explained_variance(name):
    Estimator, k, data = ESTIMATORS[name]
    params = {"kernel": "linear"} if name == "KernelAA" else {}
    model = Estimator(k, random_state=0, **params).fit(X, **data)

    expected = 1 - model.rss_ / np.sum((X - X.mean(axis=0)) ** 2)
    np.testing.assert_allclose(model.score(X, **data), expected, rtol=1e-5)
    approximation = model.inverse_transform(model.transform(X, **data))
    np.testing.assert_allclose(r2(X, approximation), expected, rtol=1e-5)


def r2(X, approximation):
    return r2_score(X, approximation, multioutput="variance_weighted")


def test_score_with_sparse_and_constant_data():
    model = AA(3, random_state=0).fit(X)
    np.testing.assert_allclose(model.score(csr_matrix(X)), model.score(X))
    assert AA(1).fit(np.ones((5, 2))).score(np.ones((5, 2))) == 1


def test_NAA_inverse_transform():
    model = NAA((3, 2), random_state=0).fit(X)
    rss = np.sum((X - model.inverse_transform(model.coefficients_)) ** 2)
    np.testing.assert_allclose(rss, model.rss_)


@pytest.mark.parametrize("name", ["AA", "ADA", "KernelAA", "FairAA"])
def test_output_as_data_frame(name):
    pd = pytest.importorskip("pandas")
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator(k, random_state=0).set_output(transform="pandas")

    coefficients = model.fit_transform(pd.DataFrame(X), **data)

    assert list(coefficients.columns) == [f"{name.lower()}{i}" for i in range(k)]


def test_grid_search():
    search = GridSearchCV(AA(2, random_state=0), {"n_archetypes": [2, 4]}, cv=3).fit(X)
    assert search.best_params_ == {"n_archetypes": 4}


@pytest.mark.parametrize("name", ["AA", "ADA", "KernelAA"])
def test_transform_does_not_depend_on_the_batch(name):
    model = ESTIMATORS[name][0](3, random_state=0).fit(X)

    one_by_one = np.vstack([model.transform(x[None]) for x in X])

    # the coefficients are solved up to 1e-8, and rounding depends on the shape of the batch
    np.testing.assert_allclose(model.transform(X), one_by_one, atol=1e-6)


def test_transform_far_from_the_origin():
    model = AA(3, random_state=0).fit(X)
    shifted = AA(3, random_state=0).fit(X + 1000)
    shifted.archetypes_ = model.archetypes_ + 1000

    np.testing.assert_allclose(shifted.transform(X + 1000), model.transform(X), atol=1e-3)


@pytest.mark.parametrize("name", ["AA", "ADA", "KernelAA", "FairAA"])
def test_transform_is_as_good_as_fit(name):
    Estimator, k, data = ESTIMATORS[name]
    params = {"kernel": "linear"} if name == "KernelAA" else {}
    model = Estimator(k, random_state=0, **params).fit(X, **data)
    D = model.archetypes_

    def loss(A):
        fairness = 200 * np.sum((Z.T @ A) ** 2) if name == "FairAA" else 0
        return np.sum((X - A @ D) ** 2) + fairness

    assert loss(model.transform(X, **data)) <= loss(model.S_) * (1 + 1e-4)


def test_linear_kernel_and_no_fairness_are_AA():
    params = {"n_archetypes": 3, "n_init": 1, "method": "pgd", "random_state": 0}
    expected = AA(**params).fit(X).archetypes_

    np.testing.assert_allclose(KernelAA(kernel="linear", **params).fit(X).archetypes_, expected)
    np.testing.assert_allclose(
        FairAA(fairness_weight=0, **params).fit(X, Z=Z).archetypes_, expected
    )


@pytest.mark.parametrize("kernel", ["linear", "poly", "rbf", "sigmoid"])
def test_kernels(kernel):
    model = KernelAA(3, kernel=kernel, random_state=0).fit(X)
    assert model.transform(X).shape == (30, 3)


def test_kernel_params_are_used():
    rss = [KernelAA(3, kernel_params={"gamma": g}, random_state=0).fit(X).rss_ for g in (0.01, 10)]
    assert rss[0] < rss[1] / 10


def test_fairness_reduces_the_dependence_on_Z():
    fair = [FairAA(3, fairness_weight=c, random_state=0).fit(X, Z=Z) for c in (0, 200)]
    dependence = [np.sum((Z.T @ model.S_) ** 2) for model in fair]
    assert dependence[1] < dependence[0] / 100


def test_fairness_needs_Z():
    with pytest.raises(ValueError, match="sensitive features"):
        FairAA(3).fit(X)


def test_NAA_needs_one_number_of_archetypes_per_dimension():
    with pytest.raises(ValueError, match="one value for each"):
        NAA((3, 2)).fit(np.ones((5, 5, 5)))


@pytest.mark.parametrize(
    "method,old,new",
    [
        (
            "pgd",
            {"max_iter_optimizer": 3, "beta": 0.8},
            {"max_step_reductions": 3, "step_shrinkage": 0.8},
        ),
        (
            "nnls",
            {"max_iter_optimizer": 90, "const": 10},
            {"max_iter": 90, "sum_to_one_weight": 10},
        ),
    ],
)
def test_old_names_of_method_params(method, old, new):
    expected = AA(3, method=method, method_params=new, random_state=0).fit(X)
    model = AA(3, method=method, method_params=old, random_state=0)
    with pytest.warns(FutureWarning) as record:
        model.fit(X)

    messages = " ".join(str(r.message) for r in record)
    assert all(name in messages for name in [*old, *new])
    np.testing.assert_array_equal(model.coefficients_, expected.coefficients_)
    np.testing.assert_array_equal(model.transform(X), expected.transform(X))


def test_old_name_of_normalized_pgd():
    expected = AA(3, method="normalized_pgd", random_state=0).fit(X)
    with pytest.warns(FutureWarning, match="normalized_pgd"):
        model = AA(3, method="pseudo_pgd", random_state=0).fit(X)
    np.testing.assert_array_equal(model.coefficients_, expected.coefficients_)


def test_old_name_of_fairness_weight():
    expected = FairAA(3, fairness_weight=5, random_state=0).fit(X, Z=Z)
    with pytest.warns(FutureWarning, match="fairness_weight"):
        model = FairAA(3, fairness_const=5, random_state=0).fit(X, Z=Z)
    np.testing.assert_array_equal(model.coefficients_, expected.coefficients_)
    np.testing.assert_array_equal(model.transform(X, Z), expected.transform(X, Z))


def test_new_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        FairAA(3, method="normalized_pgd", random_state=0).fit(X, Z=Z).transform(X, Z)


@pytest.mark.parametrize("name", ["AA", "NAA"])
def test_aliases_and_old_attributes(name):
    Estimator, k, data = ESTIMATORS[name]
    model = Estimator(k, save_init=True, random_state=0).fit(X, **data)

    assert model.S_ is model.coefficients_
    assert model.C_ is model.arch_coefficients_
    for old, new in {
        "A_": "coefficients_",
        "B_": "arch_coefficients_",
        "B_init_": "arch_coefficients_init_",
        "reconstruction_error_": "rss_",
    }.items():
        with pytest.warns(FutureWarning, match=new):
            assert getattr(model, old) is getattr(model, new)


@pytest.mark.parametrize("method", ["pgd", "normalized_pgd"])
def test_fairness_costs_little_if_the_sensitive_feature_is_unrelated(method):
    rng = np.random.default_rng(0)
    data, unrelated = rng.normal(size=(200, 5)), rng.normal(size=(200, 1))
    unrelated -= unrelated.mean()

    fair = FairAA(4, method=method, random_state=0).fit(data, Z=unrelated)

    assert fair.rss_ < 1.05 * AA(4, method=method, random_state=0).fit(data).rss_
    assert np.abs(unrelated.T @ fair.coefficients_).max() < 0.1
