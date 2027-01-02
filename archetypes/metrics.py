"""Metrics to compare models."""

import numpy as np
from sklearn.utils import check_array, check_consistent_length

__all__ = ["normalized_mutual_info"]


def normalized_mutual_info(S1, S2):
    """
    Normalized mutual information between the coefficients of two models of the same samples.

    It measures whether two models describe the samples with the same archetypes [1]_. It does not
    depend on the order of the archetypes. Use it to check if the result is stable, with models that
    only differ in `random_state`: if it is clearly below one, there may be too many archetypes.

    Parameters
    ----------
    S1, S2 : array-like of shape (n_samples, n_archetypes)
        The coefficients of each model, `coefficients_`. The number of archetypes can differ.

    Returns
    -------
    float
        One if the coefficients are the same, and close to zero if they are not related.

    References
    ----------
    .. [1] Hinrich, J. L., Bardenfleth, S. E., Røge, R. E., Churchill, N. W., Madsen, K. H. and
           Mørup, M. (2016). Archetypal analysis for modeling multisubject fMRI data. IEEE Journal
           of Selected Topics in Signal Processing, 10(7), 1160-1171.
           https://doi.org/10.1109/JSTSP.2016.2595103

    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from archetypes import AA
    >>> from archetypes.metrics import normalized_mutual_info
    >>> X = load_iris().data
    >>> S1, S2 = (AA(3, random_state=seed).fit(X).coefficients_ for seed in (0, 1))
    >>> round(normalized_mutual_info(S1, S2), 2)
    1.0
    """
    S1, S2 = (check_array(S, dtype=np.float64, ensure_non_negative=True) for S in (S1, S2))
    check_consistent_length(S1, S2)

    total = _mutual_info(S1, S1) + _mutual_info(S2, S2)
    if total < 1e-12:  # neither tells the samples apart, as with a single archetype
        return 1.0
    return float(2 * _mutual_info(S1, S2) / total)


def _mutual_info(S1, S2):
    """Mutual information of the archetypes, with the coefficients as their probabilities."""
    joint = S1.T @ S2 / len(S1)
    independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    used = joint > 0
    return np.sum(joint[used] * np.log(joint[used] / independent[used]))
