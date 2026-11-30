import pytest

from ground_truth.agreement import (
    bootstrap_agreement_ci,
    cohens_kappa,
    pairwise_agreement,
    percent_agreement,
    wilson_interval,
)


def test_kappa_perfect_agreement():
    a = ["x", "y", "x", "y"]
    assert cohens_kappa(a, a) == 1.0
    assert percent_agreement(a, a) == 1.0


def test_kappa_hand_computable():
    # a vs b agree on 6/8; marginals: a has 4x'a',4x'b'; b has 4x'a',4x'b'
    # observed 0.75, expected 0.5, kappa = (0.75-0.5)/0.5 = 0.5
    a = ["a", "a", "b", "b", "a", "b", "a", "b"]
    b = ["a", "b", "b", "b", "a", "b", "a", "a"]
    assert percent_agreement(a, b) == 0.75
    assert cohens_kappa(a, b) == 0.5


def test_kappa_rejects_mismatched():
    with pytest.raises(ValueError):
        cohens_kappa(["a"], ["a", "b"])


def test_wilson_interval_bounds():
    result = wilson_interval(25, 100)
    assert result["rate"] == 0.25
    assert 0.0 <= result["low"] < 0.25 < result["high"] <= 1.0
    assert wilson_interval(0, 0)["n"] == 0


def test_pairwise_and_bootstrap():
    ratings = {
        "ANN-A": ["a", "b", "a", "b", "a", "b"],
        "ANN-B": ["a", "b", "a", "a", "a", "b"],
        "ANN-C": ["a", "a", "a", "b", "b", "b"],
    }
    result = pairwise_agreement(ratings)
    assert result["n"] == 6
    assert set(result["pairs"]) == {"ANN-A__ANN-B", "ANN-A__ANN-C", "ANN-B__ANN-C"}
    ci = bootstrap_agreement_ci(ratings, iterations=200)
    assert ci["ci_low"] <= ci["observed_agreement"] <= 1.0
    assert ci["ci_high"] >= ci["ci_low"]
