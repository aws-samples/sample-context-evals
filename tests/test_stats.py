# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Statistics behind `report`, checked against hand-worked values."""

import pytest

from context_evals import stats


def test_pass_hat_k_is_the_chance_that_k_trials_drawn_without_replacement_are_all_correct():
    # 4 of 5 trials correct: C(4,3) / C(5,3) = 4 / 10.
    assert stats.pass_hat_k(correct=4, trials=5, k=3) == pytest.approx(0.4)
    assert stats.pass_hat_k(correct=3, trials=3, k=3) == 1.0
    assert stats.pass_hat_k(correct=2, trials=3, k=3) == 0.0
    # k = 1 is the share correct.
    assert stats.pass_hat_k(correct=2, trials=3, k=1) == pytest.approx(2 / 3)


def test_pass_hat_k_needs_at_least_k_trials():
    with pytest.raises(ValueError):
        stats.pass_hat_k(correct=1, trials=2, k=3)


def test_sign_test_is_exact_and_two_sided_and_drops_ties():
    # 9 questions better, 1 worse, 2 tied: P = 2 * P(X <= 1 | n=10, p=1/2) = 2 * 11/1024.
    diffs = [0.5] * 9 + [-1 / 3] + [0.0, 0.0]
    assert stats.sign_test(diffs) == pytest.approx(22 / 1024)
    # Symmetric: the direction doesn't change the p-value.
    assert stats.sign_test([-d for d in diffs]) == pytest.approx(22 / 1024)
    # 3 and 3: no evidence, p capped at 1.
    assert stats.sign_test([1, 1, 1, -1, -1, -1]) == 1.0
    # All tied: nothing to test.
    assert stats.sign_test([0.0, 0.0]) == 1.0


def test_holm_adjusts_p_values_in_their_original_order():
    # Sorted 0.01, 0.03, 0.04 -> 3*0.01, max(0.03, 2*0.03), max(0.06, 1*0.04).
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert stats.holm([]) == []


def test_weighted_quantile_with_equal_weights_is_the_inverted_cdf():
    values = list(range(1, 101))
    assert stats.quantile(values, [1] * 100, 0.5) == 50
    assert stats.quantile(values, [1] * 100, 0.95) == 95


def test_weighted_quantile_counts_each_value_by_its_weight():
    # One question's 5 trials (weight 1/5 each) weigh as much as another question's single run.
    values = [10, 10, 10, 10, 10, 1000]
    weights = [0.2] * 5 + [1.0]
    assert stats.quantile(values, weights, 0.5) == 10
    assert stats.quantile(values, weights, 0.95) == 1000


def test_bootstrap_ci_of_a_constant_is_that_constant():
    assert stats.bootstrap_ci({"g": [0.5, 0.5, 0.5]}, seed=0) == (0.5, 0.5)


def test_bootstrap_ci_matches_the_normal_approximation_for_a_proportion():
    # 50 of 100 correct: the normal approximation gives 0.5 +/- 1.96 * sqrt(0.25 / 100) = [0.402, 0.598].
    lo, hi = stats.bootstrap_ci({"g": [1.0] * 50 + [0.0] * 50}, seed=0, resamples=4000)
    assert lo == pytest.approx(0.402, abs=0.015)
    assert hi == pytest.approx(0.598, abs=0.015)


def test_bootstrap_ci_is_reproducible_for_a_seed():
    strata = {"g": [1.0, 0.0, 1.0, 1.0, 0.0, 0.5]}
    assert stats.bootstrap_ci(strata, seed=7) == stats.bootstrap_ci(strata, seed=7)


def test_bootstrap_resamples_within_strata():
    # Each stratum is constant, so resampling within strata can't move the mean: no spread at all.
    # Resampling the pooled questions would give a wide interval.
    assert stats.bootstrap_ci({"a": [0.0, 0.0], "b": [1.0, 1.0]}, seed=0) == (0.5, 0.5)


def test_bootstrap_weights_strata_by_their_weight():
    # Stratum a holds 80% of the weight; both constant, so the interval is the weighted mean exactly.
    lo, hi = stats.bootstrap_ci({"a": [0.0, 0.0], "b": [1.0]}, weights={"a": 0.8, "b": 0.2}, seed=0)
    assert (lo, hi) == (pytest.approx(0.2), pytest.approx(0.2))


def test_weighted_mean_gives_each_stratum_its_weight_and_each_question_an_equal_share_within_it():
    strata = {"a": [0.0, 1.0], "b": [1.0]}
    assert stats.stratified_mean(strata) == pytest.approx(2 / 3)
    assert stats.stratified_mean(strata, {"a": 0.8, "b": 0.2}) == pytest.approx(0.8 * 0.5 + 0.2 * 1.0)
