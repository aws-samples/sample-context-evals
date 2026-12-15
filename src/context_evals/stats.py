# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Statistics for `report`, in pure Python so the harness needs no numerical dependency.

The unit of analysis is the question, not the run. Every per-question value (share of trials correct, pass^k,
cost, the difference between two arms) is computed from that question's trials first, so a question with 5
trials weighs the same as one with 3. Questions are grouped in strata (their primary groups): the eval set is
drawn stratified by group, so means and bootstrap resamples are stratified too.
"""

from __future__ import annotations

import math
import random
from typing import Mapping, Sequence

RESAMPLES = 2000
LEVEL = 0.95


def pass_hat_k(correct: int, trials: int, k: int) -> float:
    """The chance that k trials drawn without replacement from a question's `trials` are all correct:
    C(correct, k) / C(trials, k). Unbiased for pass^k, and uses every trial when there are more than k."""
    if k < 1 or trials < k:
        raise ValueError(f"pass^{k} needs at least {k} trials; got {trials}")
    return math.comb(correct, k) / math.comb(trials, k)


def sign_test(diffs: Sequence[float]) -> float:
    """Exact two-sided sign test on paired per-question differences. Ties (zero differences) are dropped."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input's order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """Weighted quantile by the inverted CDF: the smallest value whose cumulative weight reaches q of the total."""
    if not values:
        raise ValueError("quantile of no values")
    pairs = sorted(zip(values, weights))
    total = sum(weights)
    cum = 0.0
    for v, w in pairs:
        cum += w
        if cum >= q * total - 1e-12 * total:
            return v
    return pairs[-1][0]


def _stratum_weights(strata: Mapping[str, Sequence[float]], weights: Mapping[str, float] | None) -> dict:
    present = {g: v for g, v in strata.items() if v}
    if weights is None:
        raw = {g: float(len(v)) for g, v in present.items()}
    else:
        raw = {g: float(weights[g]) for g in present}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("strata carry no weight")
    return {g: w / total for g, w in raw.items()}


def stratified_mean(strata: Mapping[str, Sequence[float]], weights: Mapping[str, float] | None = None) -> float:
    """The mean of per-question values: each stratum at its weight (renormalized over the strata present),
    and each question an equal share within its stratum. With no weights, every question counts once."""
    w = _stratum_weights(strata, weights)
    return sum(w[g] * sum(strata[g]) / len(strata[g]) for g in w)


Z95 = 1.959963984540054


def wilson(p: float, n: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion p from n trials (n may be an effective size, so not whole). Unlike
    a bootstrap, it isn't empty when every trial agrees: 0 of 30 gives about [0, 11%]."""
    if n <= 0:
        raise ValueError("a Wilson interval needs n > 0")
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def effective_n(strata: Mapping[str, Sequence[float]], weights: Mapping[str, float]) -> float:
    """Kish's effective sample size of a stratified sample, (sum of unit weights)^2 / (sum of their squares),
    each unit in stratum g weighing weights[g] / its sample size there. Equal to the sample size when the
    sample is proportional; smaller the further it is from proportional."""
    present = {g: v for g, v in strata.items() if v}
    units = [weights[g] / len(v) for g, v in present.items() for _ in v]
    return sum(units) ** 2 / sum(u * u for u in units)


def bootstrap_ci(strata: Mapping[str, Sequence[float]], weights: Mapping[str, float] | None = None, *,
                 seed: int, resamples: int = RESAMPLES, level: float = LEVEL) -> tuple[float, float]:
    """Percentile bootstrap interval for `stratified_mean`, resampling questions within each stratum.

    A fresh generator is seeded for every call, so the same seed draws the same question indices for every
    arm with the same strata sizes (common random numbers), and a report is reproducible.
    """
    w = _stratum_weights(strata, weights)
    rng = random.Random(seed)
    groups = sorted(w)
    stats = []
    for _ in range(resamples):
        total = 0.0
        for g in groups:
            vals = strata[g]
            total += w[g] * sum(rng.choices(vals, k=len(vals))) / len(vals)
        stats.append(total)
    alpha = 1 - level
    ones = [1.0] * resamples
    return quantile(stats, ones, alpha / 2), quantile(stats, ones, 1 - alpha / 2)
