"""Agreement math: percent agreement, Cohen's kappa, Wilson intervals,
and bootstrap confidence intervals — all computed, never hard-coded."""

from __future__ import annotations

import math
import random


def cohens_kappa(a: list, b: list) -> float:
    """Cohen's kappa for two categorical rating lists of equal length."""
    if len(a) != len(b) or not a:
        raise ValueError("rating lists must be non-empty and equal length")
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    labels = set(a) | set(b)
    expected = 0.0
    for label in labels:
        expected += (a.count(label) / n) * (b.count(label) / n)
    if expected >= 1.0:
        return 1.0
    return round((observed - expected) / (1 - expected), 6)


def percent_agreement(a: list, b: list) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("rating lists must be non-empty and equal length")
    return round(sum(1 for x, y in zip(a, b) if x == y) / len(a), 6)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict:
    """Wilson score interval for a binomial proportion."""
    if total == 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "n": 0}
    p = successes / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    margin = (z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))) / denom
    return {
        "rate": round(p, 4),
        "low": round(max(0.0, centre - margin), 4),
        "high": round(min(1.0, centre + margin), 4),
        "n": total,
    }


def bootstrap_agreement_ci(
    ratings_by_annotator: dict[str, list],
    iterations: int = 1000,
    seed: int = 7,
) -> dict:
    """Bootstrap percentile CI on overall percent agreement.

    Overall agreement for one episode = all annotators gave the same
    label. Resamples episodes with replacement (seeded, deterministic).
    """
    annotators = sorted(ratings_by_annotator)
    n = len(ratings_by_annotator[annotators[0]])
    agree_flags = [len({ratings_by_annotator[a][i] for a in annotators}) == 1 for i in range(n)]
    observed = sum(agree_flags) / n if n else 0.0
    rng = random.Random(seed)
    stats = []
    for _ in range(iterations):
        sample = [agree_flags[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(sample) / n)
    stats.sort()
    low = stats[int(0.025 * iterations)]
    high = stats[min(iterations - 1, int(0.975 * iterations))]
    return {
        "observed_agreement": round(observed, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "iterations": iterations,
        "n": n,
    }


def pairwise_agreement(ratings_by_annotator: dict[str, list]) -> dict:
    """Percent agreement + kappa for every annotator pair, plus means."""
    annotators = sorted(ratings_by_annotator)
    pairs = {}
    kappas = []
    pcts = []
    for i, a in enumerate(annotators):
        for b in annotators[i + 1 :]:
            pct = percent_agreement(ratings_by_annotator[a], ratings_by_annotator[b])
            kap = cohens_kappa(ratings_by_annotator[a], ratings_by_annotator[b])
            pairs[f"{a}__{b}"] = {"percent_agreement": pct, "cohens_kappa": kap}
            kappas.append(kap)
            pcts.append(pct)
    n = len(ratings_by_annotator[annotators[0]]) if annotators else 0
    all_agree = 0
    for idx in range(n):
        if len({ratings_by_annotator[a][idx] for a in annotators}) == 1:
            all_agree += 1
    return {
        "annotators": annotators,
        "n": n,
        "overall_percent_agreement": round(all_agree / n, 4) if n else 0.0,
        "mean_pairwise_percent_agreement": round(sum(pcts) / len(pcts), 4) if pcts else 0.0,
        "mean_pairwise_kappa": round(sum(kappas) / len(kappas), 4) if kappas else 0.0,
        "pairs": pairs,
    }
