"""Sampling strategy for human review.

Two combined strategies, both deterministic:
1. Stratified sampling — episodes spread across every task and capture
   site so no stratum is silently missing from the gold set.
2. Uncertainty-directed sampling — episodes the auto-labeler / tracker
   was least sure about are reviewed first, because that is where label
   noise concentrates.

Every queued episode carries a stated rationale.
"""

from __future__ import annotations

import random

from ground_truth.generator import EPISODES

DEFAULT_SAMPLE_SIZE = 60


def uncertainty_score(episode: dict) -> float:
    """0..1 — higher means the automated signals were less certain."""
    return round(
        0.5 * (1 - episode["tracking_confidence"]) + 0.5 * (1 - episode["auto_label_confidence"]),
        4,
    )


def build_sample(
    episodes: list[dict] | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = 42,
) -> list[dict]:
    """Build the review queue. Deterministic for a given seed/size."""
    episodes = EPISODES if episodes is None else episodes
    rng = random.Random(seed)
    selected: dict[str, dict] = {}

    def add(episode: dict, kind: str, rationale: str) -> None:
        if episode["episode_id"] not in selected and len(selected) < sample_size:
            selected[episode["episode_id"]] = {
                "episode_id": episode["episode_id"],
                "task": episode["true_label"],
                "capture_site_id": episode["capture_site_id"],
                "sampling_kind": kind,
                "uncertainty_score": uncertainty_score(episode),
                "rationale": rationale,
            }

    # 1) Uncertainty-directed half, highest uncertainty first.
    uncertainty_budget = sample_size // 2
    by_uncertainty = sorted(episodes, key=lambda e: (-uncertainty_score(e), e["episode_id"]))
    for episode in by_uncertainty[:uncertainty_budget]:
        add(
            episode,
            "uncertainty",
            f"uncertainty-directed: uncertainty {uncertainty_score(episode)} "
            f"(tracking {episode['tracking_confidence']}, "
            f"auto-label confidence {episode['auto_label_confidence']})",
        )

    # 2) Stratified half: round-robin across (task, site) strata.
    strata: dict[tuple[str, str], list[dict]] = {}
    for episode in episodes:
        key = (episode["true_label"], episode["capture_site_id"])
        strata.setdefault(key, []).append(episode)
    for key in strata:
        strata[key].sort(key=lambda e: e["episode_id"])
        rng.shuffle(strata[key])
    keys = sorted(strata)
    cursor = {k: 0 for k in keys}
    while len(selected) < sample_size:
        progressed = False
        for key in keys:
            if len(selected) >= sample_size:
                break
            pool = strata[key]
            while cursor[key] < len(pool) and pool[cursor[key]]["episode_id"] in selected:
                cursor[key] += 1
            if cursor[key] < len(pool):
                episode = pool[cursor[key]]
                cursor[key] += 1
                progressed = True
                add(
                    episode,
                    "stratified",
                    f"stratified: covers task={key[0]} at site={key[1]}",
                )
        if not progressed:
            break
    return [selected[k] for k in sorted(selected)]
