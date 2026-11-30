"""Simulated annotation by 3 annotators with different reliability.

SYNTHETIC — the annotators are simulated profiles, not real people.
Each annotator rates every sampled episode: a label judgement plus
defect flags. Reliability is the probability of matching the generator's
known truth on each judgement; errors are seeded deterministically per
(episode, annotator) so runs are reproducible.
"""

from __future__ import annotations

import hashlib
import random

from ground_truth.generator import TASKS

ANNOTATORS = {
    "ANN-A": {"reliability": 0.92},
    "ANN-B": {"reliability": 0.85},
    "ANN-C": {"reliability": 0.75},
}
DEFECT_TYPES = [
    "mislabel",
    "tracking_dropout",
    "truncated",
    "near_duplicate",
    "duration_anomaly",
]


def _rng_for(episode_id: str, annotator_id: str) -> random.Random:
    digest = hashlib.sha256(f"{episode_id}|{annotator_id}".encode()).hexdigest()
    return random.Random(int(digest[:12], 16))


def annotate(episode: dict, annotator_id: str) -> dict:
    """One simulated annotator's rating of one episode."""
    reliability = ANNOTATORS[annotator_id]["reliability"]
    rng = _rng_for(episode["episode_id"], annotator_id)
    truth_label = episode["true_label"]
    if rng.random() < reliability:
        label = truth_label
    elif rng.random() < 0.6:
        label = episode["auto_label"]
    else:
        others = [t for t in TASKS if t not in (truth_label, episode["auto_label"])]
        label = others[rng.randrange(len(others))] if others else episode["auto_label"]
    flags = []
    for defect in DEFECT_TYPES:
        present = defect in episode["defects"]
        roll = rng.random()
        if present and roll < reliability:
            flags.append(defect)
        elif not present and roll < (1 - reliability) * 0.25:
            flags.append(defect)
    return {
        "episode_id": episode["episode_id"],
        "annotator_id": annotator_id,
        "label": label,
        "defect_flags": sorted(flags),
        "reliability": reliability,
    }


def annotate_sample(episodes_by_id: dict[str, dict], sample: list[dict]) -> list[dict]:
    """All annotators rate all sampled episodes."""
    ratings = []
    for entry in sample:
        episode = episodes_by_id[entry["episode_id"]]
        for annotator_id in sorted(ANNOTATORS):
            ratings.append(annotate(episode, annotator_id))
    return ratings
