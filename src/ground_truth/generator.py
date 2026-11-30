"""Seeded deterministic generator for SYNTHETIC demonstration episodes.

SYNTHETIC DATA — every episode is generated, no real demonstration,
person, or capture site is represented. The generator records the known
defect truth for each episode (``defects`` / ``defect_truth``) so detector
precision/recall can be measured against ground truth, not asserted.

Defects injected at known target rates (seed 42):
- mislabel          auto-label differs from the true task label
- tracking_dropout  hand/pose tracking confidence collapses
- truncated         segment count below the expected count for the task
- near_duplicate    episode closely duplicates an earlier episode
- duration_anomaly  duration far outside the task's normal range
"""

from __future__ import annotations

import random

SEED = 42
EPISODE_COUNT = 240

TASKS = [
    "make_coffee",
    "fold_laundry",
    "assemble_product",
    "stock_shelf",
    "wipe_surface",
    "sort_items",
]
SITES = ["site-home-a", "site-home-b", "site-warehouse", "site-store"]
DEMONSTRATORS = [f"DEMO-{i:02d}" for i in range(1, 13)]

# Normal duration (seconds) and expected segment count per task.
TASK_PROFILE = {
    "make_coffee": {"duration": 180.0, "segments": 6},
    "fold_laundry": {"duration": 240.0, "segments": 5},
    "assemble_product": {"duration": 420.0, "segments": 9},
    "stock_shelf": {"duration": 300.0, "segments": 7},
    "wipe_surface": {"duration": 150.0, "segments": 4},
    "sort_items": {"duration": 210.0, "segments": 6},
}

DEFECT_RATES = {
    "mislabel": 0.12,
    "tracking_dropout": 0.10,
    "truncated": 0.10,
    "near_duplicate": 0.08,
    "duration_anomaly": 0.08,
}


def generate_episodes(count: int = EPISODE_COUNT, seed: int = SEED) -> list[dict]:
    """Generate ``count`` synthetic episodes deterministically."""
    rng = random.Random(seed)
    episodes: list[dict] = []
    for idx in range(count):
        episode_id = f"EP-{idx + 1:03d}"
        task = TASKS[idx % len(TASKS)]
        site = SITES[rng.randrange(len(SITES))]
        demonstrator = DEMONSTRATORS[rng.randrange(len(DEMONSTRATORS))]
        profile = TASK_PROFILE[task]
        duration = round(rng.gauss(profile["duration"], profile["duration"] * 0.12), 1)
        duration = max(30.0, duration)
        expected_segments = profile["segments"]
        segment_count = expected_segments
        tracking_confidence = round(min(0.99, max(0.55, rng.gauss(0.86, 0.08))), 4)
        tracking_min = round(
            min(tracking_confidence, max(0.4, tracking_confidence - rng.random() * 0.2)), 4
        )
        auto_label = task
        auto_confidence = round(min(0.99, max(0.55, rng.gauss(0.88, 0.07))), 4)

        defects: list[str] = []

        if rng.random() < DEFECT_RATES["mislabel"]:
            others = [t for t in TASKS if t != task]
            auto_label = others[rng.randrange(len(others))]
            auto_confidence = round(rng.uniform(0.45, 0.75), 4)
            defects.append("mislabel")
        if rng.random() < DEFECT_RATES["tracking_dropout"]:
            tracking_confidence = round(rng.uniform(0.18, 0.48), 4)
            tracking_min = round(rng.uniform(0.05, 0.25), 4)
            defects.append("tracking_dropout")
        if rng.random() < DEFECT_RATES["truncated"]:
            segment_count = max(1, expected_segments - rng.choice([2, 3]))
            defects.append("truncated")
        if rng.random() < DEFECT_RATES["duration_anomaly"]:
            duration = round(duration * rng.choice([2.6, 0.32]), 1)
            defects.append("duration_anomaly")
        # Near-duplicate needs an earlier episode to copy.
        duplicate_of = None
        if episodes and rng.random() < DEFECT_RATES["near_duplicate"]:
            source = episodes[rng.randrange(len(episodes))]
            task = source["true_label"]
            # Re-derive label fields for the copied task: keep the
            # episode's own auto-label unless it was a mislabel case.
            if "mislabel" not in defects:
                auto_label = task
            demonstrator = source["demonstrator_id"]
            duration = round(source["duration_sec"] * rng.uniform(0.99, 1.01), 1)
            segment_count = source["segment_count"]
            expected_segments = source["expected_segments"]
            duplicate_of = source["episode_id"]
            defects.append("near_duplicate")

        episodes.append(
            {
                "episode_id": episode_id,
                "synthetic": True,
                "task": task,
                "true_label": task,
                "auto_label": auto_label,
                "auto_label_confidence": auto_confidence,
                "tracking_confidence": tracking_confidence,
                "tracking_min": tracking_min,
                "duration_sec": duration,
                "segment_count": segment_count,
                "expected_segments": expected_segments,
                "demonstrator_id": demonstrator,
                "capture_site_id": site,
                "duplicate_of": duplicate_of,
                "defects": sorted(set(defects)),
            }
        )
    return episodes


EPISODES = generate_episodes()
BY_ID = {e["episode_id"]: e for e in EPISODES}


def defect_truth(episodes: list[dict] | None = None) -> dict[str, list[str]]:
    """Known defect truth recorded by the generator, per episode id."""
    episodes = EPISODES if episodes is None else episodes
    return {e["episode_id"]: list(e["defects"]) for e in episodes}
