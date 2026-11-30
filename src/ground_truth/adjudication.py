"""Adjudication: ratings -> gold labels.

Rule (stated, logged): majority vote across the 3 annotators; when all
three disagree on the label, the highest-reliability annotator (ANN-A)
breaks the tie. Defect flags use majority (>=2 of 3). Every disagreement
and its resolution is logged.
"""

from __future__ import annotations

from collections import Counter

from ground_truth.annotation import ANNOTATORS, DEFECT_TYPES

# Highest reliability first — the tie-break order.
TIE_BREAK_ORDER = sorted(ANNOTATORS, key=lambda a: -ANNOTATORS[a]["reliability"])


def adjudicate(ratings: list[dict]) -> dict:
    """Adjudicate all ratings into gold labels with a full log."""
    by_episode: dict[str, list[dict]] = {}
    for rating in ratings:
        by_episode.setdefault(rating["episode_id"], []).append(rating)
    gold = []
    log = []
    disagreements = 0
    for episode_id in sorted(by_episode):
        rows = sorted(by_episode[episode_id], key=lambda r: r["annotator_id"])
        labels = [r["label"] for r in rows]
        counts = Counter(labels)
        top_label, top_count = counts.most_common(1)[0]
        tie_broken = False
        if top_count >= 2:
            gold_label = top_label
            rule = "majority"
        else:
            tie_broken = True
            by_annotator = {r["annotator_id"]: r["label"] for r in rows}
            gold_label = next(by_annotator[a] for a in TIE_BREAK_ORDER if a in by_annotator)
            rule = "tie-break: highest-reliability annotator"
        gold_defects = []
        for defect in DEFECT_TYPES:
            votes = sum(1 for r in rows if defect in r["defect_flags"])
            if votes >= 2:
                gold_defects.append(defect)
        unanimous = len(set(labels)) == 1
        if not unanimous:
            disagreements += 1
            log.append(
                {
                    "episode_id": episode_id,
                    "labels": {r["annotator_id"]: r["label"] for r in rows},
                    "gold_label": gold_label,
                    "rule": rule,
                    "tie_broken": tie_broken,
                }
            )
        gold.append(
            {
                "episode_id": episode_id,
                "gold_label": gold_label,
                "gold_defects": sorted(gold_defects),
                "unanimous": unanimous,
                "rule": rule,
            }
        )
    return {
        "gold": gold,
        "disagreements": disagreements,
        "total": len(gold),
        "log": log,
        "rule": "majority vote; label ties broken by highest-reliability annotator (ANN-A)",
    }
