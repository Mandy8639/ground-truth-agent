"""Data-quality detectors — deterministic, per-episode flags with reasons.

- label_noise:       auto-label differs from the adjudicated gold label
                     (sampled episodes only, where gold exists).
- tracking_dropout:  tracking confidence < 0.60 or tracking_min < 0.30.
- truncated:         segment_count below expected_segments.
- near_duplicate:    same task + demonstrator as an earlier episode,
                     duration within 1% and identical segment count.
- duration_anomaly:  duration outside [0.5x, 1.8x] of the task median.
"""

from __future__ import annotations

import statistics

TRACKING_THRESHOLD = 0.60
TRACKING_MIN_THRESHOLD = 0.30


def task_medians(episodes: list[dict]) -> dict[str, float]:
    by_task: dict[str, list[float]] = {}
    for e in episodes:
        by_task.setdefault(e["true_label"], []).append(e["duration_sec"])
    return {t: statistics.median(v) for t, v in by_task.items()}


def detect_episode(
    episode: dict,
    episodes: list[dict],
    medians: dict[str, float],
    gold_label: str | None = None,
) -> dict:
    flags: list[str] = []
    reasons: dict[str, str] = {}
    if gold_label is not None and episode["auto_label"] != gold_label:
        flags.append("mislabel")
        reasons["mislabel"] = (
            f"label noise: auto-label {episode['auto_label']} != gold {gold_label}"
        )
    if (
        episode["tracking_confidence"] < TRACKING_THRESHOLD
        or episode["tracking_min"] < TRACKING_MIN_THRESHOLD
    ):
        flags.append("tracking_dropout")
        reasons["tracking_dropout"] = (
            f"tracking dropout: confidence {episode['tracking_confidence']}, "
            f"min {episode['tracking_min']} "
            f"(thresholds {TRACKING_THRESHOLD}/{TRACKING_MIN_THRESHOLD})"
        )
    if episode["segment_count"] < episode["expected_segments"]:
        flags.append("truncated")
        reasons["truncated"] = (
            f"truncated: {episode['segment_count']} of "
            f"{episode['expected_segments']} expected segments"
        )
    for other in episodes:
        if other["episode_id"] >= episode["episode_id"]:
            continue
        if (
            other["true_label"] == episode["true_label"]
            and other["demonstrator_id"] == episode["demonstrator_id"]
            and other["segment_count"] == episode["segment_count"]
            and other["duration_sec"] > 0
            and abs(other["duration_sec"] - episode["duration_sec"]) / other["duration_sec"] <= 0.01
        ):
            flags.append("near_duplicate")
            reasons["near_duplicate"] = (
                f"near-duplicate of {other['episode_id']}: same task/demonstrator/segments, "
                "duration within 1%"
            )
            break
    median = medians.get(episode["true_label"])
    if median and (
        episode["duration_sec"] < 0.5 * median or episode["duration_sec"] > 1.8 * median
    ):
        flags.append("duration_anomaly")
        reasons["duration_anomaly"] = (
            f"duration anomaly: {episode['duration_sec']}s vs task median {round(median, 1)}s "
            "(outside 0.5x-1.8x band)"
        )
    return {
        "episode_id": episode["episode_id"],
        "flags": sorted(set(flags)),
        "reasons": reasons,
    }


def run_detectors(episodes: list[dict], gold_by_id: dict[str, str] | None = None) -> list[dict]:
    medians = task_medians(episodes)
    gold_by_id = gold_by_id or {}
    return [detect_episode(e, episodes, medians, gold_by_id.get(e["episode_id"])) for e in episodes]


def evaluate_detectors(detections: list[dict], truth_by_id: dict[str, list[str]]) -> dict:
    """Precision/recall per defect type + overall, vs generator truth.

    Only episodes present in ``truth_by_id`` are scored (the sampled set
    when gold/truth comparison is restricted to reviewed episodes).
    """
    defect_types = sorted(
        {d for v in truth_by_id.values() for d in v} | {f for d in detections for f in d["flags"]}
    )
    det_by_id = {d["episode_id"]: d for d in detections}
    per_type = {}
    tot_tp = tot_fp = tot_fn = 0
    for defect in defect_types:
        tp = fp = fn = 0
        for episode_id, truth in truth_by_id.items():
            predicted = defect in det_by_id.get(episode_id, {"flags": []})["flags"]
            actual = defect in truth
            if predicted and actual:
                tp += 1
            elif predicted and not actual:
                fp += 1
            elif not predicted and actual:
                fn += 1
        per_type[defect] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        }
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
    return {
        "per_type": per_type,
        "overall": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(tot_tp / (tot_tp + tot_fp), 4) if (tot_tp + tot_fp) else 0.0,
            "recall": round(tot_tp / (tot_tp + tot_fn), 4) if (tot_tp + tot_fn) else 0.0,
        },
        "episodes_scored": len(truth_by_id),
    }
