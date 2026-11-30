"""End-to-end ground-truth pipeline, run once and cached.

generate -> sample -> annotate -> agreement -> adjudicate -> detect ->
evaluate detectors vs known truth -> uncertainty. All computed.
"""

from __future__ import annotations

from ground_truth import agreement as agreement_mod
from ground_truth.adjudication import adjudicate
from ground_truth.annotation import annotate_sample
from ground_truth.detectors import evaluate_detectors, run_detectors
from ground_truth.generator import BY_ID, EPISODES
from ground_truth.sampling import DEFAULT_SAMPLE_SIZE, build_sample


def run_pipeline(sample_size: int = DEFAULT_SAMPLE_SIZE) -> dict:
    episodes = EPISODES
    sample = build_sample(episodes, sample_size=sample_size)
    sampled_ids = [s["episode_id"] for s in sample]
    ratings = annotate_sample(BY_ID, sample)
    labels_by_annotator: dict[str, list] = {}
    for annotator in ("ANN-A", "ANN-B", "ANN-C"):
        labels_by_annotator[annotator] = [
            r["label"] for r in ratings if r["annotator_id"] == annotator
        ]
    # Ratings are appended annotator-major per episode order? annotate_sample
    # iterates episodes outer, annotators inner, so filtering preserves
    # the sampled episode order for each annotator.
    agreement = agreement_mod.pairwise_agreement(labels_by_annotator)
    agreement_ci = agreement_mod.bootstrap_agreement_ci(labels_by_annotator)
    adjudication = adjudicate(ratings)
    gold_by_id = {g["episode_id"]: g["gold_label"] for g in adjudication["gold"]}
    detections = run_detectors(episodes, gold_by_id)
    det_by_id = {d["episode_id"]: d for d in detections}
    sampled_detections = [det_by_id[i] for i in sampled_ids]
    truth_sampled = {i: BY_ID[i]["defects"] for i in sampled_ids}
    detector_eval = evaluate_detectors(sampled_detections, truth_sampled)

    # Uncertainty: Wilson intervals for defect rates per detector (on the
    # sampled set) and per task (detector-flagged share, full dataset).
    wilson_by_detector: dict[str, dict] = {}
    for defect in (
        "mislabel",
        "tracking_dropout",
        "truncated",
        "near_duplicate",
        "duration_anomaly",
    ):
        hits = sum(1 for d in sampled_detections if defect in d["flags"])
        wilson_by_detector[defect] = agreement_mod.wilson_interval(hits, len(sampled_detections))
    wilson_by_task: dict[str, dict] = {}
    for task in sorted({e["true_label"] for e in episodes}):
        task_eps = [e for e in episodes if e["true_label"] == task]
        flagged = sum(1 for e in task_eps if det_by_id[e["episode_id"]]["flags"])
        wilson_by_task[task] = agreement_mod.wilson_interval(flagged, len(task_eps))

    # Per task / site quality verdicts from detector flag rates.
    verdicts = []
    for task in sorted({e["true_label"] for e in episodes}):
        task_eps = [e for e in episodes if e["true_label"] == task]
        flagged = sum(1 for e in task_eps if det_by_id[e["episode_id"]]["flags"])
        rate = flagged / len(task_eps) if task_eps else 0.0
        verdicts.append(
            {
                "scope": "task",
                "name": task,
                "episodes": len(task_eps),
                "flagged": flagged,
                "flag_rate": round(rate, 4),
                "verdict": "review" if rate >= 0.35 else "acceptable",
            }
        )
    for site in sorted({e["capture_site_id"] for e in episodes}):
        site_eps = [e for e in episodes if e["capture_site_id"] == site]
        flagged = sum(1 for e in site_eps if det_by_id[e["episode_id"]]["flags"])
        rate = flagged / len(site_eps) if site_eps else 0.0
        verdicts.append(
            {
                "scope": "site",
                "name": site,
                "episodes": len(site_eps),
                "flagged": flagged,
                "flag_rate": round(rate, 4),
                "verdict": "review" if rate >= 0.35 else "acceptable",
            }
        )

    return {
        "episodes": episodes,
        "sample": sample,
        "ratings": ratings,
        "agreement": agreement,
        "agreement_ci": agreement_ci,
        "adjudication": adjudication,
        "detections": detections,
        "detector_eval": detector_eval,
        "uncertainty": {
            "wilson_by_detector_sampled": wilson_by_detector,
            "wilson_by_task_full": wilson_by_task,
            "agreement_bootstrap_ci": agreement_ci,
        },
        "verdicts": verdicts,
    }


_CACHE: dict | None = None


def get_pipeline() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = run_pipeline()
    return _CACHE
