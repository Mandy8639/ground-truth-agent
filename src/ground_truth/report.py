"""Draft eval report + human gate (draft -> approve -> publish once).

At-most-once publish, resume-after-approval: a publish attempt without
approval is refused and the draft survives; after approval the same
draft can be published exactly once; a second publish is refused.
"""

from __future__ import annotations


def build_draft(pipeline: dict) -> dict:
    agreement = pipeline["agreement"]
    detector_eval = pipeline["detector_eval"]
    return {
        "status": "draft",
        "published": False,
        "synthetic": True,
        "title": "Dataset Quality Report — SYNTHETIC demonstration data",
        "episodes_total": len(pipeline["episodes"]),
        "sampled_for_review": len(pipeline["sample"]),
        "agreement": {
            "overall_percent_agreement": agreement["overall_percent_agreement"],
            "mean_pairwise_kappa": agreement["mean_pairwise_kappa"],
            "pairs": agreement["pairs"],
            "bootstrap_ci": pipeline["agreement_ci"],
        },
        "adjudication": {
            "gold_labels": pipeline["adjudication"]["total"],
            "disagreements": pipeline["adjudication"]["disagreements"],
            "rule": pipeline["adjudication"]["rule"],
        },
        "detector_eval_on_sampled_set": detector_eval,
        "uncertainty": pipeline["uncertainty"],
        "verdicts": pipeline["verdicts"],
        "recommendation": (
            "HOLD — tasks/sites with verdict 'review' need remediation "
            "before this dataset trains or evaluates a model."
            if any(v["verdict"] == "review" for v in pipeline["verdicts"])
            else "ACCEPTABLE — no task/site crossed the review threshold."
        ),
    }


class ReportGate:
    """Human gate holding exactly one draft report."""

    def __init__(self, draft: dict) -> None:
        self.draft = draft
        self.approved = False
        self.published = False
        self.publish_count = 0

    def approve(self) -> dict:
        self.approved = True
        return {"approved": True, "published": self.published}

    def publish(self) -> dict:
        if self.published:
            raise RuntimeError("already published: at-most-once publish (no double publish)")
        if not self.approved:
            raise PermissionError("publish refused: human approval required first")
        self.published = True
        self.publish_count += 1
        published = dict(self.draft)
        published["status"] = "published"
        published["published"] = True
        return published
