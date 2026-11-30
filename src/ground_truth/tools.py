"""Exactly three MCP tools — sample, detect, draft. Nothing else.

All three are read-only or draft-only: ``draft_quality_report`` produces
a draft behind the human gate and never publishes.
"""

from __future__ import annotations

from ground_truth.pipeline import get_pipeline
from ground_truth.report import build_draft
from ground_truth.sampling import build_sample

ALLOWED_TOOLS = ["build_review_sample", "run_quality_detectors", "draft_quality_report"]

_AUDIT: list[dict] = []


def audit_log() -> list[dict]:
    return [dict(e) for e in _AUDIT]


def note(tool: str, detail: str) -> None:
    _log(tool, detail)


def _log(tool: str, detail: str) -> None:
    _AUDIT.append({"seq": len(_AUDIT) + 1, "tool": tool, "detail": detail})


def build_review_sample(sample_size: int = 60) -> list[dict]:
    """Build the stratified + uncertainty-directed human review queue."""
    sample = build_sample(sample_size=sample_size)
    _log("build_review_sample", f"{len(sample)} episodes queued for review")
    return sample


def run_quality_detectors() -> dict:
    """Run all five data-quality detectors + score them vs known truth."""
    pipeline = get_pipeline()
    _log(
        "run_quality_detectors",
        f"detectors run on {len(pipeline['detections'])} episodes; "
        f"scored on {pipeline['detector_eval']['episodes_scored']} sampled",
    )
    return {
        "detections": pipeline["detections"],
        "detector_eval_on_sampled_set": pipeline["detector_eval"],
        "uncertainty": pipeline["uncertainty"],
    }


def draft_quality_report() -> dict:
    """Draft the dataset quality report. Draft only, never publishes."""
    draft = build_draft(get_pipeline())
    _log("draft_quality_report", "draft quality report created (not published)")
    return draft
