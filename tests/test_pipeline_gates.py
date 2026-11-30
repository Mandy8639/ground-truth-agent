import pytest

from ground_truth.adjudication import adjudicate
from ground_truth.annotation import annotate
from ground_truth.generator import BY_ID
from ground_truth.pipeline import run_pipeline
from ground_truth.report import ReportGate, build_draft


def test_annotator_deterministic():
    episode = BY_ID["EP-001"]
    assert annotate(episode, "ANN-A") == annotate(episode, "ANN-A")


def test_adjudication_majority_and_log():
    ratings = [
        {"episode_id": "E1", "annotator_id": "ANN-A", "label": "a", "defect_flags": ["truncated"]},
        {"episode_id": "E1", "annotator_id": "ANN-B", "label": "a", "defect_flags": []},
        {"episode_id": "E1", "annotator_id": "ANN-C", "label": "b", "defect_flags": ["truncated"]},
    ]
    result = adjudicate(ratings)
    assert result["gold"][0]["gold_label"] == "a"
    assert result["gold"][0]["gold_defects"] == ["truncated"]
    assert result["disagreements"] == 1


def test_adjudication_tie_break_highest_reliability():
    ratings = [
        {"episode_id": "E1", "annotator_id": "ANN-A", "label": "x", "defect_flags": []},
        {"episode_id": "E1", "annotator_id": "ANN-B", "label": "y", "defect_flags": []},
        {"episode_id": "E1", "annotator_id": "ANN-C", "label": "z", "defect_flags": []},
    ]
    result = adjudicate(ratings)
    assert result["gold"][0]["gold_label"] == "x"
    assert result["gold"][0]["rule"].startswith("tie-break")


def test_pipeline_end_to_end():
    p = run_pipeline()
    assert len(p["episodes"]) == 240
    assert len(p["sample"]) == 60
    assert p["adjudication"]["total"] == 60
    assert 0.0 <= p["agreement"]["overall_percent_agreement"] <= 1.0
    assert p["detector_eval"]["episodes_scored"] == 60
    assert p["uncertainty"]["wilson_by_detector_sampled"]


def test_gate_no_publish_without_approval():
    gate = ReportGate({"status": "draft", "published": False})
    with pytest.raises(PermissionError):
        gate.publish()
    assert gate.published is False


def test_gate_publish_exactly_once_after_approval():
    gate = ReportGate({"status": "draft", "published": False})
    gate.approve()
    published = gate.publish()
    assert published["published"] is True
    with pytest.raises(RuntimeError):
        gate.publish()
    assert gate.publish_count == 1


def test_draft_report_is_draft():
    draft = build_draft(run_pipeline())
    assert draft["status"] == "draft"
    assert draft["published"] is False
    assert draft["synthetic"] is True
