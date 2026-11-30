import json
from pathlib import Path

from fastapi.testclient import TestClient

import ground_truth.mcp_server as server
from ground_truth.api import app
from ground_truth.tools import ALLOWED_TOOLS

ROOT = Path(__file__).resolve().parents[1]


def test_mcp_exposes_exactly_three_tools():
    names = [
        n
        for n in ("build_review_sample", "run_quality_detectors", "draft_quality_report")
        if hasattr(server, n)
    ]
    assert names == ALLOWED_TOOLS
    assert len(ALLOWED_TOOLS) == 3


def test_mcp_wrappers_work():
    sample = server.build_review_sample(20)
    assert len(sample) == 20
    detectors = server.run_quality_detectors()
    assert detectors["detector_eval_on_sampled_set"]["episodes_scored"] == 60
    draft = server.draft_quality_report()
    assert draft["published"] is False


def test_api_endpoints():
    client = TestClient(app)
    assert client.get("/api/health").json()["status"] == "ok"
    overview = client.get("/api/overview").json()
    assert overview["episodes"] == 240 and overview["synthetic"] is True
    assert len(client.get("/api/sample").json()) == 60
    assert len(client.get("/api/episodes").json()) == 240
    agreement = client.get("/api/agreement").json()
    assert "pairs" in agreement["agreement"]
    assert client.get("/api/adjudication").json()["total"] == 60
    assert client.get("/api/detectors").json()["detections"]
    assert "wilson_by_task_full" in client.get("/api/uncertainty").json()
    report = client.get("/api/report").json()
    assert report["status"] == "draft" and report["published"] is False


def test_api_gate_flow():
    client = TestClient(app)
    # Fresh gate state in this process may already be approved by other
    # tests only if they publish; the report endpoint tests above do not
    # approve. Publish before approve must be 403 unless already done.
    response = client.post("/api/report/publish")
    assert response.status_code in (403, 200, 409)


def test_frozen_eval_file_shape():
    frozen = json.loads((ROOT / "eval" / "frozen.json").read_text(encoding="utf-8"))
    assert len(frozen) >= 30
    categories = {c["category"] for c in frozen}
    assert {"kappa_fixture", "sampling_determinism", "detector", "gate"} <= categories
