"""FastAPI backend for the Ground Truth Agent.

- ``GET /api/health`` — liveness.
- ``GET /api/overview`` — dataset overview (counts, defect truth rates).
- ``GET /api/episodes`` — all synthetic episodes with detector flags.
- ``GET /api/sample`` — the human review queue with rationales.
- ``GET /api/agreement`` — agreement stats + bootstrap CI.
- ``GET /api/adjudication`` — gold labels + disagreement log.
- ``GET /api/detectors`` — detector findings + precision/recall vs truth.
- ``GET /api/uncertainty`` — Wilson intervals + agreement CI.
- ``GET /api/report`` — the DRAFT quality report (never published here).
- ``POST /api/report/approve`` — human gate: approve the draft.
- ``POST /api/report/publish`` — publish exactly once after approval.
- ``GET /api/eval`` — the frozen eval report.
- ``GET /api/audit`` — tool-call audit trail.

The dashboard (``frontend/dist``) is served at ``/`` when built.
Run: ``uvicorn ground_truth.api:app --reload``.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from ground_truth.pipeline import get_pipeline
from ground_truth.report import ReportGate, build_draft
from ground_truth.tools import audit_log, note

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="ground-truth-agent")
_GATE: ReportGate | None = None


def _gate() -> ReportGate:
    global _GATE
    if _GATE is None:
        _GATE = ReportGate(build_draft(get_pipeline()))
    return _GATE


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "agent": "ground-truth-agent", "synthetic": True}


@app.get("/api/overview")
def overview() -> dict:
    p = get_pipeline()
    episodes = p["episodes"]
    defect_counts: dict[str, int] = {}
    for e in episodes:
        for d in e["defects"]:
            defect_counts[d] = defect_counts.get(d, 0) + 1
    return {
        "synthetic": True,
        "episodes": len(episodes),
        "tasks": sorted({e["true_label"] for e in episodes}),
        "sites": sorted({e["capture_site_id"] for e in episodes}),
        "demonstrators": len({e["demonstrator_id"] for e in episodes}),
        "sampled_for_review": len(p["sample"]),
        "known_defect_counts_from_generator": defect_counts,
        "episodes_with_any_known_defect": sum(1 for e in episodes if e["defects"]),
    }


@app.get("/api/episodes")
def list_episodes() -> list[dict]:
    p = get_pipeline()
    det = {d["episode_id"]: d for d in p["detections"]}
    out = []
    for e in p["episodes"]:
        row = dict(e)
        row["detector_flags"] = det[e["episode_id"]]["flags"]
        row["detector_reasons"] = det[e["episode_id"]]["reasons"]
        out.append(row)
    return out


@app.get("/api/sample")
def sample() -> list[dict]:
    result = get_pipeline()["sample"]
    note("build_review_sample", f"{len(result)} episodes queued for review")
    return result


@app.get("/api/agreement")
def agreement() -> dict:
    p = get_pipeline()
    return {"agreement": p["agreement"], "bootstrap_ci": p["agreement_ci"]}


@app.get("/api/adjudication")
def adjudication() -> dict:
    return get_pipeline()["adjudication"]


@app.get("/api/detectors")
def detectors() -> dict:
    p = get_pipeline()
    note("run_quality_detectors", f"detectors run on {len(p['detections'])} episodes")
    return {
        "detections": p["detections"],
        "detector_eval_on_sampled_set": p["detector_eval"],
    }


@app.get("/api/uncertainty")
def uncertainty() -> dict:
    return get_pipeline()["uncertainty"]


@app.get("/api/report")
def report() -> dict:
    note("draft_quality_report", "draft quality report served (not published)")
    gate = _gate()
    draft = dict(gate.draft)
    draft["gate"] = {"approved": gate.approved, "published": gate.published}
    return draft


@app.post("/api/report/approve")
def approve_report() -> dict:
    return _gate().approve()


@app.post("/api/report/publish")
def publish_report() -> dict:
    try:
        return _gate().publish()
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/eval")
def eval_report() -> dict:
    path = ROOT / "eval" / "report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="eval report not found")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/audit")
def audit() -> list[dict]:
    return audit_log()


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="dashboard")
