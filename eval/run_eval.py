"""Run the frozen eval and write eval/report.json.

Categories: kappa fixtures (agreement math), sampling determinism +
coverage, detector hits/misses on frozen episodes, gate behaviour
(no publish without approval, no double publish). Verifies the frozen
file's sha256 before running. Prints pass/fail counts.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ground_truth.agreement import cohens_kappa, percent_agreement  # noqa: E402
from ground_truth.detectors import detect_episode, task_medians  # noqa: E402
from ground_truth.generator import generate_episodes  # noqa: E402
from ground_truth.pipeline import run_pipeline  # noqa: E402
from ground_truth.report import ReportGate  # noqa: E402
from ground_truth.sampling import build_sample  # noqa: E402


def run_case(case: dict, episodes: list[dict]) -> bool:
    category = case["category"]
    if category == "kappa_fixture":
        return (
            abs(cohens_kappa(case["a"], case["b"]) - case["expected_kappa"]) < 1e-9
            and abs(percent_agreement(case["a"], case["b"]) - case["expected_agreement"]) < 1e-9
        )
    if category == "sampling_determinism":
        sample = build_sample(episodes, sample_size=case["sample_size"])
        return [s["episode_id"] for s in sample] == case["expected_ids"]
    if category == "sampling_coverage":
        sample = build_sample(episodes, sample_size=case["sample_size"])
        if "expected_tasks" in case:
            return (
                sorted({s["task"] for s in sample}) == case["expected_tasks"]
                and sorted({s["capture_site_id"] for s in sample}) == case["expected_sites"]
            )
        return sorted({s["sampling_kind"] for s in sample}) == case["expected_kinds"]
    if category == "detector":
        pool = case["context"] + [case["episode"]]
        result = detect_episode(case["episode"], pool, task_medians(pool), case["gold_label"])
        return result["flags"] == case["expected_flags"]
    if category == "gate":
        gate = ReportGate({"status": "draft", "published": False})
        outcomes = []
        for action in case["actions"]:
            if action == "approve":
                gate.approve()
                outcomes.append("ok")
            else:
                try:
                    published = gate.publish()
                    outcomes.append("published" if published["published"] else "not-published")
                except PermissionError:
                    outcomes.append("error:PermissionError")
                except RuntimeError:
                    outcomes.append("error:RuntimeError")
        return outcomes == case["expected_outcomes"]
    raise ValueError(f"unknown category: {category}")


def main() -> None:
    frozen_path = ROOT / "eval" / "frozen.json"
    text = frozen_path.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    recorded = (ROOT / "eval" / "frozen.sha256").read_text(encoding="utf-8").strip()
    assert digest == recorded, f"frozen hash mismatch: {digest} != {recorded}"
    cases = json.loads(text)
    episodes = generate_episodes()
    results = []
    per_slice: dict[str, dict[str, int]] = {}
    for case in cases:
        passed = run_case(case, episodes)
        stats = per_slice.setdefault(case["category"], {"total": 0, "passed": 0})
        stats["total"] += 1
        stats["passed"] += int(passed)
        results.append({"case_id": case["id"], "category": case["category"], "passed": passed})
    passed = sum(1 for r in results if r["passed"])
    pipeline = run_pipeline()
    report = {
        "eval": "ground-truth-agent frozen eval (synthetic, $0.00)",
        "total": len(cases),
        "passed": passed,
        "failed": len(cases) - passed,
        "slices": per_slice,
        "frozen_sha256": digest,
        "agreement": {
            "overall_percent_agreement": pipeline["agreement"]["overall_percent_agreement"],
            "mean_pairwise_kappa": pipeline["agreement"]["mean_pairwise_kappa"],
            "pairs": pipeline["agreement"]["pairs"],
            "bootstrap_ci": pipeline["agreement_ci"],
        },
        "detector_eval_on_sampled_set": pipeline["detector_eval"],
        "results": results,
    }
    out = ROOT / "eval" / "report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"eval: {passed}/{len(cases)} passed")
    for category, stats in sorted(per_slice.items()):
        print(f"  {category:22s} {stats['passed']}/{stats['total']}")
    print(f"frozen sha256: {digest}")
    print(f"wrote {out}")
    if passed != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
