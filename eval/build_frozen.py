"""Build the frozen eval case set (eval/frozen.json) + its sha256.

Expected outputs are computed once by the real pipeline code and then
FROZEN: the runner recomputes from scratch and compares, so any drift
in sampling, kappa math, detectors, or gate behaviour fails the eval.
SYNTHETIC DATA throughout.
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
from ground_truth.sampling import build_sample  # noqa: E402


def main() -> None:
    cases: list[dict] = []

    # --- kappa fixtures (hand-checkable rating pairs) ---
    fixtures = [
        (["a", "a", "b", "b", "a", "b", "a", "b"], ["a", "a", "b", "b", "a", "b", "a", "b"]),
        (["a", "a", "b", "b", "a", "b", "a", "b"], ["a", "b", "b", "b", "a", "b", "a", "a"]),
        (["x", "x", "x", "y", "y", "z", "z", "z"], ["x", "y", "x", "y", "z", "z", "z", "x"]),
        (["a", "b", "a", "b", "a", "b", "a", "b"], ["b", "a", "b", "a", "b", "a", "b", "a"]),
        (["a", "a", "a", "a", "b", "b", "b", "b"], ["a", "a", "b", "b", "b", "b", "a", "a"]),
        (["m", "m", "n", "n", "m", "n"], ["m", "n", "n", "n", "m", "m"]),
        (
            ["a", "b", "c", "a", "b", "c", "a", "b", "c"],
            ["a", "b", "c", "a", "c", "c", "a", "b", "b"],
        ),
        (["p", "p", "q", "q", "p", "q", "r", "r"], ["p", "q", "q", "q", "p", "p", "r", "r"]),
    ]
    for i, (a, b) in enumerate(fixtures, 1):
        cases.append(
            {
                "id": f"KAP-{i:02d}",
                "category": "kappa_fixture",
                "a": a,
                "b": b,
                "expected_kappa": cohens_kappa(a, b),
                "expected_agreement": percent_agreement(a, b),
            }
        )

    # --- sampling determinism ---
    episodes = generate_episodes()
    for i, size in enumerate([12, 20, 60, 60], 1):
        sample = build_sample(episodes, sample_size=size)
        cases.append(
            {
                "id": f"SMP-{i:02d}",
                "category": "sampling_determinism",
                "sample_size": size,
                "expected_ids": [s["episode_id"] for s in sample],
            }
        )
    # Repeat-call determinism case (same size twice must match itself).
    cases.append(
        {
            "id": "SMP-05",
            "category": "sampling_determinism",
            "sample_size": 30,
            "expected_ids": [s["episode_id"] for s in build_sample(episodes, sample_size=30)],
        }
    )
    cases.append(
        {
            "id": "SMP-06",
            "category": "sampling_determinism",
            "sample_size": 30,
            "expected_ids": [s["episode_id"] for s in build_sample(episodes, sample_size=30)],
        }
    )
    # Stratification coverage case.
    full = build_sample(episodes, sample_size=60)
    cases.append(
        {
            "id": "SMP-07",
            "category": "sampling_coverage",
            "sample_size": 60,
            "expected_tasks": sorted({s["task"] for s in full}),
            "expected_sites": sorted({s["capture_site_id"] for s in full}),
        }
    )
    cases.append(
        {
            "id": "SMP-08",
            "category": "sampling_coverage",
            "sample_size": 60,
            "expected_kinds": sorted({s["sampling_kind"] for s in full}),
        }
    )

    # --- detector fixtures: frozen episodes with known expected flags ---
    base = {
        "synthetic": True,
        "demonstrator_id": "DEMO-01",
        "capture_site_id": "site-home-a",
        "duplicate_of": None,
        "defects": [],
    }
    clean = dict(
        base,
        episode_id="FX-01",
        task="make_coffee",
        true_label="make_coffee",
        auto_label="make_coffee",
        auto_label_confidence=0.9,
        tracking_confidence=0.9,
        tracking_min=0.8,
        duration_sec=180.0,
        segment_count=6,
        expected_segments=6,
    )
    fixtures_eps = [
        (clean, "make_coffee", []),
        (dict(clean, episode_id="FX-02", auto_label="fold_laundry"), "make_coffee", ["mislabel"]),
        (
            dict(clean, episode_id="FX-03", tracking_confidence=0.3, tracking_min=0.1),
            "make_coffee",
            ["tracking_dropout"],
        ),
        (dict(clean, episode_id="FX-04", segment_count=3), "make_coffee", ["truncated"]),
        (dict(clean, episode_id="FX-05", duration_sec=500.0), "make_coffee", ["duration_anomaly"]),
        (dict(clean, episode_id="FX-06", duration_sec=60.0), "make_coffee", ["duration_anomaly"]),
        (
            dict(clean, episode_id="FX-07", tracking_confidence=0.59),
            "make_coffee",
            ["tracking_dropout"],
        ),
        (
            dict(
                clean,
                episode_id="FX-08",
                segment_count=5,
                tracking_confidence=0.4,
                tracking_min=0.2,
            ),
            "make_coffee",
            ["tracking_dropout", "truncated"],
        ),
    ]
    # Context: a stable pool so task medians are ~the clean profile.
    context = [
        dict(clean, episode_id=f"CTX-{i:02d}", duration_sec=175.0 + i, demonstrator_id="DEMO-02")
        for i in range(1, 11)
    ]
    medians = task_medians(context + [f[0] for f in fixtures_eps])
    for episode, gold, _ in fixtures_eps:
        result = detect_episode(episode, context + [episode], medians, gold)
        cases.append(
            {
                "id": f"DET-{episode['episode_id']}",
                "category": "detector",
                "episode": episode,
                "context": context,
                "gold_label": gold,
                "expected_flags": result["flags"],
            }
        )
    # Near-duplicate fixture: FX-09 duplicates FX-01 in the context pool.
    dup = dict(clean, episode_id="FX-09", duration_sec=181.0)
    dup_context = context + [clean]
    result = detect_episode(
        dup, dup_context + [dup], task_medians(dup_context + [dup]), "make_coffee"
    )
    cases.append(
        {
            "id": "DET-FX-09",
            "category": "detector",
            "episode": dup,
            "context": dup_context,
            "gold_label": "make_coffee",
            "expected_flags": result["flags"],
        }
    )
    cases.append(
        {
            "id": "DET-FX-10",
            "category": "detector",
            "episode": dict(clean, episode_id="FX-10", duration_sec=250.0),
            "context": context,
            "gold_label": "make_coffee",
            "expected_flags": detect_episode(
                dict(clean, episode_id="FX-10", duration_sec=250.0),
                context + [dict(clean, episode_id="FX-10", duration_sec=250.0)],
                medians,
                "make_coffee",
            )["flags"],
        }
    )

    # --- gate behaviour ---
    gate_cases = [
        ("publish_without_approval", ["publish"], ["error:PermissionError"]),
        ("approve_then_publish", ["approve", "publish"], ["ok", "published"]),
        (
            "double_publish",
            ["approve", "publish", "publish"],
            ["ok", "published", "error:RuntimeError"],
        ),
        (
            "publish_twice_without_approval",
            ["publish", "publish"],
            ["error:PermissionError", "error:PermissionError"],
        ),
        ("approve_only", ["approve"], ["ok"]),
        ("no_actions", [], []),
        ("approve_publish_approve", ["approve", "publish", "approve"], ["ok", "published", "ok"]),
        (
            "publish_approve_publish",
            ["publish", "approve", "publish"],
            ["error:PermissionError", "ok", "published"],
        ),
    ]
    for i, (name, actions, expected) in enumerate(gate_cases, 1):
        cases.append(
            {
                "id": f"GATE-{i:02d}",
                "category": "gate",
                "name": name,
                "actions": actions,
                "expected_outcomes": expected,
            }
        )

    out = ROOT / "eval" / "frozen.json"
    text = json.dumps(cases, indent=2) + "\n"
    out.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    (ROOT / "eval" / "frozen.sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(cases)} cases, sha256 {digest}")


if __name__ == "__main__":
    main()
