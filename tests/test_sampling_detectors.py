from ground_truth.detectors import detect_episode, evaluate_detectors, run_detectors, task_medians
from ground_truth.generator import generate_episodes
from ground_truth.sampling import build_sample, uncertainty_score


def test_sampling_deterministic_and_sized():
    episodes = generate_episodes()
    a = build_sample(episodes, sample_size=40)
    b = build_sample(episodes, sample_size=40)
    assert a == b
    assert len(a) == 40
    assert all(s["rationale"] for s in a)


def test_sampling_covers_tasks_and_sites():
    episodes = generate_episodes()
    sample = build_sample(episodes, sample_size=60)
    assert {s["task"] for s in sample} == {e["true_label"] for e in episodes}
    assert len({s["capture_site_id"] for s in sample}) >= 3
    kinds = {s["sampling_kind"] for s in sample}
    assert "uncertainty" in kinds and "stratified" in kinds


def test_uncertainty_score_range():
    for e in generate_episodes()[:20]:
        assert 0.0 <= uncertainty_score(e) <= 1.0


def _clean(**overrides):
    episode = {
        "episode_id": "T-01",
        "synthetic": True,
        "task": "make_coffee",
        "true_label": "make_coffee",
        "auto_label": "make_coffee",
        "auto_label_confidence": 0.9,
        "tracking_confidence": 0.9,
        "tracking_min": 0.8,
        "duration_sec": 180.0,
        "segment_count": 6,
        "expected_segments": 6,
        "demonstrator_id": "DEMO-01",
        "capture_site_id": "site-home-a",
        "duplicate_of": None,
        "defects": [],
    }
    episode.update(overrides)
    return episode


def _detect(episode, gold="make_coffee"):
    pool = [
        _clean(episode_id=f"C-{i:02d}", duration_sec=178.0 + i, demonstrator_id="DEMO-02")
        for i in range(10)
    ]
    pool.append(episode)
    return detect_episode(episode, pool, task_medians(pool), gold)


def test_detector_clean_episode_no_flags():
    assert _detect(_clean())["flags"] == []


def test_detector_each_defect():
    assert "mislabel" in _detect(_clean(auto_label="sort_items"))["flags"]
    assert "tracking_dropout" in _detect(_clean(tracking_confidence=0.3))["flags"]
    assert "truncated" in _detect(_clean(segment_count=2))["flags"]
    assert "duration_anomaly" in _detect(_clean(duration_sec=600.0))["flags"]


def test_detector_reasons_present():
    result = _detect(_clean(tracking_confidence=0.2))
    assert result["reasons"]["tracking_dropout"]


def test_run_and_evaluate_detectors():
    episodes = generate_episodes()
    detections = run_detectors(episodes)
    assert len(detections) == len(episodes)
    truth = {e["episode_id"]: e["defects"] for e in episodes[:30]}
    scored = evaluate_detectors(detections[:30], truth)
    assert scored["episodes_scored"] == 30
    assert 0.0 <= scored["overall"]["precision"] <= 1.0
    assert 0.0 <= scored["overall"]["recall"] <= 1.0
