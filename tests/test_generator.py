from ground_truth.generator import EPISODE_COUNT, generate_episodes


def test_generator_deterministic():
    a = generate_episodes()
    b = generate_episodes()
    assert a == b


def test_episode_count_and_shape():
    episodes = generate_episodes()
    assert len(episodes) == EPISODE_COUNT == 240
    first = episodes[0]
    for key in (
        "episode_id",
        "true_label",
        "auto_label",
        "auto_label_confidence",
        "tracking_confidence",
        "duration_sec",
        "segment_count",
        "expected_segments",
        "demonstrator_id",
        "capture_site_id",
        "defects",
    ):
        assert key in first
    assert first["synthetic"] is True


def test_defects_injected_and_labelled():
    episodes = generate_episodes()
    all_defects = [d for e in episodes for d in e["defects"]]
    assert len(all_defects) > 20
    for defect in ("mislabel", "tracking_dropout", "truncated"):
        assert defect in all_defects
    mislabelled = [e for e in episodes if "mislabel" in e["defects"]]
    assert all(e["auto_label"] != e["true_label"] for e in mislabelled)
