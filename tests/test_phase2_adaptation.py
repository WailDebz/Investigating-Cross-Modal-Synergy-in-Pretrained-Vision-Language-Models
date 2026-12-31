from phase2_helpers import fake_clip, study_config
from synergy_bench.phase2.adaptation_study import run_adaptation
from synergy_bench.phase2.report import build_report, read_rows


def test_h3_matched_frozen_and_adapted_arms_audit_encoder_change(tmp_path):
    config = study_config(tmp_path, "H3")
    artifacts = tmp_path / "artifacts"
    raw = artifacts / "h3" / "raw.jsonl"
    rows = run_adaptation(config, artifacts, raw, clip_factory=fake_clip)

    assert [row["family"] for row in rows] == ["frozen_clip", "adapted_clip"]
    assert rows[0]["sample_manifest_hash"] == rows[1]["sample_manifest_hash"]
    assert rows[0]["selected_ids_hash"] == rows[1]["selected_ids_hash"]
    audit = rows[1]["audit"]
    assert audit["changed_encoder_names"]
    assert audit["gradient_encoder_names"]
    assert set(audit["changed_encoder_names"]) <= set(audit["approved_trainable_names"])
    assert audit["frozen_prefix_sha256_before"] == audit["frozen_prefix_sha256_after"]
    assert "extraction" in rows[0]["timings_seconds"]
    assert "extraction" not in rows[1]["timings_seconds"]
    assert len(read_rows(raw)) == 2
    table, figure = artifacts / "h3" / "summary.csv", artifacts / "h3" / "accuracy.svg"
    build_report(raw, table, figure)
    assert table.is_file() and figure.is_file()
