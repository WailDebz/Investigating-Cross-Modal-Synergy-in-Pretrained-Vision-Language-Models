from dataclasses import replace

import torch

from phase2_helpers import REVISION, fake_clip, study_config
from synergy_bench.evaluation.core import mark_missing
from synergy_bench.models.contracts import ModelBatch
from synergy_bench.phase2.common import prepare_inputs
from synergy_bench.phase2.fusion_study import fit_late, run_fusion
from synergy_bench.phase2.report import build_report, read_rows


def test_h1_heads_share_ids_and_late_calibration_uses_training_only(tmp_path):
    config = study_config(tmp_path, "H1")
    artifacts = tmp_path / "artifacts"
    raw = artifacts / "h1" / "raw.jsonl"
    rows = run_fusion(config, artifacts, raw, clip_factory=fake_clip)

    assert len(rows) == 6
    assert {(row["head"], tuple(row["modalities"])) for row in rows} == {
        ("linear", ("image", "text")), ("mlp", ("image", "text")),
        ("bilinear", ("image", "text")), ("late", ("image", "text")),
        ("linear", ("image",)), ("linear", ("text",)),
    }
    assert len({row["sample_manifest_hash"] for row in rows}) == 1
    assert len({row["selected_ids_hash"] for row in rows}) == 1
    assert all(row["revision"] == REVISION for row in rows)
    assert all(row["metrics"]["text_aware_oracle_accuracy"] >= 0 for row in rows)
    assert all("image_missing_accuracy" in row["metrics"] for row in rows[:4])
    assert all("text_missing_accuracy" in row["metrics"] for row in rows[:4])
    late = next(row for row in rows if row["head"] == "late")
    partitions = late["audit"]["late_training_ids"]
    inputs = prepare_inputs(config, artifacts, "H1", clip_factory=fake_clip)
    train_ids = set(inputs.selected_ids["train"])
    assert set().union(*(set(ids) for ids in partitions.values())) == train_ids
    assert all(set(ids).isdisjoint(inputs.selected_ids["validation"]) for ids in partitions.values())
    assert all(set(ids).isdisjoint(inputs.selected_ids["test"]) for ids in partitions.values())
    assert len(read_rows(raw)) == 6

    table, figure = artifacts / "h1" / "summary.csv", artifacts / "h1" / "accuracy.svg"
    build_report(raw, table, figure)
    assert table.is_file() and figure.is_file()


def test_late_fit_is_independent_of_test_labels_and_handles_missingness(tmp_path):
    inputs = prepare_inputs(study_config(tmp_path, "H1"), tmp_path / "artifacts", "H1",
                            clip_factory=fake_clip)
    original = fit_late(inputs, 0).model
    changed_test = [
        ModelBatch(batch.sample_ids, batch.modalities, 1 - batch.targets, batch.availability)
        for batch in inputs.embeddings["test"]
    ]
    tampered = replace(inputs, embeddings={**inputs.embeddings, "test": changed_test})
    repeated = fit_late(tampered, 0).model
    assert all(torch.equal(value, repeated.state_dict()[name])
               for name, value in original.state_dict().items())
    masked = mark_missing(inputs.embeddings["test"][0], "image",
                          torch.ones_like(inputs.embeddings["test"][0].targets, dtype=torch.bool))
    assert torch.isfinite(original(masked)).all()
