from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

from synergy_bench.data import build_dataset, make_nested_train_subsets
from synergy_bench.models.contracts import seeded_model_init
from synergy_bench.models.foundation import FrozenCLIP
from synergy_bench.models.scratch import TextVocabulary
from synergy_bench.phase2 import report_2_1, representation, sample_efficiency
from synergy_bench.phase2.common_2_1 import FrozenFeatures

from model_fakes import FakeCLIP, FakeProcessor

DATA = Path(__file__).parents[1] / "configs" / "phase1" / "data" / "vl_matched_C.yaml"
CLIP = {"checkpoint": "fake", "revision": "abc123"}


def fake_clip(revision, model_id):
    with seeded_model_init(0):
        return FrozenCLIP(FakeCLIP(), FakeProcessor(), model_id, revision)


@pytest.fixture
def configs(tmp_path):
    data = yaml.safe_load(DATA.read_text())
    data["n_samples"], data["image"]["size"] = 60, 32
    (tmp_path / "data.yaml").write_text(yaml.safe_dump(data))
    common = {
        "clip": CLIP, "seeds": [0, 1], "batch_size": 8, "hidden_dim": 8,
        "training": {"epochs": 1, "batches_per_epoch": 3, "learning_rates": [0.001, 0.01]},
    }
    probes, curves = tmp_path / "probes.yaml", tmp_path / "curves.yaml"
    probes.write_text(yaml.safe_dump({**common, "data": ["data.yaml"]}))
    curves.write_text(yaml.safe_dump(
        {**common, "data": "data.yaml", "fractions": [0.25, 1.0], "embedding_dim": 8}
    ))
    return probes, curves


def test_studies_resume_and_report_without_training(configs, tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    probes = representation.run(configs[0], artifacts, fake_clip)
    curves = sample_efficiency.run(configs[1], artifacts, fake_clip)
    assert len(probes.rows) == 2 * 2 * 2 * 2  # modalities, targets, heads, seeds
    assert len(curves.rows) == 2 * (2 * 2 + 1)  # seeds, (fractions x families + ablation)

    rows = pd.DataFrame(curves.rows)
    assert rows.sample_manifest_hash.nunique() == 1
    assert (rows.groupby(["seed", "fraction"]).subset_hash.nunique() == 1).all()

    def no_training(*args, **kwargs):
        raise AssertionError("a finished study must not train again")

    monkeypatch.setattr("synergy_bench.phase2.common_2_1.fit_binary", no_training)
    assert len(sample_efficiency.run(configs[1], artifacts, fake_clip).rows) == len(curves.rows)
    report_2_1.build(artifacts)
    assert len(list((artifacts / "figures").glob("phase2_*.pdf"))) == 2
    assert len(list((artifacts / "tables").glob("phase2_*.csv"))) == 2


def test_results_of_another_config_are_rejected(configs, tmp_path):
    representation.run(configs[0], tmp_path / "a", fake_clip)
    configs[0].write_text(configs[0].read_text().replace("hidden_dim: 8", "hidden_dim: 4"))
    with pytest.raises(ValueError, match="another config"):
        representation.run(configs[0], tmp_path / "a", fake_clip)


def test_features_are_aligned_and_scaled_on_the_training_subset_only(configs, tmp_path):
    bundle = build_dataset(tmp_path / "data.yaml")
    frozen = FrozenFeatures(bundle, CLIP, tmp_path / "a", fake_clip)
    chosen = make_nested_train_subsets(bundle.manifest, [0.5], 0)["0.5"]
    scaled = frozen.standardized(chosen)["image"]
    rows = [frozen.row[sample_id] for sample_id in chosen]
    assert torch.allclose(scaled[rows].mean(0), torch.zeros(4), atol=1e-2)

    targets = bundle.manifest.set_index("sample_id").target.to_dict()
    reversed_ids = chosen[::-1]
    batch = frozen.batches({"image": scaled}, reversed_ids, targets, len(chosen))[0]
    assert torch.equal(batch.modalities["image"], scaled[rows[::-1]])
    assert batch.targets.tolist() == [targets[sample_id] for sample_id in reversed_ids]


def test_scratch_grid_keeps_left_right_position():
    vocabulary = TextVocabulary(["maple"])
    image = torch.zeros(1, 3, 224, 224)
    image[..., 96:128, 32:64] = 1
    flat = {}
    for grid in (1, 4):
        network = sample_efficiency.scratch_model(vocabulary, 8, 8, grid).encoders["image"].network
        flat[grid] = [network[:8](x) for x in (image, image.roll(96, dims=3))]
    assert torch.allclose(*flat[1], atol=1e-5)
    assert not torch.allclose(*flat[4], atol=1e-3)
