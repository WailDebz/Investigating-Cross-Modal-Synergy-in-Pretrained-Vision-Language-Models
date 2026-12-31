import dataclasses
from pathlib import Path

import numpy as np
import pytest

from synergy_bench.data import build_dataset, load_split
from synergy_bench.data.config import load_data_config
from synergy_bench.data.visual import render_visual

CONFIGS = Path(__file__).parents[1] / "configs"
VISUAL = {name: CONFIGS / "phase2" / "data" / f"{name}_C.yaml" for name in ("vl_color", "vl_orientation")}


@pytest.fixture(scope="module")
def bundles():
    return {name: build_dataset(path) for name, path in VISUAL.items()}


def test_conditions_reuse_scenario_c(bundles):
    reference = build_dataset(CONFIGS / "phase1" / "data" / "vl_matched_C.yaml")
    for name, bundle in bundles.items():
        assert bundle.manifest.sample_id[0] == f"{name}/C/0/000000"
        assert (bundle.manifest[["split", "target"]] == reference.manifest[["split", "target"]]).all().all()
        assert (bundle.latents.text == reference.latents.text).all()
        assert bundle.metadata["oracle"]["accuracy"] == reference.metadata["oracle"]["accuracy"]
    assert len({b.metadata["manifest_hash"] for b in (reference, *bundles.values())}) == 3


def test_attributes_are_balanced_and_uninformative_alone(bundles):
    bundle = bundles["vl_color"]
    label = bundle.manifest.target.to_numpy()
    for bit in (bundle.latents.obs_img > 0, bundle.latents.nuisance > 0, bundle.latents.text_category):
        assert abs(np.mean(bit) - 0.5) < 0.03
        assert abs(np.mean(bit.to_numpy() == label) - 0.5) < 0.03


def test_only_the_named_attribute_follows_the_signal():
    def image(variant, signal, other):
        return render_visual(variant, signal, other, 224, 0, 7)

    # swapping the roles of the two bits gives the same picture in the other condition
    assert np.array_equal(image("vl_color", 1, -1), image("vl_orientation", -1, 1))
    red, green = image("vl_color", -1, 1), image("vl_color", 1, 1)
    assert red[..., 0].mean() > red[..., 1].mean() and green[..., 1].mean() > green[..., 0].mean()
    left, right = image("vl_orientation", -1, 1), image("vl_orientation", 1, 1)
    assert not np.array_equal(left, right)
    assert abs(left.mean() - right.mean()) < 5


def test_items_are_deterministic_rgb_without_metadata(bundles):
    dataset = load_split(bundles["vl_orientation"], "test")
    item, again = dataset[3], dataset[3]
    assert item["image"].shape == (3, 224, 224) and 0 <= item["image"].min() and item["image"].max() <= 1
    assert (item["image"] == again["image"]).all()
    assert item["metadata"] == {}


def test_unsupported_settings_are_rejected(tmp_path):
    config = load_data_config(VISUAL["vl_color"])
    with pytest.raises(ValueError):
        build_dataset(dataclasses.replace(config, scenario="A"))
    with pytest.raises(ValueError):
        build_dataset(config, cache_dir=tmp_path)
