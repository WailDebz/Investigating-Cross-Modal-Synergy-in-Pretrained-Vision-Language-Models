"""Shared, sample-aligned inputs for the Phase 2.2 studies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from torch import Tensor

from synergy_bench.data import build_dataset, load_split
from synergy_bench.data.manifest import manifest_to_csv_bytes
from synergy_bench.evaluation.cache import CacheMetadata, EmbeddingCache
from synergy_bench.evaluation.core import runtime_metadata, timed_call
from synergy_bench.evaluation.extraction import extract_to_cache
from synergy_bench.experiment import (
    _CombinedBatches,
    _batches,
    _embedding_batches,
    _embedding_code_hash,
)
from synergy_bench.models.contracts import ModelBatch
from synergy_bench.models.foundation import FrozenCLIP


ClipFactory = Callable[[str, str], FrozenCLIP]
PREPROCESSING_POLICY = "float01:no-rescale:normalized"
BASE_COMMIT = "f4dc7a2fdf922a9c81251be1ccf71347f99a8f62"


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def load_config(path: str | Path, study: str) -> tuple[dict[str, Any], str]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    common = {
        "version", "study", "data", "clip", "seeds", "batch_size", "sample_limits",
        "training", "hidden_dim", "projection_dim",
    }
    extra = {"heads"} if study == "H1" else {"head"}
    if not isinstance(config, dict) or set(config) != common | extra:
        raise ValueError(f"{study} config fields must be exactly {sorted(common | extra)}")
    if config["version"] != 1 or config["study"] != study:
        raise ValueError(f"expected {study} study config version 1")
    if not isinstance(config["data"], str) or not config["data"]:
        raise ValueError("a data config path is required")
    clip = config["clip"]
    if set(clip) != {"checkpoint", "revision"} or any(
        not isinstance(value, str) or not value or value == "main" for value in clip.values()
    ):
        raise ValueError("a pinned CLIP checkpoint and revision are required")
    seeds = config["seeds"]
    if not isinstance(seeds, list) or not seeds or any(
        isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seeds
    ) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique non-negative integers")
    limits = config["sample_limits"]
    if set(limits) != {"train", "validation", "test"} or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in limits.values()
    ):
        raise ValueError("positive train, validation, and test limits are required")
    training = config["training"]
    if set(training) != {"epochs", "learning_rate", "patience"} or any(
        isinstance(training[name], bool) or not isinstance(training[name], int) or training[name] <= 0
        for name in ("epochs", "patience")
    ) or isinstance(training["learning_rate"], bool) or not isinstance(
        training["learning_rate"], (int, float)
    ) or training["learning_rate"] <= 0:
        raise ValueError("training requires positive epochs, learning_rate, and patience")
    for field in ("batch_size", "hidden_dim", "projection_dim"):
        value = config[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if study == "H1":
        if config["heads"] != ["linear", "mlp", "bilinear", "late"]:
            raise ValueError("H1 heads must be predeclared in linear, mlp, bilinear, late order")
    elif config["head"] != "mlp":
        raise ValueError("H3 compares the same MLP head in both arms")
    return config, digest(config)


@dataclass
class StudyInputs:
    config: Mapping[str, Any]
    config_hash: str
    manifest_hash: str
    scenario: str
    selected_ids: Mapping[str, tuple[str, ...]]
    raw: Mapping[str, Sequence[ModelBatch]]
    embeddings: Mapping[str, Sequence[ModelBatch]]
    encoder: FrozenCLIP
    extraction_seconds: float
    cache_hit: bool
    oracle_accuracy: float


def prepare_inputs(
    config_path: str | Path,
    artifacts: str | Path,
    study: str,
    *,
    clip_factory: ClipFactory | None = None,
) -> StudyInputs:
    config_path = Path(config_path).resolve()
    config, config_hash = load_config(config_path, study)
    artifacts = Path(artifacts)
    data_path = (config_path.parent / config["data"]).resolve()
    bundle = build_dataset(data_path)
    raw = {
        split: _batches(load_split(bundle, split), config["batch_size"], config["sample_limits"][split])
        for split in ("train", "validation", "test")
    }
    selected_ids = {split: raw[split].sample_ids for split in raw}
    if any(len(selected_ids[split]) != config["sample_limits"][split] for split in selected_ids):
        raise ValueError("a requested sample limit exceeds its data split")
    manifest_hash = bundle.metadata["manifest_hash"]
    snapshot = artifacts / "configs" / study.lower()
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / f"{config_hash}.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (snapshot / f"{config_hash}.runtime.json").write_text(
        json.dumps({**runtime_metadata(), "phase1_base_commit": BASE_COMMIT}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifests = artifacts / "manifests" / study.lower()
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / f"{bundle.config.scenario}-{manifest_hash[:16]}.csv").write_bytes(
        manifest_to_csv_bytes(bundle.manifest)
    )
    (manifests / f"selected-{bundle.config.scenario}-{config_hash[:16]}.json").write_text(
        json.dumps(selected_ids, indent=2) + "\n", encoding="utf-8"
    )
    factory = clip_factory or (
        lambda checkpoint, revision: FrozenCLIP.from_pretrained(revision, checkpoint)
    )
    encoder = factory(config["clip"]["checkpoint"], config["clip"]["revision"])
    if (encoder.model_id, encoder.revision) != (
        config["clip"]["checkpoint"], config["clip"]["revision"]
    ):
        raise ValueError("CLIP factory returned a different checkpoint or revision")
    combined = _CombinedBatches([raw[split] for split in ("train", "validation", "test")])
    cache_identity = digest({"data": bundle.config_hash, "selected_ids": selected_ids})
    metadata = {
        modality: CacheMetadata(
            sample_manifest_hash=manifest_hash,
            checkpoint=encoder.model_id,
            revision=encoder.revision,
            preprocessing_hash=digest({"checkpoint": encoder.model_id, "revision": encoder.revision,
                                       "policy": PREPROCESSING_POLICY}),
            code_hash=_embedding_code_hash(),
            config_hash=cache_identity,
            dtype="float32",
            modality=modality,
        )
        for modality in ("image", "text")
    }
    (sample_ids, features, cache_hit), extraction_seconds = timed_call(
        extract_to_cache, encoder, combined, EmbeddingCache(artifacts / "embeddings"), metadata
    )
    expected_ids = sum((selected_ids[split] for split in ("train", "validation", "test")), ())
    if sample_ids != expected_ids:
        raise ValueError("frozen extraction changed selected sample order")
    embedded = _embedding_batches(combined, features)
    boundaries = [len(raw[split]) for split in ("train", "validation", "test")]
    first, second = boundaries[0], boundaries[0] + boundaries[1]
    target_by_id = dict(zip(bundle.manifest.sample_id, bundle.manifest.target))
    oracle_by_id = dict(zip(bundle.latents.sample_id, bundle.latents.oracle_pred))
    oracle_accuracy = sum(
        oracle_by_id[sample_id] == target_by_id[sample_id]
        for sample_id in selected_ids["test"]
    ) / len(selected_ids["test"])
    return StudyInputs(
        config, config_hash, manifest_hash, bundle.config.scenario, selected_ids, raw,
        {"train": embedded[:first], "validation": embedded[first:second], "test": embedded[second:]},
        encoder, extraction_seconds, cache_hit, float(oracle_accuracy),
    )


def embedding_dimensions(batches: Sequence[ModelBatch]) -> dict[str, int]:
    if not batches:
        raise ValueError("embedding batches are required")
    return {
        name: values.shape[1]
        for name, values in batches[0].modalities.items()
        if isinstance(values, Tensor)
    }
