"""Shared steps of the Phase 2.1 studies: frozen features, validated training, result rows."""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml
from torch import Tensor

from ..data import build_dataset, load_split
from ..data.dataset import DatasetBundle
from ..evaluation.cache import CacheMetadata, EmbeddingCache
from ..evaluation.extraction import extract_to_cache
from ..evaluation.runner import ExperimentIdentity, evaluate_model
from ..evaluation.training import TrainingSummary, fit_binary
from ..experiment import _CombinedBatches, _LazyBatches
from ..models.contracts import ModelBatch, seeded_model_init
from ..models.foundation import FrozenCLIP

SPLITS = ("train", "validation", "test")
MODALITIES = ("image", "text")


def load_config(path: str | Path) -> tuple[dict[str, Any], str]:
    """YAML config and its hash."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return config, hashlib.sha256(canonical.encode()).hexdigest()


def open_dataset(path: str | Path, artifacts: Path) -> DatasetBundle:
    """Dataset bundle; ``vl_matched`` images are rendered once into ``artifacts``."""
    bundle = build_dataset(path)
    if bundle.config.benchmark_variant == "vl_matched":
        bundle = build_dataset(path, cache_dir=artifacts / "images")
    return bundle


class FrozenFeatures:
    """Cached CLIP embeddings of one dataset, addressed by sample ID."""

    def __init__(
        self, bundle: DatasetBundle, clip: Mapping[str, str], artifacts: Path,
        clip_factory: Callable[..., FrozenCLIP] = FrozenCLIP.from_pretrained,
    ) -> None:
        self.encoder = clip_factory(revision=clip["revision"], model_id=clip["checkpoint"])
        batches = _CombinedBatches([_LazyBatches(load_split(bundle, s), 32, None) for s in SPLITS])
        render = json.dumps(bundle.metadata["render"], sort_keys=True)
        metadata = {
            name: CacheMetadata(
                sample_manifest_hash=bundle.metadata["manifest_hash"],
                checkpoint=clip["checkpoint"],
                revision=clip["revision"],
                preprocessing_hash=hashlib.sha256(b"float01:no-rescale:normalized").hexdigest(),
                code_hash=hashlib.sha256(render.encode()).hexdigest(),
                config_hash=bundle.config_hash,
                dtype="float32",
                modality=name,
            )
            for name in MODALITIES
        }
        started = time.perf_counter()
        ids, self.values, self.cache_hit = extract_to_cache(
            self.encoder, batches, EmbeddingCache(artifacts / "embeddings"), metadata
        )
        timing = artifacts / "embeddings" / f"{metadata['image'].key}.seconds"
        if not self.cache_hit:
            timing.write_text(str(time.perf_counter() - started))
        self.extraction_seconds = float(timing.read_text())
        self.row = {sample_id: row for row, sample_id in enumerate(ids)}

    def standardized(self, train_ids: Sequence[str]) -> dict[str, Tensor]:
        """Embeddings scaled per dimension with the mean and deviation of ``train_ids`` only.

        CLIP embeddings of these images differ by about 0.005 per dimension; without this
        step an MLP on their concatenation stays at chance on XOR.
        """
        rows = [self.row[sample_id] for sample_id in train_ids]
        scaled = {}
        for name, values in self.values.items():
            mean, std = values[rows].mean(0), values[rows].std(0)
            scaled[name] = (values - mean) / (std + 1e-6)
        return scaled

    def batches(
        self, features: Mapping[str, Tensor], ids: Sequence[str], targets: Mapping[str, int],
        batch_size: int,
    ) -> list[ModelBatch]:
        result = []
        for start in range(0, len(ids), batch_size):
            part = tuple(ids[start : start + batch_size])
            rows = [self.row[sample_id] for sample_id in part]
            present = torch.ones(len(part), dtype=torch.bool)
            result.append(ModelBatch(
                part, {name: values[rows] for name, values in features.items()},
                torch.tensor([targets[sample_id] for sample_id in part]),
                {name: present for name in features},
            ))
        return result


def train_and_evaluate(
    build: Callable[[], torch.nn.Module], batches: Mapping[str, Sequence[ModelBatch]],
    training: Mapping[str, Any], identity: ExperimentIdentity,
    extra: Callable[[torch.nn.Module], Mapping[str, float]] = lambda model: {},
    extraction_seconds: float | None = None,
) -> dict[str, Any]:
    """Select the learning rate and epoch on validation loss, then test the winner once.

    The training batches are repeated so that every training size gets the same number
    of updates: ``epochs * batches_per_epoch``.
    """
    count = training["batches_per_epoch"]
    source = batches["train"]
    repeated = _Repeated(source, count)
    best: tuple[torch.nn.Module, TrainingSummary, float] | None = None
    seconds = 0.0
    for rate in training["learning_rates"]:
        with seeded_model_init(identity.seed):
            model = build()
            summary = fit_binary(
                model, repeated, batches["validation"], epochs=training["epochs"],
                learning_rate=rate, patience=training["epochs"], seed=identity.seed,
            )
        seconds += summary.training_seconds
        if best is None or summary.best_validation_loss < best[1].best_validation_loss:
            best = model, summary, rate
    model, summary, rate = best
    result = evaluate_model(
        model, batches["test"], identity, training=replace(summary, training_seconds=seconds),
        extraction_seconds=extraction_seconds, extra_metrics=extra(model),
    )
    return {**result.to_row(), "learning_rate": rate}


class _Repeated(Sequence[ModelBatch]):
    def __init__(self, batches: Sequence[ModelBatch], count: int) -> None:
        self.batches, self.count = batches, count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> ModelBatch:
        if not 0 <= index < self.count:
            raise IndexError(index)
        return self.batches[index % len(self.batches)]


class ResultTable:
    """CSV of raw rows, saved after every run so that an interrupted study can resume."""

    def __init__(self, path: Path, config_hash: str, keys: Sequence[str]) -> None:
        self.path, self.config_hash, self.keys = path, config_hash, list(keys)
        rows = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if len(rows) and set(rows["config_hash"]) != {config_hash}:
            raise ValueError(f"{path} was produced by another config; move it before rerunning")
        self.rows = rows.to_dict("records")

    def has(self, **key: Any) -> bool:
        return any(all(row[name] == key[name] for name in self.keys) for row in self.rows)

    def add(self, row: Mapping[str, Any]) -> None:
        self.rows.append(dict(row))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.path, index=False, lineterminator="\n")
        print({name: row[name] for name in self.keys}, f"accuracy={row['metric_accuracy']:.3f}", flush=True)
