"""H1: compare predeclared fusion heads on identical frozen CLIP features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from synergy_bench.evaluation.runner import ExperimentIdentity, evaluate_model
from synergy_bench.evaluation.training import TrainingSummary, fit_binary, predict_logits
from synergy_bench.experiment import _fusion, _missingness_metrics, _train
from synergy_bench.models.contracts import ModelBatch, seeded_model_init
from synergy_bench.models.fusion import EmbeddingClassifier, LateFusionHead

from .common import ClipFactory, StudyInputs, embedding_dimensions, prepare_inputs
from .report import record, write_rows


def select_rows(batches: Sequence[ModelBatch], indices: Sequence[int], batch_size: int) -> list[ModelBatch]:
    ids = tuple(sample_id for batch in batches for sample_id in batch.sample_ids)
    modalities = {
        name: torch.cat([batch.modalities[name] for batch in batches])
        for name in ("image", "text")
    }
    targets = torch.cat([batch.targets for batch in batches])
    availability = {
        name: torch.cat([batch.availability[name] for batch in batches])
        for name in ("image", "text")
    }
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(ids):
        raise ValueError("row indices must be non-empty, unique, and in range")
    result = []
    for start in range(0, len(indices), batch_size):
        chosen = list(indices[start:start + batch_size])
        result.append(ModelBatch(
            sample_ids=tuple(ids[index] for index in chosen),
            modalities={name: values[chosen] for name, values in modalities.items()},
            targets=targets[chosen],
            availability={name: values[chosen] for name, values in availability.items()},
        ))
    return result


def late_train_split(batches: Sequence[ModelBatch], seed: int) -> tuple[list[int], list[int], list[int]]:
    """Stratified 50/25/25 split: component fit, checkpoint, calibration."""

    targets = torch.cat([batch.targets for batch in batches])
    generator = torch.Generator().manual_seed(seed)
    fit, checkpoint, calibration = [], [], []
    for label in (0, 1):
        indices = torch.where(targets == label)[0]
        if len(indices) < 4:
            raise ValueError("late fusion needs at least four training samples per class")
        shuffled = indices[torch.randperm(len(indices), generator=generator)].tolist()
        fit_end = len(shuffled) // 2
        checkpoint_end = fit_end + (len(shuffled) - fit_end) // 2
        fit.extend(shuffled[:fit_end])
        checkpoint.extend(shuffled[fit_end:checkpoint_end])
        calibration.extend(shuffled[checkpoint_end:])
    if set(fit) & set(checkpoint) or set(fit) & set(calibration) or set(checkpoint) & set(calibration):
        raise AssertionError("late-fusion training partitions overlap")
    return sorted(fit), sorted(checkpoint), sorted(calibration)


def _logit_batches(
    components: nn.ModuleDict, batches: Sequence[ModelBatch]
) -> list[ModelBatch]:
    logits = {
        name: predict_logits(components[name], batches)[0].clone()
        for name in ("image", "text")
    }
    result = []
    offset = 0
    for batch in batches:
        stop = offset + len(batch.sample_ids)
        result.append(ModelBatch(
            sample_ids=batch.sample_ids,
            modalities={name: values[offset:stop, None] for name, values in logits.items()},
            targets=batch.targets,
            availability=batch.availability,
        ))
        offset = stop
    return result


class LatePipeline(nn.Module):
    def __init__(self, encoder: nn.Module, components: nn.ModuleDict, calibrator: EmbeddingClassifier):
        super().__init__()
        self.encoder = encoder
        self.components = components
        self.calibrator = calibrator

    def forward(self, batch: ModelBatch) -> Tensor:
        component_batch = ModelBatch(
            sample_ids=batch.sample_ids, modalities=batch.modalities, targets=batch.targets,
            availability={name: torch.ones_like(mask) for name, mask in batch.availability.items()},
        )
        logits = {
            name: self.components[name](component_batch)[:, None]
            for name in ("image", "text")
        }
        return self.calibrator(ModelBatch(
            sample_ids=batch.sample_ids, modalities=logits, targets=batch.targets,
            availability=batch.availability,
        ))


@dataclass
class LateFit:
    model: LatePipeline
    training: TrainingSummary
    partitions: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]


def fit_late(inputs: StudyInputs, seed: int) -> LateFit:
    training = inputs.config["training"]
    train = inputs.embeddings["train"]
    dimensions = embedding_dimensions(train)
    fit_indices, checkpoint_indices, calibration_indices = late_train_split(train, seed)
    batch_size = inputs.config["batch_size"]
    fit_batches = select_rows(train, fit_indices, batch_size)
    checkpoint_batches = select_rows(train, checkpoint_indices, batch_size)
    calibration_batches = select_rows(train, calibration_indices, batch_size)
    components = nn.ModuleDict()
    summaries = []
    for modality in ("image", "text"):
        with seeded_model_init(seed):
            model = EmbeddingClassifier(_fusion("linear", {modality: dimensions[modality]}, 1, 1))
        summaries.append(_train(model, fit_batches, checkpoint_batches, training, seed))
        components[modality] = model
    with seeded_model_init(seed):
        calibrator = EmbeddingClassifier(LateFusionHead(("image", "text")))
    calibration_logits = _logit_batches(components, calibration_batches)
    validation_logits = _logit_batches(components, inputs.embeddings["validation"])
    summaries.append(_train(calibrator, calibration_logits, validation_logits, training, seed))
    pipeline = LatePipeline(inputs.encoder, components, calibrator)
    summary = TrainingSummary(
        epochs=sum(item.epochs for item in summaries),
        best_validation_loss=summaries[-1].best_validation_loss,
        training_seconds=sum(item.training_seconds for item in summaries),
        peak_device_bytes=max((item.peak_device_bytes or 0) for item in summaries) or None,
    )
    partitions = tuple(
        tuple(sample_id for batch in part for sample_id in batch.sample_ids)
        for part in (fit_batches, checkpoint_batches, calibration_batches)
    )
    return LateFit(pipeline, summary, partitions)


def run_fusion(
    config_path: str | Path,
    artifacts: str | Path,
    results_path: str | Path,
    *,
    clip_factory: ClipFactory | None = None,
) -> list[dict]:
    inputs = prepare_inputs(config_path, artifacts, "H1", clip_factory=clip_factory)
    dimensions = embedding_dimensions(inputs.embeddings["train"])
    rows = []
    comparisons = [
        ("linear", ("image", "text")),
        ("mlp", ("image", "text")),
        ("bilinear", ("image", "text")),
        ("late", ("image", "text")),
        ("linear", ("image",)),
        ("linear", ("text",)),
    ]
    for seed in inputs.config["seeds"]:
        for head, modalities in comparisons:
            audit = {}
            if head == "late":
                fitted = fit_late(inputs, seed)
                model, training = fitted.model, fitted.training
                audit["late_training_ids"] = {
                    name: ids for name, ids in zip(
                        ("component_fit", "component_checkpoint", "calibration"), fitted.partitions
                    )
                }
            else:
                with seeded_model_init(seed):
                    fusion = _fusion(
                        head, {name: dimensions[name] for name in modalities},
                        inputs.config["hidden_dim"], inputs.config["projection_dim"],
                    )
                    model = EmbeddingClassifier(fusion, encoder=inputs.encoder)
                training = _train(
                    model, inputs.embeddings["train"], inputs.embeddings["validation"],
                    inputs.config["training"], seed,
                )
            identity = ExperimentIdentity(
                config_hash=inputs.config_hash,
                sample_manifest_hash=inputs.manifest_hash,
                seed=seed, family="frozen_clip", modalities=modalities, head=head,
            )
            metrics = {"text_aware_oracle_accuracy": inputs.oracle_accuracy,
                       "cache_hit": float(inputs.cache_hit)}
            if len(modalities) == 2:
                metrics.update(_missingness_metrics(model, inputs.embeddings["test"], modalities))
            result = evaluate_model(
                model, inputs.embeddings["test"], identity, training=training,
                extraction_seconds=inputs.extraction_seconds, extra_metrics=metrics,
            )
            rows.append(record(inputs, result, audit))
    write_rows(results_path, rows)
    return rows
