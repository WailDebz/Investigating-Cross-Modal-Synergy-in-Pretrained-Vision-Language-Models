"""H3: matched frozen versus final-block-adapted CLIP comparison."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from synergy_bench.evaluation.runner import ExperimentIdentity, evaluate_model
from synergy_bench.experiment import _fusion, _missingness_metrics, _train
from synergy_bench.models.adaptation import AdaptiveCLIPClassifier
from synergy_bench.models.contracts import seeded_model_init
from synergy_bench.models.foundation import FrozenCLIP
from synergy_bench.models.fusion import EmbeddingClassifier

from .common import ClipFactory, StudyInputs, embedding_dimensions, prepare_inputs
from .report import record, write_rows


def frozen_prefix_digest(model: AdaptiveCLIPClassifier) -> str:
    hasher = hashlib.sha256()
    count = 0
    for name, parameter in model.model.named_parameters():
        if not parameter.requires_grad:
            hasher.update(name.encode("utf-8"))
            hasher.update(parameter.detach().cpu().contiguous().numpy().tobytes())
            count += 1
    if not count:
        raise ValueError("adaptation must leave a frozen encoder prefix")
    return hasher.hexdigest()


def audit_adaptation(
    model: AdaptiveCLIPClassifier,
    before: dict[str, torch.Tensor],
    prefix_before: str,
) -> dict:
    parameters = dict(model.model.named_parameters())
    if set(before) != set(model.trainable_encoder_names):
        raise ValueError("approved trainable encoder names changed")
    changed = [
        name for name, old in before.items()
        if not torch.equal(old, parameters[name].detach().cpu())
    ]
    gradients = [
        name for name in before
        if parameters[name].grad is not None and torch.count_nonzero(parameters[name].grad).item() > 0
    ]
    prefix_after = frozen_prefix_digest(model)
    if not changed or not gradients or prefix_after != prefix_before:
        raise RuntimeError("adaptation audit failed: encoder change, gradient, or frozen-prefix invariant")
    return {
        "approved_trainable_names": list(before),
        "changed_encoder_names": changed,
        "gradient_encoder_names": gradients,
        "frozen_prefix_sha256_before": prefix_before,
        "frozen_prefix_sha256_after": prefix_after,
    }


def run_adaptation(
    config_path: str | Path,
    artifacts: str | Path,
    results_path: str | Path,
    *,
    clip_factory: ClipFactory | None = None,
) -> list[dict]:
    inputs = prepare_inputs(config_path, artifacts, "H3", clip_factory=clip_factory)
    factory = clip_factory or (
        lambda checkpoint, revision: FrozenCLIP.from_pretrained(revision, checkpoint)
    )
    dimensions = embedding_dimensions(inputs.embeddings["train"])
    rows = []
    for seed in inputs.config["seeds"]:
        with seeded_model_init(seed):
            fusion = _fusion("mlp", dimensions, inputs.config["hidden_dim"], inputs.config["projection_dim"])
            frozen = EmbeddingClassifier(fusion, encoder=inputs.encoder)
        frozen_training = _train(
            frozen, inputs.embeddings["train"], inputs.embeddings["validation"],
            inputs.config["training"], seed,
        )
        identity = ExperimentIdentity(
            config_hash=inputs.config_hash,
            sample_manifest_hash=inputs.manifest_hash,
            seed=seed, family="frozen_clip", modalities=("image", "text"), head="mlp",
        )
        frozen_result = evaluate_model(
            frozen, inputs.embeddings["test"], identity, training=frozen_training,
            extraction_seconds=inputs.extraction_seconds,
            extra_metrics={
                "text_aware_oracle_accuracy": inputs.oracle_accuracy,
                "cache_hit": float(inputs.cache_hit),
                **_missingness_metrics(frozen, inputs.embeddings["test"], ("image", "text")),
            },
        )
        rows.append(record(inputs, frozen_result))

        encoder = factory(inputs.config["clip"]["checkpoint"], inputs.config["clip"]["revision"])
        if (encoder.model_id, encoder.revision) != (
            inputs.config["clip"]["checkpoint"], inputs.config["clip"]["revision"]
        ):
            raise ValueError("adapted CLIP factory returned a different checkpoint or revision")
        with seeded_model_init(seed):
            adaptive_fusion = _fusion(
                "mlp", dimensions, inputs.config["hidden_dim"], inputs.config["projection_dim"]
            )
            adapted = AdaptiveCLIPClassifier(
                encoder.model, encoder.processor, adaptive_fusion, inputs.feature_stats
            )
        before = {
            name: dict(adapted.model.named_parameters())[name].detach().cpu().clone()
            for name in adapted.trainable_encoder_names
        }
        prefix_before = frozen_prefix_digest(adapted)
        adapted_training = _train(
            adapted, inputs.raw["train"], inputs.raw["validation"],
            inputs.config.get("adapted_training", inputs.config["training"]), seed,
        )
        audit = audit_adaptation(adapted, before, prefix_before)
        adapted_identity = ExperimentIdentity(
            config_hash=inputs.config_hash,
            sample_manifest_hash=inputs.manifest_hash,
            seed=seed, family="adapted_clip", modalities=("image", "text"), head="mlp",
        )
        adapted_result = evaluate_model(
            adapted, inputs.raw["test"], adapted_identity, training=adapted_training,
            extra_metrics={
                "text_aware_oracle_accuracy": inputs.oracle_accuracy,
                **_missingness_metrics(adapted, inputs.raw["test"], ("image", "text")),
            },
        )
        rows.append(record(inputs, adapted_result, audit))
    write_rows(results_path, rows)
    return rows
