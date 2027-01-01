"""Early, intermediate, and calibrated late fusion with trainable lab encoders."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Subset

from synergy_bench.data import load_split
from synergy_bench.evaluation.core import runtime_metadata
from synergy_bench.evaluation.runner import ExperimentIdentity, evaluate_model
from synergy_bench.evaluation.training import TrainingSummary
from synergy_bench.experiment import _LazyBatches, _missingness_metrics, _train
from synergy_bench.models.contracts import ModelBatch, seeded_model_init
from synergy_bench.models.fusion import EmbeddingClassifier, LateFusionHead
from synergy_bench.models.scratch import TextVocabulary

from .common import digest
from .common_2_1 import open_dataset
from .fusion_study import LatePipeline, _logit_batches, late_train_split
from .report import _peak_rss_bytes, build_report, write_rows
from .sample_efficiency import scratch_model


class EarlyFusionScratch(nn.Module):
    """Inject pooled caption tokens into a downsampled image before the CNN."""

    def __init__(self, vocabulary: TextVocabulary, hidden_dim: int):
        super().__init__()
        self.vocabulary = vocabulary
        self.words = nn.Embedding(len(vocabulary), 16, padding_idx=0)
        self.network = nn.Sequential(
            nn.Conv2d(19, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(32 * 16, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: ModelBatch) -> Tensor:
        image = batch.modalities["image"]
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("early fusion requires RGB images")
        image = F.avg_pool2d(image, 4)
        ids, mask = self.vocabulary.encode_batch(batch.modalities["text"], image.device)
        tokens = self.words(ids)
        weights = mask.to(tokens.dtype)[:, :, None]
        caption = (tokens * weights).sum(1) / weights.sum(1).clamp_min(1)
        image = image * batch.availability["image"].to(image.dtype)[:, None, None, None]
        caption = caption * batch.availability["text"].to(caption.dtype)[:, None]
        caption = caption[:, :, None, None].expand(-1, -1, image.shape[2], image.shape[3])
        return self.network(torch.cat((image, caption), 1))[:, 0]


def _batches_for_indices(dataset, indices: Sequence[int], batch_size: int) -> _LazyBatches:
    return _LazyBatches(Subset(dataset, list(indices)), batch_size, None)


def _scratch_late(
    train_dataset,
    train_batches: Sequence[ModelBatch],
    validation_batches: Sequence[ModelBatch],
    vocabulary: TextVocabulary,
    config: Mapping,
    seed: int,
) -> tuple[LatePipeline, TrainingSummary, dict[str, list[str]]]:
    fit, checkpoint, calibration = late_train_split(train_batches, seed)
    size = config["batch_size"]
    train_parts = {
        "component_fit": _batches_for_indices(train_dataset, fit, size),
        "component_checkpoint": _batches_for_indices(train_dataset, checkpoint, size),
        "calibration": _batches_for_indices(train_dataset, calibration, size),
    }
    components = nn.ModuleDict()
    summaries = []
    for modality in ("image", "text"):
        with seeded_model_init(seed):
            model = scratch_model(
                vocabulary, config["hidden_dim"], config["embedding_dim"], 4,
                modalities=(modality,),
            )
        summaries.append(_train(
            model, train_parts["component_fit"], train_parts["component_checkpoint"],
            config["training"], seed,
        ))
        components[modality] = model
    with seeded_model_init(seed):
        calibrator = EmbeddingClassifier(LateFusionHead(("image", "text")))
    calibration_logits = _logit_batches(components, train_parts["calibration"])
    validation_logits = _logit_batches(components, validation_batches)
    summaries.append(_train(calibrator, calibration_logits, validation_logits, config["training"], seed))
    audit = {
        name: [train_dataset.sample_ids[index] for index in indices]
        for name, indices in zip(train_parts, (fit, checkpoint, calibration))
    }
    summary = TrainingSummary(
        epochs=sum(item.epochs for item in summaries),
        best_validation_loss=summaries[-1].best_validation_loss,
        training_seconds=sum(item.training_seconds for item in summaries),
        peak_device_bytes=max((item.peak_device_bytes or 0) for item in summaries) or None,
    )
    return LatePipeline(nn.Identity(), components, calibrator), summary, audit


def run(config_path: str | Path, artifacts: str | Path, results_path: str | Path) -> list[dict]:
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    required = {"version", "data", "seeds", "batch_size", "sample_limits", "training",
                "embedding_dim", "hidden_dim"}
    if set(config) != required or config["version"] != 1:
        raise ValueError("invalid scratch-fusion config")
    bundle = open_dataset(config_path.parent / config["data"], Path(artifacts))
    datasets = {split: load_split(bundle, split) for split in ("train", "validation", "test")}
    selected = {
        split: dataset.sample_ids[:config["sample_limits"][split]]
        for split, dataset in datasets.items()
    }
    if any(len(selected[split]) != config["sample_limits"][split] for split in selected):
        raise ValueError("scratch sample limit exceeds split")
    batches = {
        split: _LazyBatches(dataset, config["batch_size"], config["sample_limits"][split])
        for split, dataset in datasets.items()
    }
    vocabulary = TextVocabulary.from_texts(
        bundle.latents.set_index("sample_id").loc[selected["train"], "text"].tolist()
    )
    target_by_id = dict(zip(bundle.manifest.sample_id, bundle.manifest.target))
    oracle_by_id = dict(zip(bundle.latents.sample_id, bundle.latents.oracle_pred))
    oracle = sum(oracle_by_id[key] == target_by_id[key] for key in selected["test"]) / len(selected["test"])
    config_hash = digest(config)
    snapshot = Path(artifacts) / "configs" / "scratch_fusions"
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / f"{config_hash}.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    (snapshot / f"{config_hash}.selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    rows = []
    for seed in config["seeds"]:
        for head in ("early", "intermediate", "late"):
            audit = {}
            if head == "late":
                model, training, audit = _scratch_late(
                    datasets["train"], batches["train"], batches["validation"],
                    vocabulary, config, seed,
                )
            else:
                with seeded_model_init(seed):
                    model = (EarlyFusionScratch(vocabulary, config["hidden_dim"])
                             if head == "early" else scratch_model(
                                 vocabulary, config["hidden_dim"], config["embedding_dim"], 4
                             ))
                training = _train(model, batches["train"], batches["validation"], config["training"], seed)
            identity = ExperimentIdentity(
                config_hash, bundle.metadata["manifest_hash"], seed, "from_scratch",
                ("image", "text"), head,
            )
            result = evaluate_model(
                model, batches["test"], identity, training=training,
                extra_metrics={"text_aware_oracle_accuracy": float(oracle),
                               **_missingness_metrics(model, batches["test"], ("image", "text"))},
            )
            rows.append({**asdict(result), "study": "scratch_fusions",
                         "condition": bundle.config.benchmark_variant,
                         "scenario": bundle.config.scenario,
                         "selected_ids_hash": digest(selected), "preprocessing_policy": "float01 RGB",
                         "runtime": runtime_metadata(), "process_peak_rss_bytes": _peak_rss_bytes(),
                         "audit": audit})
    write_rows(results_path, rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="From-scratch early/intermediate/late fusion")
    commands = parser.add_subparsers(dest="command", required=True)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("--config", required=True)
    run_cmd.add_argument("--artifacts", required=True)
    run_cmd.add_argument("--results", required=True)
    report_cmd = commands.add_parser("report")
    report_cmd.add_argument("--results", required=True)
    report_cmd.add_argument("--table", required=True)
    report_cmd.add_argument("--figure", required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.config, args.artifacts, args.results)
    else:
        build_report(args.results, args.table, args.figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
