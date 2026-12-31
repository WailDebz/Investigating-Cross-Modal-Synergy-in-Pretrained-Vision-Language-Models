"""Phase 2.1-A: which attributes can be read from frozen CLIP embeddings?

    python -m synergy_bench.phase2.representation configs/phase2/representation.yaml

Probe targets: ``attribute`` is what the modality shows (image: 1[obs_img > 0], text: the
caption category) and ``label`` is the XOR target, expected at chance from one modality.
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..data import load_split
from ..evaluation.runner import ExperimentIdentity
from ..models.foundation import FrozenCLIP
from ..models.fusion import EmbeddingClassifier, LinearFusionHead, MLPFusionHead
from .common_2_1 import MODALITIES, SPLITS, FrozenFeatures, ResultTable, load_config, open_dataset
from .common_2_1 import train_and_evaluate

KEYS = ("condition", "modalities", "probe_target", "head", "seed")


def run(config_path, artifacts="artifacts", clip_factory=FrozenCLIP.from_pretrained) -> ResultTable:
    config, digest = load_config(config_path)
    artifacts = Path(artifacts)
    table = ResultTable(artifacts / "results" / "phase2_probes.csv", digest, KEYS)
    heads = {
        "linear": LinearFusionHead,
        "mlp": lambda dims: MLPFusionHead(dims, hidden_dim=config["hidden_dim"]),
    }
    for data in config["data"]:
        bundle = open_dataset(Path(config_path).parent / data, artifacts)
        frozen = FrozenFeatures(bundle, config["clip"], artifacts, clip_factory)
        latents = bundle.latents.set_index("sample_id")
        label = bundle.manifest.set_index("sample_id").target
        attributes = {
            "image": (latents.obs_img > 0).astype(int), "text": latents.text_category,
        }
        ids = {split: load_split(bundle, split).sample_ids for split in SPLITS}
        features = frozen.standardized(ids["train"])
        for modality in MODALITIES:
            width = {modality: features[modality].shape[1]}
            for name, target in (("attribute", attributes[modality]), ("label", label)):
                batches = {
                    split: frozen.batches(
                        {modality: features[modality]}, ids[split], target.to_dict(), config["batch_size"]
                    )
                    for split in SPLITS
                }
                for head, make in heads.items():
                    for seed in config["seeds"]:
                        key = dict(condition=bundle.config.benchmark_variant, modalities=modality,
                                   probe_target=name, head=head, seed=seed)
                        if table.has(**key):
                            continue
                        identity = ExperimentIdentity(
                            digest, bundle.metadata["manifest_hash"], seed, "frozen_clip", (modality,), head
                        )
                        row = train_and_evaluate(
                            lambda: EmbeddingClassifier(make(width), encoder=frozen.encoder),
                            batches, config["training"], identity,
                            extraction_seconds=frozen.extraction_seconds,
                        )
                        table.add({**row, **key, "clip_revision": config["clip"]["revision"]})
    return table


if __name__ == "__main__":
    run(*sys.argv[1:])
