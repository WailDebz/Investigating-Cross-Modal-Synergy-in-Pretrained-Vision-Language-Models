"""Phase 2.1-B: H2, from-scratch versus frozen CLIP on nested training subsets.

    python -m synergy_bench.phase2.sample_efficiency configs/phase2/sample_efficiency.yaml

``from_scratch`` keeps a 4 x 4 grid of image features so that the blob position reaches
the head. ``from_scratch_gap`` is the Phase 1 encoder, whose global average pooling
discards that position; it is reported at the full training size as an ablation.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from torch import nn
from torch.utils.data import Subset

from ..data import load_split, make_nested_train_subsets
from ..evaluation.runner import ExperimentIdentity
from ..experiment import _LazyBatches, _missingness_metrics
from ..models.foundation import FrozenCLIP
from ..models.fusion import EmbeddingClassifier, MLPFusionHead
from ..models.scratch import ScratchClassifier, TextVocabulary, scratch_input_dims
from .common_2_1 import MODALITIES, SPLITS, FrozenFeatures, ResultTable, load_config, open_dataset
from .common_2_1 import train_and_evaluate

KEYS = ("family", "fraction", "seed")
GRID = 4


def scratch_model(
    vocabulary: TextVocabulary,
    hidden_dim: int,
    dim: int,
    grid: int,
    modalities: tuple[str, ...] = MODALITIES,
) -> ScratchClassifier:
    head = MLPFusionHead(scratch_input_dims(modalities, dim), hidden_dim=hidden_dim)
    model = ScratchClassifier(head, vocabulary, embedding_dim=dim)
    if grid > 1 and "image" in modalities:
        network = model.encoders["image"].network
        network[6] = nn.AdaptiveAvgPool2d(grid)
        network[8] = nn.Linear(network[8].in_features * grid**2, dim)
    return model


def run(config_path, artifacts="artifacts", clip_factory=FrozenCLIP.from_pretrained) -> ResultTable:
    config, digest = load_config(config_path)
    artifacts = Path(artifacts)
    table = ResultTable(artifacts / "results" / "phase2_sample_efficiency.csv", digest, KEYS)
    bundle = open_dataset(Path(config_path).parent / config["data"], artifacts)
    frozen = FrozenFeatures(bundle, config["clip"], artifacts, clip_factory)
    datasets = {split: load_split(bundle, split) for split in SPLITS}
    ids = {split: dataset.sample_ids for split, dataset in datasets.items()}
    targets = bundle.manifest.set_index("sample_id").target.to_dict()
    oracle = bundle.metadata["oracle"]["accuracy"]["test"]
    size, hidden = config["batch_size"], config["hidden_dim"]

    for seed in config["seeds"]:
        subsets = make_nested_train_subsets(bundle.manifest, config["fractions"], seed)
        for fraction, chosen in subsets.items():
            families = ["frozen_clip", "from_scratch"] + ["from_scratch_gap"] * (fraction == "1")
            for family in families:
                key = dict(family=family, fraction=float(fraction), seed=seed)
                if table.has(**key):
                    continue
                if family == "frozen_clip":
                    features = frozen.standardized(chosen)
                    batches = {
                        split: frozen.batches(features, chosen if split == "train" else ids[split], targets, size)
                        for split in SPLITS
                    }
                    dims = {name: values.shape[1] for name, values in features.items()}
                    build = lambda: EmbeddingClassifier(MLPFusionHead(dims, hidden), encoder=frozen.encoder)
                else:
                    position = {sample_id: row for row, sample_id in enumerate(ids["train"])}
                    subset = Subset(datasets["train"], [position[sample_id] for sample_id in chosen])
                    batches = {
                        split: _LazyBatches(subset if split == "train" else datasets[split], size, None)
                        for split in SPLITS
                    }
                    vocabulary = TextVocabulary.from_texts(
                        bundle.latents.set_index("sample_id").loc[chosen, "text"].tolist()
                    )
                    grid = GRID if family == "from_scratch" else 1
                    build = lambda: scratch_model(vocabulary, hidden, config["embedding_dim"], grid)
                identity = ExperimentIdentity(
                    digest, bundle.metadata["manifest_hash"], seed, family, MODALITIES, "mlp"
                )
                row = train_and_evaluate(
                    build, batches, config["training"], identity,
                    extra=lambda model: {
                        "oracle": oracle, **_missingness_metrics(model, batches["test"], MODALITIES)
                    },
                    extraction_seconds=frozen.extraction_seconds if family == "frozen_clip" else None,
                )
                subset_hash = hashlib.sha256("\n".join(chosen).encode()).hexdigest()
                table.add({**row, **key, "n_train": len(chosen), "subset_hash": subset_hash,
                           "clip_revision": config["clip"]["revision"]})
    return table


if __name__ == "__main__":
    run(*sys.argv[1:])
