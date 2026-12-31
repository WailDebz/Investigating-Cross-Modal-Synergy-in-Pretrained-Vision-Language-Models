from pathlib import Path

from model_fakes import FakeCLIP, FakeProcessor
from synergy_bench.models.contracts import seeded_model_init
from synergy_bench.models.foundation import FrozenCLIP


REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def fake_clip(checkpoint: str, revision: str) -> FrozenCLIP:
    with seeded_model_init(0):
        return FrozenCLIP(FakeCLIP(), FakeProcessor(), checkpoint, revision)


def study_config(tmp_path: Path, study: str) -> Path:
    (tmp_path / "data.yaml").write_text(
        """benchmark_variant: vl_matched
scenario: C
n_samples: 100
data_seed: 0
split_seed: 0
image:
  size: 16
  channels: 3
  render_chunk_size: 8
text:
  noise: 1.0
  template_set: v1
split:
  train: 0.6
  validation: 0.2
  test: 0.2
""", encoding="utf-8"
    )
    suffix = "heads: [linear, mlp, bilinear, late]" if study == "H1" else "head: mlp"
    config = tmp_path / f"{study.lower()}.yaml"
    config.write_text(
        f"""version: 1
study: {study}
data: data.yaml
clip:
  checkpoint: fake/clip
  revision: {REVISION}
seeds: [0]
batch_size: 4
sample_limits:
  train: 32
  validation: 8
  test: 8
training:
  epochs: 2
  learning_rate: 0.001
  patience: 2
hidden_dim: 8
projection_dim: 4
{suffix}
""", encoding="utf-8"
    )
    return config
