from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Literal

import numpy as np
import yaml


@dataclass
class AugmentConfig:
    # Crop settings
    max_len: int = 1024
    max_seq_len: int = 1024
    min_seq_len: int = 150
    min_overlap_percent: float = 0.2
    containment_prob: float = 0.4
    overlap_prob: float = 0.6
    min_alignment_len: int = 149
    max_alignment_ratio: float = 1.0
    min_coverage: float = 0.1
    alignment_threshold: float = 0.6
    max_containment_ratio: float = 1.0
    min_read_len: int = 91
    max_read_len: int = 150

    identity_mean: float = 95
    identity_max: float = 99
    identity_stdev: float = 2.5

    # Mutation rates
    disable_mutations: bool = False
    insertion_rate: float = 0.005
    deletion_rate: float = 0.005
    substitution_rate: float = 0.02

    # Mutation lengths (geometric distribution param)
    average_insertion_length: int = 10
    average_deletion_length: int = 10

    # Substitution matrix (A, C, G, T -> probs)
    # Using a dict for easy YAML mapping, but converting to something faster usually happens in __post_init__
    substitution_matrix: Dict[str, list[float]] = field(
        default_factory=lambda: {
            "A": [0.0, 0.15, 0.77, 0.08],
            "C": [0.13, 0.00, 0.17, 0.70],
            "G": [0.70, 0.17, 0.00, 0.13],
            "T": [0.08, 0.78, 0.14, 0.00],
        }
    )

    # How each mutated position is edited: P(substitution), P(insertion),
    # P(deletion). The benchmark's mutation-simulator queries are ~82%
    # substitutions / 18% indels at every rate; the historical default is
    # indel-heavy.
    mutation_type_probs: list[float] = field(default_factory=lambda: [0.4, 0.3, 0.3])

    def __post_init__(self):
        # Validate logic immediately upon loading
        if not np.isclose(self.containment_prob + self.overlap_prob, 1.0):
            raise ValueError("Probabilities must sum to 1.0")

        if len(self.mutation_type_probs) != 3 or not np.isclose(
            sum(self.mutation_type_probs), 1.0
        ):
            raise ValueError(
                "mutation_type_probs must be [P(sub), P(ins), P(del)] summing to 1.0"
            )

        for _, probs in self.substitution_matrix.items():
            if not np.isclose(sum(probs), 1.0):
                raise ValueError("Probabilities must sum to 1.0")

        if self.min_seq_len >= self.max_seq_len:
            raise ValueError("min_seq_len must be strictly less than max_seq_len")

        # Validate overlap percent
        if not (0.0 < self.min_overlap_percent < 1.0):
            raise ValueError("min_overlap_percent must be between 0.0 and 1.0")

    @classmethod
    def from_yaml(cls, path):
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def save(self, path):
        with open(path, "w") as f:
            # vars() converts the dataclass to a dict
            yaml.dump(vars(self), f, default_flow_style=False)


@dataclass
class TrainConfig:
    dataset_path: str
    data_type: Literal["reference", "contig"] = "contig"
    num_epochs: int = 1
    # Seeds torch (model init, dataloader worker RNG for crops/mutations) and
    # the DistributedSampler permutation. Change it to measure run-to-run noise.
    seed: int = 0
    per_device_batch_size: int = 64
    schedule: Literal["cosine", "hold"] = "cosine"
    lr: float = 1e-3
    backbone_lr: float = 4e-6
    # Global grad-norm clip applied before every optimizer step; None disables.
    grad_clip_norm: float | None = 5.0
    total_samples: int | None = None
    warmup_fraction: float | None = 0.05
    warmup_samples: int | None = None
    moco_queue_size: int = 65536
    moco_momentum: float = 0.999
    moco_softmax_temp: float = 0.07
    moco_filter_queue: bool = False
    moco_filter_queue_identity_cutoff: float = 0.91
    checkpoint_dir: str | None = None
    log_dir: str = "logs"
    checkpoint_interval_samples: int = 65_536
    starting_checkpoint_path: Path | None = None
    # In-training validation: after every checkpoint save the benchmark
    # (benchmark/scripts/run_benchmark.py, this yaml) is run on this published
    # bundle and accession recall at the top-10 vectors is logged per rate.
    # See lae/training/validation.py.
    val_benchmark_repo: str = "rsynk/locale-benchmark-sra50-sampled"
    val_benchmark_config: str = "benchmark/configs/val/sra50_sampled.yaml"
    val_rates: list[float] = field(default_factory=lambda: [0.0, 0.05, 0.10])
    dim: int = 128
    pooling: str = "mean"
    # Encoder backbone id (see lae.modeling.backbones.BACKBONES). Persisted into
    # the checkpoint's model_args so the eval path reloads the matching encoder
    # and tokenizer without a second flag.
    backbone: str = "dnabert2"
    num_workers: int = 4
    sanity_test: bool = False
    containment_only: bool = False
    use_projection_head: bool = False
    smith_waterman_temperature: float = 0.1
    kl: bool = False
    hnm_num_negatives: int = (
        0  # hard negatives per query mined from queue (0 = disabled)
    )
    use_hard_negatives: bool = False
    reference_global_batch_size: int = 1024
    # Objective. "infonce" is the paper loss (LOCALE.forward). "edit_distance"
    # regresses exp(scale) * (1 - cos) of every local (query, key) and (query,
    # hard negative) pair onto the pair's exact global edit distance (edlib
    # NW, end windows included), normalized per ed_normalization; see
    # lae/training/edit_distance.py and lae/training/losses.py. Negatives are
    # then the per-rank batch only (the global keys have no strings on this
    # rank), and the MoCo queue is unsupported.
    loss: Literal["infonce", "edit_distance"] = "infonce"
    ed_normalization: Literal["max_len", "sum_len", "none"] = "max_len"
    # Additive margin on the positive (infonce only): the positive's cosine
    # enters the softmax as cos - margin, so the loss keeps pulling a positive
    # up until it clears the in-batch negatives by the margin. 0 is the plain
    # loss.
    pos_margin: float = 0.0
    # Weight of an isotropy penalty on the batch's unit-norm query embeddings:
    # d * ||cov - I/d||_F^2 (0 for an isotropic cloud), against the collapse
    # of the head onto a subspace. 0 disables it.
    iso_weight: float = 0.0
    # Save checkpoints without running the in-training benchmark.
    skip_validation: bool = False
    augment_config: AugmentConfig = field(default_factory=AugmentConfig)

    def __post_init__(self):
        if self.loss == "edit_distance" and self.moco_queue_size > 0:
            raise ValueError(
                "loss=edit_distance needs in-batch keys (moco_queue_size: 0); "
                "the queue has no edit-distance targets."
            )
