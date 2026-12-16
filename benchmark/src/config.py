"""Benchmark configuration: a method is an encoder plus an index, or a
non-dense tool (metagraph, mmseqs).

Layout on disk (labels are directory names chosen by the caller; every
``config.json`` is the identity the directory was built or searched under and
is checked before anything is reused)::

    <index_dir>/<encoder_label>/                config.json (EncoderConfig identity),
                                                embeddings.fbin, meta.parquet, .done
    <index_dir>/<encoder_label>/<index_label>/  config.json (engine + BUILD fields), codes, .done
    <index_dir>/<label>/                        metagraph / mmseqs: config.json, ..., .done
    <results_dir>/<encoder_label>/<index_label>/<search_label>/
                                                config.json (engine + SEARCH fields + strands,
                                                num_queries, seed), mut<rate>.parquet,
                                                mut<rate>.timing.parquet, hits/mut<rate>.parquet
    <results_dir>/<label>/<search_label>/       metagraph / mmseqs results

Each index dataclass declares which of its fields change the artifact on disk
(``BUILD``) and which change only the hits (``SEARCH``). That is the only
naming logic in the codebase; engines read their own dataclass and nothing
else from here.
"""

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import ClassVar, Literal, Union

# The LOCALE checkpoint published with the paper, downloaded when a locale
# config leaves checkpoint_path unset.
#
# ckpt_id and step are pinned here rather than parsed from the file. For a local
# checkpoint both are read off the path -- the parent directory is the wandb run
# id and the digits after "checkpoint" are the step -- but a Hub download lands
# in a content-addressed cache under a blob hash, which encodes neither. Pinning
# them is what makes a downloaded checkpoint carry the same identity as the
# original run, so its config.json matches an index built from the local copy.
#
# revision is a commit sha, not a branch: a downloaded checkpoint that silently
# changes underneath a published benchmark is exactly the failure this pin
# exists to prevent.
PAPER_CHECKPOINT = {
    "repo_id": "rsynk/locale",
    "filename": "checkpoint5859.pth.tar",
    "revision": "2ab2b18f0b93bd0051e5a7d9e4e8696123cfab5a",
    "ckpt_id": "8vqiabk9",
    "step": 5859,
}

CONFIG_FILE = "config.json"
DONE_FILE = ".done"


def results_file_name(mutation_rate: float) -> str:
    """Results (and hits) file for one mutation rate: mut0.10.parquet."""
    return f"mut{mutation_rate:.2f}.parquet"


def _check_label(label: str, what: str) -> None:
    if not label or "/" in label or label in (".", "..") or label.startswith("."):
        raise ValueError(f"{what} must be a plain directory name, got {label!r}")


# --------------------------------------------------------------------------- #
# encoder
# --------------------------------------------------------------------------- #


@dataclass
class EncoderConfig:
    """How sequences become vectors. ``identity()`` is what an index directory
    is stamped with; batch_size / device / query_embed_gpus / both_strands do
    not change the vectors (both_strands is a query-time choice and lives in
    the search identity instead)."""

    name: Literal["locale", "dna2vec", "llmed", "dnaberts", "dnabert2"]
    checkpoint_path: str | None = None  # locale only; None = PAPER_CHECKPOINT
    pooling: str = "mean"
    # How a contig becomes chunks.
    #   stride: fixed max_seq_len windows every (max_seq_len - chunk_overlap) bp.
    #   lcp: the contig's LCP (locally consistent parsing) cores at lcp_level,
    #     each embedded as is whatever its length, plus the fallbacks below
    #     for what the cores leave out. Needs the `lcp` extra (src/lcp.py).
    # Under lcp the fields below keep their names but apply to the fallbacks;
    # each one says how.
    chunking: Literal["stride", "lcp"] = "stride"
    # lcp only. Each level merges the cores of the one below, so cores get
    # longer and fewer: at level 5 they run about 90-300 bp (median ~145) and
    # a contig under ~200 bp usually has none.
    lcp_level: int = 5
    # lcp only: what to do with a contig that has no cores at lcp_level.
    #   whole: embed the contig as one chunk, whatever its length.
    #   window: cut it as stride chunking would (max_seq_len, chunk_overlap,
    #     end_window_min_tail_bp), or pass it whole if it fits in max_seq_len.
    lcp_short_contig: Literal["whole", "window"] = "whole"
    # stride: window length. lcp: length of the start/end chunks and of the
    # windows over coreless contigs; cores and whole contigs are not cut to it.
    max_seq_len: int = 256
    # How a query longer than max_seq_len becomes chunks (a shorter one is
    # always a single chunk). Query-time only: not part of the index identity.
    #   split: non-overlapping max_seq_len pieces (the last may be short).
    #   whole: the query as one chunk, whatever its length.
    #   stride: max_seq_len windows every query_stride bp plus the end-aligned
    #     window, so every chunk is full length.
    #   whole+stride: both sets.
    query_chunking: Literal["split", "whole", "stride", "whole+stride"] = "split"
    query_stride: int = 32
    # stride: overlap of consecutive windows. lcp: the same, for the windows
    # over coreless contigs (lcp_short_contig: window); otherwise unused.
    chunk_overlap: int = 150
    # Contigs longer than max_seq_len are cut into strided windows that must
    # fit whole, which leaves up to (max_seq_len - chunk_overlap - 1) bp at
    # the contig's 3' end unembedded. When that uncovered tail is longer than
    # this many bp, one extra window aligned to the contig's end
    # (seq[-max_seq_len:]) is added; None never adds it (the original
    # chunking, which every index before 2026-10-13 was built with).
    #
    # lcp: cores cover a contig without gaps from the first core's start to
    # the last one's end, but leave some bp at both ends of the contig in no
    # core. When more than this many bp are uncovered at an end, one chunk
    # anchored there is added: the contig's first (or last) max_seq_len bp, or
    # the whole uncovered stretch if that is longer. None adds neither. It is
    # also the end-window threshold of the windows over coreless contigs.
    end_window_min_tail_bp: int | None = None
    # Contigs shorter than this many bp are not embedded at all (None: embed
    # everything, the original behaviour). The cutoff is applied to the
    # contig before any chunking and never changes how a longer contig is
    # chunked. It may exceed max_seq_len: contigs between the two, which
    # would have been cut into windows, are then dropped as well. An
    # accession whose contigs are all shorter keeps a zero-row entry in
    # meta.parquet. Index-side only: queries are never filtered.
    #
    # lcp: the same cutoff, applied before parsing.
    min_seq_len: int | None = None
    # Embed each distinct chunk once. A chunk (the exact string, forward
    # strand) belongs to the first accession that contains it, in the merged
    # index's accession order; later copies are not embedded, and the other
    # accessions that contain it are listed in shared.parquet (vector_id,
    # srr_id), next to meta.parquet. An accession's rows in meta.parquet are
    # then the vectors it owns.
    dedup: bool = False
    # Embed through the checkpoint's projection head (the space the
    # contrastive loss trained, of dimension model_args["dim"]) instead of
    # the pooled backbone output. locale only; refused for checkpoints
    # without a head.
    project: bool = False
    batch_size: int = 128
    # Also embed each query's reverse complement and union the two hit lists
    # before the top_k cut (dense methods only; metagraph/mmseqs already see
    # both strands).
    both_strands: bool = True
    # Embed query chunks with one encoder replica per GPU (the first
    # query_embed_gpus visible devices) instead of only on `device`. Search
    # time only; the embeddings are the same up to GPU float noise.
    query_embed_gpus: int = 1
    device: str = "cuda"

    def __post_init__(self):
        if self.name not in ("locale", "dna2vec", "llmed", "dnaberts", "dnabert2"):
            raise ValueError(
                "name expected: locale, dna2vec, llmed, dnaberts, or dnabert2. "
                f"Got = {self.name}"
            )
        if self.chunk_overlap >= self.max_seq_len:
            raise ValueError("chunk_overlap must be strictly less than max_seq_len")
        step = self.max_seq_len - self.chunk_overlap
        if self.chunking not in ("stride", "lcp"):
            raise ValueError(f"chunking expected: stride or lcp. Got = {self.chunking}")
        if self.chunking == "lcp":
            self._check_lcp()
            return
        if self.lcp_level != 5 or self.lcp_short_contig != "whole":
            # Silently ignoring them would build a stride index under a config
            # that reads as an LCP one.
            raise ValueError(
                "lcp_level and lcp_short_contig only apply with chunking: lcp"
            )
        if self.end_window_min_tail_bp is not None and not (
            0 <= self.end_window_min_tail_bp < step - 1
        ):
            # The tail is at most step - 1 bp, so a threshold of step - 1 or
            # more could never fire: refuse it rather than silently do nothing.
            raise ValueError(
                f"end_window_min_tail_bp must be in [0, {step - 1}) for "
                f"max_seq_len {self.max_seq_len} / chunk_overlap "
                f"{self.chunk_overlap}, got {self.end_window_min_tail_bp}"
            )
        if self.min_seq_len is not None and self.min_seq_len <= 0:
            raise ValueError(f"min_seq_len must be positive, got {self.min_seq_len}")

    def _check_lcp(self) -> None:
        """Field checks under chunking: lcp. The stride bound on
        end_window_min_tail_bp comes from every chunk being max_seq_len long,
        which does not hold here."""
        if self.lcp_level < 1:
            raise ValueError(f"lcp_level must be at least 1, got {self.lcp_level}")
        if self.lcp_short_contig not in ("whole", "window"):
            raise ValueError(
                f"lcp_short_contig expected: whole or window. Got = {self.lcp_short_contig}"
            )
        if self.end_window_min_tail_bp is not None and self.end_window_min_tail_bp < 0:
            raise ValueError(
                "end_window_min_tail_bp must be at least 0, "
                f"got {self.end_window_min_tail_bp}"
            )
        if self.min_seq_len is not None and self.min_seq_len <= 0:
            raise ValueError(f"min_seq_len must be positive, got {self.min_seq_len}")

    def checkpoint(self) -> tuple[str | None, int | None]:
        """(run id, step) of the checkpoint; (None, None) for pretrained encoders."""
        if self.name != "locale":
            return None, None
        if self.checkpoint_path is None:
            return PAPER_CHECKPOINT["ckpt_id"], PAPER_CHECKPOINT["step"]
        p = Path(self.checkpoint_path).resolve()
        return p.parent.name, int(p.name.split(".")[0][len("checkpoint") :])

    def identity(self) -> dict:
        ckpt, step = self.checkpoint()
        return {
            "name": self.name,
            "checkpoint": ckpt,
            "step": step,
            "pooling": self.pooling,
            "max_seq_len": self.max_seq_len,
            "chunk_overlap": self.chunk_overlap,
            # Only when set, so every index built before the option existed
            # (identical to None) keeps its config.json identity.
            **(
                {"end_window_min_tail_bp": self.end_window_min_tail_bp}
                if self.end_window_min_tail_bp is not None
                else {}
            ),
            **(
                {"min_seq_len": self.min_seq_len}
                if self.min_seq_len is not None
                else {}
            ),
            **({"project": True} if self.project else {}),
            **({"dedup": True} if self.dedup else {}),
            # Only under lcp, so every stride index keeps its identity. The
            # cores depend on the lcptools version, so that is part of it.
            **(self._lcp_identity() if self.chunking == "lcp" else {}),
        }

    def _lcp_identity(self) -> dict:
        from . import lcp  # lazy: stride configs never touch lcptools

        return {
            "chunking": "lcp",
            "lcp_level": self.lcp_level,
            "lcp_short_contig": self.lcp_short_contig,
            "lcptools": lcp.version(),
        }


# --------------------------------------------------------------------------- #
# index engines
# --------------------------------------------------------------------------- #


@dataclass
class ExactIndex:
    """Exact fp32 top-k scan over embeddings.fbin (no artifact of its own)."""

    BUILD: ClassVar[tuple[str, ...]] = ()
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["exact"] = "exact"
    top_k: int = 100


@dataclass
class ExhaustiveIndex:
    """Reference protocol: every accession scored by the max over ALL its
    vectors (streaming per-accession scan). No hits are persisted."""

    BUILD: ClassVar[tuple[str, ...]] = ()
    SEARCH: ClassVar[tuple[str, ...]] = ()
    engine: Literal["exhaustive"] = "exhaustive"


@dataclass
class RaBitQIndex:
    """1-bit RaBitQ codes (src/rabitq.py); sample_rows rows estimate the centroid."""

    BUILD: ClassVar[tuple[str, ...]] = ("sample_rows",)
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["rabitq"] = "rabitq"
    top_k: int = 100
    sample_rows: int = 2_000_000


@dataclass
class IVFPQIndex:
    """GPU IVF-PQ (cuVS, src/ivfpq_gpu.py): num_shards independent IVF-PQ
    indexes over row ranges of the fbin, lists_per_shard lists each, pq_dim x
    pq_bits codes, searched with nprobe lists per shard; the best rerank
    candidates per query chunk are re-scored exactly from the fbin (0 = PQ
    estimates only)."""

    BUILD: ClassVar[tuple[str, ...]] = (
        "pq_dim",
        "pq_bits",
        "lists_per_shard",
        "num_shards",
    )
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k", "nprobe", "rerank", "lut")
    engine: Literal["ivfpq"] = "ivfpq"
    top_k: int = 100
    pq_dim: int = 128
    pq_bits: int = 8
    lists_per_shard: int = 4096
    num_shards: int = 16
    nprobe: int = 34
    rerank: int = 0
    lut: Literal["float16", "float32"] = "float16"


@dataclass
class IVFRaBitQIndex:
    """IVF + RaBitQ (faiss, src/ivf_rabitq.py): nlist spherical k-means cells
    with nb_bits RaBitQ residual codes, nprobe cells scanned per query chunk,
    the best rerank candidates re-scored from the fbin. quantizer "hnsw" puts
    an HNSW graph over the centroids; fastscan converts the codes to faiss'
    SIMD 4-bit LUT layout at load time. Built multi-node by build_ivf.py."""

    BUILD: ClassVar[tuple[str, ...]] = ("nlist", "nb_bits", "train_rows")
    SEARCH: ClassVar[tuple[str, ...]] = (
        "top_k",
        "nprobe",
        "rerank",
        "qb",
        "quantizer",
        "fastscan",
    )
    engine: Literal["ivfrabitq"] = "ivfrabitq"
    top_k: int = 100
    nlist: int = 16384
    nb_bits: int = 1
    train_rows: int = 6_000_000
    nprobe: int = 512
    rerank: int = 300
    qb: int = 8
    quantizer: Literal["flat", "hnsw"] = "flat"
    fastscan: bool = False


@dataclass
class EpsilonNetIndex:
    BUILD: ClassVar[tuple[str, ...]] = ("epsilon",)
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["epsilonnet"] = "epsilonnet"
    epsilon: float = 0.99
    top_k: int = 100


@dataclass
class MergedEpsilonNetIndex:
    BUILD: ClassVar[tuple[str, ...]] = ("epsilon", "per_accession_epsilon")
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["merged_epsilonnet"] = "merged_epsilonnet"
    epsilon: float = 0.99
    per_accession_epsilon: float = 0.2
    top_k: int = 100


@dataclass
class RandomSampleIndex:
    BUILD: ClassVar[tuple[str, ...]] = ("compression_ratio", "seed")
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["randomsample"] = "randomsample"
    compression_ratio: float = 3.0
    seed: int = 0
    top_k: int = 100

    def __post_init__(self):
        if self.compression_ratio < 1:
            raise ValueError(
                f"compression_ratio must be >= 1, got {self.compression_ratio}"
            )


@dataclass
class PCAIndex:
    """PCA projection to pca_dim (src/pca.py), stored as dtype, then the exact
    scan over it."""

    BUILD: ClassVar[tuple[str, ...]] = ("pca_dim", "dtype")
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["pca"] = "pca"
    top_k: int = 100
    pca_dim: int = 128
    dtype: Literal["fp32", "fp16", "bf16"] = "fp32"


@dataclass
class WhitenIndex:
    """PCA whitening (src/whiten.py): centre, rotate onto the top pca_dim
    covariance eigenvectors, scale each by eigenvalue ** -alpha, renormalise;
    stored as dtype, then the exact scan over it. alpha 0 leaves the scale
    alone, 0.5 is full whitening."""

    BUILD: ClassVar[tuple[str, ...]] = ("alpha", "pca_dim", "center", "dtype")
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["whiten"] = "whiten"
    top_k: int = 100
    alpha: float = 0.5
    pca_dim: int = 256
    center: bool = True
    dtype: Literal["fp32", "fp16", "bf16"] = "fp32"

    def __post_init__(self):
        if self.alpha < 0:
            raise ValueError(f"alpha must be at least 0, got {self.alpha}")


@dataclass
class QuantizedExactIndex:
    """Exact top-k scan (ExactEngine) over a 2-byte copy of the encoder fbin
    (src/quantized_exact.py): fp16 or bf16 storage, upcast to fp32 on the
    device before the matmul, so only the stored values are rounded."""

    BUILD: ClassVar[tuple[str, ...]] = ("dtype",)
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k",)
    engine: Literal["quantized_exact"] = "quantized_exact"
    dtype: Literal["fp16", "bf16"] = "bf16"
    top_k: int = 100


@dataclass
class JasperIndex:
    """Jasper GPU Vamana graph (src/jasper_index.py; optional dependency):
    n_neighbors edges per vector (8, 16, 32 or 64) pruned with alpha, over an
    fp16 copy of the vectors, on one GPU, under L2 (unit-norm vectors only).
    Searched with a beam of beam_width (top_k <= beam_width < 1984)."""

    BUILD: ClassVar[tuple[str, ...]] = ("n_neighbors", "alpha")
    SEARCH: ClassVar[tuple[str, ...]] = ("top_k", "beam_width")
    engine: Literal["jasper"] = "jasper"
    top_k: int = 100
    n_neighbors: int = 64
    alpha: float = 1.2
    beam_width: int = 256


IndexConfig = Union[
    ExactIndex,
    ExhaustiveIndex,
    RaBitQIndex,
    IVFPQIndex,
    IVFRaBitQIndex,
    EpsilonNetIndex,
    MergedEpsilonNetIndex,
    RandomSampleIndex,
    PCAIndex,
    WhitenIndex,
    QuantizedExactIndex,
    JasperIndex,
]
INDEX_TYPES: tuple[type, ...] = (
    ExactIndex,
    ExhaustiveIndex,
    RaBitQIndex,
    IVFPQIndex,
    IVFRaBitQIndex,
    EpsilonNetIndex,
    MergedEpsilonNetIndex,
    RandomSampleIndex,
    PCAIndex,
    WhitenIndex,
    QuantizedExactIndex,
    JasperIndex,
)


def build_identity(index) -> dict:
    """Engine name + BUILD fields: what an index directory is stamped with."""
    return {"engine": index.engine, **{f: getattr(index, f) for f in index.BUILD}}


def search_fields(index) -> dict:
    return {f: getattr(index, f) for f in index.SEARCH}


# --------------------------------------------------------------------------- #
# methods
# --------------------------------------------------------------------------- #


@dataclass
class DenseMethod:
    """An encoder plus an index. The three labels name the directories the
    artifacts live in (see the module docstring); they carry identity, not
    parameters -- the parameters are in config.json and checked on load."""

    encoder: EncoderConfig
    index: IndexConfig = field(default_factory=ExactIndex)
    encoder_label: str = "locale"
    index_label: str = "exact"
    search_label: str = "default"

    def __post_init__(self):
        _check_label(self.encoder_label, "encoder_label")
        _check_label(self.index_label, "index_label")
        _check_label(self.search_label, "search_label")
        # Both read an accession's vectors as its meta.parquet rows, which
        # under dedup are only the ones it owns: exhaustive scans that range,
        # merged_epsilonnet returns an accession as its first row.
        if self.encoder.dedup and self.index.engine in (
            "exhaustive",
            "merged_epsilonnet",
        ):
            raise ValueError(
                f"model.encoder.dedup is not supported by the {self.index.engine} index"
            )

    def labels(self) -> dict[str, str | None]:
        return {
            "encoder": self.encoder_label,
            "index": self.index_label,
            "search": self.search_label,
        }

    def index_path(self, index_dir: Path) -> Path:
        """The encoder's directory: embeddings.fbin + meta.parquet."""
        return Path(index_dir) / self.encoder_label

    def engine_path(self, index_dir: Path) -> Path:
        return self.index_path(index_dir) / self.index_label

    def results_path(self, results_dir: Path) -> Path:
        return (
            Path(results_dir)
            / self.encoder_label
            / self.index_label
            / self.search_label
        )

    def index_identity(self) -> dict:
        return self.encoder.identity()

    def engine_identity(self) -> dict:
        return build_identity(self.index)

    def search_identity(self) -> dict:
        return {
            "engine": self.index.engine,
            **search_fields(self.index),
            "both_strands": self.encoder.both_strands,
            # Only when not the default, so saved identities stay valid.
            **(
                {
                    "query_chunking": self.encoder.query_chunking,
                    "query_stride": self.encoder.query_stride,
                }
                if self.encoder.query_chunking != "split"
                else {}
            ),
        }

    def __str__(self):
        return "/".join(v for v in self.labels().values() if v)


@dataclass
class MetagraphConfig:
    name: str = "metagraph"
    executable: str = "metagraph"
    k: int = 31
    # server_query accepts this many connections at once (its -p) and the
    # client splits a query batch into as many concurrent requests; 1 is the
    # original single-request protocol, where one server thread answers the
    # whole batch. Rankings are per query, so results do not change -- only
    # wall time, which is why >1 belongs under its own search_label.
    server_parallel: int = 1
    label: str = "metagraph"
    search_label: str = "default"

    def __post_init__(self):
        _check_label(self.label, "label")
        _check_label(self.search_label, "search_label")

    def labels(self) -> dict[str, str | None]:
        return {"encoder": None, "index": self.label, "search": self.search_label}

    def index_path(self, index_dir: Path) -> Path:
        return Path(index_dir) / self.label

    def results_path(self, results_dir: Path) -> Path:
        return Path(results_dir) / self.label / self.search_label

    def index_identity(self) -> dict:
        return {"engine": "metagraph", "k": self.k}

    def search_identity(self) -> dict:
        return {"engine": "metagraph", "server_parallel": self.server_parallel}

    def __str__(self):
        return f"{self.label}/{self.search_label}"


@dataclass
class MMseqs2Config:
    name: str = "mmseqs"
    executable: str = "mmseqs"
    max_seqs: int = 300
    label: str = "mmseqs"
    search_label: str = "default"

    def __post_init__(self):
        _check_label(self.label, "label")
        _check_label(self.search_label, "search_label")

    def labels(self) -> dict[str, str | None]:
        return {"encoder": None, "index": self.label, "search": self.search_label}

    def index_path(self, index_dir: Path) -> Path:
        return Path(index_dir) / self.label

    def results_path(self, results_dir: Path) -> Path:
        return Path(results_dir) / self.label / self.search_label

    def index_identity(self) -> dict:
        return {"engine": "mmseqs"}

    def search_identity(self) -> dict:
        return {"engine": "mmseqs", "max_seqs": self.max_seqs}

    def __str__(self):
        return f"{self.label}/{self.search_label}"


MethodConfig = Union[DenseMethod, MetagraphConfig, MMseqs2Config]


@dataclass
class ExperimentConfig:
    model: MethodConfig
    dataset_name: str
    # Must already hold accs.txt and queries_mut<rate>.parquet (fetch_dataset.py
    # downloads a published bundle; nothing is downloaded here).
    dataset_dir: str
    index_dir: Path
    results_dir: Path
    mutation_rate: float = 0.0
    do_timing: bool = False
    timing_runs: int = 5
    num_queries: int = 1000
    random_seed: int = 1337
    no_search: bool = False
    # This process's shard of a multi-process run and the shard count, passed
    # by the launcher (e.g. the node rank and node count of the allocation).
    # A build splits accessions shard::num_shards into shard_<shard>/; the
    # exhaustive and SHARDABLE top-k searches split across shards too.
    shard: int = 0
    num_shards: int = 1
    # all: build what is missing, then search (every shard runs to the end).
    # dedup: find the chunks that occur more than once (model.encoder.dedup)
    #   and write dedup.npz + shared.parquet for embed to read, then exit
    #   (CPU; run with the num_shards the embed will use).
    # embed: build this shard's embeddings (or the whole index when
    #   num_shards is 1) and exit, so GPU nodes are not held for the merge.
    # merge: join every shard_<r>/ into the index and mark it .done (CPU;
    #   refuses unless all num_shards shards are .done).
    # engine: build shard `shard` of the engine artifact over the merged fbin
    #   (IVF-PQ: one process per GPU, num_shards = model.index.num_shards).
    # search: search an index that is already .done.
    stage: Literal["all", "dedup", "embed", "merge", "engine", "search"] = "all"
    # Smoke-test knob: cap how many accessions enter the index so an end-to-end
    # run finishes in minutes. Leave unset for real runs — a truncated index is
    # still marked .done, so always pair this with a throwaway index_dir.
    max_accessions: int | None = None

    def __post_init__(self):
        if not 0 <= self.shard < self.num_shards:
            raise ValueError(
                f"shard {self.shard} is not in [0, num_shards={self.num_shards})"
            )
        if self.stage == "merge":
            index_path = self.model.index_path(self.index_dir)
            missing = [
                r
                for r in range(self.num_shards)
                if not (index_path / f"shard_{r}" / DONE_FILE).exists()
            ]
            if missing and not (index_path / DONE_FILE).exists():
                raise ValueError(
                    f"Refusing to merge {index_path}: shards not complete: {missing}"
                )
        self.results_dir.mkdir(exist_ok=True, parents=True)


def run_search_identity(cfg: ExperimentConfig) -> dict:
    """The method's search identity plus the query draw: what a results
    directory is stamped with. (A function, not a method: jsonargparse's CLI
    turns public methods of ExperimentConfig into subcommands.)"""
    return {
        **cfg.model.search_identity(),
        "num_queries": cfg.num_queries,
        "random_seed": cfg.random_seed,
    }


# --------------------------------------------------------------------------- #
# config.json: written on build/search, checked on load
# --------------------------------------------------------------------------- #


class ConfigMismatch(RuntimeError):
    pass


def _canonical(identity: dict) -> dict:
    return json.loads(json.dumps(identity, sort_keys=True))


def read_config(directory: Path) -> dict | None:
    p = Path(directory) / CONFIG_FILE
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def write_config(directory: Path, identity: dict) -> None:
    """Atomic write of directory/config.json (concurrent identical writers are safe)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f".{CONFIG_FILE}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(_canonical(identity), f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, directory / CONFIG_FILE)


def check_config(directory: Path, identity: dict) -> None:
    """Raise ConfigMismatch if directory/config.json exists and differs."""
    on_disk = read_config(directory)
    if on_disk is None:
        return
    want = _canonical(identity)
    if on_disk != want:
        diff = {
            k: (on_disk.get(k), want.get(k))
            for k in sorted(set(on_disk) | set(want))
            if on_disk.get(k) != want.get(k)
        }
        raise ConfigMismatch(
            f"{Path(directory) / CONFIG_FILE} was written for a different "
            f"configuration (on disk, requested): {diff}. Use another label or "
            "delete the directory."
        )


def ensure_config(directory: Path, identity: dict, artifact_present: bool) -> None:
    """Check config.json against ``identity`` or write it.

    ``artifact_present`` says whether the directory already holds the thing
    the config describes (a .done index, a results parquet); such a directory
    without config.json was not built by this code and is refused rather
    than trusted.
    """
    on_disk = read_config(directory)
    if on_disk is not None:
        check_config(directory, identity)
        return
    if artifact_present:
        raise ConfigMismatch(
            f"{directory} holds an artifact but no {CONFIG_FILE}; it was not "
            "built under this layout. Stamp it with the identity it was built "
            "under, or use another label."
        )
    write_config(directory, identity)


def dataclass_to_dict(obj) -> dict:
    """Plain dict of a config dataclass, recursing into nested ones."""
    out = {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        if hasattr(v, "__dataclass_fields__"):
            v = dataclass_to_dict(v)
        elif isinstance(v, Path):
            v = str(v)
        out[f.name] = v
    return out
