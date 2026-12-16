"""DenseIndex: chunk accessions, embed them into embeddings.fbin + meta.parquet,
embed queries, and hand the query vectors to an index engine.

Everything after "I have query vectors" is the engine's (src/engines.py):
every engine reads the encoder's fbin and returns per-chunk (scores, ids);
this class unions a query's chunks
(positions and, with both_strands, strands) into its hits frame and regroups
hits to accessions (topk_regroup). The exhaustive reference protocol is the
one non-top-k path: it scores every accession through the engine's
slot_scores.
"""

import copy
import faulthandler
import hashlib
import multiprocessing as mp
import os
import sys
import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    process,
)
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import torch
from Bio import SeqIO
from tqdm import tqdm

from .base_index import BaseIndex
from .config import DenseMethod, ExhaustiveIndex, ExperimentConfig
from .encoders import DenseEncoder, batched  # noqa: F401  (re-exported for tests)
from .engines import make_engine
from .fbin import (  # noqa: F401  (re-exported for tests)
    _create_fbin_memmap,
    _load_fbin_mmap,
)
from .topk_regroup import build_hits_frame, regroup_topk_hits

# IUPAC complement; case is preserved. Anything else (gaps, '*') maps to itself,
# which the encoders' own tokenizers already have to cope with in the forward
# strand.
_COMPLEMENT = str.maketrans(
    "ACGTUNRYSWKMBDHVacgtunryswkmbdhv", "TGCAANYRSWMKVHDBtgcaanyrswmkvhdb"
)


def reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _end_tail(seq_len: int, chunk_size: int, step_size: int) -> int:
    """bp after the last strided window of a sequence longer than chunk_size."""
    return (seq_len - chunk_size) % step_size


def _chunks_for_length(
    seq_len: int,
    chunk_size: int,
    step_size: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
) -> int:
    """Chunk count iter_chunks yields for one sequence, from its length alone.

    Mirrors its branches exactly: sequences shorter than min_seq_len (when
    set) yield nothing; sequences of at most chunk_size (including empty
    ones) pass through whole as a single chunk; longer ones go through
    chunk_sequence's stride mode, which yields
    range(0, seq_len - chunk_size + 1, step_size) chunks, plus the end-aligned
    window when the uncovered tail exceeds end_window_min_tail_bp.
    """
    if min_seq_len is not None and seq_len < min_seq_len:
        return 0
    if seq_len <= chunk_size:
        return 1
    n = (seq_len - chunk_size) // step_size + 1
    if (
        end_window_min_tail_bp is not None
        and _end_tail(seq_len, chunk_size, step_size) > end_window_min_tail_bp
    ):
        n += 1
    return n


def _stride_spans(
    seq_len: int,
    chunk_size: int,
    step_size: int,
    end_window_min_tail_bp: int | None,
) -> list[tuple[int, int]]:
    """Stride chunks of one sequence as [start, end) spans: the whole sequence
    if it fits in chunk_size, otherwise the strided windows plus the
    end-aligned one when the uncovered tail exceeds end_window_min_tail_bp."""
    if seq_len <= chunk_size:
        return [(0, seq_len)]
    spans = [
        (i, i + chunk_size) for i in range(0, seq_len - chunk_size + 1, step_size)
    ]
    if (
        end_window_min_tail_bp is not None
        and _end_tail(seq_len, chunk_size, step_size) > end_window_min_tail_bp
    ):
        spans.append((seq_len - chunk_size, seq_len))
    return spans


def _lcp_spans(
    seq: str,
    chunk_size: int,
    step_size: int,
    end_window_min_tail_bp: int | None,
    lcp_level: int,
    lcp_short_contig: str,
) -> list[tuple[int, int]]:
    """LCP chunks of one sequence as [start, end) spans.

    Every core at lcp_level is a chunk, whatever its length. Cores leave some
    bp uncovered at both ends of the sequence; when the uncovered head is
    longer than end_window_min_tail_bp, the first chunk_size bp (or the whole
    head, if longer) are added as a start chunk, and likewise the last
    chunk_size bp for the tail. A sequence so short that both would be the
    whole of it gets that chunk once. Order: start chunk, cores, end chunk.

    A sequence with no cores is one chunk (lcp_short_contig "whole") or is cut
    by the stride rule ("window").
    """
    from . import lcp  # lazy: stride indexes never touch lcptools

    n = len(seq)
    cores = lcp.cores(seq, lcp_level)
    if not cores:
        if lcp_short_contig == "whole":
            return [(0, n)]
        if lcp_short_contig == "window":
            return _stride_spans(n, chunk_size, step_size, end_window_min_tail_bp)
        raise ValueError(f"Incorrect lcp_short_contig received: {lcp_short_contig}")
    spans: list[tuple[int, int]] = []
    head = cores[0][0]
    tail = n - cores[-1][1]
    start_chunk = end_chunk = None
    if end_window_min_tail_bp is not None:
        if head > end_window_min_tail_bp:
            start_chunk = (0, min(n, max(chunk_size, head)))
        if tail > end_window_min_tail_bp:
            end_chunk = (max(0, n - max(chunk_size, tail)), n)
    if start_chunk is not None:
        spans.append(start_chunk)
    spans.extend(cores)
    if end_chunk is not None and end_chunk != start_chunk:
        spans.append(end_chunk)
    return spans


def chunk_spans(
    seq: str,
    chunk_size: int,
    chunk_overlap: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
    chunking: str = "stride",
    lcp_level: int = 5,
    lcp_short_contig: str = "whole",
) -> list[tuple[int, int]]:
    """The chunks of one contig, as [start, end) spans in fbin row order.

    This is the one place that decides a contig's chunks, for both chunking
    modes: iter_chunks slices with it, and every count of an index's rows
    (the build's pre-count, scripts replaying fbin rows) must agree with its
    length. A contig shorter than min_seq_len (when set) has none.
    """
    step_size = chunk_size - chunk_overlap
    if chunk_size <= 0:
        raise ValueError("Chunk size (c) must be greater than 0.")
    if step_size <= 0:
        raise ValueError("The overlap must be strictly less than the chunk size.")
    if min_seq_len is not None and len(seq) < min_seq_len:
        return []
    if chunking == "stride":
        return _stride_spans(len(seq), chunk_size, step_size, end_window_min_tail_bp)
    if chunking == "lcp":
        return _lcp_spans(
            seq,
            chunk_size,
            step_size,
            end_window_min_tail_bp,
            lcp_level,
            lcp_short_contig,
        )
    raise ValueError(f"Incorrect chunking received: {chunking}")


def count_chunks(
    seq: str,
    chunk_size: int,
    chunk_overlap: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
    chunking: str = "stride",
    lcp_level: int = 5,
    lcp_short_contig: str = "whole",
) -> int:
    """len(chunk_spans(...)). Stride counts from the length alone
    (_chunks_for_length, tested equal); lcp has to parse the sequence."""
    if chunking == "stride":
        return _chunks_for_length(
            len(seq),
            chunk_size,
            chunk_size - chunk_overlap,
            end_window_min_tail_bp,
            min_seq_len,
        )
    return len(
        chunk_spans(
            seq,
            chunk_size,
            chunk_overlap,
            end_window_min_tail_bp,
            min_seq_len,
            chunking,
            lcp_level,
            lcp_short_contig,
        )
    )


def _fasta_sequences(fasta_path):
    """Each record's sequence, exactly as iter_chunks sees it."""
    for record in SeqIO.parse(fasta_path, "fasta"):
        yield str(record.seq)


def _count_file_chunks(
    fasta_path: str,
    chunk_size: int,
    step_size: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
    chunking: str = "stride",
    lcp_level: int = 5,
    lcp_short_contig: str = "whole",
) -> int:
    """Count the chunks one FASTA contributes without materializing any of them.

    Stride: plain text scan instead of SeqIO: only per-record sequence lengths
    are needed, and Logan assemblies can have >10M records per file, where
    SeqRecord construction alone dominates the runtime.

    lcp: the chunks depend on the sequence, so every contig is read the way
    iter_chunks reads it and parsed with the same chunk_spans.
    """
    if chunking != "stride":
        return sum(
            count_chunks(
                seq,
                chunk_size,
                chunk_size - step_size,
                end_window_min_tail_bp,
                min_seq_len,
                chunking,
                lcp_level,
                lcp_short_contig,
            )
            for seq in _fasta_sequences(fasta_path)
        )
    total = 0
    seq_len = 0
    in_record = False
    with open(fasta_path) as f:
        for line in f:
            if line.startswith(">"):
                if in_record:
                    total += _chunks_for_length(
                        seq_len, chunk_size, step_size, end_window_min_tail_bp,
                        min_seq_len,
                    )  # fmt: skip
                in_record = True
                seq_len = 0
            else:
                seq_len += len(line.strip())
        if in_record:
            total += _chunks_for_length(
                seq_len, chunk_size, step_size, end_window_min_tail_bp, min_seq_len
            )
    return total


def count_total_chunks(
    accessions: list[Path],
    chunk_size: int,
    chunk_overlap: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
    chunking: str = "stride",
    lcp_level: int = 5,
    lcp_short_contig: str = "whole",
) -> int:
    """Parallel replacement for `sum(1 for _ in iter_chunks(...))`: arithmetic
    on contig lengths under stride, a parse of every contig under lcp."""
    step_size = chunk_size - chunk_overlap
    if step_size <= 0:
        raise ValueError("The overlap must be strictly less than the chunk size.")
    if chunking == "lcp":
        from . import lcp

        # Fail here, once, rather than in every worker.
        if not lcp.available():
            raise lcp.LcpUnavailable(lcp._hint())
    # Fork, not spawn: workers only read files (no torch/CUDA use), and fork
    # skips re-importing this module's heavy dependencies in every worker.
    num_workers = min(len(accessions), len(os.sched_getaffinity(0)))
    ctx = mp.get_context("fork")
    total = 0
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        futures = [
            executor.submit(
                _count_file_chunks,
                str(acc),
                chunk_size,
                step_size,
                end_window_min_tail_bp,
                min_seq_len,
                chunking,
                lcp_level,
                lcp_short_contig,
            )
            for acc in accessions
        ]
        for f in tqdm(
            as_completed(futures), total=len(futures), desc="Counting chunks"
        ):
            total += f.result()
    return total


def iter_chunks(
    accessions: list[Path],
    chunk_size: int,
    chunk_overlap: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
    chunking: str = "stride",
    lcp_level: int = 5,
    lcp_short_contig: str = "whole",
):
    """Yield (srr_id, sequence_chunk) for every chunk across all accessions,
    in file order: the fbin row order of a build. chunk_spans decides each
    contig's chunks; the build's pre-count must count exactly what this
    yields."""
    for accession in accessions:
        srr_id = accession.parent.stem
        for seq in _fasta_sequences(accession):
            for start, end in chunk_spans(
                seq,
                chunk_size,
                chunk_overlap,
                end_window_min_tail_bp,
                min_seq_len,
                chunking,
                lcp_level,
                lcp_short_contig,
            ):
                yield srr_id, seq[start:end]


# --------------------------------------------------------------------------- #
# dedup: embed each distinct chunk once (encoder.dedup)
# --------------------------------------------------------------------------- #

DEDUP_FILE = "dedup.npz"
SHARED_FILE = "shared.parquet"


def _hash_file_chunks(
    fasta_path: str,
    chunk_size: int,
    chunk_overlap: int,
    end_window_min_tail_bp: int | None,
    min_seq_len: int | None,
    chunking: str,
    lcp_level: int,
    lcp_short_contig: str,
) -> np.ndarray:
    """A 64-bit hash of every chunk of one FASTA, in iter_chunks order."""
    chunks = iter_chunks(
        [Path(fasta_path)],
        chunk_size,
        chunk_overlap,
        end_window_min_tail_bp,
        min_seq_len,
        chunking,
        lcp_level,
        lcp_short_contig,
    )
    digests = b"".join(
        hashlib.blake2b(chunk.encode(), digest_size=8).digest() for _, chunk in chunks
    )
    return np.frombuffer(digests, dtype="<u8")


def dedup_chunks(
    accessions: list[Path],
    chunk_size: int,
    chunk_overlap: int,
    end_window_min_tail_bp: int | None = None,
    min_seq_len: int | None = None,
    chunking: str = "stride",
    lcp_level: int = 5,
    lcp_short_contig: str = "whole",
) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    """Which chunks of ``accessions`` to embed, and who else holds them. The
    chunking arguments are iter_chunks'.

    A chunk is the exact string iter_chunks yields. Its first occurrence, in
    iter_chunks order over ``accessions``, is kept and belongs to that
    accession; every later one is dropped. Returns

        keep    bool, one per chunk in iter_chunks order: embed it or not.
                The kept chunks, in order, are the rows of the fbin.
        counts  int64, one per accession: how many chunks it has before
                dedup, so a build of some of the accessions can find its
                part of keep.
        shared  (vector_id, srr_id): fbin row and an accession, other than
                the row's owner, that also contains the chunk. One row per
                pair, by vector_id then accession order.

    Chunks are compared by a 64-bit hash, so two different chunks are merged
    with probability about n^2 / 2^65 over n chunks (3e-4 at 1e8).
    """
    if chunking == "lcp":
        from . import lcp

        # Fail here, once, rather than in every worker.
        if not lcp.available():
            raise lcp.LcpUnavailable(lcp._hint())
    # Fork, not spawn: see count_total_chunks.
    num_workers = max(1, min(len(accessions), len(os.sched_getaffinity(0))))
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as executor:
        futures = [
            executor.submit(
                _hash_file_chunks,
                str(acc),
                chunk_size,
                chunk_overlap,
                end_window_min_tail_bp,
                min_seq_len,
                chunking,
                lcp_level,
                lcp_short_contig,
            )
            for acc in accessions
        ]
        # Collected in accession order, not completion order.
        per_file = [
            f.result()
            for f in tqdm(futures, total=len(futures), desc="Hashing chunks")
        ]
    counts = np.array([len(h) for h in per_file], dtype=np.int64)
    hashes = np.concatenate(per_file) if per_file else np.empty(0, dtype="<u8")
    del per_file
    acc = np.repeat(np.arange(len(accessions)), counts)

    _, first, inverse = np.unique(hashes, return_index=True, return_inverse=True)
    keep = np.zeros(len(hashes), dtype=bool)
    keep[first] = True
    src = first[inverse]  # each chunk's first occurrence
    row = np.cumsum(keep) - 1  # fbin row of a kept chunk
    extra = acc != acc[src]  # held by an accession that does not own it
    n_acc = max(len(accessions), 1)
    pairs = np.unique(row[src[extra]] * n_acc + acc[extra])
    names = np.array([a.parent.stem for a in accessions], dtype=object)
    shared = pl.DataFrame(
        {
            "vector_id": pl.Series(pairs // n_acc, dtype=pl.Int64),
            "srr_id": pl.Series(names[pairs % n_acc].tolist(), dtype=pl.String),
        }
    )
    return keep, counts, shared


def dedup_order(accessions: list[Path], num_shards: int) -> list[Path]:
    """The accession order of the finished index, which is the order dedup
    runs over: shard r embeds accessions[r::num_shards] and merge_shards joins
    the shards by rank. With one shard this is ``accessions``."""
    return [a for r in range(num_shards) for a in accessions[r::num_shards]]


def shard_keep(
    keep: np.ndarray, counts: np.ndarray, shard: int, num_shards: int
) -> np.ndarray:
    """Shard ``shard``'s part of ``keep``, for a keep and counts computed over
    dedup_order: the mask of the chunks of accessions[shard::num_shards]."""
    sizes = [len(range(r, len(counts), num_shards)) for r in range(num_shards)]
    first = sum(sizes[:shard])
    bounds = np.concatenate([[0], np.cumsum(counts)])
    return keep[bounds[first] : bounds[first + sizes[shard]]]


def save_dedup(
    index_path: Path,
    accessions: list[Path],
    keep: np.ndarray,
    counts: np.ndarray,
    shared: pl.DataFrame,
) -> None:
    """Write dedup_chunks' result for ``accessions`` under index_path:
    shared.parquet, which search reads, and dedup.npz (keep, counts and the
    accession order they are for), which only the build reads."""
    index_path.mkdir(parents=True, exist_ok=True)
    shared.write_parquet(index_path / SHARED_FILE)
    # Renamed into place last, so a dedup.npz always has its shared.parquet.
    tmp = index_path / f".dedup.{os.getpid()}.npz"
    srr_ids = np.array([a.parent.stem for a in accessions], dtype=np.str_)
    np.savez(tmp, keep=keep, counts=counts, srr_ids=srr_ids)
    os.replace(tmp, index_path / DEDUP_FILE)


def load_dedup(
    index_path: Path, accessions: list[Path]
) -> tuple[np.ndarray, np.ndarray] | None:
    """(keep, counts) from index_path/dedup.npz, or None if there is none.

    The mask is only right for the accession order it was computed over, so a
    file written for any other order (a different num_shards or
    max_accessions) is refused.
    """
    path = index_path / DEDUP_FILE
    if not path.exists():
        return None
    with np.load(path) as f:
        keep, counts, srr_ids = f["keep"], f["counts"], f["srr_ids"]
    if srr_ids.tolist() != [a.parent.stem for a in accessions]:
        raise ValueError(
            f"{path} was written for a different accession list or order "
            "(num_shards or max_accessions changed?). Delete it and "
            f"{index_path / SHARED_FILE}, then run stage dedup again."
        )
    return keep, counts


def complete_meta_rows(rows: list[dict], srr_ids: list[str]) -> list[dict]:
    """meta.parquet rows for every accession in ``srr_ids`` order.

    ``rows`` are the (srr_id, start_row, num_rows) entries a build recorded,
    one per accession that contributed at least one vector, in build order.
    An accession that contributed none (every contig below min_seq_len) gets
    a zero-row entry at the offset where its vectors would have started, so
    the accession list stays equal to accs.txt and the offsets stay
    contiguous (an empty range: start_row equals the next accession's).
    """
    present = {r["srr_id"]: r for r in rows}
    if len(present) != len(rows):
        raise ValueError("duplicate accession in build rows")
    unknown = present.keys() - set(srr_ids)
    if unknown:
        raise ValueError(f"build rows name accessions not in the list: {unknown}")
    out: list[dict] = []
    offset = 0
    for srr_id in srr_ids:
        r = present.get(srr_id)
        if r is None:
            out.append({"srr_id": srr_id, "start_row": offset, "num_rows": 0})
            continue
        if r["start_row"] != offset:
            raise ValueError(
                f"{srr_id} starts at row {r['start_row']}, expected {offset}: "
                "build rows are not in accession order"
            )
        out.append(dict(r))
        offset = r["start_row"] + r["num_rows"]
    return out


# Global variable to hold the model instance per worker process
_worker_encoder = None


def _init_worker(encoder_cfg, gpu_queue):
    """Initializes the model once per worker process on a specific GPU."""
    global _worker_encoder
    faulthandler.enable(file=sys.stderr)  # dump traceback on SIGSEGV/SIGFPE/etc.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device_id = gpu_queue.get()

    local_cfg = copy.copy(encoder_cfg)
    local_cfg.device = f"cuda:{device_id}"

    # Initialize and keep in memory
    _worker_encoder = DenseEncoder(local_cfg)


def _encode_length_sorted(encoder, sequences: list[str]) -> torch.Tensor:
    """encoder.encode(sequences), on CPU, in the order given.

    The encoder pads each of its batches to the longest sequence in it. LCP
    chunks vary in length (about 90-460 bp on sra500), so in build order
    nearly every batch is padded to its few longest chunks, about twice the
    real sequence. Encoding in length order keeps similar lengths together;
    the rows are put back in the given order afterwards. Equal-length input
    (stride windows) is left in place by the stable sort.
    """
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    embeddings = encoder.encode([sequences[i] for i in order]).cpu()
    out = torch.empty_like(embeddings)
    out[torch.as_tensor(order, dtype=torch.long)] = embeddings
    return out


def _process_sequence_batch(batch):
    """Encodes a batch of (srr_id, sequence) tuples."""
    global _worker_encoder
    assert isinstance(_worker_encoder, DenseEncoder)
    try:
        # Unzip the batch into IDs and sequences
        srr_ids = [item[0] for item in batch]
        sequences = [item[1] for item in batch]

        # Encode the batch (encoder.encode handles its own internal batching if needed,
        # but ideally this function's batch size matches your optimal GPU batch size)
        embeddings = _encode_length_sorted(_worker_encoder, sequences)

        # Return the mapping to be re-assembled by the main process
        return srr_ids, embeddings
    except Exception as e:
        # Print the full traceback directly to the console from the worker
        print("\n--- WORKER ERROR ---\n", file=sys.stderr)
        traceback.print_exc()
        print("--------------------\n", file=sys.stderr)
        raise e  # Re-raise so the main thread knows it failed


class DenseIndex(BaseIndex):
    # shared.parquet of a deduplicated index (encoder.dedup), else None.
    shared: pl.DataFrame | None = None

    def __init__(self, cfg: ExperimentConfig):
        assert isinstance(cfg.model, DenseMethod)
        self.no_search: bool = cfg.no_search
        self.cfg = cfg
        self.method: DenseMethod = cfg.model
        self.encoder_cfg = cfg.model.encoder
        self.engine = make_engine(cfg.model.index)
        # Scoring protocol: top_k vectors regrouped to accessions unless the
        # index is the exhaustive reference.
        self.exhaustive: bool = isinstance(cfg.model.index, ExhaustiveIndex)
        self.top_k: int | None = getattr(cfg.model.index, "top_k", None)
        self.both_strands: bool = cfg.model.encoder.both_strands

        # Unconditional: build() needs the encoder for embed_dim and the chunking
        # attributes for _iter_chunks, so a no_search (build-only) run crashed
        # when these lived behind `if not self.no_search`.
        enc_cfg = copy.copy(cfg.model.encoder)
        if self.engine.WORKER_EMBED:
            # The engine's GPU workers embed the queries on their own cards;
            # this process stays off CUDA (the cards are ~97% full of index).
            enc_cfg.device = "cpu"
        self.model = DenseEncoder(enc_cfg)
        # Legacy column in run_benchmark, "stride" whatever the index's
        # chunking; the chunking itself is encoder_cfg.chunking.
        self.chunk_type: Literal["stride"] = "stride"
        self.chunk_overlap: int = cfg.model.encoder.chunk_overlap
        self.end_window_min_tail_bp: int | None = (
            cfg.model.encoder.end_window_min_tail_bp
        )
        self.min_seq_len: int | None = cfg.model.encoder.min_seq_len

    # ------------------------------------------------------------------ #
    # load / build
    # ------------------------------------------------------------------ #

    @staticmethod
    def _devices(fallback: str) -> list[str]:
        if torch.cuda.is_available():
            return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        return [fallback]

    def load(self, index_path: Path):
        """index_path is the encoder's directory; the engine's artifact is
        index_path/<index_label>."""
        meta = pl.read_parquet(index_path / "meta.parquet")
        self.acc_names_flat = meta["srr_id"].to_list()
        starts = meta["start_row"].to_list()
        counts = meta["num_rows"].to_list()
        self.acc_offsets = starts + [starts[-1] + counts[-1]] if starts else [0]
        self.n_vectors: int = int(self.acc_offsets[-1])
        if (index_path / SHARED_FILE).exists():
            self.shared = pl.read_parquet(index_path / SHARED_FILE)
        self.engine.load(
            index_path,
            index_path / self.method.index_label,
            self._devices(self.encoder_cfg.device),
            encoder_cfg=self.encoder_cfg if self.engine.WORKER_EMBED else None,
        )

    def _iter_chunks(self, accessions: list[Path]):
        """Yield (srr_id, sequence_chunk) for every chunk across all accessions."""
        yield from iter_chunks(
            accessions,
            chunk_size=self.encoder_cfg.max_seq_len,
            chunk_overlap=self.chunk_overlap,
            end_window_min_tail_bp=self.end_window_min_tail_bp,
            min_seq_len=self.min_seq_len,
            chunking=self.encoder_cfg.chunking,
            lcp_level=self.encoder_cfg.lcp_level,
            lcp_short_contig=self.encoder_cfg.lcp_short_contig,
        )

    def build(
        self,
        accessions: list[Path],
        index_path: Path,
        keep: np.ndarray | None = None,
    ):
        """Embed every chunk of ``accessions`` into index_path/embeddings.fbin
        (+ meta.parquet). The engine's own artifact, if any, is built by
        engine.build afterwards (run_benchmark / build_*.py).

        ``keep`` (encoder.dedup) is a bool per chunk, in _iter_chunks order:
        only the chunks it marks are embedded (dedup_chunks, shard_keep)."""
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            raise RuntimeError("No GPUs available for building the index.")

        chunks = self._iter_chunks(accessions)
        if keep is None:
            print(
                f"Pre-counting chunks ({self.encoder_cfg.chunking}, parallel scan)..."
            )
            total_chunks = count_total_chunks(
                accessions,
                chunk_size=self.encoder_cfg.max_seq_len,
                chunk_overlap=self.chunk_overlap,
                end_window_min_tail_bp=self.end_window_min_tail_bp,
                min_seq_len=self.min_seq_len,
                chunking=self.encoder_cfg.chunking,
                lcp_level=self.encoder_cfg.lcp_level,
                lcp_short_contig=self.encoder_cfg.lcp_short_contig,
            )
        else:
            # The mask is the count. strict: a mask for other accessions or
            # another chunking fails here rather than writing a wrong index.
            total_chunks = int(keep.sum())
            chunks = (c for c, k in zip(chunks, keep, strict=True) if k)
            print(f"Dedup: embedding {total_chunks:,} of {len(keep):,} chunks")
        print(f"Total chunks: {total_chunks:,}")

        embed_dim = self.model.encode(["ACGT"]).shape[1]

        index_path.mkdir(exist_ok=True, parents=True)
        raw_mmap = _create_fbin_memmap(
            index_path / "embeddings.fbin", total_chunks, embed_dim
        )

        print(f"Embedding across {num_gpus} GPUs...")
        ctx = mp.get_context("spawn")
        m = ctx.Manager()
        gpu_queue = m.Queue()
        for i in range(num_gpus):
            gpu_queue.put(i)

        submission_batch_size = self.encoder_cfg.batch_size * 4
        rows: list[dict] = []
        offset = 0

        # Window size caps how many completed-but-uncollected results sit in RAM.
        # Submitting all futures at once lets workers race far ahead of the main
        # loop, causing unbounded result accumulation that triggers OOM kills.
        window_size = num_gpus * 2
        batch_iter = iter(batched(chunks, submission_batch_size))
        total_batches = -(-total_chunks // submission_batch_size)  # ceil div

        def _next_future(ex):
            batch = next(batch_iter, None)
            return (
                ex.submit(_process_sequence_batch, batch) if batch is not None else None
            )

        with ProcessPoolExecutor(
            max_workers=num_gpus,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(self.encoder_cfg, gpu_queue),
        ) as executor:
            # Seed the window
            window = [
                f
                for _ in range(window_size)
                if (f := _next_future(executor)) is not None
            ]

            # Process in submission order so accession chunks land contiguously.
            with tqdm(total=total_batches, desc="Embedding batches") as pbar:
                while window:
                    future = window.pop(0)
                    try:
                        srr_ids, embeddings = future.result()
                    except process.BrokenProcessPool:
                        print("\n[!] A worker died abruptly. Halting.")
                        executor.shutdown(wait=False, cancel_futures=True)
                        break
                    except Exception as e:
                        print(f"Worker failed: {e}")
                        pbar.update(1)
                        nxt = _next_future(executor)
                        if nxt:
                            window.append(nxt)
                        continue

                    arr = embeddings.numpy()
                    srr_groups: dict[str, list[int]] = defaultdict(list)
                    for i, srr_id in enumerate(srr_ids):
                        srr_groups[srr_id].append(i)
                    for srr_id, indices in srr_groups.items():
                        chunk = arr[indices]
                        n = len(chunk)
                        raw_mmap[offset : offset + n] = chunk
                        rows.append(
                            {"srr_id": srr_id, "start_row": offset, "num_rows": n}
                        )
                        offset += n

                    pbar.update(1)
                    nxt = _next_future(executor)
                    if nxt:
                        window.append(nxt)

        raw_mmap.flush()
        del raw_mmap

        # The fbin was allocated for total_chunks rows. Fewer written means a
        # batch was lost (a failed or dead worker) or the pre-count and the
        # chunking disagree; either way the file's tail is not embeddings.
        if offset != total_chunks:
            raise RuntimeError(
                f"Build wrote {offset:,} vectors but the pre-count was "
                f"{total_chunks:,}: {index_path / 'embeddings.fbin'} is incomplete "
                "or mis-sized and must not be used."
            )

        # Merge consecutive rows for the same accession into single entries
        # (a batch boundary may split one accession across two consecutive rows).
        final_rows: list[dict] = []
        for r in rows:
            if final_rows and final_rows[-1]["srr_id"] == r["srr_id"]:
                final_rows[-1]["num_rows"] += r["num_rows"]
            else:
                final_rows.append(dict(r))
        # Every accession gets a row, including ones min_seq_len emptied.
        final_rows = complete_meta_rows(final_rows, [a.parent.stem for a in accessions])

        pl.DataFrame(final_rows).write_parquet(index_path / "meta.parquet")
        self._streamed_to = index_path
        print(
            f"Built: {offset:,} vectors, {len(final_rows)} accessions -> {index_path}"
        )

    # ------------------------------------------------------------------ #
    # search
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def search(
        self, queries: pl.DataFrame, acc_indices: list[int] | None = None
    ) -> pl.DataFrame:
        """Per-accession results frame for ``queries`` (see topk_regroup).

        Default protocol: the engine retrieves each query's top_k nearest
        index vectors (topk_hits), the hits are grouped by accession and each
        accession scored by its max hit; accessions with no hit get
        MISS_SCORE. run_benchmark calls topk_hits itself to persist the raw
        hits and shard the scan across nodes; this is the single-node wrapper
        that also serves the timing runs.

        ``ExhaustiveIndex`` is the reference protocol: every accession is
        scored by the max over all its vectors (a long query is chunked
        without overlap and scored as the sum of per-chunk maxima; a query at
        most max_seq_len long is one chunk, so that reduces to a plain max).
        With both_strands the query and its reverse complement are scored
        separately and the accession keeps the larger. acc_indices restricts
        the exhaustive scan to that subset of accessions -- used by multi-node
        search, where each node scores a stride of the index -- and the
        results then cover only those accessions.
        """
        if not self.exhaustive:
            if acc_indices is not None:
                raise NotImplementedError(
                    "acc_indices is only supported by the exhaustive search path"
                )
            hits = self.topk_hits(queries)
            df = regroup_topk_hits(hits, self.acc_names_flat, shared=self.shared)
            assert len(df) == len(queries)
            return df
        if acc_indices is None:
            acc_indices = list(range(len(self.acc_names_flat)))
        queries = queries.with_row_index()
        query_chunk_features, query_indices, chunk_strand = self._embed_queries(queries)
        n_strands = 2 if self.both_strands else 1
        n_chunks = len(query_chunk_features)
        n_queries = len(queries)

        # Slot = (query, strand): chunk maxima are summed within a slot and
        # a query keeps its best strand.
        chunk_to_query = np.zeros(n_chunks, dtype=np.int64)
        for qi, (s, e) in enumerate(query_indices):
            chunk_to_query[s:e] = qi
        chunk_to_slot = chunk_to_query * n_strands + chunk_strand.numpy().astype(
            np.int64
        )
        slot_scores = self.engine.slot_scores(
            query_chunk_features.float().cpu().numpy(),
            chunk_to_slot,
            n_queries * n_strands,
            self.acc_offsets,
            acc_indices,
        )
        scores_cpu = slot_scores.reshape(n_queries, n_strands, -1).max(axis=1)

        accession_names = [self.acc_names_flat[i] for i in acc_indices]
        scores_df = []
        for i in range(scores_cpu.shape[0]):
            for j in range(scores_cpu.shape[1]):
                scores_df.append(
                    {
                        "query_idx": i,
                        "accession": accession_names[j],
                        "score": float(scores_cpu[i, j]),
                    }
                )

        scores_df = pl.from_dicts(scores_df)
        scores_df = (
            scores_df.with_columns(pl.struct("accession", "score").alias("result"))
            .group_by("query_idx")
            .agg(pl.col("result").alias("results"))
        )
        df = queries.join(
            scores_df, left_on="index", right_on="query_idx", how="left"
        ).select("query_id", "results")

        assert len(df) == len(queries)
        return df

    @torch.no_grad()
    def topk_hits(
        self, queries: pl.DataFrame, vec_range: tuple[int, int] | None = None
    ) -> pl.DataFrame:
        """Each query's top_k vector hits from the engine.

        Returns one row per query: ``query_id`` and ``hits``, a
        score-descending list of at most top_k ``{accession, score,
        vector_id}`` structs. This is the artifact run_benchmark persists:
        smaller k are its prefixes, and regroup_topk_hits turns any prefix
        into the standard per-accession results. A long query's chunks each
        keep their own top-k; the query's list is their union, deduplicated
        by vector (max score) and cut back to top_k. With both_strands a
        query's reverse-complement chunks are simply more chunks of that
        query. vec_range (row sharding, SHARDABLE engines only) makes the
        scan shardable across nodes; node 0 merges with merge_topk_hits.
        """
        if self.exhaustive:
            raise NotImplementedError("topk_hits has no meaning under exhaustive")
        if vec_range is not None and not self.engine.SHARDABLE:
            raise NotImplementedError(
                f"{type(self.engine).__name__} cannot be row-sharded"
            )
        t0 = time.time()
        query_chunk_features, query_indices, _ = self._embed_queries(queries)
        q = query_chunk_features.float().cpu().numpy()
        embed_s = time.time() - t0
        scores, ids = self.engine.topk_hits(q, self.top_k, vec_range)
        t1 = time.time()
        hits = self._hits_from_chunk_topk(queries, query_indices, scores, ids)
        timings = getattr(self.engine, "last_timings", None)
        if timings:
            self.last_timings = {
                "embed_s": embed_s,
                "n_chunks": len(q),
                **timings,
                "hits_s": time.time() - t1,
            }
            print(f"search timings: {self.last_timings}")
        return hits

    def _hits_from_chunk_topk(
        self,
        queries: pl.DataFrame,
        query_indices: list[tuple[int, int]],
        top_vals: np.ndarray,
        top_ids: np.ndarray,
    ) -> pl.DataFrame:
        """Per-chunk (n_chunks, k) top-k -> per-query hits frame.

        Maps chunk rows back to their query and lets build_hits_frame union a
        query's chunks (positions and, with both_strands, strands), dedup by
        vector and cut to top_k. Padding slots (id -1 / -inf) fall out
        there.
        """
        top_vals = np.asarray(top_vals)
        top_ids = np.asarray(top_ids)
        n_chunks, k = top_ids.shape
        chunk_to_query = np.zeros(n_chunks, dtype=np.int64)
        for qi, (cs, ce) in enumerate(query_indices):
            chunk_to_query[cs:ce] = qi
        return build_hits_frame(
            query_ids=queries["query_id"].to_list(),
            flat_query_pos=np.repeat(chunk_to_query, k),
            flat_vector_ids=top_ids.ravel().astype(np.int64),
            flat_scores=top_vals.ravel().astype(np.float64),
            acc_offsets=np.asarray(self.acc_offsets, dtype=np.int64),
            acc_names=self.acc_names_flat,
            top_k=self.top_k,
        )

    def num_vectors(self) -> int:
        return self.n_vectors

    def indexed_accessions(self) -> list[str]:
        return self.acc_names_flat

    def save(self, output_path: Path):
        print(f"Index already written to {output_path} during build.")

    def index_size_gb(self, index_path: Path):
        size = self.engine.size_gb(index_path, index_path / self.method.index_label)
        # A deduplicated index cannot be scored without its shared.parquet.
        shared = index_path / SHARED_FILE
        return size + (shared.stat().st_size / (1024**3) if shared.exists() else 0)

    @staticmethod
    def merge_shards(
        index_path: Path,
        num_nodes: int,
        copy_workers: int = 8,
        buf_bytes: int = 64 << 20,
    ):
        """Concatenate per-node shard fbins into one file, without loading into RAM.

        Each shard owns a disjoint byte range of the merged file, so shards are
        copied concurrently as raw byte streams (fbin is header + contiguous
        float32 rows). A progress file records fully-copied shards, making an
        interrupted merge resumable; completed ranks are recorded only after an
        fsync, so a crash can never mark a partially-written shard done.
        """
        header_bytes = 8
        all_meta = []
        shard_sizes: list[int] = []
        total_vectors = 0
        embed_dim = None

        for rank in range(num_nodes):
            shard_path = index_path / f"shard_{rank}"
            fbin_path = shard_path / "embeddings.fbin"
            with open(fbin_path, "rb") as f:
                n, d = (int(x) for x in np.frombuffer(f.read(8), dtype=np.uint32))
            expected = header_bytes + n * d * 4
            actual = fbin_path.stat().st_size
            if actual != expected:
                raise ValueError(
                    f"{fbin_path}: size {actual} != {expected} for header ({n}, {d})"
                )
            if embed_dim is None:
                embed_dim = d
            elif d != embed_dim:
                raise ValueError(f"{fbin_path}: dim {d} != {embed_dim}")
            meta = pl.read_parquet(shard_path / "meta.parquet")
            meta = meta.with_columns(
                (pl.col("start_row") + total_vectors).alias("start_row")
            )
            all_meta.append(meta)
            shard_sizes.append(n)
            total_vectors += n
            print(f"  Shard {rank}: {len(meta)} accessions")

        if embed_dim is None:
            raise ValueError("No valid shards found")

        row_bytes = embed_dim * 4
        merged_path = index_path / "embeddings.fbin"
        progress_path = index_path / ".merge_progress"
        expected_size = header_bytes + total_vectors * row_bytes

        done_ranks: set[int] = set()
        if (
            progress_path.exists()
            and merged_path.exists()
            and merged_path.stat().st_size == expected_size
        ):
            done_ranks = {int(x) for x in progress_path.read_text().split()}
            print(f"Resuming merge: {len(done_ranks)} shards already streamed")
        else:
            # Sparse pre-allocation: header, then seek-and-touch the last byte
            with open(merged_path, "wb") as f:
                np.array([total_vectors, embed_dim], dtype=np.uint32).tofile(f)
                f.seek(total_vectors * row_bytes - 1, 1)
                f.write(b"\x00")
            progress_path.write_text("")

        shard_offsets = [
            header_bytes + sum(shard_sizes[:r]) * row_bytes for r in range(num_nodes)
        ]
        progress_lock = threading.Lock()

        def _copy_shard(rank: int) -> int:
            src_path = index_path / f"shard_{rank}" / "embeddings.fbin"
            target = shard_sizes[rank] * row_bytes
            with open(src_path, "rb") as src, open(merged_path, "r+b") as out:
                src.seek(header_bytes)
                out.seek(shard_offsets[rank])
                copied = 0
                while copied < target:
                    chunk = src.read(min(buf_bytes, target - copied))
                    if not chunk:
                        raise IOError(f"{src_path} truncated at byte {copied}")
                    out.write(chunk)
                    copied += len(chunk)
                out.flush()
                os.fsync(out.fileno())
            with progress_lock:
                with open(progress_path, "a") as pf:
                    pf.write(f"{rank}\n")
            return rank

        todo = [r for r in range(num_nodes) if r not in done_ranks]
        if todo:
            with ThreadPoolExecutor(max_workers=min(copy_workers, len(todo))) as pool:
                futures = [pool.submit(_copy_shard, r) for r in todo]
                for f in tqdm(
                    as_completed(futures), total=len(futures), desc="Merging shards"
                ):
                    rank = f.result()
                    print(f"  Streamed shard {rank} ({shard_sizes[rank]} vectors)")

        pl.concat(all_meta).write_parquet(index_path / "meta.parquet")
        progress_path.unlink(missing_ok=True)
        print(f"Merged {num_nodes} shards -> {total_vectors} vectors")

    # ------------------------------------------------------------------ #
    # query embedding
    # ------------------------------------------------------------------ #

    def _embed_queries(
        self, queries
    ) -> tuple[torch.Tensor, list[tuple[int, int]], torch.Tensor]:
        """Embed every query, chunking any that exceed max_seq_len.

        Queries are split into non-overlapping max_seq_len windows, so a query
        shorter than that yields exactly one chunk identical to itself. With
        both_strands the query's reverse complement is chunked the same way
        and its chunks follow the forward ones inside the query's range, so
        the second strand costs one more embedding per chunk and nothing
        else -- every caller that reduces over a query's range sees both
        strands. Returns the (n_chunks, dim) features, per query the
        [start, end) range of rows it owns, and per row its strand (0
        forward, 1 reverse complement) for callers that must not sum across
        strands.
        """
        query_chunks: list[str] = []
        query_indices: list[tuple[int, int]] = []
        strands: list[int] = []
        prev_idx = 0
        max_len = self.encoder_cfg.max_seq_len
        for query in queries["query_sequence"].to_list():
            variants = [query]
            if self.both_strands:
                variants.append(reverse_complement(query))
            num_chunks = 0
            for strand, seq in enumerate(variants):
                chunked = query_chunks_for(
                    seq,
                    max_len,
                    getattr(self.encoder_cfg, "query_chunking", "split"),
                    getattr(self.encoder_cfg, "query_stride", 32),
                )
                query_chunks.extend(chunked)
                strands.extend([strand] * len(chunked))
                num_chunks += len(chunked)
            query_indices.append((prev_idx, prev_idx + num_chunks))
            prev_idx += num_chunks

        query_features = self._encode_chunks(query_chunks)
        return query_features, query_indices, torch.tensor(strands, dtype=torch.long)

    _query_replicas: list | None = None

    def _encode_chunks(self, chunks: list[str]) -> torch.Tensor:
        """Encode on self.model, on the engine's workers (WORKER_EMBED), or
        split across query_embed_gpus replicas.

        Replicas (DenseEncoder on cuda:1..n-1, same checkpoint) are built on
        first use; each takes a contiguous slice and results are concatenated
        in order on the CPU.
        """
        engine = getattr(self, "engine", None)
        if engine is not None and engine.WORKER_EMBED:
            return torch.from_numpy(engine.embed(chunks))
        n_gpu = min(
            getattr(self.encoder_cfg, "query_embed_gpus", 1), torch.cuda.device_count()
        )
        if n_gpu <= 1 or len(chunks) < 2 * n_gpu:
            return self.model.encode(chunks)
        if self._query_replicas is None:
            replicas = [self.model]
            for i in range(1, n_gpu):
                rcfg = copy.copy(self.encoder_cfg)
                rcfg.device = f"cuda:{i}"
                replicas.append(DenseEncoder(rcfg))
            self._query_replicas = replicas
        bounds = [len(chunks) * i // n_gpu for i in range(n_gpu + 1)]

        def _run(i):
            with torch.cuda.device(i):
                return (
                    self._query_replicas[i]
                    .encode(chunks[bounds[i] : bounds[i + 1]])
                    .cpu()
                )

        with ThreadPoolExecutor(max_workers=n_gpu) as pool:
            return torch.cat(list(pool.map(_run, range(n_gpu))))


def _windows(seq: str, length: int, stride: int) -> list[str]:
    """Full-length windows every ``stride`` bp plus the end-aligned one."""
    if len(seq) <= length:
        return [seq]
    starts = list(range(0, len(seq) - length + 1, stride))
    if starts[-1] != len(seq) - length:
        starts.append(len(seq) - length)
    return [seq[i : i + length] for i in starts]


def query_chunks_for(seq: str, max_len: int, mode: str, stride: int) -> list[str]:
    """Chunks one query is embedded as (see EncoderConfig.query_chunking)."""
    if mode == "split":
        return [seq[i : i + max_len] for i in range(0, len(seq), max_len)]
    chunks = [seq] if mode in ("whole", "whole+stride") else []
    if mode in ("stride", "whole+stride"):
        chunks.extend(_windows(seq, max_len, stride))
    return list(dict.fromkeys(chunks))


def chunk_sequence(
    seq: str,
    contig_id: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_type: Literal["stride"],
    end_window_min_tail_bp: int | None = None,
):
    """Strided chunk_size windows of ``seq`` (each must fit whole), plus one
    window aligned to the end, seq[-chunk_size:], when the strided windows
    leave more than end_window_min_tail_bp bp uncovered (None: never).
    Sequences shorter than chunk_size yield no windows; _iter_chunks passes
    those through whole instead."""
    if chunk_type == "stride":
        if chunk_overlap >= chunk_size:
            raise ValueError("The overlap must be strictly less than the chunk size.")
        if chunk_size <= 0:
            raise ValueError("Chunk size (c) must be greater than 0.")

        step_size = chunk_size - chunk_overlap

        # Generate chunks of exactly size c
        chunks = [
            seq[i : i + chunk_size]
            for i in range(0, len(seq) - chunk_size + 1, step_size)
        ]
        if (
            end_window_min_tail_bp is not None
            and chunks
            and _end_tail(len(seq), chunk_size, step_size) > end_window_min_tail_bp
        ):
            chunks.append(seq[-chunk_size:])
    else:
        raise ValueError(f"Incorrect chunk_type recieved: {chunk_type}")

    return chunks
