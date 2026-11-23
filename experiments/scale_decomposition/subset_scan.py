"""Exact top-k scan of the queries over an ACCESSION SUBSET of a built dense
index (scale-degradation rungs, PLAN.md 2026-11-15).

Each accession of an index is a contiguous row range of embeddings.fbin
(meta.parquet: srr_id, start_row, num_rows), so a subset is a list of row
ranges; this streams only those rows through the benchmark's exact engine
machinery (FbinBlockLoader preads, running top-k on GPU) and writes the
standard layout, so the usual scorers work unchanged:

  <results_dir>/<encoder_label>/<index_label>/<search_label>/
      config.json, mut<rate>.parquet (per-accession results over the
      subset's accessions, annotated like run_benchmark's), hits/mut<rate>.parquet

Nothing in benchmark/ changes; this imports its modules. Queries are embedded
on both strands exactly as DenseIndex._embed_queries does (chunks of
max_seq_len, reverse complement appended), and the encoder identity is
checked against the index's config.json.

Multi-node: the subset's rows are split evenly across --num_shards (runs are
cut at the boundaries; blocks never straddle runs; ids stay global fbin rows);
each shard writes a partial hits file and shard 0 merges them
(merge_topk_hits), regroups over the subset's accessions and writes the
results. Launch one task per node with --shard $SLURM_NODEID.

  cd locale/experiments/scale_decomposition
  srun --ntasks-per-node=1 --gpus-per-node=4 bash -c 'exec "$@" --shard $SLURM_NODEID --num_shards $SLURM_NNODES' _ \\
    uv run --no-sync --project ../../ python subset_scan.py \\
      --queries /pscratch/sd/r/rsynk/locale-data/constructed/sra50/bundle/queries_mut0.10.parquet \\
      --subset subsets/p541.txt --results_dir results/p541 --mutation_rate 0.10
  uv run --no-sync --project ../../ python subset_scan.py ... --dry_run true   # rows per shard, no GPU
"""

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from jsonargparse import auto_cli

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "benchmark"
sys.path.insert(0, str(BENCH))
from src.config import EncoderConfig, check_config, read_config, write_config  # noqa: E402
from src.dense_index import reverse_complement  # noqa: E402
from src.encoders import DenseEncoder  # noqa: E402
from src.exact import BLOCK_ROWS, FbinBlockLoader  # noqa: E402
from src.fbin import _load_fbin_mmap  # noqa: E402
from src.topk_regroup import build_hits_frame, merge_topk_hits, regroup_topk_hits  # noqa: E402

DEFAULT_INDEX = BENCH / "indexes/sra4571/locale@8vqiabk9"
DEFAULT_CKPT = "/pscratch/sd/r/rsynk/locale/checkpoints/8vqiabk9/checkpoint5859.pth.tar"
Run = tuple[int, int]


# --------------------------------------------------------------------------- #
# row ranges
# --------------------------------------------------------------------------- #


def subset_runs(meta: pl.DataFrame, accessions: list[str]) -> list[Run]:
    """Merged, sorted [start, end) fbin row runs of the given accessions."""
    rows = {s: (st, st + n) for s, st, n in zip(meta["srr_id"], meta["start_row"], meta["num_rows"])}
    missing = [a for a in accessions if a not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} subset accessions not in meta.parquet, e.g. {missing[:3]}")
    ranges = sorted(rows[a] for a in accessions if rows[a][1] > rows[a][0])
    runs: list[Run] = []
    for s, e in ranges:
        if runs and runs[-1][1] == s:
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))
    return runs


def slice_runs(runs: list[Run], lo: int, hi: int) -> list[Run]:
    """The sub-runs covering subset-row positions [lo, hi) (positions count
    rows along the concatenated runs)."""
    out: list[Run] = []
    pos = 0
    for s, e in runs:
        n = e - s
        a, b = max(lo, pos), min(hi, pos + n)
        if a < b:
            out.append((s + a - pos, s + b - pos))
        pos += n
    return out


def split_runs(runs: list[Run], parts: int) -> list[list[Run]]:
    total = sum(e - s for s, e in runs)
    bounds = [total * i // parts for i in range(parts + 1)]
    return [slice_runs(runs, bounds[i], bounds[i + 1]) for i in range(parts)]


# --------------------------------------------------------------------------- #
# scan
# --------------------------------------------------------------------------- #


@torch.no_grad()
def scan_runs(
    fbin_path: Path,
    d: int,
    runs: list[Run],
    query_vecs: np.ndarray,
    top_k: int,
    devices: list[str],
    block_rows: int = BLOCK_ROWS,
) -> tuple[np.ndarray, np.ndarray]:
    """Per query row its top_k index vectors over the rows in ``runs``.

    Mirrors ExactEngine.topk_hits (one thread per device, each streaming its
    share of the runs in blocks that never cross a run boundary; running
    top-k folded per block, then across devices). Returns (scores, ids) of
    shape (n_queries, k') with k' <= top_k, score-descending, ids = global
    fbin rows, -1 = padding.
    """
    q_cpu = torch.as_tensor(np.ascontiguousarray(query_vecs, dtype=np.float32))
    n_q = len(q_cpu)
    per_dev = split_runs(runs, len(devices))

    def _scan(di: int):
        dev = torch.device(devices[di])
        q = q_cpu.to(dev)
        best_vals = torch.full((n_q, top_k), float("-inf"), device=dev)
        best_ids = torch.full((n_q, top_k), -1, device=dev, dtype=torch.int64)
        loader = FbinBlockLoader(fbin_path, d, block_rows, dev)
        n_rows = sum(e - s for s, e in per_dev[di])
        done = n_blocks = 0
        t0 = time.time()
        try:
            for s, e in per_dev[di]:
                for bs in range(s, e, block_rows):
                    be = min(bs + block_rows, e)
                    logits = q @ loader(bs, be).T
                    k = min(top_k, be - bs)
                    vals, idx = torch.topk(logits, k, dim=-1)
                    del logits
                    cand_vals = torch.cat([best_vals, vals], dim=1)
                    cand_ids = torch.cat([best_ids, idx + bs], dim=1)
                    best_vals, pos = torch.topk(cand_vals, top_k, dim=-1)
                    best_ids = torch.gather(cand_ids, 1, pos)
                    del vals, idx, cand_vals, cand_ids, pos
                    done += be - bs
                    n_blocks += 1
                    if di == 0 and n_blocks % 10 == 0:
                        print(f"  [{devices[di]}] {done:,}/{n_rows:,} rows, {time.time() - t0:.0f}s", flush=True)
        finally:
            loader.close()
        return best_vals.cpu(), best_ids.cpu()

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        parts = list(pool.map(_scan, range(len(devices))))
    all_vals = torch.cat([p[0] for p in parts], dim=1)
    all_ids = torch.cat([p[1] for p in parts], dim=1)
    k = min(top_k, all_vals.shape[1])
    top_vals, pos = torch.topk(all_vals, k, dim=-1)
    return top_vals.numpy(), torch.gather(all_ids, 1, pos).numpy()


# --------------------------------------------------------------------------- #
# queries
# --------------------------------------------------------------------------- #


def embed_queries(
    encoder: DenseEncoder, sequences: list[str], max_seq_len: int, both_strands: bool
) -> tuple[np.ndarray, np.ndarray]:
    """(chunk features, chunk -> query position), chunked as DenseIndex._embed_queries."""
    chunks: list[str] = []
    owner: list[int] = []
    for qi, seq in enumerate(sequences):
        variants = [seq, reverse_complement(seq)] if both_strands else [seq]
        for v in variants:
            pieces = [v[i : i + max_seq_len] for i in range(0, len(v), max_seq_len)]
            chunks.extend(pieces)
            owner.extend([qi] * len(pieces))
    feats = encoder.encode(chunks).float().cpu().numpy()
    return feats, np.asarray(owner, dtype=np.int64)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def main(
    queries: Path,
    subset: Path,
    results_dir: Path,
    mutation_rate: float,
    index_dir: Path = DEFAULT_INDEX,
    top_k: int = 1000,
    checkpoint_path: str = DEFAULT_CKPT,
    max_seq_len: int = 256,
    chunk_overlap: int = 150,
    batch_size: int = 1000,
    both_strands: bool = True,
    encoder_label: str = "locale@8vqiabk9",
    index_label: str = "exact-subset",
    search_label: str | None = None,
    dataset_name: str | None = None,
    shard: int = 0,
    num_shards: int = 1,
    block_rows: int = BLOCK_ROWS,
    dry_run: bool = False,
):
    """
    Args:
        queries: a bundle's queries_mut<rate>.parquet (query_id, query_sequence).
        subset: accession list (one per line); the rung's indexed set.
        results_dir: rung results root; the standard label subtree goes under it.
        mutation_rate: recorded in the results and in the file names.
        index_dir: the encoder directory holding embeddings.fbin + meta.parquet.
        top_k: vectors per query (both strands unioned before the cut).
        checkpoint_path / max_seq_len / chunk_overlap: must match the index's
            config.json (checked).
        search_label: defaults to top<top_k>.
        dataset_name: results `dataset` column; defaults to the subset's stem.
        shard / num_shards: this task's share of the subset rows.
        dry_run: print the rung's runs and per-shard rows, then exit.
    """
    queries, subset, results_dir, index_dir = map(Path, (queries, subset, results_dir, index_dir))
    search_label = search_label or f"top{top_k}"
    dataset_name = dataset_name or subset.stem
    if not (0 <= shard < num_shards):
        raise ValueError(f"shard {shard} not in [0, {num_shards})")

    enc_cfg = EncoderConfig(
        name="locale", checkpoint_path=checkpoint_path, max_seq_len=max_seq_len,
        chunk_overlap=chunk_overlap, batch_size=batch_size, both_strands=both_strands,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    check_config(index_dir, enc_cfg.identity())  # raises on a mismatch
    if read_config(index_dir) is None:
        raise SystemExit(f"{index_dir} has no config.json")

    meta = pl.read_parquet(index_dir / "meta.parquet")
    acc_names = meta["srr_id"].to_list()
    starts, counts = meta["start_row"].to_list(), meta["num_rows"].to_list()
    acc_offsets = np.asarray(starts + [starts[-1] + counts[-1]], dtype=np.int64)
    accessions = sorted(set(subset.read_text().split()))
    runs = subset_runs(meta, accessions)
    n_rows = sum(e - s for s, e in runs)
    my_runs = split_runs(runs, num_shards)[shard]
    my_rows = sum(e - s for s, e in my_runs)
    print(f"[{subset.stem}] {len(accessions)} accessions, {n_rows:,} rows in {len(runs)} runs; "
          f"shard {shard}/{num_shards}: {my_rows:,} rows in {len(my_runs)} runs", flush=True)
    if dry_run:
        for r in range(num_shards):
            rr = split_runs(runs, num_shards)[r]
            print(f"  shard {r}: {sum(e - s for s, e in rr):,} rows, {len(rr)} runs")
        return

    out_dir = results_dir / encoder_label / index_label / search_label
    identity = {
        "engine": "exact-subset", "top_k": top_k, "both_strands": both_strands,
        "subset": subset.name, "n_accessions": len(accessions), "n_vectors": int(n_rows),
        "index_dir": str(index_dir), "num_queries": None, "random_seed": None,
    }
    qdf = pl.read_parquet(queries)
    identity["num_queries"] = qdf.height
    if read_config(out_dir) is not None:
        check_config(out_dir, identity)
    elif shard == 0:
        write_config(out_dir, identity)

    mmap = _load_fbin_mmap(index_dir / "embeddings.fbin")
    n_vecs, d = mmap.shape
    assert n_vecs == acc_offsets[-1], "meta.parquet and embeddings.fbin disagree on row count"
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]

    t0 = time.time()
    encoder = DenseEncoder(enc_cfg)
    feats, owner = embed_queries(encoder, qdf["query_sequence"].to_list(), max_seq_len, both_strands)
    del encoder
    torch.cuda.empty_cache()
    print(f"embedded {len(feats)} chunks of {qdf.height} queries in {time.time() - t0:.0f}s", flush=True)

    t0 = time.time()
    vals, ids = scan_runs(index_dir / "embeddings.fbin", d, my_runs, feats, top_k, devices, block_rows)
    print(f"scanned {my_rows:,} rows on {len(devices)} device(s) in {time.time() - t0:.0f}s", flush=True)
    k = ids.shape[1]
    hits = build_hits_frame(
        query_ids=qdf["query_id"].to_list(),
        flat_query_pos=np.repeat(owner, k),
        flat_vector_ids=ids.ravel().astype(np.int64),
        flat_scores=vals.ravel().astype(np.float64),
        acc_offsets=acc_offsets, acc_names=acc_names, top_k=top_k,
    )

    rate_tag = f"mut{mutation_rate:.2f}"
    if num_shards > 1:
        partials = out_dir / f"partials_{rate_tag}"
        partials.mkdir(parents=True, exist_ok=True)
        mine = partials / f"rank_{shard}_of_{num_shards}.parquet"
        tmp = mine.with_suffix(".parquet.tmp")
        hits.write_parquet(tmp)
        tmp.rename(mine)
        if shard != 0:
            print(f"[shard {shard}] partial written, exiting")
            return
        paths = [partials / f"rank_{r}_of_{num_shards}.parquet" for r in range(num_shards)]
        waited = 0
        while not all(p.exists() for p in paths):
            time.sleep(15)
            waited += 15
            if waited > 4 * 3600:
                raise TimeoutError(f"missing partials: {[str(p) for p in paths if not p.exists()]}")
        hits = merge_topk_hits([pl.read_parquet(p) for p in paths], top_k)
        shutil.rmtree(partials)

    results = regroup_topk_hits(hits, accessions)
    ckpt, step = enc_cfg.checkpoint()
    annotate = {
        "index_size_gb": n_rows * d * 4 / 1024**3, "avg_time": -1.0, "dataset": dataset_name,
        "encoder": encoder_label, "index": index_label, "search": search_label,
        "mutation_rate": mutation_rate, "query_type": "raw_read", "checkpoint": ckpt,
        "max_len": max_seq_len, "checkpoint_step_num": step, "chunk_type": "stride",
    }
    cols = [pl.lit(v).alias(c) for c, v in annotate.items()]
    out_dir.mkdir(parents=True, exist_ok=True)
    results.with_columns(cols).write_parquet(out_dir / f"{rate_tag}.parquet")
    (out_dir / "hits").mkdir(exist_ok=True)
    hits.with_columns(cols).write_parquet(out_dir / "hits" / f"{rate_tag}.parquet")
    print(f"wrote {out_dir / f'{rate_tag}.parquet'} and hits/ ({len(hits)} queries, k<={top_k})")


if __name__ == "__main__":
    auto_cli(main, as_positional=False)
