"""Retrieve-and-rerank: re-score a finished run's top-k vector hits by local
alignment.

A dense run saves, per query, its top-k index vectors
(<results>/hits/mut<rate>.parquet). This script fetches the sequence each hit
vector was embedded from, by replaying the index's chunking over the contigs,
aligns the (mutated) query and its reverse complement to every hit (local
alignment, Biopython), and scores an accession by its best alignment plus
``cos_weight`` times that hit's cosine, which only breaks ties between equal
alignment scores. Accessions with no hit in the top k keep the run's default
score. Nothing is re-embedded and the index is not read: only meta.parquet,
the contigs and the saved hits.

Results go next to the run, under <search_label>-rerank, in the standard
layout, so print_results.py / plot_results.py read them:

    uv run python scripts/rerank_hits.py --cfg <run config with top_k K>

Use a larger top_k than a plain run would: the rerank can only promote what
was retrieved (sra500, l6e9itq9, 128/64 windows, AUPRC at 0/5/10%: plain
top-100 0.963/0.927/0.752; reranked top-100 0.965/0.954/0.887, top-1000
0.965/0.964/0.932, top-5000 0.967/0.965/0.951; 2026-12-02).
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmark/, for `src`

import numpy as np
import polars as pl
from Bio import Align
from jsonargparse import auto_cli
from src.config import ExperimentConfig
from src.dense_index import _fasta_sequences, chunk_spans

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_WANTED: np.ndarray | None = None  # sorted hit rows, shared with forked workers


def _chunk_args(cfg: ExperimentConfig) -> tuple:
    enc = cfg.model.encoder
    return (
        enc.max_seq_len,
        enc.chunk_overlap,
        enc.end_window_min_tail_bp,
        enc.min_seq_len,
        enc.chunking,
        enc.lcp_level,
        enc.lcp_short_contig,
    )


def _fetch(job) -> dict[int, str]:
    """{row: chunk sequence} for the wanted rows of one accession."""
    path, start, num, chunk_args, flank = job
    lo, hi = np.searchsorted(_WANTED, [start, start + num])
    want = set(_WANTED[lo:hi].tolist())
    out: dict[int, str] = {}
    if not want:
        return out
    row = start
    for seq in _fasta_sequences(path):
        for s, e in chunk_spans(seq, *chunk_args):
            if row in want:
                out[row] = seq[max(0, s - flank) : e + flank].upper()
            row += 1
        if len(out) == len(want):
            break
    return out


def _align(job) -> dict[str, float]:
    """{accession: best alignment score (+ cos_weight * cosine)} for one query."""
    query, hits, scoring, cos_weight = job
    aligner = Align.PairwiseAligner(
        mode="local",
        match_score=scoring[0],
        mismatch_score=scoring[1],
        open_gap_score=scoring[2],
        extend_gap_score=scoring[3],
    )
    q = query.upper()
    rc = q.translate(_COMPLEMENT)[::-1]
    best: dict[str, float] = {}
    for accession, window, cosine in hits:
        s = max(aligner.score(q, window), aligner.score(rc, window))
        s += cos_weight * cosine
        if s > best.get(accession, -np.inf):
            best[accession] = s
    return best


def main(
    cfg: ExperimentConfig,
    rates: list[float] = [0.0, 0.05, 0.1],
    match: float = 1.0,
    mismatch: float = -1.0,
    gap_open: float = -2.0,
    gap_extend: float = -1.0,
    cos_weight: float = 1.0,
    flank: int = 0,
    label: str = "rerank",
    workers: int = 64,
):
    """
    Args:
        cfg: the finished run to rerank (its hits must exist at every rate).
        rates: mutation rates to rerank.
        match, mismatch, gap_open, gap_extend: local alignment scoring.
        cos_weight: weight of the hit's cosine added to its alignment score.
        flank: bp of the contig on each side of a hit chunk to align against
            as well. A query overlaps a 128 bp window only partly; with the
            flanks its whole length can align.
        label: results go under <search_label>-<label>.
        workers: processes for the chunk replay and the alignments.
    """
    global _WANTED
    run = cfg.model.results_path(cfg.results_dir)
    out = run.with_name(f"{run.name}-{label}")
    bundle = Path(cfg.dataset_dir)
    meta = pl.read_parquet(cfg.model.index_path(cfg.index_dir) / "meta.parquet")
    files = [f"mut{r:.2f}.parquet" for r in rates]
    hits = {
        f: pl.read_parquet(run / "hits" / f, columns=["query_id", "hits"])
        for f in files
    }
    _WANTED = np.unique(
        np.array(
            [
                h["vector_id"]
                for frame in hits.values()
                for hs in frame["hits"]
                for h in hs
                if h["vector_id"] >= 0
            ],
            dtype=np.int64,
        )
    )
    paths = {
        p.name.removesuffix(".contigs.fa"): p
        for p in (bundle / "logan_accessions").rglob("*.contigs.fa")
    }
    args = _chunk_args(cfg)
    jobs = [
        (paths[a], s, n, args, flank)
        for a, s, n in zip(meta["srr_id"], meta["start_row"], meta["num_rows"])
        if n > 0
    ]
    windows: dict[int, str] = {}
    with ProcessPoolExecutor(workers) as pool:  # fork: workers inherit _WANTED
        for found in pool.map(_fetch, jobs, chunksize=2):
            windows.update(found)
        if len(windows) != len(_WANTED):
            raise RuntimeError(
                f"replayed {len(windows):,} of {len(_WANTED):,} hit rows: the "
                "contigs or the chunking differ from the index's"
            )
        print(f"Fetched {len(windows):,} hit windows")
        out.mkdir(parents=True, exist_ok=True)
        ident = json.loads((run / "config.json").read_text())
        ident["rerank"] = {
            "match": match,
            "mismatch": mismatch,
            "gap_open": gap_open,
            "gap_extend": gap_extend,
            "cos_weight": cos_weight,
            "flank": flank,
        }
        (out / "config.json").write_text(json.dumps(ident, indent=1))
        scoring = (match, mismatch, gap_open, gap_extend)
        for f in files:
            base = pl.read_parquet(run / f)
            queries = dict(
                pl.read_parquet(bundle / f"queries_{f}")
                .select("query_id", "query_sequence")
                .iter_rows()
            )
            by_query = dict(zip(hits[f]["query_id"], hits[f]["hits"]))
            work = [
                (
                    queries[qid],
                    [
                        (h["accession"], windows[h["vector_id"]], h["score"])
                        for h in by_query[qid]
                        if h["vector_id"] >= 0
                    ],
                    scoring,
                    cos_weight,
                )
                for qid in base["query_id"]
            ]
            scores = list(pool.map(_align, work, chunksize=4))
            results = [
                [
                    {
                        "accession": r["accession"],
                        # an accession with no hit keeps the run's default
                        "score": float(sc.get(r["accession"], r["score"])),
                    }
                    for r in old
                ]
                for old, sc in zip(base["results"], scores)
            ]
            base.with_columns(
                pl.Series("results", results, dtype=base.schema["results"]),
                pl.lit(out.name).alias("search"),
            ).write_parquet(out / f)
            print(f"Wrote {out / f}")


if __name__ == "__main__":
    auto_cli(main)
