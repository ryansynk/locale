"""rerank_hits: the chunk replay returns the sequence a row was embedded from
(with flanks), and the alignment scores an accession by its best hit."""

import importlib.util
import random
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "rerank_hits",
    Path(__file__).resolve().parents[1] / "benchmark" / "scripts" / "rerank_hits.py",
)
rerank_hits = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rerank_hits)

CHUNK_ARGS = (128, 64, 30, 150, "stride", 5, "whole")
SCORING = (1.0, -1.0, -2.0, -1.0)


def _seq(n, seed):
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


def _fasta(tmp_path, seqs):
    path = tmp_path / "A.contigs.fa"
    path.write_text("".join(f">c{i}\n{s}\n" for i, s in enumerate(seqs)))
    return path


def test_fetch_replays_the_index_rows(tmp_path):
    from src.dense_index import chunk_spans

    seqs = [_seq(400, 0), _seq(120, 1), _seq(300, 2)]  # the 120 bp contig is dropped
    path = _fasta(tmp_path, seqs)
    rows = [seq[s:e] for seq in seqs for s, e in chunk_spans(seq, *CHUNK_ARGS)]
    start = 1000  # this accession's first row in the index
    rerank_hits._WANTED = np.array([start, start + 3, start + len(rows) - 1])
    got = rerank_hits._fetch((path, start, len(rows), CHUNK_ARGS, 0))
    assert got == {start + i: rows[i] for i in (0, 3, len(rows) - 1)}


def test_fetch_flank_extends_within_the_contig(tmp_path):
    seq = _seq(400, 3)
    path = _fasta(tmp_path, [seq])
    rerank_hits._WANTED = np.array([0, 2])
    got = rerank_hits._fetch((path, 0, 6, CHUNK_ARGS, 64))
    assert got[0] == seq[0:192]  # clipped at the contig's start
    assert got[2] == seq[64:320]  # row 2 is seq[128:256], 64 bp on each side


def test_align_scores_an_accession_by_its_best_hit_on_either_strand():
    target = _seq(128, 4)
    query = target[10:110]
    rc = query.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    other = _seq(128, 5)
    hits = [("REL", other, 0.9), ("REL", target, 0.5), ("DIS", other, 0.8)]
    fwd = rerank_hits._align((query, hits, SCORING, 0.0))
    rev = rerank_hits._align((rc, hits, SCORING, 0.0))
    assert fwd["REL"] == 100.0 and rev["REL"] == 100.0  # 100 matching bases
    assert fwd["DIS"] < 30
    # the cosine only separates equal alignment scores
    tied = rerank_hits._align(
        (query, [("A", target, 0.5), ("B", target, 0.7)], SCORING, 1.0)
    )
    assert tied["B"] > tied["A"] and tied["B"] - tied["A"] < 1
