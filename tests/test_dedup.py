"""Dedup of index chunks (dense_index.dedup_chunks, encoder.dedup).

The rule: a chunk is embedded once, by the first accession that contains it
in iter_chunks order; later copies are dropped, and every other accession
that contains it gets a (vector_id, srr_id) row in shared.parquet.
"""

import random
from itertools import compress

import numpy as np
import pytest
from src import lcp
from src.dense_index import (
    DEDUP_FILE,
    SHARED_FILE,
    dedup_chunks,
    dedup_order,
    iter_chunks,
    load_dedup,
    save_dedup,
    shard_keep,
)

import polars as pl

needs_lcp = pytest.mark.skipif(
    not lcp.available(), reason="lcptools shim not installed (uv sync --extra lcp)"
)

# 8 bp windows, no overlap: an 8 bp contig is exactly one chunk.
STRIDE = (8, 0, None, None, "stride", 5, "whole")
A, C, G, T = "AAAAAAAA", "CCCCCCCC", "GGGGGGGG", "TTTTTTTT"


def _accession(root, srr: str, contigs: list[str]):
    """root/<srr>/<srr>.contigs.fa, the layout iter_chunks names accessions by."""
    d = root / srr
    d.mkdir()
    path = d / f"{srr}.contigs.fa"
    with open(path, "w") as f:
        for i, seq in enumerate(contigs):
            f.write(f">c{i}\n{seq}\n")
    return path


def _rand(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(n))


def _reference(accessions, chunk_args):
    """The rule again, with a dict instead of hashes."""
    row_of: dict[str, int] = {}
    owner: dict[str, str] = {}
    keep, pairs = [], set()
    for srr, chunk in iter_chunks(accessions, *chunk_args):
        if chunk not in row_of:
            row_of[chunk] = len(row_of)
            owner[chunk] = srr
            keep.append(True)
            continue
        keep.append(False)
        if owner[chunk] != srr:
            pairs.add((row_of[chunk], srr))
    return keep, pairs


def _pairs(shared: pl.DataFrame) -> list[tuple[int, str]]:
    return list(zip(shared["vector_id"].to_list(), shared["srr_id"].to_list()))


class TestRule:
    @pytest.fixture
    def accessions(self, tmp_path):
        return [
            _accession(tmp_path, "S1", [A, C, A]),  # A repeats inside S1
            _accession(tmp_path, "S2", [C, G]),  # C is S1's
            _accession(tmp_path, "S3", [A, C]),  # owns nothing
            _accession(tmp_path, "S4", [G, T]),  # G is S2's
        ]

    def test_first_occurrence_is_kept(self, accessions):
        keep, counts, _ = dedup_chunks(accessions, *STRIDE)
        assert counts.tolist() == [3, 2, 2, 2]
        assert keep.tolist() == [
            True, True, False,  # S1: A, C, (A again)
            False, True,  # S2: (C), G
            False, False,  # S3: (A), (C)
            False, True,  # S4: (G), T
        ]  # fmt: skip

    def test_shared_lists_the_other_accessions(self, accessions):
        # fbin rows: 0 = A (S1), 1 = C (S1), 2 = G (S2), 3 = T (S4)
        _, _, shared = dedup_chunks(accessions, *STRIDE)
        assert shared.schema == {"vector_id": pl.Int64, "srr_id": pl.String}
        assert _pairs(shared) == [(0, "S3"), (1, "S2"), (1, "S3"), (2, "S4")]

    def test_repeat_inside_the_owner_is_not_shared(self, tmp_path):
        acc = [_accession(tmp_path, "S1", [A, A, A])]
        keep, counts, shared = dedup_chunks(acc, *STRIDE)
        assert keep.tolist() == [True, False, False]
        assert counts.tolist() == [3]
        assert len(shared) == 0

    def test_a_pair_is_listed_once(self, tmp_path):
        accs = [
            _accession(tmp_path, "S1", [A]),
            _accession(tmp_path, "S2", [A, A, A]),
        ]
        _, _, shared = dedup_chunks(accs, *STRIDE)
        assert _pairs(shared) == [(0, "S2")]

    def test_nothing_shared(self, tmp_path):
        accs = [_accession(tmp_path, "S1", [A]), _accession(tmp_path, "S2", [C])]
        keep, _, shared = dedup_chunks(accs, *STRIDE)
        assert keep.all()
        assert len(shared) == 0

    def test_accession_with_no_chunks(self, tmp_path):
        # every contig below min_seq_len: zero chunks, and the others' parts
        # of keep still line up through counts
        args = (8, 0, None, 8, "stride", 5, "whole")
        accs = [
            _accession(tmp_path, "S1", [A]),
            _accession(tmp_path, "S2", ["ACG"]),
            _accession(tmp_path, "S3", [A, C]),
        ]
        keep, counts, shared = dedup_chunks(accs, *args)
        assert counts.tolist() == [1, 0, 2]
        assert keep.tolist() == [True, False, True]
        assert _pairs(shared) == [(0, "S3")]

    def test_no_accessions(self):
        keep, counts, shared = dedup_chunks([], *STRIDE)
        assert len(keep) == 0 and len(counts) == 0 and len(shared) == 0


def _random_accessions(root, seed: int, lengths) -> list:
    """Accessions that share contigs: each contig is drawn from a small pool
    with probability 1/2."""
    rng = random.Random(seed)
    pool = [_rand(rng, rng.choice(lengths)) for _ in range(12)]
    return [
        _accession(
            root,
            f"S{i}",
            [
                rng.choice(pool) if rng.random() < 0.5 else _rand(rng, rng.choice(lengths))
                for _ in range(15)
            ],
        )
        for i in range(6)
    ]  # fmt: skip


def _check_against_reference(accessions, chunk_args):
    keep, counts, shared = dedup_chunks(accessions, *chunk_args)
    want_keep, want_pairs = _reference(accessions, chunk_args)
    assert keep.tolist() == want_keep
    assert set(_pairs(shared)) == want_pairs
    assert len(shared) == len(want_pairs)
    assert _pairs(shared) == sorted(
        _pairs(shared), key=lambda p: (p[0], int(p[1][1:]))
    )  # by vector_id, then accession order
    assert not keep.all()  # the fixture does share chunks

    # counts is each accession's part of the chunk stream
    chunks = list(iter_chunks(accessions, *chunk_args))
    assert counts.sum() == len(chunks) == len(keep)
    for acc, n in zip(accessions, counts):
        assert n == sum(1 for _ in iter_chunks([acc], *chunk_args))

    # what the build embeds: every distinct chunk once, first-seen order
    kept = [c for _, c in compress(chunks, keep)]
    assert kept == list(dict.fromkeys(c for _, c in chunks))
    assert keep.sum() == len(kept)


class TestMatchesReference:
    def test_stride(self, tmp_path):
        # windows of 32 every 16 bp, with end windows: contigs overlap in
        # whole windows as well as whole contigs
        accs = _random_accessions(tmp_path, 0, [20, 32, 50, 90, 200])
        _check_against_reference(accs, (32, 16, 4, None, "stride", 5, "whole"))

    @needs_lcp
    @pytest.mark.parametrize("mode", ["whole", "window"])
    def test_lcp(self, tmp_path, mode):
        accs = _random_accessions(tmp_path, 1, [70, 200, 600, 1500])
        _check_against_reference(accs, (128, 64, 30, 100, "lcp", 5, mode))


class TestShards:
    """A multi-shard build: dedup runs once over dedup_order, each shard
    embeds its part of the mask, and merge_shards joins the shards by rank."""

    ARGS = (32, 16, 4, None, "stride", 5, "whole")

    def test_order_is_the_merged_index_order(self):
        accs = list("abcdefg")
        assert dedup_order(accs, 1) == accs
        assert dedup_order(accs, 3) == ["a", "d", "g", "b", "e", "c", "f"]

    @pytest.mark.parametrize("num_shards", [1, 2, 3, 4, 7])
    def test_shards_embed_the_deduped_index(self, tmp_path, num_shards):
        accs = _random_accessions(tmp_path, 2, [20, 32, 50, 90, 200])
        order = dedup_order(accs, num_shards)
        keep, counts, shared = dedup_chunks(order, *self.ARGS)

        # What each shard's build embeds, joined by rank (merge_shards).
        merged: list[tuple[str, str]] = []
        n_masks = 0
        for shard in range(num_shards):
            mine = accs[shard::num_shards]
            mask = shard_keep(keep, counts, shard, num_shards)
            chunks = list(iter_chunks(mine, *self.ARGS))
            assert len(mask) == len(chunks)
            merged += list(compress(chunks, mask))
            n_masks += len(mask)
        assert n_masks == len(keep)

        # Every distinct chunk once, owned by its first accession in order.
        all_chunks = list(iter_chunks(order, *self.ARGS))
        first_owner = {}
        for srr, chunk in all_chunks:
            first_owner.setdefault(chunk, srr)
        assert [c for _, c in merged] == list(first_owner)
        assert all(first_owner[c] == srr for srr, c in merged)

        # shared's vector ids are rows of that merged index.
        holders: dict[str, set[str]] = {}
        for srr, chunk in all_chunks:
            holders.setdefault(chunk, set()).add(srr)
        want = {
            (row, srr)
            for row, (owner, chunk) in enumerate(merged)
            for srr in holders[chunk] - {owner}
        }
        assert set(_pairs(shared)) == want and len(shared) == len(want)

    def test_more_shards_than_accessions(self, tmp_path):
        accs = [_accession(tmp_path, "S1", [A, C]), _accession(tmp_path, "S2", [C])]
        keep, counts, _ = dedup_chunks(dedup_order(accs, 3), *STRIDE)
        assert shard_keep(keep, counts, 0, 3).tolist() == [True, True]
        assert shard_keep(keep, counts, 1, 3).tolist() == [False]
        assert shard_keep(keep, counts, 2, 3).tolist() == []


class TestSaveLoad:
    @pytest.fixture
    def accessions(self, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        return [
            _accession(data, "S1", [A, C]),
            _accession(data, "S2", [C, G]),
            _accession(data, "S3", [A, T]),
        ]

    def test_round_trip(self, tmp_path, accessions):
        index = tmp_path / "index"
        keep, counts, shared = dedup_chunks(accessions, *STRIDE)
        save_dedup(index, accessions, keep, counts, shared)
        assert sorted(p.name for p in index.iterdir()) == [DEDUP_FILE, SHARED_FILE]
        got_keep, got_counts = load_dedup(index, accessions)
        assert np.array_equal(got_keep, keep) and got_keep.dtype == bool
        assert np.array_equal(got_counts, counts)
        assert pl.read_parquet(index / SHARED_FILE).equals(shared)

    def test_missing_is_none(self, tmp_path, accessions):
        assert load_dedup(tmp_path / "index", accessions) is None

    def test_another_accession_order_is_refused(self, tmp_path, accessions):
        index = tmp_path / "index"
        save_dedup(index, accessions, *dedup_chunks(accessions, *STRIDE))
        with pytest.raises(ValueError, match="different accession list"):
            load_dedup(index, accessions[::-1])
        with pytest.raises(ValueError, match="different accession list"):
            load_dedup(index, accessions[:2])
