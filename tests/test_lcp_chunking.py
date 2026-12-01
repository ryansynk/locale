"""LCP chunking of contigs for the dense index (dense_index.chunk_spans).

The rule, per contig of at least min_seq_len bp:
  - every LCP core at lcp_level is a chunk, whatever its length;
  - if more than end_window_min_tail_bp bp at the start are in no core, the
    first max_seq_len bp (or the whole uncovered head, if longer) are a chunk;
    the same at the end; a contig both would cover whole gets that chunk once;
  - a contig with no cores is one chunk (whole) or stride-cut (window).

These need the lcptools shim and are skipped without it, except the stride
class at the bottom, which checks that the shared function reproduces the
stride rule it replaced.
"""

import random

import pytest
from src import lcp
from src.dense_index import (
    _chunks_for_length,
    _count_file_chunks,
    chunk_sequence,
    chunk_spans,
    count_chunks,
    count_total_chunks,
    iter_chunks,
)

needs_lcp = pytest.mark.skipif(
    not lcp.available(), reason="lcptools shim not installed (uv sync --extra lcp)"
)

W, OVERLAP, STEP = 128, 64, 64
LEVEL = 5
# 70 bp, no level-5 core (tests/test_lcp.py).
CORELESS = "GGGACCTGGTGACCCCAGCCCACGACAGCCAAGCGCCAGCTGAGCTCAGGTGTGAGGAGATCACAGTCCT"


def _rand(n: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


def _lcp(seq, tail=30, min_len=None, mode="whole", w=W, overlap=OVERLAP):
    return chunk_spans(seq, w, overlap, tail, min_len, "lcp", LEVEL, mode)


def _reference(seq, w, overlap, tail, min_len, mode):
    """The rule again, written without sharing code with dense_index."""
    n = len(seq)
    if min_len is not None and n < min_len:
        return []
    cores = lcp.cores(seq, LEVEL)
    if not cores:
        if mode == "whole" or n <= w:
            return [(0, n)]
        out, i = [], 0
        while i + w <= n:
            out.append((i, i + w))
            i += w - overlap
        last_end = out[-1][1]
        if tail is not None and n - last_end > tail:
            out.append((n - w, n))
        return out
    first_start = min(s for s, _ in cores)
    last_end = max(e for _, e in cores)
    out = list(cores)
    extra = []
    if tail is not None and first_start > tail:
        extra.append((0, min(n, max(w, first_start))))
    if tail is not None and n - last_end > tail:
        extra.append((max(0, n - max(w, n - last_end)), n))
    if len(extra) == 2 and extra[0] == extra[1]:
        extra.pop()
    return out + extra


def _reference_sorted(seq, w, overlap, tail, min_len, mode):
    """Order aside: the reference says which chunks, not in what order."""
    return sorted(_reference(seq, w, overlap, tail, min_len, mode))


def _write_fasta(path, seqs: list[str]):
    with open(path, "w") as f:
        for i, s in enumerate(seqs):
            f.write(f">c{i}\n")
            for j in range(0, len(s), 60):
                f.write(s[j : j + 60] + "\n")
            if not s:
                f.write("\n")


# ---------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------


@needs_lcp
class TestLcpRule:
    def test_every_core_is_a_chunk_in_order(self):
        seq = _rand(5000)
        cores = lcp.cores(seq, LEVEL)
        assert len(cores) > 10
        spans = _lcp(seq, tail=None)
        # no end chunks at all without a threshold: the chunks are the cores
        assert spans == cores

    def test_cores_are_not_capped_at_max_seq_len(self):
        seq = _rand(5000)
        cores = lcp.cores(seq, LEVEL)
        assert any(e - s > 64 for s, e in cores)
        spans = _lcp(seq, tail=None, w=64, overlap=32)
        assert spans == cores

    def test_start_and_end_chunks(self):
        seq = _rand(5000)
        cores = lcp.cores(seq, LEVEL)
        head, tail = cores[0][0], len(seq) - cores[-1][1]
        assert 0 < head < W and 0 < tail < W
        spans = _lcp(seq, tail=0)
        assert spans == [(0, W), *cores, (len(seq) - W, len(seq))]

    def test_threshold_is_strictly_greater_than(self):
        seq = _rand(5000)
        cores = lcp.cores(seq, LEVEL)
        head, tail = cores[0][0], len(seq) - cores[-1][1]
        assert head != tail
        # exactly at the threshold: no chunk for that end
        at_head = _lcp(seq, tail=head)
        assert (0, W) not in at_head
        below_head = _lcp(seq, tail=head - 1)
        assert below_head[0] == (0, W)
        at_tail = _lcp(seq, tail=tail)
        assert (len(seq) - W, len(seq)) not in at_tail
        below_tail = _lcp(seq, tail=tail - 1)
        assert below_tail[-1] == (len(seq) - W, len(seq))

    def test_uncovered_end_longer_than_max_seq_len_is_one_chunk(self):
        body = _rand(3000)
        cores = lcp.cores(body, LEVEL)
        pad = 400
        # Non-ACGT runs have no cores, so both ends are uncovered for > W bp.
        seq = "N" * pad + body + "N" * pad
        shifted = [(s + pad, e + pad) for s, e in cores]
        assert lcp.cores(seq, LEVEL) == shifted
        head = shifted[0][0]
        tail = len(seq) - shifted[-1][1]
        assert head > W and tail > W
        spans = _lcp(seq, tail=30)
        assert spans == [(0, head), *shifted, (len(seq) - tail, len(seq))]

    def test_short_contig_both_ends_whole_is_emitted_once(self):
        # A contig that has a core but fits in max_seq_len: the start chunk
        # and the end chunk are both the whole contig.
        w = 256
        for seed in range(200):
            seq = _rand(200, seed)
            cores = lcp.cores(seq, LEVEL)
            if cores and cores[0][0] > 0 and len(seq) - cores[-1][1] > 0:
                break
        else:
            pytest.fail("no 200 bp sequence with a core and two uncovered ends")
        spans = _lcp(seq, tail=0, w=w, overlap=64)
        assert spans == [(0, 200), *cores]
        assert spans.count((0, 200)) == 1

    def test_no_cores_whole(self):
        assert lcp.cores(CORELESS, LEVEL) == []
        # one chunk, whatever its length relative to max_seq_len
        assert _lcp(CORELESS, mode="whole", w=30, overlap=10) == [(0, 70)]
        assert _lcp(CORELESS, mode="whole") == [(0, 70)]

    def test_no_cores_window_is_the_stride_rule(self):
        for tail in (None, 0, 5, 18):
            got = _lcp(CORELESS, tail=tail, mode="window", w=30, overlap=10)
            want = chunk_spans(CORELESS, 30, 10, tail, None, "stride")
            assert got == want
            assert [CORELESS[a:b] for a, b in got] == chunk_sequence(
                CORELESS, "c", 30, 10, "stride", tail
            )
        # fits in max_seq_len: passed whole
        assert _lcp(CORELESS, mode="window") == [(0, 70)]

    def test_modes_agree_when_there_are_cores(self):
        seq = _rand(3000, 3)
        assert lcp.cores(seq, LEVEL)
        assert _lcp(seq, mode="whole") == _lcp(seq, mode="window")

    def test_no_core_spans_a_non_acgt_character(self):
        left, right = _rand(2000, 1), _rand(2000, 2)
        seq = left + "N" + right
        cl, cr = lcp.cores(left, LEVEL), lcp.cores(right, LEVEL)
        spans = _lcp(seq, tail=None)
        assert spans == cl + [(s + 2001, e + 2001) for s, e in cr]
        assert not any(s <= 2000 < e for s, e in spans)

    def test_min_seq_len_drops_the_contig_cores_or_not(self):
        seq = _rand(1000)
        assert lcp.cores(seq, LEVEL)
        assert _lcp(seq, min_len=1001) == []
        assert _lcp(seq, min_len=1000) == _lcp(seq)
        assert _lcp(CORELESS, min_len=71) == []
        assert _lcp(CORELESS, min_len=70) == [(0, 70)]

    def test_empty_sequence(self):
        assert _lcp("") == [(0, 0)]
        assert _lcp("", min_len=1) == []

    def test_spans_stay_inside_the_contig(self):
        for n in (1, 50, 128, 129, 150, 200, 300, 1000):
            for mode in ("whole", "window"):
                for a, b in _lcp(_rand(n, n), tail=0, mode=mode):
                    assert 0 <= a < b <= n

    @pytest.mark.parametrize("mode", ["whole", "window"])
    @pytest.mark.parametrize("tail", [None, 0, 30, 60])
    def test_matches_independent_reference(self, mode, tail):
        lengths = list(range(100, 420, 7)) + [600, 1000, 2500, 6000]
        for i, n in enumerate(lengths):
            seq = _rand(n, 1000 + i)
            if i % 9 == 0:
                seq = seq[: n // 2] + "NN" + seq[n // 2 + 2 :]
            for min_len in (None, 150):
                got = _lcp(seq, tail=tail, min_len=min_len, mode=mode)
                want = _reference_sorted(seq, W, OVERLAP, tail, min_len, mode)
                assert sorted(got) == want, (n, tail, min_len, mode)

    def test_unknown_values_are_refused(self):
        with pytest.raises(ValueError, match="chunking"):
            chunk_spans("ACGT", W, OVERLAP, None, None, "sliding")
        with pytest.raises(ValueError, match="lcp_short_contig"):
            chunk_spans(CORELESS, W, OVERLAP, None, None, "lcp", LEVEL, "drop")


# ---------------------------------------------------------------------------
# the pre-count must equal what the build yields
# ---------------------------------------------------------------------------


@needs_lcp
class TestLcpCountMatchesChunking:
    def _fasta(self, tmp_path, name="SRR1"):
        acc = tmp_path / name
        acc.mkdir()
        fa = acc / f"{name}.contigs.fa"
        seqs = [_rand(n, n) for n in (10, 99, 149, 150, 151, 199, 250, 400, 2000, 9000)]
        seqs.append(_rand(700, 7) + "N" * 5 + _rand(700, 8))
        seqs.append("A" * 600)
        seqs.append(CORELESS * 4)
        _write_fasta(fa, seqs)
        return fa, seqs

    @pytest.mark.parametrize("mode", ["whole", "window"])
    @pytest.mark.parametrize("min_len", [None, 150])
    def test_count_matches_iterator(self, tmp_path, mode, min_len):
        fa, seqs = self._fasta(tmp_path)
        args = (30, min_len, "lcp", LEVEL, mode)
        got = list(iter_chunks([fa], W, OVERLAP, *args))
        assert got
        assert all(srr == "SRR1" for srr, _ in got)
        assert _count_file_chunks(str(fa), W, STEP, *args) == len(got)
        assert count_total_chunks([fa], W, OVERLAP, *args) == len(got)
        assert sum(count_chunks(s, W, OVERLAP, *args) for s in seqs) == len(got)
        # the yielded strings are the spans' slices, contig by contig
        want = [s[a:b] for s in seqs for a, b in chunk_spans(s, W, OVERLAP, *args)]
        assert [c for _, c in got] == want

    def test_whole_and_window_differ_only_on_coreless_contigs(self, tmp_path):
        fa, seqs = self._fasta(tmp_path)
        whole = count_total_chunks([fa], W, OVERLAP, 30, 150, "lcp", LEVEL, "whole")
        window = count_total_chunks([fa], W, OVERLAP, 30, 150, "lcp", LEVEL, "window")
        coreless_long = [s for s in seqs if len(s) >= 150 and not lcp.cores(s, LEVEL)]
        assert coreless_long
        extra = sum(_chunks_for_length(len(s), W, STEP, 30) - 1 for s in coreless_long)
        assert window - whole == extra

    def test_two_accessions_keep_file_order(self, tmp_path):
        fa1, _ = self._fasta(tmp_path, "SRR1")
        fa2, _ = self._fasta(tmp_path, "SRR2")
        args = (30, 150, "lcp", LEVEL, "whole")
        got = list(iter_chunks([fa1, fa2], W, OVERLAP, *args))
        ids = [srr for srr, _ in got]
        assert ids == sorted(ids)
        assert count_total_chunks([fa1, fa2], W, OVERLAP, *args) == len(got)


# ---------------------------------------------------------------------------
# stride through the shared function is the stride rule it replaced
# ---------------------------------------------------------------------------


class TestStrideSpans:
    @pytest.mark.parametrize("tail", [None, 0, 30, 62])
    def test_spans_are_the_old_chunks(self, tail):
        for n in range(0, 700):
            seq = _rand(n, 1) if n < 300 else ("ACGT" * 200)[:n]
            spans = chunk_spans(seq, W, OVERLAP, tail)
            old = (
                [seq]
                if n <= W
                else chunk_sequence(seq, "c", W, OVERLAP, "stride", tail)
            )
            assert [seq[a:b] for a, b in spans] == old, (n, tail)
            assert len(spans) == _chunks_for_length(n, W, STEP, tail)
            assert count_chunks(seq, W, OVERLAP, tail) == len(spans)

    def test_min_seq_len(self):
        seq = "ACGT" * 100
        assert chunk_spans(seq, W, OVERLAP, 30, 401) == []
        assert chunk_spans(seq, W, OVERLAP, 30, 400) == chunk_spans(seq, W, OVERLAP, 30)

    def test_bad_geometry_is_refused(self):
        with pytest.raises(ValueError, match="overlap"):
            chunk_spans("ACGT", 30, 30)
        with pytest.raises(ValueError, match="greater than 0"):
            chunk_spans("ACGT", 0, -1)
