"""src.lcp: the ctypes binding to lcptools.

These need the shared object (`uv sync --extra lcp`, or `uv run python -m
src.lcp` from benchmark/) and are skipped when there is none.
"""

import resource

import pytest
from src import lcp

pytestmark = pytest.mark.skipif(
    not lcp.available(), reason="lcptools shim not installed (uv sync --extra lcp)"
)

# The usage example from the lcptools README (70 bp), and its cores at each
# level as lcptools v2.1 reports them.
SEQ = "GGGACCTGGTGACCCCAGCCCACGACAGCCAAGCGCCAGCTGAGCTCAGGTGTGAGGAGATCACAGTCCT"
LEVEL_2 = [
    (2, 10), (5, 13), (8, 18), (15, 26), (20, 31), (25, 35),
    (29, 39), (36, 46), (41, 51), (47, 58), (54, 64), (58, 68),
]  # fmt: skip
LEVEL_3 = [(5, 31), (15, 39), (25, 51), (36, 64)]
LEVEL_4 = [(5, 64)]


class TestCores:
    def test_known_cores_per_level(self):
        assert len(lcp.cores(SEQ, 1)) == 31
        assert lcp.cores(SEQ, 2) == LEVEL_2
        assert lcp.cores(SEQ, 3) == LEVEL_3
        assert lcp.cores(SEQ, 4) == LEVEL_4

    def test_level_one_first_and_last(self):
        cores = lcp.cores(SEQ, 1)
        assert cores[0] == (2, 5)
        assert cores[-1] == (66, 70)

    def test_too_short_for_the_level_has_no_cores(self):
        assert lcp.cores(SEQ, 5) == []
        assert lcp.cores(SEQ, 9) == []

    def test_empty_and_tiny_sequences(self):
        assert lcp.cores("", 1) == []
        assert lcp.cores("AC", 1) == []
        assert lcp.cores("", 5) == []

    def test_offsets_are_python_ints_within_the_sequence(self):
        for start, end in lcp.cores(SEQ, 2):
            assert type(start) is int and type(end) is int
            assert 0 <= start < end <= len(SEQ)

    def test_lowercase_parses_like_uppercase(self):
        assert lcp.cores(SEQ.lower(), 3) == LEVEL_3
        mixed = SEQ[:30].lower() + SEQ[30:]
        assert lcp.cores(mixed, 3) == LEVEL_3

    def test_calls_do_not_disturb_each_other(self):
        # Results come back in a buffer the shim reuses; each call must copy out.
        first = lcp.cores(SEQ, 2)
        lcp.cores(SEQ, 3)
        assert first == LEVEL_2

    def test_level_must_be_positive(self):
        with pytest.raises(ValueError):
            lcp.cores(SEQ, 0)


class TestNonAcgt:
    def test_pieces_are_parsed_separately_with_offsets(self):
        # Two copies joined by N: each piece gives the same cores, the second
        # shifted by the piece's start.
        joined = SEQ + "N" + SEQ
        shift = len(SEQ) + 1
        want = LEVEL_3 + [(s + shift, e + shift) for s, e in LEVEL_3]
        assert lcp.cores(joined, 3) == want

    def test_no_core_spans_a_non_acgt_character(self):
        seq = SEQ[:40] + "N" + SEQ[40:]
        for start, end in lcp.cores(seq, 1):
            assert "N" not in seq[start:end]

    def test_leading_trailing_and_repeated_separators(self):
        seq = "NN" + SEQ + "NRN"
        assert lcp.cores(seq, 3) == [(s + 2, e + 2) for s, e in LEVEL_3]

    def test_non_ascii_keeps_offsets_aligned(self):
        # One character must stay one byte, or later offsets would shift.
        seq = SEQ + "é" + SEQ
        shift = len(SEQ) + 1
        assert lcp.cores(seq, 3) == LEVEL_3 + [
            (s + shift, e + shift) for s, e in LEVEL_3
        ]

    def test_all_separators(self):
        assert lcp.cores("NNNNNNNN", 1) == []


class TestConsistency:
    def test_cores_cover_the_span_without_gaps(self):
        seq = SEQ * 20
        for level in (1, 2, 3, 4, 5):
            cores = lcp.cores(seq, level)
            assert cores, level
            reach = cores[0][0]
            for start, end in cores:
                assert start <= reach, (level, start, reach)
                reach = max(reach, end)

    def test_starts_are_non_decreasing(self):
        cores = lcp.cores(SEQ * 20, 4)
        assert [s for s, _ in cores] == sorted(s for s, _ in cores)

    def test_same_content_same_cores_away_from_the_ends(self):
        # Local consistency: a shared middle is cut the same way whatever
        # surrounds it, once clear of the context each side depends on.
        middle = SEQ * 6
        a = "ACGTTGCAAGGCTTACGATC" * 4 + middle + "TTGACCGATAGGCATCAGTA" * 4
        b = "GATTACAGGCCTTAAGCTAG" * 4 + middle + "CCATGGTTAACGGATCCTAG" * 4
        off = 80

        def inner(seq):
            return {
                (s - off, e - off)
                for s, e in lcp.cores(seq, 3)
                if s - off >= 100 and e - off <= len(middle) - 100
            }

        assert inner(a) and inner(a) == inner(b)


class TestMemory:
    def test_repeated_parsing_does_not_leak(self):
        # lcptools' own lps_deepen1 leaks ~12 bytes per base; the shim's
        # replacement must not. 4000 x 7 kb = 28 Mbp would leak ~340 MB.
        seq = SEQ * 100
        for _ in range(200):
            lcp.cores(seq, 5)
        before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        for _ in range(4000):
            lcp.cores(seq, 5)
        grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
        assert grown_mb < 30, f"RSS grew by {grown_mb:.0f} MB"


class TestBuildInfo:
    def test_records_commit_and_config(self):
        info = lcp.build_info()
        assert len(info["lcptools_commit"]) == 40
        assert info["lcptools_config"] == {"LABEL": 32, "POS": 32, "DCT": 1}
