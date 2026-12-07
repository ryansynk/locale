"""Query-side chunking modes (EncoderConfig.query_chunking)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmark"))

from src.dense_index import query_chunks_for  # noqa: E402


def _sequence(n: int) -> str:
    state, out = 12345, []
    for _ in range(n):
        state = (state * 1103515245 + 12345) % 2**31
        out.append("ACGT"[(state >> 16) % 4])
    return "".join(out)


SEQ = _sequence(150)


def test_short_query_is_one_chunk_in_every_mode():
    for mode in ("split", "whole", "stride", "whole+stride"):
        assert query_chunks_for(SEQ[:100], 128, mode, 32) == [SEQ[:100]]


def test_split_keeps_the_original_non_overlapping_pieces():
    assert query_chunks_for(SEQ, 128, "split", 32) == [SEQ[:128], SEQ[128:]]


def test_stride_yields_only_full_length_windows_and_covers_the_end():
    chunks = query_chunks_for(SEQ, 128, "stride", 32)
    assert chunks == [SEQ[:128], SEQ[22:]]
    assert all(len(c) == 128 for c in chunks)
    fine = query_chunks_for(SEQ, 128, "stride", 8)
    assert fine == [SEQ[0:128], SEQ[8:136], SEQ[16:144], SEQ[22:150]]


def test_whole_modes_add_the_full_query_once():
    assert query_chunks_for(SEQ, 128, "whole", 32) == [SEQ]
    assert query_chunks_for(SEQ, 128, "whole+stride", 32) == [SEQ, SEQ[:128], SEQ[22:]]
