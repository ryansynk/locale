"""regroup_topk_hits / merge_topk_hits: pure polars, no model or GPU."""

import numpy as np
import polars as pl
import pytest
from src.topk_regroup import (
    HITS_DTYPE,
    MISS_SCORE,
    build_hits_frame,
    merge_topk_hits,
    regroup_topk_hits,
)

ACCS = ["accA", "accB", "accC", "accD"]


def _hits(rows_per_query: dict[str, list[tuple[str, float, int]]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "query_id": list(rows_per_query),
            "hits": [
                [{"accession": a, "score": s, "vector_id": v} for a, s, v in rows]
                for rows in rows_per_query.values()
            ],
        },
        schema={"query_id": pl.String, "hits": HITS_DTYPE},
    )


def _scores(results: pl.DataFrame, query_id: str) -> dict[str, float]:
    row = results.filter(pl.col("query_id") == query_id)["results"][0]
    return {r["accession"]: r["score"] for r in row}


class TestRegroup:
    def test_every_accession_present_misses_get_sentinel(self):
        hits = _hits({"q0": [("accB", 0.9, 10), ("accB", 0.8, 11), ("accD", 0.7, 30)]})
        res = regroup_topk_hits(hits, ACCS)
        assert res.columns == ["query_id", "results"]
        s = _scores(res, "q0")
        assert set(s) == set(ACCS)
        assert s == {"accA": MISS_SCORE, "accB": 0.9, "accC": MISS_SCORE, "accD": 0.7}

    def test_truncation_to_k_changes_which_accessions_clear_the_cutoff(self):
        # Crowding: accB fills the first two slots, accD only enters at k=3.
        hits = _hits({"q0": [("accB", 0.9, 10), ("accB", 0.8, 11), ("accD", 0.7, 30)]})
        assert _scores(regroup_topk_hits(hits, ACCS, k=2), "q0")["accD"] == MISS_SCORE
        assert _scores(regroup_topk_hits(hits, ACCS, k=3), "q0")["accD"] == 0.7
        assert _scores(regroup_topk_hits(hits, ACCS, k=1), "q0")["accB"] == 0.9

    def test_full_k_equals_no_k(self):
        hits = _hits(
            {"q0": [("accB", 0.9, 10), ("accD", 0.7, 30)], "q1": [("accA", 0.5, 0)]}
        )
        assert regroup_topk_hits(hits, ACCS, k=2).equals(regroup_topk_hits(hits, ACCS))

    def test_results_follow_accession_order_and_query_order(self):
        hits = _hits({"q1": [("accC", 0.3, 20)], "q0": [("accA", 0.5, 0)]})
        res = regroup_topk_hits(hits, ACCS)
        assert res["query_id"].to_list() == ["q1", "q0"]
        assert [r["accession"] for r in res["results"][0]] == ACCS

    def test_empty_hits_list_is_all_sentinel(self):
        hits = _hits({"q0": []})
        assert set(_scores(regroup_topk_hits(hits, ACCS), "q0").values()) == {
            MISS_SCORE
        }

    def test_unknown_accession_raises(self):
        hits = _hits({"q0": [("accZ", 0.5, 0)]})
        with pytest.raises(ValueError):
            regroup_topk_hits(hits, ACCS)


def _shared(pairs: list[tuple[int, str]]) -> pl.DataFrame:
    """A shared.parquet frame: (vector_id, srr_id) rows."""
    return pl.DataFrame(
        {"vector_id": [v for v, _ in pairs], "srr_id": [a for _, a in pairs]},
        schema={"vector_id": pl.Int64, "srr_id": pl.String},
    )


class TestRegroupShared:
    """Deduplicated index: a hit vector also scores the accessions that share it."""

    def test_sharing_accessions_get_the_hit_score(self):
        hits = _hits({"q0": [("accB", 0.9, 10), ("accD", 0.7, 30)]})
        shared = _shared([(10, "accC"), (10, "accD"), (99, "accA")])
        s = _scores(regroup_topk_hits(hits, ACCS, shared=shared), "q0")
        # accC only through vector 10; accD keeps the larger of 0.9 and 0.7;
        # vector 99 was not hit, so accA stays a miss
        assert s == {"accA": MISS_SCORE, "accB": 0.9, "accC": 0.9, "accD": 0.9}

    def test_own_hit_beats_a_weaker_shared_one(self):
        hits = _hits({"q0": [("accD", 0.9, 30), ("accB", 0.4, 10)]})
        s = _scores(regroup_topk_hits(hits, ACCS, shared=_shared([(10, "accD")])), "q0")
        assert s["accD"] == 0.9 and s["accB"] == 0.4

    def test_expansion_comes_after_the_cut_to_k(self):
        # k counts vectors: vector 30 is outside the top 1, so neither its
        # owner nor its sharer scores; vector 10's sharers all do.
        hits = _hits({"q0": [("accB", 0.9, 10), ("accD", 0.7, 30)]})
        shared = _shared([(10, "accA"), (10, "accC"), (30, "accC")])
        s = _scores(regroup_topk_hits(hits, ACCS, k=1, shared=shared), "q0")
        assert s == {"accA": 0.9, "accB": 0.9, "accC": 0.9, "accD": MISS_SCORE}

    def test_per_query(self):
        hits = _hits({"q0": [("accB", 0.9, 10)], "q1": [("accD", 0.5, 30)], "q2": []})
        res = regroup_topk_hits(hits, ACCS, shared=_shared([(10, "accA")]))
        assert _scores(res, "q0")["accA"] == 0.9
        assert _scores(res, "q1")["accA"] == MISS_SCORE
        assert set(_scores(res, "q2").values()) == {MISS_SCORE}

    def test_empty_shared_and_none_are_the_same(self):
        hits = _hits({"q0": [("accB", 0.9, 10), ("accD", 0.7, 30)], "q1": []})
        plain = regroup_topk_hits(hits, ACCS)
        assert regroup_topk_hits(hits, ACCS, shared=_shared([])).equals(plain)

    def test_unknown_shared_accession_raises(self):
        hits = _hits({"q0": [("accB", 0.9, 10)]})
        with pytest.raises(ValueError):
            regroup_topk_hits(hits, ACCS, shared=_shared([(10, "accZ")]))

    def test_dedup_index_scores_like_the_full_index(self):
        # A full index where accessions repeat vectors, and its deduplicated
        # twin (dense_index.dedup_chunks' rule: first accession owns). With
        # every vector in the hit list the two give the same results.
        rng = np.random.default_rng(0)
        n_distinct, n_acc = 40, len(ACCS)
        held = [
            rng.choice(n_distinct, size=25, replace=True).tolist() for _ in range(n_acc)
        ]
        for n_q in range(3):
            score = rng.normal(size=n_distinct)  # one score per distinct vector
            full, dedup, pairs = [], [], []
            row_of: dict[int, tuple[int, int]] = {}  # distinct -> (row, owner)
            full_row = 0
            for a, vectors in enumerate(held):
                for v in vectors:
                    full.append((ACCS[a], float(score[v]), full_row))
                    full_row += 1
                    if v not in row_of:
                        row_of[v] = (len(row_of), a)
                        dedup.append((ACCS[a], float(score[v]), row_of[v][0]))
                    elif row_of[v][1] != a:
                        pairs.append((row_of[v][0], ACCS[a]))
            by_score = lambda h: sorted(h, key=lambda t: -t[1])  # noqa: E731
            want = regroup_topk_hits(_hits({"q": by_score(full)}), ACCS)
            got = regroup_topk_hits(
                _hits({"q": by_score(dedup)}),
                ACCS,
                shared=_shared(sorted(set(pairs))),
            )
            assert _scores(got, "q") == _scores(want, "q"), n_q


class TestMerge:
    def test_union_retakes_global_top_k_and_dedups_vectors(self):
        a = _hits(
            {"q0": [("accA", 0.9, 1), ("accB", 0.5, 2)], "q1": [("accC", 0.2, 3)]}
        )
        b = _hits({"q0": [("accD", 0.7, 9), ("accA", 0.6, 8)], "q1": []})
        merged = merge_topk_hits([a, b], top_k=3)
        assert merged["query_id"].to_list() == ["q0", "q1"]
        q0 = merged["hits"][0].to_list()
        assert [r["vector_id"] for r in q0] == [1, 9, 8]
        assert merged["hits"][1].to_list() == [
            {"accession": "accC", "score": 0.2, "vector_id": 3}
        ]


class TestBuildHitsFrame:
    def test_dedups_chunks_by_vector_and_drops_padding(self):
        offsets = np.array([0, 2, 4])
        names = ["accA", "accB"]
        # query 0 has two chunks: both hit vector 3 (scores .5/.9), one padding.
        frame = build_hits_frame(
            query_ids=["q0", "q1"],
            flat_query_pos=np.array([0, 0, 0, 0]),
            flat_vector_ids=np.array([3, -1, 3, 0]),
            flat_scores=np.array([0.5, -np.inf, 0.9, 0.1]),
            acc_offsets=offsets,
            acc_names=names,
            top_k=5,
        )
        assert frame["hits"][0].to_list() == [
            {"accession": "accB", "score": 0.9, "vector_id": 3},
            {"accession": "accA", "score": 0.1, "vector_id": 0},
        ]
        assert frame["hits"][1].to_list() == []
