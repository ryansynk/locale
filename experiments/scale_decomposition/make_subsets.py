"""Accession lists for the scale-degradation rungs (PLAN.md, 2026-11-15).

Pure-distractor rungs p<N>: sra50 plus the first N - 50 accessions of one
seeded permutation of the pure pool -- the sra4571 accessions that no sra50
query aligns to above the bundle identity cut (i.e. absent from every
relevance list of the sra50-queries-over-sra4571 bundle). Nested by
construction. Native rungs: n541 = sra500 u sra50, n4571 = everything.
p50 = sra50 is the shared origin.

Writes subsets/<rung>.txt (sorted accessions, one per line) and
subsets/manifest.json (per rung: accessions, vectors from the index's
meta.parquet, pure-distractor count; seed, pool size, nesting checks).

  cd locale/experiments/scale_decomposition
  uv run --no-sync --project ../../ python make_subsets.py            # defaults
  uv run --no-sync --project ../../ python make_subsets.py --pure_sizes "[541, 1500, 2643]"
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from jsonargparse import auto_cli

HERE = Path(__file__).resolve().parent
DATA = Path("/pscratch/sd/r/rsynk/locale-data")
INDEX = Path("/pscratch/sd/r/rsynk/locale/benchmark/indexes/sra4571/locale@8vqiabk9")


def read_list(path: Path) -> list[str]:
    accs = path.read_text().split()
    assert len(accs) == len(set(accs)), f"duplicates in {path}"
    return accs


def main(
    sra50: Path = DATA / "accessions/sra50.txt",
    sra500: Path = DATA / "accessions/sra500.txt",
    sra4571: Path = DATA / "accessions/sra4571.txt",
    relevance_bundle: Path = DATA / "constructed/sra50_scale/sra4571/bundle",
    meta: Path = INDEX / "meta.parquet",
    out_dir: Path = HERE / "subsets",
    pure_sizes: list[int] = [541, 1500, 2643],
    seed: int = 50,
):
    """
    Args:
        sra50 / sra500 / sra4571: the frozen accession lists.
        relevance_bundle: the sra50-queries-over-sra4571 bundle; every
            accession in its relevance lists is excluded from the pure pool.
        meta: the sra4571 index's meta.parquet (srr_id, start_row, num_rows)
            for the vector counts.
        out_dir: where <rung>.txt and manifest.json go.
        pure_sizes: total accession counts of the pure rungs (sra50 included).
        seed: permutation seed for the pure pool.
    """
    s50, s500, s4571 = read_list(sra50), read_list(sra500), read_list(sra4571)
    set50, set4571 = set(s50), set(s4571)
    assert set50 <= set4571 and set(s500) <= set4571
    relevant = set(
        pl.read_parquet(relevance_bundle / "queries.parquet", columns=["contig_accession"])
        ["contig_accession"].explode().drop_nulls().to_list()
    )
    assert relevant <= set4571
    pool = sorted(set4571 - set50 - relevant)
    perm = np.random.default_rng(seed).permutation(len(pool))
    pool_perm = [pool[i] for i in perm]

    m = pl.read_parquet(meta)
    rows = dict(zip(m["srr_id"].to_list(), m["num_rows"].to_list()))
    assert set4571 <= rows.keys(), "accessions missing from meta.parquet"

    rungs: dict[str, list[str]] = {"p50": sorted(s50)}
    for n in pure_sizes:
        k = n - len(s50)
        assert 0 <= k <= len(pool), f"pure rung {n} needs {k} of {len(pool)} pool accessions"
        rungs[f"p{n}"] = sorted(set50 | set(pool_perm[:k]))
    rungs["n541"] = sorted(set50 | set(s500))
    rungs["n4571"] = sorted(set4571)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": seed,
        "pool_size": len(pool),
        "n_relevant_excluded": len(relevant - set50),
        "relevance_bundle": str(relevance_bundle),
        "meta": str(meta),
        "rungs": {},
    }
    prev_pure = None
    for name, accs in rungs.items():
        assert set50 <= set(accs)
        if name.startswith("p"):
            assert not (set(accs) - set50) & relevant, f"{name} contains a relevant accession"
            if prev_pure is not None:
                assert set(prev_pure) <= set(accs), f"{name} not nested in the previous pure rung"
            prev_pure = accs
        (out_dir / f"{name}.txt").write_text("\n".join(accs) + "\n")
        manifest["rungs"][name] = {
            "accessions": len(accs),
            "vectors": int(sum(rows[a] for a in accs)),
            "pure_distractors": len(set(accs) - set50 - relevant),
            "relevant_non_sra50": len(set(accs) & relevant - set50),
        }
        r = manifest["rungs"][name]
        print(f"{name:7s} {r['accessions']:5d} accessions {r['vectors'] / 1e6:9.1f}M vectors "
              f"pure {r['pure_distractors']:5d} relevant-non-sra50 {r['relevant_non_sra50']:5d}")
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"pool {len(pool)} (excluded {len(relevant - set50)} relevant); wrote {out_dir}")


if __name__ == "__main__":
    auto_cli(main, as_positional=False)
