"""Phase 3 scorer for the scale-decomposition experiment.

Standalone (pyarrow + numpy + sklearn + matplotlib; no benchmark/ imports):
scores every rung x rate under results/ against fixed sra50 relevance, with
the native rungs also scored under T1/T2/T3, and writes per-query metrics,
a rung x rate summary, strata, impostor classes and two figures.

Metrics are an exact port of benchmark/scripts/plot_results.py
(DEFAULT_SCORE = -2 unscored rule, sklearn average_precision_score).

Variants
  pure  (p* rungs)   truth = sra50 lists; index = sra50 + pure distractors.
  T1    (n* rungs)   truth = native lists of that bundle.
  T2    (n* rungs)   truth = sra50 lists; the query's new relevants (native
                     minus sra50) are removed from the ranking.
  T3    (n* rungs)   truth = sra50 lists; new relevants count as distractors.

Usage (from the /tmp scoring venv, see PLAN.md pitfalls):
    python -I score.py [--out scored] [--bootstrap 2000]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

EXP = Path(__file__).resolve().parent
DATA = Path("/pscratch/sd/r/rsynk/locale-data/constructed")
SRA50_BUNDLE = DATA / "sra50/bundle"
NATIVE_BUNDLE = {
    "n541": DATA / "sra50_scale/sra500u50/bundle",
    "n4571": DATA / "sra50_scale/sra4571/bundle",
}
GRADED = DATA / "sra50_scale/sra4571/bundle/graded.parquet"
TABLE_S12 = Path(
    "/pscratch/sd/r/rsynk/locale-data/accessions/TableS12_SRA_Public_100studies.tsv"
)
RES_SUB = Path("locale@8vqiabk9/exact-subset/top1000")
PURE = ["p50", "p541", "p1500", "p2643"]
NATIVE = ["n541", "n4571"]
RATES = ["0.00", "0.05", "0.10"]
DEFAULT_SCORE = -2.0
RECALL_KS = (7, 100)
VEC_RANK_CUTS = (1, 10, 100, 1000)
AQ_BINS = [(1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"), (11, 10**9, ">10")]


# ----------------------------------------------------------------- metrics
def _drop_unscored(idx: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    return idx[y_score[idx] > DEFAULT_SCORE]


def r_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    r = int(y_true.sum())
    top = _drop_unscored((-y_score).argsort()[:r], y_score)
    return int(y_true[top].sum()) / r


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    r = int(y_true.sum())
    top = _drop_unscored((-y_score).argsort()[:k], y_score)
    return int(y_true[top].sum()) / r


def first_relevant_rank(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """1-based rank of the best-scored relevant accession among scored
    accessions (stable sort, score descending); NaN if no relevant is scored."""
    order = np.argsort(-y_score, kind="stable")
    order = _drop_unscored(order, y_score)
    hits = np.flatnonzero(y_true[order])
    return float(hits[0] + 1) if len(hits) else np.nan


def mean_ci(values, bootstrap: int, rng) -> tuple[float, float]:
    v = np.asarray([x for x in values if not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan
    boots = rng.choice(v, size=(bootstrap, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(1.96 * boots.std())


# ----------------------------------------------------------------- loading
def load_lists(bundle: Path) -> dict[str, tuple[str, set[str]]]:
    """query_id -> (source accession, set of relevant accessions)."""
    t = pq.read_table(
        bundle / "queries.parquet",
        columns=["query_id", "accession", "contig_accession"],
    )
    return {
        r["query_id"]: (r["accession"], set(r["contig_accession"]))
        for r in t.to_pylist()
    }


def load_list_column(path: Path, col: str, fields: list[str]):
    """query_id -> dict(field -> np.ndarray) for a list<struct> column."""
    t = pq.read_table(path, columns=["query_id", col])
    arr = t[col].combine_chunks()
    offsets = np.asarray(arr.offsets)
    flat = arr.flatten()
    cols = {
        f: np.asarray(
            flat.field(f).to_pylist(), dtype=object if f == "accession" else float
        )
        for f in fields
    }
    out = {}
    for i, qid in enumerate(t["query_id"].to_pylist()):
        lo, hi = offsets[i], offsets[i + 1]
        out[qid] = {f: cols[f][lo:hi] for f in fields}
    return out


def load_graded() -> dict[tuple[str, str], float]:
    """(query_id, accession) -> best alignment identity over all 4571 accessions."""
    t = pq.read_table(GRADED, columns=["query_id", "accession", "identity"])
    best: dict[tuple[str, str], float] = {}
    for q, a, ident in zip(
        *(t[c].to_pylist() for c in ("query_id", "accession", "identity"))
    ):
        key = (q, a)
        if ident > best.get(key, -1.0):
            best[key] = ident
    return best


def load_organisms() -> dict[str, tuple[str, str]]:
    with open(TABLE_S12, newline="") as f:
        return {
            r["acc"]: (r["organism"], r["taxid"])
            for r in csv.DictReader(f, delimiter="\t")
        }


def impostor_class(ident: float | None) -> str:
    if ident is None:
        return "no-alignment"
    if ident >= 0.9:
        return "aligned>=0.9"
    if ident >= 0.8:
        return "near 0.8-0.9"
    if ident >= 0.5:
        return "homolog 0.5-0.8"
    return "weak <0.5"


# ----------------------------------------------------------------- scoring
def score_rung(rung, rate, variant, truth, removed, results, hits, graded, organisms):
    """Per-query metric rows for one (rung, rate, variant).

    truth:   qid -> set of relevant accessions for this variant
    removed: qid -> set of accessions dropped from the ranking (T2), else empty
    """
    rows = []
    for qid in sorted(results):
        res = results[qid]
        rel = truth[qid]
        drop = removed.get(qid, set())
        keep = np.array([a not in drop for a in res["accession"]], dtype=bool)
        accs = res["accession"][keep]
        y_score = res["score"][keep]
        y_true = np.array([a in rel for a in accs], dtype=int)
        n_rel = int(y_true.sum())
        row = {
            "rung": rung,
            "rate": float(rate),
            "variant": variant,
            "query_id": qid,
            "n_rel": n_rel,
            "n_acc_ranked": int(len(accs)),
        }
        if n_rel == 0:
            row.update(
                ap=np.nan,
                r_prec=np.nan,
                first_rel_acc_rank=np.nan,
                top1=np.nan,
                **{f"recall@{k}": np.nan for k in RECALL_KS},
            )
        else:
            row["ap"] = float(average_precision_score(y_true, y_score))
            row["r_prec"] = r_precision(y_true, y_score)
            for k in RECALL_KS:
                row[f"recall@{k}"] = recall_at_k(y_true, y_score, k)
            fr = first_relevant_rank(y_true, y_score)
            row["first_rel_acc_rank"] = fr
            row["top1"] = float(fr == 1.0)

        # vector-level view from the top-1000 hits (score-descending)
        h = hits[qid]
        hk = np.array([a not in drop for a in h["accession"]], dtype=bool)
        h_acc, h_score = h["accession"][hk], h["score"][hk]
        is_rel = np.array([a in rel for a in h_acc], dtype=bool)
        rel_pos = np.flatnonzero(is_rel)
        imp_pos = np.flatnonzero(~is_rel)
        row["n_hits"] = int(len(h_acc))
        row["last_hit_score"] = float(h_score[-1]) if len(h_score) else np.nan
        if len(rel_pos):
            row["first_rel_vec_rank"] = float(rel_pos[0] + 1)
            row["true_score"] = float(h_score[rel_pos[0]])
            row["n_impostor_vecs_above"] = int((~is_rel[: rel_pos[0]]).sum())
            row["n_rel_vecs_top1000"] = int(len(rel_pos))
        else:
            row["first_rel_vec_rank"] = np.nan
            row["true_score"] = np.nan
            row["n_impostor_vecs_above"] = np.nan
            row["n_rel_vecs_top1000"] = 0
        if len(imp_pos):
            j = imp_pos[0]
            imp_acc = h_acc[j]
            row["impostor_score"] = float(h_score[j])
            row["impostor_acc"] = imp_acc
            ident = graded.get((qid, imp_acc))
            row["impostor_identity"] = np.nan if ident is None else ident
            row["impostor_class"] = impostor_class(ident)
            src = truth_source[qid]
            row["impostor_same_organism"] = float(
                organisms.get(imp_acc, ("?", ""))[0] == organisms.get(src, ("!", ""))[0]
            )
            row["impostor_organism"] = organisms.get(imp_acc, ("?", ""))[0]
        else:
            row["impostor_score"] = np.nan
            row["impostor_acc"] = None
            row["impostor_identity"] = np.nan
            row["impostor_class"] = "none"
            row["impostor_same_organism"] = np.nan
            row["impostor_organism"] = None
        row["margin"] = row["true_score"] - row["impostor_score"]
        # true vector missing from top-1000 => margin is below the k-th score
        row["margin_negative"] = float(
            (row["margin"] < 0) if not np.isnan(row["margin"]) else (n_rel > 0)
        )
        rows.append(row)
    return rows


# ----------------------------------------------------------------- summary
def summarize(rows, manifest, bootstrap, rng):
    by = defaultdict(list)
    for r in rows:
        by[(r["rung"], r["variant"], r["rate"])].append(r)
    out = []
    for (rung, variant, rate), rs in sorted(
        by.items(),
        key=lambda kv: (
            PURE.index(kv[0][0]) if kv[0][0] in PURE else 10 + NATIVE.index(kv[0][0]),
            kv[0][1],
            kv[0][2],
        ),
    ):
        scored = [r for r in rs if r["n_rel"] > 0]
        row = {
            "rung": rung,
            "variant": variant,
            "rate": rate,
            "n_acc": manifest["rungs"][rung]["accessions"],
            "n_vectors": manifest["rungs"][rung]["vectors"],
            "n_queries": len(rs),
            "n_scored": len(scored),
            "mean_n_rel": float(np.mean([r["n_rel"] for r in scored])),
        }
        for m in ["r_prec", "recall@7", "recall@100", "ap", "top1"]:
            mu, ci = mean_ci([r[m] for r in scored], bootstrap, rng)
            row[m], row[m + "_ci"] = mu, ci
        for c in VEC_RANK_CUTS:
            row[f"frac_first_rel_vec_rank<={c}"] = float(
                np.mean(
                    [
                        (not np.isnan(r["first_rel_vec_rank"]))
                        and r["first_rel_vec_rank"] <= c
                        for r in scored
                    ]
                )
            )
        row["frac_first_rel_acc_rank<=100"] = float(
            np.mean(
                [
                    (not np.isnan(r["first_rel_acc_rank"]))
                    and r["first_rel_acc_rank"] <= 100
                    for r in scored
                ]
            )
        )
        row["frac_margin_negative"] = float(
            np.mean([r["margin_negative"] for r in scored])
        )
        margins = np.array([r["margin"] for r in scored if not np.isnan(r["margin"])])
        row["median_margin"] = float(np.median(margins)) if len(margins) else np.nan
        row["mean_true_score"] = float(np.nanmean([r["true_score"] for r in scored]))
        row["mean_impostor_score"] = float(
            np.nanmean([r["impostor_score"] for r in scored])
        )
        row["median_impostor_vecs_above"] = float(
            np.nanmedian([r["n_impostor_vecs_above"] for r in scored])
        )
        out.append(row)
    return out


def strata(rows, aq50, bootstrap, rng):
    """R@Rq by |A_q^50| bin, per (rung, variant, rate)."""
    by = defaultdict(list)
    for r in rows:
        if r["n_rel"] == 0:
            continue
        n50 = aq50[r["query_id"]]
        label = next(lab for lo, hi, lab in AQ_BINS if lo <= n50 <= hi)
        by[(r["rung"], r["variant"], r["rate"], label)].append(r)
    out = []
    for (rung, variant, rate, label), rs in sorted(by.items()):
        mu, ci = mean_ci([r["r_prec"] for r in rs], bootstrap, rng)
        r7, _ = mean_ci([r["recall@7"] for r in rs], bootstrap, rng)
        out.append(
            {
                "rung": rung,
                "variant": variant,
                "rate": rate,
                "aq50_bin": label,
                "n_queries": len(rs),
                "mean_n_rel": float(np.mean([r["n_rel"] for r in rs])),
                "r_prec": mu,
                "r_prec_ci": ci,
                "recall@7": r7,
                "frac_margin_negative": float(
                    np.mean([r["margin_negative"] for r in rs])
                ),
            }
        )
    return out


def impostor_table(rows):
    by = defaultdict(lambda: defaultdict(int))
    same = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["n_rel"] == 0:
            continue
        key = (r["rung"], r["variant"], r["rate"])
        by[key][r["impostor_class"]] += 1
        if not np.isnan(r["impostor_same_organism"]):
            same[key][0] += int(r["impostor_same_organism"])
            same[key][1] += 1
        if r["margin_negative"]:
            by[key]["(neg-margin) " + r["impostor_class"]] += 1
    classes = [
        "aligned>=0.9",
        "near 0.8-0.9",
        "homolog 0.5-0.8",
        "weak <0.5",
        "no-alignment",
        "none",
    ]
    out = []
    for key in sorted(by):
        n = sum(by[key][c] for c in classes)
        row = {"rung": key[0], "variant": key[1], "rate": key[2], "n": n}
        for c in classes:
            row[c] = by[key][c] / n
        for c in classes:
            row["negmargin:" + c] = by[key]["(neg-margin) " + c]
        row["frac_same_organism"] = same[key][0] / max(1, same[key][1])
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_parquet(path: Path, rows: list[dict]):
    import pyarrow as pa

    cols = {k: [r[k] for r in rows] for k in rows[0]}
    pq.write_table(pa.table(cols), path)


def fmt(mu, ci):
    return "nan" if np.isnan(mu) else f"{mu:.3f} ± {ci:.3f}"


def write_markdown(path: Path, summary, strata_rows, imp_rows):
    lines = [
        "# Scale decomposition: sra50 queries, fixed relevance",
        "",
        "R@Rq, recall@7, AUPRC: mean over queries with ≥1 relevant accession, ±1.96 bootstrap SE.",
        "margin = top relevant vector score − top non-relevant vector score (top-1000 hits);",
        "a query whose relevant vectors fall outside the top-1000 counts as negative margin.",
        "",
        "| rung | variant | rate | accs | vectors (M) | mean |A_q| | R@Rq | recall@7 | recall@100 | AUPRC | top-1 | rel-vec ≤1 | ≤10 | ≤100 | ≤1000 | neg margin | median margin | mean true | mean impostor |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['rung']} | {s['variant']} | {s['rate']:.2f} | {s['n_acc']} | {s['n_vectors'] / 1e6:.0f} | "
            f"{s['mean_n_rel']:.1f} | {fmt(s['r_prec'], s['r_prec_ci'])} | {fmt(s['recall@7'], s['recall@7_ci'])} | "
            f"{fmt(s['recall@100'], s['recall@100_ci'])} | {fmt(s['ap'], s['ap_ci'])} | {s['top1']:.3f} | "
            f"{s['frac_first_rel_vec_rank<=1']:.3f} | {s['frac_first_rel_vec_rank<=10']:.3f} | "
            f"{s['frac_first_rel_vec_rank<=100']:.3f} | {s['frac_first_rel_vec_rank<=1000']:.3f} | "
            f"{s['frac_margin_negative']:.3f} | {s['median_margin']:.3f} | {s['mean_true_score']:.3f} | "
            f"{s['mean_impostor_score']:.3f} |"
        )
    lines += [
        "",
        "## R@Rq by |A_q^50| (relevant-set size at sra50), rate 0.10",
        "",
        "| rung | variant | bin | n | mean |A_q| | R@Rq | recall@7 | neg margin |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in strata_rows:
        if s["rate"] != 0.10:
            continue
        lines.append(
            f"| {s['rung']} | {s['variant']} | {s['aq50_bin']} | {s['n_queries']} | {s['mean_n_rel']:.1f} | "
            f"{fmt(s['r_prec'], s['r_prec_ci'])} | {s['recall@7']:.3f} | {s['frac_margin_negative']:.3f} |"
        )
    lines += [
        "",
        "## Best-impostor classes (fraction of scored queries), by alignment identity of the query to the impostor accession (graded.parquet, no cutoff)",
        "",
        "| rung | variant | rate | n | ≥0.9 | 0.8-0.9 | 0.5-0.8 | <0.5 | no aln | same organism |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in imp_rows:
        lines.append(
            f"| {s['rung']} | {s['variant']} | {s['rate']:.2f} | {s['n']} | {s['aligned>=0.9']:.3f} | "
            f"{s['near 0.8-0.9']:.3f} | {s['homolog 0.5-0.8']:.3f} | {s['weak <0.5']:.3f} | "
            f"{s['no-alignment']:.3f} | {s['frac_same_organism']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------- figures
SERIES = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
]  # fixed categorical order: rates 0.00, 0.05, 0.10
TEXT2 = "#52514e"


def plot_rprec(summary, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    for ci_, rate in enumerate([0.0, 0.05, 0.10]):
        pure = [s for s in summary if s["variant"] == "pure" and s["rate"] == rate]
        pure.sort(key=lambda s: s["n_vectors"])
        x = [s["n_vectors"] for s in pure]
        y = [s["r_prec"] for s in pure]
        e = [s["r_prec_ci"] for s in pure]
        ax.errorbar(
            x,
            y,
            yerr=e,
            color=SERIES[ci_],
            lw=2,
            marker="o",
            ms=5,
            capsize=2,
            label=f"pure distractors, {rate:.0%} noise",
        )
        for variant, mk, fill in (("T2", "s", "none"), ("T1", "^", SERIES[ci_])):
            nat = [s for s in summary if s["variant"] == variant and s["rate"] == rate]
            nat.sort(key=lambda s: s["n_vectors"])
            ax.errorbar(
                [s["n_vectors"] for s in nat],
                [s["r_prec"] for s in nat],
                yerr=[s["r_prec_ci"] for s in nat],
                color=SERIES[ci_],
                ls="none",
                marker=mk,
                ms=7,
                mfc=fill,
                mec=SERIES[ci_],
                mew=1.5,
                capsize=2,
                label=(f"native index, {variant}" if ci_ == 2 else None),
            )
    ax.set_xscale("log")
    ax.set_xlabel("index size (vectors)")
    ax.set_ylabel("R@R$_q$ (sra50 queries, fixed relevance)")
    ax.set_ylim(0, 1)
    ax.grid(True, which="major", color="#e6e5e1", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=TEXT2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title(
        "sra50 queries, fixed relevance. lines: pure distractors; hollow: native T2; filled: native T1",
        fontsize=8,
        color=TEXT2,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out.parent / (out.name + ".png"))
    fig.savefig(out.parent / (out.name + ".pdf"))
    plt.close(fig)


def plot_margin(rows, out: Path, rate=0.10):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [(r, "pure") for r in PURE] + [("n541", "T2"), ("n4571", "T2")]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), dpi=150)
    ax = axes[0]
    pos = np.arange(len(order))
    true_d, imp_d = [], []
    for rung, variant in order:
        rs = [
            r
            for r in rows
            if r["rung"] == rung
            and r["variant"] == variant
            and r["rate"] == rate
            and r["n_rel"] > 0
        ]
        true_d.append([r["true_score"] for r in rs if not np.isnan(r["true_score"])])
        imp_d.append(
            [r["impostor_score"] for r in rs if not np.isnan(r["impostor_score"])]
        )
    for d, off, col, lab in (
        (true_d, -0.18, SERIES[0], "best relevant vector"),
        (imp_d, 0.18, SERIES[1], "best non-relevant vector"),
    ):
        bp = ax.boxplot(
            d, positions=pos + off, widths=0.3, showfliers=False, patch_artist=True
        )
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.35, edgecolor=col, lw=1.2)
        for k in ("whiskers", "caps", "medians"):
            for l in bp[k]:
                l.set(color=col, lw=1.2)
        ax.plot([], [], color=col, lw=6, alpha=0.5, label=lab)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{r}\n{v}" for r, v in order], fontsize=8)
    ax.set_ylabel(f"cosine score, {rate:.0%} noise")
    ax.set_ylim(0.4, 0.95)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    ax.grid(True, axis="y", color="#e6e5e1", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = axes[1]
    for i, (rung, variant) in enumerate(order):
        rs = [
            r
            for r in rows
            if r["rung"] == rung
            and r["variant"] == variant
            and r["rate"] == rate
            and r["n_rel"] > 0
        ]
        m = np.array([r["margin"] if not np.isnan(r["margin"]) else -1.0 for r in rs])
        m.sort()
        ax.step(
            m,
            np.arange(1, len(m) + 1) / len(m),
            where="post",
            lw=1.6,
            color=plt.cm.Blues(0.35 + 0.6 * i / (len(order) - 1))
            if variant == "pure"
            else SERIES[1],
            ls="-" if variant == "pure" else "--",
            label=f"{rung} {variant}",
        )
    ax.axvline(0, color=TEXT2, lw=0.8, ls=":")
    ax.set_xlim(-0.3, 0.5)
    ax.set_xlabel("margin = best relevant − best non-relevant score\n(relevant outside top-1000 → −1)")
    ax.set_ylabel("fraction of queries ≤ margin")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(True, color="#e6e5e1", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out.parent / (out.name + ".png"))
    fig.savefig(out.parent / (out.name + ".pdf"))
    plt.close(fig)


# ----------------------------------------------------------------- main
truth_source: dict[str, str] = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "scored"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--rungs", default=",".join(PURE + NATIVE))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    manifest = json.loads((EXP / "subsets/manifest.json").read_text())
    sra50 = load_lists(SRA50_BUNDLE)
    truth_source.update({q: src for q, (src, _) in sra50.items()})
    aq50 = {q: len(rel) for q, (_, rel) in sra50.items()}
    graded = load_graded()
    organisms = load_organisms()
    print(
        f"sra50 queries {len(sra50)}, graded pairs {len(graded)}, organisms {len(organisms)}"
    )

    all_rows = []
    for rung in args.rungs.split(","):
        subset = set((EXP / f"subsets/{rung}.txt").read_text().split())
        if rung in NATIVE:
            native = load_lists(NATIVE_BUNDLE[rung])
            assert set(native) == set(sra50)
            for q in sra50:
                assert sra50[q][1] <= native[q][1], q
                assert native[q][1] <= subset, q
            variants = {
                "T1": ({q: native[q][1] for q in sra50}, {}),
                "T2": (
                    {q: sra50[q][1] for q in sra50},
                    {q: native[q][1] - sra50[q][1] for q in sra50},
                ),
                "T3": ({q: sra50[q][1] for q in sra50}, {}),
            }
        else:
            for q in sra50:
                assert sra50[q][1] <= subset, q
            variants = {"pure": ({q: sra50[q][1] for q in sra50}, {})}
        for rate in RATES:
            rdir = EXP / "results" / rung / RES_SUB
            rpath, hpath = (
                rdir / f"mut{rate}.parquet",
                rdir / "hits" / f"mut{rate}.parquet",
            )
            if not rpath.exists():
                print(f"skip {rung} {rate}: missing {rpath}")
                continue
            results = load_list_column(rpath, "results", ["accession", "score"])
            hits = load_list_column(hpath, "hits", ["accession", "score"])
            assert set(results) == set(sra50) == set(hits), rung
            n_acc = {len(v["accession"]) for v in results.values()}
            assert n_acc == {len(subset)}, (rung, n_acc)
            for variant, (truth, removed) in variants.items():
                rows = score_rung(
                    rung,
                    rate,
                    variant,
                    truth,
                    removed,
                    results,
                    hits,
                    graded,
                    organisms,
                )
                all_rows.extend(rows)
                sc = [r["r_prec"] for r in rows if r["n_rel"] > 0]
                print(
                    f"{rung:>6} {variant:>4} mut{rate}: R@Rq {np.mean(sc):.3f}  n={len(sc)}"
                )

    summary = summarize(all_rows, manifest, args.bootstrap, rng)
    strata_rows = strata(all_rows, aq50, args.bootstrap, rng)
    imp_rows = impostor_table(all_rows)
    write_parquet(out / "per_query.parquet", all_rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "strata_aq50.csv", strata_rows)
    write_csv(out / "impostor_classes.csv", imp_rows)
    write_markdown(out / "summary.md", summary, strata_rows, imp_rows)
    plot_rprec(summary, out / "fig_rprec_vs_vectors")
    plot_margin(all_rows, out / "fig_margin_mut0.10")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
