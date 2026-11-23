"""Extreme-value model of retrieval vs database scale on the pure ladder.

Model. For a query q the index holds a fixed part (the 50 sra50 accessions,
present at every rung) and a pure part of n accessions drawn at random from
the 2593-accession pool, none of which is relevant to any sra50 query. The
score of a relevant accession does not depend on n. A pure accession's score
(max cosine over its vectors) is an exchangeable draw, so the number of pure
accessions scoring above a level t is Poisson with mean (n / n0) * K_q(t),
n0 = 2593. K_q is fitted per query on the pure accessions scored in the
largest rung's top-1000 (k_q of them, all above the top-1000 threshold u_q)
as a peaks-over-threshold tail:
    exponential  K_q(t) = k_q exp(-(t - u_q) / beta_q)            (xi = 0)
    GPD          K_q(t) = k_q (1 + xi (t - u_q) / beta_q)^(-1/xi)  (xi < 0: bounded)
The top order statistic of the exponential tail is Gumbel with location
u_q + beta_q ln(k_q n / n0): the best impostor grows like beta * ln n. The
GPD with xi < 0 saturates at u_q + beta_q / |xi|.

Prediction for a relevant accession i with score t_i, r_i relevant
accessions above it and f_q(t_i) fixed (sra50) impostors above it:
    P(rank_i <= R) = P(Poisson(lambda) <= R - 1 - r_i - f_q(t_i)),
    lambda = (n / n0) * K_q(t_i).
R@Rq = mean_i P(rank_i <= R) with R = |A_q|; top-1 = P(rank of best = 1).
Relevant accessions outside the p50 top-1000 are unscored at every rung
(no credit, as in the scorer).

Validation: n = 0 (p50) reproduces the observed p50 numbers by construction
(fixed part read off the p50 scores); n = 491 (p541) and 1450 (p1500) test
exchangeability plus the tail form inside the fitted range; n = 4521 (n4571
T2, related-but-not-relevant accessions included) tests extrapolation past
the fitted range against a harder-than-pure index.

    python -I evt.py [--out scored]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import genpareto, poisson

EXP = Path(__file__).resolve().parent
RES_SUB = Path("locale@8vqiabk9/exact-subset/top1000")
SRA50_BUNDLE = Path("/pscratch/sd/r/rsynk/locale-data/constructed/sra50/bundle")
RATES = ["0.00", "0.05", "0.10"]
N0 = 2593  # pure accessions at p2643
LOGAN_ACCESSIONS = 27_300_000
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
TEXT2 = "#52514e"
GRID = {
    "p50": 0,
    "p541": 491,
    "p1500": 1450,
    "p2643": 2593,
    "n4571(T2)": 4571 - 50,
    "1e4": 1e4,
    "1e5": 1e5,
    "1e6": 1e6,
    "Logan 2.7e7": LOGAN_ACCESSIONS,
}
OBS_KEY = {
    "p50": ("p50", "pure"),
    "p541": ("p541", "pure"),
    "p1500": ("p1500", "pure"),
    "p2643": ("p2643", "pure"),
    "n4571(T2)": ("n4571", "T2"),
}


def load_scores(path: Path) -> dict[str, dict[str, float]]:
    t = pq.read_table(path, columns=["query_id", "results"])
    return {
        r["query_id"]: {p["accession"]: p["score"] for p in r["results"]}
        for r in t.to_pylist()
    }


def load_threshold(path: Path) -> dict[str, float]:
    """Per query: score of the last (1000th) vector hit, the top-k cut."""
    t = pq.read_table(path, columns=["query_id", "hits"])
    return {r["query_id"]: min(h["score"] for h in r["hits"]) for r in t.to_pylist()}


def load_lists(bundle: Path):
    t = pq.read_table(
        bundle / "queries.parquet", columns=["query_id", "contig_accession"]
    )
    return {r["query_id"]: set(r["contig_accession"]) for r in t.to_pylist()}


class QueryModel:
    def __init__(
        self, qid, rel_scores, n_rel, fixed_scores, pure_scores, u, beta_fallback
    ):
        self.qid = qid
        self.t = np.array(
            sorted(rel_scores, reverse=True)
        )  # scored relevant accessions
        self.R = n_rel
        self.n_unscored = n_rel - len(self.t)
        self.fixed = np.array(sorted(fixed_scores, reverse=True))
        self.pure = np.array(sorted(pure_scores, reverse=True))
        self.u = u
        self.k = len(self.pure)
        self.xi = 0.0
        self.beta_own = float((self.pure - u).mean()) if self.k else np.nan
        self.beta = self.beta_own if self.k >= 20 else beta_fallback

    def _S(self, x: float) -> float:
        """Fitted tail survival at standardized excess x (exponential or GPD)."""
        if self.xi == 0.0:
            return math.exp(-x)
        base = 1.0 + self.xi * x
        if base <= 0:
            return 0.0 if self.xi < 0 else float("inf")
        return base ** (-1.0 / self.xi)

    def K(self, t: float) -> float:
        """Expected pure accessions above t at n = n0.

        Empirical count inside the observed range [u, s_max] (exact at n0 and
        binomially thinned for n < n0); the fitted tail is used only beyond
        the observed maximum, anchored so that K(s_max) = 1, and below the
        top-1000 threshold (queries that are already lost).
        """
        if self.k == 0:
            return 0.0
        s_max = self.pure[0]
        if self.u <= t <= s_max:
            return float((self.pure > t).sum())
        x = (t - self.u) / self.beta
        if t < self.u:
            return self.k * self._S(x)
        denom = self._S((s_max - self.u) / self.beta)
        if denom <= 0.0:  # observed max already past the fitted GPD endpoint
            return math.exp(-(t - s_max) / self.beta)
        return self._S(x) / denom

    def predict(self, n: float):
        """(top1, R@Rq, recall@7) at n pure accessions."""
        probs, rec7 = [], []
        for i, t in enumerate(self.t):
            f_above = int((self.fixed > t).sum())
            lam = (n / N0) * self.K(t)
            slack = self.R - 1 - i - f_above
            probs.append(0.0 if slack < 0 else float(poisson.cdf(slack, lam)))
            slack7 = 7 - 1 - i - f_above
            rec7.append(0.0 if slack7 < 0 else float(poisson.cdf(slack7, lam)))
        probs += [0.0] * self.n_unscored
        rec7 += [0.0] * self.n_unscored
        t0 = self.t[0]
        top1 = 0.0 if (self.fixed > t0).any() else math.exp(-(n / N0) * self.K(t0))
        return top1, float(np.mean(probs)), float(np.mean(rec7))

    def typical_max_pure(self, n: float) -> float:
        """Level where the expected count of pure accessions above it is 1."""
        if self.k == 0 or n <= 0:
            return np.nan
        target = N0 / n  # K(t) at n0 that gives one expected exceedance at n
        if target >= 1.0:
            idx = min(int(math.floor(target)) - 1, self.k - 1)
            return float(self.pure[idx]) if target < self.k else float(self.u)
        x_max = (self.pure[0] - self.u) / self.beta
        if self.xi == 0.0:
            return self.pure[0] + self.beta * math.log(1.0 / target)
        if 1.0 + self.xi * x_max <= 0.0:
            return self.pure[0] + self.beta * math.log(1.0 / target)
        base = (1.0 + self.xi * x_max) * target ** (-self.xi)
        return self.u + self.beta * (base - 1.0) / self.xi


def observed(summary_csv: Path):
    out = {}
    for r in csv.DictReader(open(summary_csv)):
        out[(r["rung"], r["variant"], float(r["rate"]))] = {
            "top1": float(r["top1"]),
            "r_prec": float(r["r_prec"]),
            "recall@7": float(r["recall@7"]),
            "impostor": float(r["mean_impostor_score"]),
        }
    return out


def fmt(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "scored"))
    args = ap.parse_args()
    out = Path(args.out)
    manifest = json.loads((EXP / "subsets/manifest.json").read_text())
    v50 = manifest["rungs"]["p50"]["vectors"]
    vec_per_pure_acc = (manifest["rungs"]["p2643"]["vectors"] - v50) / N0
    sra50_accs = set((EXP / "subsets/p50.txt").read_text().split())
    pure_accs = set((EXP / "subsets/p2643.txt").read_text().split()) - sra50_accs
    assert len(pure_accs) == N0
    lists = load_lists(SRA50_BUNDLE)
    obs = observed(out / "summary.csv")

    md = [
        "# Extreme-value model of scale degradation (pure ladder, 8vqiabk9)",
        "",
        "Per query: fixed sra50 part + exchangeable pure accessions; relevant scores fixed; pure",
        "accessions above t ~ Poisson((n/2593) K_q(t)) with K_q a peaks-over-threshold tail fitted",
        "on the p2643 top-1000 (exponential: best impostor ~ u + beta ln n; GPD with pooled xi).",
        "Fit on p2643 only; p541/p1500 are in-range checks, n4571 T2 an out-of-range check on a",
        "harder (related accessions) index, so the model should sit above it.",
        "",
    ]
    rows_out, per_query, fig_data = [], [], {}
    for rate in RATES:
        rdir = EXP / "results"
        s2643 = load_scores(rdir / "p2643" / RES_SUB / f"mut{rate}.parquet")
        s50 = load_scores(rdir / "p50" / RES_SUB / f"mut{rate}.parquet")
        u = load_threshold(rdir / "p2643" / RES_SUB / "hits" / f"mut{rate}.parquet")
        betas = []
        for qid in s2643:
            pure = [s for a, s in s2643[qid].items() if a in pure_accs and s > -2]
            if len(pure) >= 20:
                betas.append(np.mean(np.array(pure) - u[qid]))
        beta_med = float(np.median(betas))

        models, exc_all = {}, []
        for qid in s2643:
            rel = lists[qid]
            rel_scores = [s50[qid][a] for a in rel if s50[qid][a] > -2]
            assert rel_scores, qid
            fixed = [
                s
                for a, s in s50[qid].items()
                if a in sra50_accs and a not in rel and s > -2
            ]
            pure = [s for a, s in s2643[qid].items() if a in pure_accs and s > -2]
            m = QueryModel(qid, rel_scores, len(rel), fixed, pure, u[qid], beta_med)
            models[qid] = m
            if m.k >= 20:
                exc_all.append((m.pure - m.u) / m.beta_own)
        exc_all = np.concatenate(exc_all)
        xi, _, sig = genpareto.fit(exc_all, floc=0)
        surv = [float((exc_all > x).mean()) for x in (1, 2, 3, 4)]
        ks = [m.k for m in models.values()]
        md += [
            f"## rate {rate}",
            "",
            f"- queries {len(models)}; pure accessions scored per query: median {np.median(ks):.0f}, "
            f"min {min(ks)}; beta median {beta_med:.4f}, IQR {np.percentile(betas, 25):.4f}-{np.percentile(betas, 75):.4f}",
            f"- pooled GPD shape of standardized excesses xi = {xi:+.3f} (sigma {sig:.3f}); "
            f"survival at 1/2/3/4 beta: {surv[0]:.3f}/{surv[1]:.3f}/{surv[2]:.3f}/{surv[3]:.3f} "
            f"(exponential: 0.368/0.135/0.050/0.018)",
            "",
        ]
        for tail, xi_use in (("exponential", 0.0), ("GPD", float(xi))):
            for m in models.values():
                m.xi = xi_use
            md += [
                f"### {tail} tail (xi = {xi_use:+.3f})",
                "",
                "| n pure accs | vectors | obs top-1 | pred top-1 | obs R@Rq | pred R@Rq | obs recall@7 | pred recall@7 | pred typical max pure | obs mean impostor |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            curve = []
            for label, n in GRID.items():
                preds = np.array([m.predict(n) for m in models.values()])
                tmax = (
                    float(np.nanmean([m.typical_max_pure(n) for m in models.values()]))
                    if n > 0
                    else np.nan
                )
                nvec = v50 + n * vec_per_pure_acc
                o = (
                    obs.get((*OBS_KEY[label], float(rate)))
                    if label in OBS_KEY
                    else None
                )
                row = {
                    "rate": float(rate),
                    "tail": tail,
                    "xi": xi_use,
                    "label": label,
                    "n_pure": n,
                    "vectors": nvec,
                    "pred_top1": preds[:, 0].mean(),
                    "pred_r_prec": preds[:, 1].mean(),
                    "pred_recall7": preds[:, 2].mean(),
                    "pred_typical_max": tmax,
                    "obs_top1": o["top1"] if o else np.nan,
                    "obs_r_prec": o["r_prec"] if o else np.nan,
                    "obs_recall7": o["recall@7"] if o else np.nan,
                    "obs_impostor": o["impostor"] if o else np.nan,
                }
                rows_out.append(row)
                curve.append(row)
                md.append(
                    f"| {label} ({n:,.0f}) | {nvec / 1e9:.2f}B | {fmt(row['obs_top1'])} | {fmt(row['pred_top1'])} | "
                    f"{fmt(row['obs_r_prec'])} | {fmt(row['pred_r_prec'])} | {fmt(row['obs_recall7'])} | "
                    f"{fmt(row['pred_recall7'])} | {fmt(row['pred_typical_max'])} | {fmt(row['obs_impostor'])} |"
                )
            md.append("")
            ns = np.logspace(0, math.log10(LOGAN_ACCESSIONS), 36)
            pr = np.array(
                [[m.predict(n)[1] for m in models.values()] for n in ns]
            ).mean(axis=1)
            pt = np.array(
                [[m.predict(n)[0] for m in models.values()] for n in ns]
            ).mean(axis=1)
            fig_data[(rate, tail)] = (v50 + ns * vec_per_pure_acc, pr, pt, curve)
        for m in models.values():
            per_query.append(
                {
                    "rate": float(rate),
                    "query_id": m.qid,
                    "k": m.k,
                    "u": m.u,
                    "beta": m.beta_own,
                    "true_best": float(m.t[0]),
                    "n_rel": m.R,
                    "n_unscored_rel": m.n_unscored,
                    "fixed_above_best": int((m.fixed > m.t[0]).sum()),
                    "excess_best": float(m.t[0] - m.u),
                }
            )

    with open(out / "evt_predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    with open(out / "evt_per_query.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_query[0]))
        w.writeheader()
        w.writerows(per_query)
    (out / "evt_summary.md").write_text("\n".join(md) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150, sharex=True)
    for ci, rate in enumerate(RATES):
        for tail, ls in (("GPD", "-"), ("exponential", "--")):
            xv, pr, pt, curve = fig_data[(rate, tail)]
            for ax, pred in ((axes[0], pr), (axes[1], pt)):
                ax.plot(
                    xv,
                    pred,
                    color=SERIES[ci],
                    lw=2 if tail == "GPD" else 1.2,
                    ls=ls,
                    label=(
                        f"{float(rate):.0%} noise, {tail} tail"
                        if (ci == 2 or tail == "GPD")
                        else None
                    ),
                )
        xv, pr, pt, curve = fig_data[(rate, "GPD")]
        for ax, key in ((axes[0], "obs_r_prec"), (axes[1], "obs_top1")):
            pure_pts = [
                c for c in curve if c["label"] in ("p50", "p541", "p1500", "p2643")
            ]
            ax.plot(
                [c["vectors"] for c in pure_pts],
                [c[key] for c in pure_pts],
                ls="none",
                marker="o",
                ms=6,
                color=SERIES[ci],
                label="observed, pure rungs" if ci == 2 else None,
            )
            nat = [c for c in curve if c["label"].startswith("n4571")]
            ax.plot(
                [c["vectors"] for c in nat],
                [c[key] for c in nat],
                ls="none",
                marker="s",
                ms=7,
                mfc="none",
                mec=SERIES[ci],
                mew=1.5,
                label="observed, n4571 T2" if ci == 2 else None,
            )
    for ax, yl in ((axes[0], "R@R$_q$"), (axes[1], "top-1 accession correct")):
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel("index size (vectors)")
        ax.set_ylabel(yl)
        ax.axvline(manifest["rungs"]["p2643"]["vectors"], color=TEXT2, lw=0.8, ls=":")
        ax.grid(True, color="#e6e5e1", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    axes[0].set_title(
        "Peaks-over-threshold model fit on the 975M-vector rung (dotted line), extrapolated to Logan scale",
        fontsize=8,
        color=TEXT2,
        loc="left",
    )
    fig.tight_layout()
    fig.savefig(out / "fig_evt.png")
    fig.savefig(out / "fig_evt.pdf")
    print((out / "evt_summary.md").read_text())


if __name__ == "__main__":
    main()
