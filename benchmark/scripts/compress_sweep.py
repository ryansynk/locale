"""compress_sweep.py <out.json> [--rows N] [--dims ...] [--bits ...]

PCA down-projection followed by (multi-bit) RaBitQ over the real SRA500 128/64 index of the best
checkpoint, searched with stride-32 queries. One pass over the index scores every (pca_dim, bits)
configuration at once on all GPUs and reports AUPRC at 0/5/10%.

Per configuration and index vector x (unit, 256-d):
  y  = x @ P[:, :d]                    uncentered PCA, as benchmark/src/pca.py
  z  = (y - c_d) @ R_d                 centroid of the projected sample, seeded random rotation
  o  = z / ||z||
  code = B-bit grid point per coordinate (odd half-integers, per-vector scale chosen to maximise
         cos(o, code)); B = 1 is the sign code of 1-bit RaBitQ
  <q, y> ~= <q, c_d> + ||z|| / <o, code> * <q @ R_d, code>      (one fp32 factor per vector)
bits == 0 stands for the fp32 PCA vectors themselves (exact scan in the projected space).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # benchmark/, for `src`
from src.config import EncoderConfig  # noqa: E402
from src.dense_index import query_chunks_for, reverse_complement  # noqa: E402
from src.encoders import LOCALEEncoder  # noqa: E402
from src.fbin import _load_fbin_mmap, read_fbin_rows  # noqa: E402
from src.topk_regroup import build_hits_frame, regroup_topk_hits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--rows", type=int, default=None, help="only the first N index rows (debug)")
ap.add_argument("--dims", type=int, nargs="+", default=[32, 48, 64, 96, 128, 192, 256])
ap.add_argument("--bits", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8])
ap.add_argument("--block", type=int, default=262144)
ap.add_argument("--tc", type=int, nargs="*", default=[], help="transform-coding total bit budgets")
ap.add_argument("--stage1", nargs="*", default=[], help="dim:bits first-stage configs reranked by exact fp32 scores")
ap.add_argument("--k1", type=int, default=1000)
ap.add_argument("--index", default="/data/synkrp/locale/benchmark/indexes/sra500/locale@ft-l64-hn-t015-proj-w128s64-endwin30-minlen150")
ap.add_argument("--ckpt", default="/data/synkrp/locale/checkpoints/0a2wksrg/checkpoint2666.pth.tar")
ap.add_argument("--bundle", default="/data/synkrp/locale-data/constructed/sra500/bundle")
args = ap.parse_args()

B = Path(args.bundle)
IDX = Path(args.index)
RATES = ["0.00", "0.05", "0.10"]
TOPK = 100
D = torch.cuda.device_count()
t_start = time.time()

# ---------------------------------------------------------------- queries
meta = pl.read_parquet(IDX / "meta.parquet")
acc_names = meta["srr_id"].to_list()
starts = meta["start_row"].to_list()
acc_offsets = np.asarray(starts + [starts[-1] + meta["num_rows"][-1]], dtype=np.int64)
mm = _load_fbin_mmap(IDX / "embeddings.fbin")
n_total, dim = mm.shape
n_rows = min(args.rows or n_total, n_total)

enc = LOCALEEncoder(EncoderConfig(name="locale", checkpoint_path=args.ckpt, pooling="mean", max_seq_len=128,
                                  chunk_overlap=64, project=True, batch_size=2048, device="cuda:0"))
queries, chunk_query, feats = {}, {}, []
with torch.no_grad():
    for rate in RATES:
        q = pl.read_parquet(B / f"queries_mut{rate}.parquet")
        chunks, owner = [], []
        for qi, seq in enumerate(q["query_sequence"].to_list()):
            for s in (seq, reverse_complement(seq)):
                c = query_chunks_for(s, 128, "stride", 32)
                chunks += c
                owner += [qi] * len(c)
        queries[rate] = q
        chunk_query[rate] = np.asarray(owner, dtype=np.int64)
        feats.append(enc.encode(chunks).float().cpu())
Q = torch.cat(feats)  # (nq, 256)
q_bounds = np.cumsum([0] + [len(chunk_query[r]) for r in RATES])
nq = len(Q)
del enc
torch.cuda.empty_cache()
print(f"{n_rows:,} of {n_total:,} index rows, {nq} query chunks, {D} GPUs", flush=True)

# ---------------------------------------------------------------- PCA basis, centroids, rotations
gen = torch.Generator().manual_seed(0)
per_acc = max(1, 400_000 // len(acc_names))
ids = np.sort(torch.cat([s + torch.randperm(c, generator=gen)[: min(c, per_acc)]
                         for c, s in zip(meta["num_rows"].to_list(), starts)]).numpy())
ids = ids[ids < n_rows] if args.rows else ids
sample = torch.from_numpy(np.asarray(mm[ids], dtype=np.float32)).cuda()
evals, evecs = torch.linalg.eigh(sample.double().T @ sample.double())
P = evecs.flip(1).float().contiguous()  # (256, 256), columns by decreasing second moment
kept = (evals.flip(0).cumsum(0) / evals.sum()).cpu().numpy()
Ys = sample @ P
cent, rot = {}, {}
for d in args.dims:
    cent[d] = Ys[:, :d].mean(0).cpu()
    g = torch.Generator().manual_seed(1000 + d)
    qmat, rmat = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    rot[d] = (qmat * torch.sign(torch.diagonal(rmat))).float()
# transform coding: PCA coordinates kept in place, bits handed out greedily to the coordinate with the
# largest remaining distortion (variance * 4^-bits), each coordinate a Gaussian-optimal uniform quantiser
STEP = {1: 1.596, 2: 0.996, 3: 0.586, 4: 0.335, 5: 0.188, 6: 0.104, 7: 0.057, 8: 0.031}
tc_mean = Ys.mean(0).cpu()
tc_std = Ys.std(0).cpu()
tc_alloc = {}
for budget in args.tc:
    bits_i = np.zeros(dim, dtype=np.int64)
    dist = (tc_std.numpy().astype(np.float64)) ** 2
    for _ in range(budget):
        j = int(np.argmax(np.where(bits_i < 8, dist, -1)))
        bits_i[j] += 1
        dist[j] /= 4
    tc_alloc[budget] = bits_i
    print(f"tc {budget} bits: {int((bits_i > 0).sum())} coordinates, max {bits_i.max()} bits, histogram {np.bincount(bits_i).tolist()}", flush=True)
print("second moment kept:", {d: round(float(kept[d - 1]), 4) for d in args.dims}, flush=True)
del sample, Ys
CONFIGS = [(d, b) for d in args.dims for b in args.bits] + [("tc", t) for t in args.tc]
STAGE1 = [tuple(int(v) for v in x.split(":")) for x in args.stage1]
KAPPAS = torch.linspace(1.2, 6.0, 13)  # clipping point of the grid, in coordinate standard deviations


def quantize(o: torch.Tensor, bits: int):
    """(code, <o, code>) for unit rows ``o``: per row the best of the candidate grid scales."""
    n, d = o.shape
    if bits == 1:
        code = torch.where(o >= 0, 0.5, -0.5)
        return code, (o * code).sum(1)
    half = float(2 ** (bits - 1))
    best_cos = torch.full((n,), -1.0, device=o.device)
    best_code = torch.empty_like(o)
    best_ip = torch.empty(n, device=o.device)
    for kappa in KAPPAS.tolist():
        t = half * (d**0.5) / kappa
        code = (torch.floor(o * t) + 0.5).clamp_(-half + 0.5, half - 0.5)
        ip = (o * code).sum(1)
        cos = ip / code.norm(dim=1)
        better = cos > best_cos
        best_cos = torch.where(better, cos, best_cos)
        best_ip = torch.where(better, ip, best_ip)
        best_code[better] = code[better]
    return best_code, best_ip


def worker(g: int):
    dev = f"cuda:{g}"
    lo, hi = n_rows * g // D, n_rows * (g + 1) // D
    Pg = P.to(dev)
    Qg = Q.to(dev) @ Pg  # queries in the PCA basis
    qd = {d: Qg[:, :d].T.contiguous() for d in args.dims}  # (d, nq)
    qr = {d: (Qg[:, :d] @ rot[d].to(dev)).T.contiguous() for d in args.dims}
    qc = {d: Qg[:, :d] @ cent[d].to(dev) for d in args.dims}
    Rg = {d: rot[d].to(dev) for d in args.dims}
    Cg = {d: cent[d].to(dev) for d in args.dims}
    top_v = {c: torch.full((TOPK, nq), -float("inf"), device=dev) for c in CONFIGS}
    top_i = {c: torch.full((TOPK, nq), -1, dtype=torch.long, device=dev) for c in CONFIGS}
    cos_sum = {c: 0.0 for c in CONFIGS}
    s1_est = {c: torch.full((args.k1, nq), -float("inf"), device=dev) for c in STAGE1}
    s1_exact = {c: torch.full((args.k1, nq), -float("inf"), device=dev) for c in STAGE1}
    s1_id = {c: torch.full((args.k1, nq), -1, dtype=torch.long, device=dev) for c in STAGE1}
    tcq = {}
    for t, bits_i in tc_alloc.items():
        keep = torch.from_numpy(np.flatnonzero(bits_i > 0)).to(dev)
        b_k = torch.from_numpy(bits_i[bits_i > 0]).to(dev)
        step = torch.tensor([STEP[int(b)] for b in b_k.tolist()], device=dev) * tc_std.to(dev)[keep]
        lim = (2.0 ** (b_k - 1).float()) - 0.5
        tcq[t] = (keep, step, lim, tc_mean.to(dev)[keep], Qg[:, keep].T.contiguous(), Qg[:, keep] @ tc_mean.to(dev)[keep])
    import os

    fd = os.open(IDX / "embeddings.fbin", os.O_RDONLY)
    buf = np.empty((args.block, dim), dtype=np.float32)
    for bs in range(lo, hi, args.block):
        be = min(bs + args.block, hi)
        x = torch.from_numpy(read_fbin_rows(fd, bs, be, buf)).to(dev)
        y = x @ Pg
        base = torch.arange(bs, be, device=dev)
        s_full = (y @ Qg.T) if STAGE1 else None  # exact scores, for reranking first-stage candidates
        for t, (keep, step, lim, mu, q_t, qc_t) in tcq.items():
            zt = y[:, keep] - mu
            rec = (torch.floor(zt / step) + 0.5).clamp_(-lim, lim) * step
            ip = (zt * rec).sum(1)
            cos_sum[("tc", t)] += float((ip / (rec.norm(dim=1) * zt.norm(dim=1))).sum())
            s = (rec @ q_t) * ((zt * zt).sum(1) / ip)[:, None] + qc_t[None, :]
            v, i = torch.topk(s, min(TOPK, s.shape[0]), dim=0)
            cv = torch.cat([top_v[("tc", t)], v])
            ci = torch.cat([top_i[("tc", t)], base[i]])
            v2, j = torch.topk(cv, TOPK, dim=0)
            top_v[("tc", t)], top_i[("tc", t)] = v2, torch.gather(ci, 0, j)
        for d in args.dims:
            yd = y[:, :d]
            z = (yd - Cg[d]) @ Rg[d]
            r = z.norm(dim=1)
            o = z / r[:, None]
            for b in args.bits:
                if b == 0:
                    s = yd @ qd[d]
                else:
                    code, ip = quantize(o, b)
                    cos_sum[(d, b)] += float((ip / code.norm(dim=1)).sum())
                    s = (code @ qr[d]) * (r / ip)[:, None] + qc[d][None, :]
                v, i = torch.topk(s, min(TOPK, s.shape[0]), dim=0)
                cv = torch.cat([top_v[(d, b)], v])
                ci = torch.cat([top_i[(d, b)], base[i]])
                v2, j = torch.topk(cv, TOPK, dim=0)
                top_v[(d, b)], top_i[(d, b)] = v2, torch.gather(ci, 0, j)
                if (d, b) in STAGE1:
                    v, i = torch.topk(s, min(args.k1, s.shape[0]), dim=0)
                    ce = torch.cat([s1_est[(d, b)], v])
                    cx = torch.cat([s1_exact[(d, b)], torch.gather(s_full, 0, i)])
                    ci = torch.cat([s1_id[(d, b)], base[i]])
                    v2, j = torch.topk(ce, args.k1, dim=0)
                    s1_est[(d, b)], s1_exact[(d, b)], s1_id[(d, b)] = v2, torch.gather(cx, 0, j), torch.gather(ci, 0, j)
        if g == 0 and ((bs - lo) // args.block) % 10 == 0:
            print(f"  gpu0 {(be - lo) / (hi - lo):.0%} ({time.time() - t_start:.0f}s)", flush=True)
    os.close(fd)
    return ({c: top_v[c].cpu() for c in CONFIGS}, {c: top_i[c].cpu() for c in CONFIGS}, cos_sum,
            {c: (s1_est[c].cpu(), s1_exact[c].cpu(), s1_id[c].cpu()) for c in STAGE1})


with torch.no_grad(), ThreadPoolExecutor(D) as ex:
    parts = list(ex.map(worker, range(D)))
print(f"scan done ({time.time() - t_start:.0f}s)", flush=True)

# ---------------------------------------------------------------- scoring
truth = {}
q0 = pl.read_parquet(B / "queries_mut0.00.parquet")
for row in q0.iter_rows(named=True):
    truth[row["query_id"]] = set(row["contig_accession"])
acc_idx = {a: i for i, a in enumerate(acc_names)}


def auprc(vals: np.ndarray, idsx: np.ndarray, rate: str) -> float:
    owner = chunk_query[rate]
    hits = build_hits_frame(
        query_ids=queries[rate]["query_id"].to_list(), flat_query_pos=np.repeat(owner, TOPK),
        flat_vector_ids=idsx.ravel().astype(np.int64), flat_scores=vals.ravel().astype(np.float64),
        acc_offsets=acc_offsets, acc_names=acc_names, top_k=TOPK)
    res = regroup_topk_hits(hits, acc_names)
    aps = []
    for row in res.iter_rows(named=True):
        y_score = np.full(len(acc_names), -2.0)
        for p in row["results"]:
            y_score[acc_idx[p["accession"]]] = p["score"]
        y_true = np.zeros(len(acc_names), dtype=int)
        for a in truth[row["query_id"]]:
            if a in acc_idx:
                y_true[acc_idx[a]] = 1
        if y_true.sum() > 0:
            aps.append(average_precision_score(y_true, y_score))
    return float(np.mean(aps))


out = []
for c in CONFIGS:
    v = torch.cat([p[0][c] for p in parts])  # (D*TOPK, nq)
    i = torch.cat([p[1][c] for p in parts])
    v, j = torch.topk(v, TOPK, dim=0)
    i = torch.gather(i, 0, j)
    v, i = v.T.numpy(), i.T.numpy()  # (nq, TOPK)
    d, b = c
    if d == "tc":
        row = {"kind": "tc", "total_bits": b, "coords": int((tc_alloc[b] > 0).sum()), "bytes_per_vector": b / 8 + 4,
               "mean_code_cos": sum(p[2][c] for p in parts) / n_rows}
    else:
        row = {"kind": "rabitq" if b else "pca", "pca_dim": d, "bits": b,
               "bytes_per_vector": 4 * d if b == 0 else d * b / 8 + 4, "second_moment_kept": float(kept[d - 1]),
               "mean_code_cos": (sum(p[2][c] for p in parts) / n_rows) if b else 1.0}
    for k, rate in enumerate(RATES):
        row[f"auprc_{rate}"] = auprc(v[q_bounds[k]:q_bounds[k + 1]], i[q_bounds[k]:q_bounds[k + 1]], rate)
    out.append(row)
    print(json.dumps(row), flush=True)
    json.dump(out, open(args.out, "w"), indent=1)
for c in STAGE1:
    est = torch.cat([p[3][c][0] for p in parts]); exact = torch.cat([p[3][c][1] for p in parts]); idc = torch.cat([p[3][c][2] for p in parts])
    order = torch.argsort(est, dim=0, descending=True)
    exact, idc = torch.gather(exact, 0, order), torch.gather(idc, 0, order)
    for k1 in sorted({200, 500, args.k1} & set(range(args.k1 + 1))):
        v, j = torch.topk(exact[:k1], TOPK, dim=0)
        i = torch.gather(idc[:k1], 0, j)
        v, i = v.T.numpy(), i.T.numpy()
        row = {"kind": "stage1+rerank", "pca_dim": c[0], "bits": c[1], "k1": k1, "bytes_per_vector": c[0] * c[1] / 8 + 4}
        for k, rate in enumerate(RATES):
            row[f"auprc_{rate}"] = auprc(v[q_bounds[k]:q_bounds[k + 1]], i[q_bounds[k]:q_bounds[k + 1]], rate)
        out.append(row)
        print(json.dumps(row), flush=True)
        json.dump(out, open(args.out, "w"), indent=1)
print(f"done ({time.time() - t_start:.0f}s)")
