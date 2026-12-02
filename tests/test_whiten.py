"""WhitenEngine: the fitted map whitens the sample, index rows and queries go
through the same map, and everything else is PCAEngine's build and scan."""

import json

import numpy as np
import polars as pl
import pytest
import torch
from src.config import PCAIndex, WhitenIndex, build_identity
from src.engines import make_engine
from src.fbin import _create_fbin_memmap
from src.pca import PCA_PROJECTOR, pca_file
from src.whiten import WhitenEngine

ROWS = [400, 1, 0, 599]  # an empty and a one-row accession
N, D = sum(ROWS), 16


@pytest.fixture
def fbin_dir(tmp_path):
    g = torch.Generator().manual_seed(0)
    # A shared offset and very unequal variances: what whitening is for.
    scales = torch.logspace(0, -1.5, D)
    X = torch.randn(N, D, generator=g) * scales + 2.0 * torch.ones(D) / D**0.5
    X = torch.nn.functional.normalize(X, dim=1).numpy()
    fb = _create_fbin_memmap(tmp_path / "embeddings.fbin", *X.shape)
    fb[:] = X
    fb.flush()
    del fb
    starts = np.cumsum([0] + ROWS[:-1]).tolist()
    pl.DataFrame(
        {"srr_id": list("ABCD"), "start_row": starts, "num_rows": ROWS}
    ).write_parquet(tmp_path / "meta.parquet")
    return tmp_path, X


def _build(fbin_dir, name="whiten", **kw):
    d, _ = fbin_dir
    kw = {"pca_dim": D, "top_k": 10, **kw}
    eng = make_engine(WhitenIndex(**kw))
    eng.build(d, d / name, 0, 1)
    eng.load(d, d / name, ["cpu"])
    return eng, d / name


def _stored(index_dir, dtype="fp32"):
    raw = (index_dir / pca_file(dtype)).read_bytes()
    n, k = np.frombuffer(raw[:8], np.uint32).tolist()
    return np.frombuffer(raw[8:], dtype=np.float32).reshape(n, k)


def _unnormalised(eng, X):
    p = eng.projector
    return torch.from_numpy(X) @ p["proj"] + p["bias"]


def test_make_engine_dispatch():
    assert isinstance(make_engine(WhitenIndex()), WhitenEngine)


def test_negative_alpha_raises():
    with pytest.raises(ValueError, match="alpha"):
        WhitenIndex(alpha=-0.1)


def test_identity():
    ident = build_identity(WhitenIndex(alpha=0.25, pca_dim=64))
    assert json.loads(json.dumps(ident)) == {
        "engine": "whiten",
        "alpha": 0.25,
        "pca_dim": 64,
        "center": True,
        "dtype": "fp32",
    }
    # the pca engine's identity is untouched by the shared code
    assert build_identity(PCAIndex(pca_dim=64)) == {
        "engine": "pca",
        "pca_dim": 64,
        "dtype": "fp32",
    }


def test_full_whitening_gives_identity_covariance(fbin_dir):
    # The fit sample here is every row but the balanced sample's cap, so the
    # whole index is close to white before the renormalisation.
    eng, _ = _build(fbin_dir, alpha=0.5)
    y = _unnormalised(eng, fbin_dir[1]).double()
    assert y.mean(0).abs().max() < 0.15
    cov = torch.cov(y.T)
    assert torch.allclose(cov, torch.eye(D, dtype=cov.dtype), atol=0.35)
    assert torch.allclose(cov.diagonal().mean(), torch.tensor(1.0).double(), atol=0.1)


def test_partial_alpha_scales_by_eigenvalue_power(fbin_dir):
    # Same rotation and centre at every alpha; only the per-direction scale
    # differs, by lam ** -(alpha difference).
    a0, _ = _build(fbin_dir, "a0", alpha=0.0)
    a25, _ = _build(fbin_dir, "a25", alpha=0.25)
    a50, _ = _build(fbin_dir, "a50", alpha=0.5)
    s0 = a0.projector["proj"].norm(dim=0)
    assert torch.allclose(s0, torch.ones(D), atol=1e-5)  # alpha 0: pure rotation
    s25, s50 = a25.projector["proj"].norm(dim=0), a50.projector["proj"].norm(dim=0)
    assert torch.allclose(s25**2, s50, rtol=1e-4)
    assert (s50[1:] >= s50[:-1] - 1e-4).all()  # smaller eigenvalue, larger scale


def test_stored_rows_are_the_map_of_the_encoder_rows(fbin_dir):
    eng, idx = _build(fbin_dir, alpha=0.5)
    want = torch.nn.functional.normalize(_unnormalised(eng, fbin_dir[1]), dim=1)
    got = _stored(idx)
    assert np.allclose(got, want.numpy(), atol=1e-5)
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-5)


def test_search_is_cosine_in_the_whitened_space(fbin_dir):
    eng, idx = _build(fbin_dir, alpha=0.5)
    _, X = fbin_dir
    q = X[[3, 500, 900]] + 0.01
    scores, ids = eng.topk_hits(q, 10)
    stored = torch.from_numpy(_stored(idx).copy())
    wq = torch.nn.functional.normalize(
        _unnormalised(eng, torch.nn.functional.normalize(torch.from_numpy(q), dim=1).numpy()),
        dim=1,
    )
    want_s, want_i = (wq @ stored.T).topk(10, dim=1)
    assert np.array_equal(ids, want_i.numpy())
    assert np.allclose(scores, want_s.numpy(), atol=1e-5)
    assert ids[0, 0] == 3 and ids[1, 0] == 500 and ids[2, 0] == 900


def test_uncentred_alpha0_full_dim_ranks_like_the_encoder_space(fbin_dir):
    # A rotation of unit vectors: the same cosines as the encoder's own.
    eng, _ = _build(fbin_dir, alpha=0.0, center=False)
    _, X = fbin_dir
    q = X[[7, 420, 801]]
    scores, ids = eng.topk_hits(q, 10)
    want_s, want_i = (torch.from_numpy(q) @ torch.from_numpy(X).T).topk(10, dim=1)
    assert np.array_equal(ids, want_i.numpy())
    assert np.allclose(scores, want_s.numpy(), atol=1e-5)


def test_queries_need_not_be_unit_norm(fbin_dir):
    eng, _ = _build(fbin_dir, alpha=0.5)
    q = fbin_dir[1][[3, 500]]
    a = eng.topk_hits(q, 10)
    b = eng.topk_hits(3.0 * q, 10)
    assert np.array_equal(a[1], b[1]) and np.allclose(a[0], b[0], atol=1e-5)


def test_reduced_dim_and_rounded_storage(fbin_dir):
    eng, idx = _build(fbin_dir, alpha=0.5, pca_dim=6, dtype="bf16")
    assert eng.projector["proj"].shape == (D, 6)
    assert eng.exact.all_embeddings.shape == (N, 6)
    _, ids = eng.topk_hits(fbin_dir[1][[3]], 10)
    assert ids.shape == (1, 10) and (ids >= 0).all()
    assert (idx / PCA_PROJECTOR).exists()


def test_sharded_build_matches_single_rank(fbin_dir):
    from concurrent.futures import ThreadPoolExecutor

    d, _ = fbin_dir
    _, one = _build(fbin_dir, "one", alpha=0.5)
    engs = [make_engine(WhitenIndex(pca_dim=D, alpha=0.5)) for _ in range(3)]
    for e in engs:
        e.WAIT_TIMEOUT, e.POLL = 30.0, 0.05
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda r: engs[r].build(d, d / "three", r, 3), range(3)))
    assert np.array_equal(_stored(one), _stored(d / "three"))
