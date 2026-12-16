"""JasperIndex: the engine's side of the contract (fp16 host input, graph file
round trip, squared L2 distances back to inner products, unfilled slots as
padding), against a brute-force stand-in for the jasper library. The library
itself needs a GPU and a source build, so it is not exercised here."""

import sys
import types

import numpy as np
import pytest
import torch
from src.config import JasperIndex
from src.engines import make_engine
from src.fbin import _create_fbin_memmap
from src.jasper_index import GRAPH_FILE, JasperEngine

N, D = 1000, 24


class FakeGraph:
    """Exact search with jasper.Graph's signatures and conventions."""

    built_from = None

    def __init__(self, vectors, n_neighbors, distance):
        assert distance == "l2"
        self.vectors, self.n_neighbors = vectors, n_neighbors

    @classmethod
    def build(cls, vectors, n_neighbors, distance, alpha, workspace_budget):
        assert vectors.dtype == torch.float16 and not vectors.is_cuda
        FakeGraph.built_from = vectors.clone()
        return cls(vectors.clone(), n_neighbors, distance)

    @classmethod
    def load(cls, path, dim, n_neighbors, distance):
        saved = torch.load(path)
        assert saved["n_neighbors"] == n_neighbors
        assert saved["vectors"].shape[1] == dim
        return cls(saved["vectors"], n_neighbors, distance)

    def save(self, path):
        torch.save({"vectors": self.vectors, "n_neighbors": self.n_neighbors}, path)

    def free(self):
        self.vectors = None

    @property
    def n_vectors(self):
        return len(self.vectors)

    def search(self, queries, k, beam_width):
        assert queries.dtype == torch.float16 and k <= beam_width
        dist = torch.cdist(queries.float(), self.vectors.float()).pow(2)
        d, i = torch.topk(dist, k, dim=1, largest=False)
        return i.to(torch.int32), d


@pytest.fixture
def fake_jasper(monkeypatch):
    monkeypatch.setitem(sys.modules, "jasper", types.SimpleNamespace(Graph=FakeGraph))


@pytest.fixture
def fbin_dir(tmp_path):
    g = torch.Generator().manual_seed(0)
    X = torch.nn.functional.normalize(torch.randn(N, D, generator=g), dim=1).numpy()
    fb = _create_fbin_memmap(tmp_path / "embeddings.fbin", *X.shape)
    fb[:] = X
    fb.flush()
    del fb
    return tmp_path, X


def _build(fbin_dir, **kw):
    d, _ = fbin_dir
    eng = make_engine(JasperIndex(top_k=10, **kw))
    eng.build(d, d / "jasper", 0, 1)
    eng.load(d, d / "jasper", ["cpu"])
    return eng


def test_make_engine_dispatch():
    assert isinstance(make_engine(JasperIndex()), JasperEngine)


@pytest.mark.parametrize(
    "kw",
    [{"n_neighbors": 48}, {"top_k": 100, "beam_width": 64}, {"beam_width": 2000}],
)
def test_invalid_config_raises(kw):
    with pytest.raises(ValueError):
        JasperEngine(JasperIndex(**kw))


def test_missing_library_names_the_install_steps(monkeypatch, fbin_dir):
    monkeypatch.setitem(sys.modules, "jasper", None)
    with pytest.raises(ImportError, match="jasper_index.py"):
        make_engine(JasperIndex()).build(fbin_dir[0], fbin_dir[0] / "jasper", 0, 1)


def test_build_hands_jasper_the_fp16_rows_and_saves_the_graph(fake_jasper, fbin_dir):
    d, X = fbin_dir
    eng = _build(fbin_dir)
    assert torch.equal(FakeGraph.built_from, torch.from_numpy(X).to(torch.float16))
    assert sorted(p.name for p in (d / "jasper").iterdir()) == [GRAPH_FILE]
    assert eng.size_gb(d, d / "jasper") > 0


def test_round_trip_returns_inner_products_descending(fake_jasper, fbin_dir):
    _, X = fbin_dir
    eng = _build(fbin_dir)
    # Not unit-norm: the score must still be the inner product
    q = (X[:20] + 0.05 * np.random.default_rng(1).standard_normal((20, D))).astype(
        np.float32
    )
    scores, ids = eng.topk_hits(q, 10)
    X16 = torch.from_numpy(X).to(torch.float16).float()
    q16 = torch.from_numpy(q).to(torch.float16).float()
    want_i = torch.topk(torch.cdist(q16, X16), 10, dim=1, largest=False).indices
    want_s = torch.gather(q16 @ X16.T, 1, want_i)
    assert scores.dtype == np.float32 and ids.dtype == np.int64
    assert np.array_equal(ids, want_i.numpy())
    # Exact up to the fp16 rounding of each row's norm
    assert np.allclose(scores, want_s.numpy(), atol=1e-3)
    assert (np.diff(scores, axis=1) <= 0).all()


def test_build_refuses_rows_that_are_not_unit_norm(fake_jasper, tmp_path):
    fb = _create_fbin_memmap(tmp_path / "embeddings.fbin", 10, D)
    fb[:] = 0.5
    fb.flush()
    del fb
    with pytest.raises(ValueError, match="unit-norm"):
        make_engine(JasperIndex()).build(tmp_path, tmp_path / "jasper", 0, 1)


def test_unfilled_slots_become_padding_at_the_tail(fake_jasper, fbin_dir, monkeypatch):
    eng = _build(fbin_dir)
    real = FakeGraph.search

    def search(self, queries, k, beam_width):
        i, d = real(self, queries, k, beam_width)
        i[:, 0] = -1  # a slot the search left empty, ahead of real hits
        return i, d

    monkeypatch.setattr(FakeGraph, "search", search)
    scores, ids = eng.topk_hits(fbin_dir[1][:5], 10)
    assert (ids[:, -1] == -1).all() and np.isneginf(scores[:, -1]).all()
    assert (ids[:, :-1] >= 0).all()
    assert (np.diff(scores, axis=1) <= 0).all()


def test_rejects_what_jasper_cannot_do(fake_jasper, fbin_dir, tmp_path):
    d, X = fbin_dir
    with pytest.raises(ValueError):
        make_engine(JasperIndex()).build(d, d / "jasper", 0, 2)
    eng = _build(fbin_dir)
    with pytest.raises(NotImplementedError):
        eng.topk_hits(X[:2], 10, vec_range=(0, 10))
    odd = tmp_path / "odd"
    odd.mkdir()
    fb = _create_fbin_memmap(odd / "embeddings.fbin", 10, 20)  # 20 % 8 != 0
    fb.flush()
    del fb
    with pytest.raises(ValueError, match="multiple of 8"):
        make_engine(JasperIndex()).build(odd, odd / "jasper", 0, 1)
