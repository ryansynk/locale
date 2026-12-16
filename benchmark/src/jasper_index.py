import ctypes
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import JasperIndex
from .exact import BLOCK_ROWS
from .fbin import _load_fbin_mmap, read_fbin_rows
from .quantized_exact import round_to

GRAPH_FILE = "graph.bin"
N_NEIGHBORS = (8, 16, 32, 64)  # the degrees Jasper's library is compiled for
MAX_BEAM_WIDTH = 1983  # Jasper requires beam_width + 64 < 2048
DIM_MULTIPLE = 8  # Jasper pads fp16 rows to 16 bytes; the input must already be
DISTANCE = "l2"  # see the module docstring for why not "ip"
NORM_TOL = 1e-2  # how far from 1 a row's norm may be
WORKSPACE_BUDGET = "10GB"  # device memory for the build's working buffers
QUERY_BATCH = 16384  # query rows per search call


# CUDA libraries Jasper's shared library links, in dependency order.
CUDA_LIBS = (
    "libcudart.so.12",
    "libnvJitLink.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcusparse.so.12",
    "libcusolver.so.11",
    "libcurand.so.10",
)


def _preload_cuda_libs() -> None:
    nvidia = Path(torch.__file__).parent.parent / "nvidia"
    for name in CUDA_LIBS:
        for lib in sorted(nvidia.glob(f"*/lib/{name}")):
            ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            break


def _import_jasper():
    try:
        _preload_cuda_libs()
        import jasper
    except ImportError as e:
        raise ImportError(
            "the jasper engine needs the `jasper` package, which is built from "
            "source; see the install steps at the top of src/jasper_index.py"
        ) from e
    return jasper


def _on_device(device: str):
    dev = torch.device(device)
    return torch.cuda.device(dev) if dev.type == "cuda" else nullcontext()


class JasperEngine:
    SHARDABLE = False  # one graph over every row; no vec_range
    WORKER_EMBED = False

    def __init__(self, cfg: JasperIndex):
        if cfg.n_neighbors not in N_NEIGHBORS:
            raise ValueError(
                f"n_neighbors must be one of {N_NEIGHBORS}, got {cfg.n_neighbors}"
            )
        if not cfg.top_k <= cfg.beam_width <= MAX_BEAM_WIDTH:
            raise ValueError(
                f"beam_width must be in [top_k = {cfg.top_k}, {MAX_BEAM_WIDTH}], "
                f"got {cfg.beam_width}"
            )
        self.cfg = cfg
        self.graph = None
        self.device = "cuda:0"
        self.n = 0
        self.last_timings: dict = {}  # of the last topk_hits call

    def build(
        self, fbin_dir: Path, index_dir: Path, shard: int, num_shards: int
    ) -> None:
        if num_shards > 1:
            raise ValueError(
                f"{type(self).__name__} build is single-process (num_shards must be 1)"
            )
        jasper = _import_jasper()
        vectors = self._read_fp16(fbin_dir / "embeddings.fbin")
        graph = jasper.Graph.build(
            vectors,
            n_neighbors=self.cfg.n_neighbors,
            distance=DISTANCE,
            alpha=self.cfg.alpha,
            workspace_budget=WORKSPACE_BUDGET,
        )
        del vectors
        index_dir.mkdir(parents=True, exist_ok=True)
        # Written under a temporary name so a build killed mid-save leaves no
        # file that load() would take for a complete graph.
        tmp = index_dir / f".{GRAPH_FILE}.tmp"
        graph.save(str(tmp))
        graph.free()
        tmp.rename(index_dir / GRAPH_FILE)

    @staticmethod
    def _read_fp16(src_path: Path) -> torch.Tensor:
        n, d = _load_fbin_mmap(src_path).shape
        if d % DIM_MULTIPLE:
            raise ValueError(
                f"Jasper needs a dimension that is a multiple of {DIM_MULTIPLE}, got {d}"
            )
        out = torch.empty(
            (n, d), dtype=torch.float16, pin_memory=torch.cuda.is_available()
        )
        buf = np.empty((min(BLOCK_ROWS, n), d), dtype=np.float32)
        with open(src_path, "rb") as f:
            for start in tqdm(range(0, n, BLOCK_ROWS), desc="Reading fbin as fp16"):
                end = min(start + BLOCK_ROWS, n)
                block = read_fbin_rows(f.fileno(), start, end, buf)
                rows = torch.from_numpy(block)
                norms = rows.norm(dim=1)
                if not torch.all((norms - 1).abs() <= NORM_TOL):
                    raise ValueError(
                        f"{src_path}: the Jasper engine searches under L2 and "
                        f"needs unit-norm rows; found norms in "
                        f"[{norms.min():.4f}, {norms.max():.4f}]"
                    )
                out[start:end] = round_to(rows, "fp16")
        return out

    def load(
        self, fbin_dir: Path, index_dir: Path, devices: list[str], encoder_cfg=None
    ) -> None:
        jasper = _import_jasper()
        n, d = _load_fbin_mmap(fbin_dir / "embeddings.fbin").shape
        self.device = devices[0]
        with _on_device(self.device):
            self.graph = jasper.Graph.load(
                str(index_dir / GRAPH_FILE),
                dim=d,
                n_neighbors=self.cfg.n_neighbors,
                distance=DISTANCE,
            )
            n_graph = self.graph.n_vectors
        if n_graph != n:
            raise ValueError(
                f"{index_dir}: graph has {n_graph:,} vectors, encoder fbin has {n:,}"
            )
        self.n = n
        print(f"Loaded Jasper graph: {n:,} x {d} on {self.device}")

    @torch.no_grad()
    def topk_hits(
        self,
        query_vecs: np.ndarray,
        top_k: int,
        vec_range: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self.graph is not None
        if vec_range is not None:
            raise NotImplementedError("the Jasper graph cannot be row-sharded")
        if top_k > self.cfg.beam_width:
            raise ValueError(f"top_k {top_k} exceeds beam_width {self.cfg.beam_width}")
        q_all = torch.as_tensor(np.ascontiguousarray(query_vecs, dtype=np.float32))
        scores = np.empty((len(q_all), top_k), dtype=np.float32)
        ids = np.empty((len(q_all), top_k), dtype=np.int64)
        t0 = time.time()
        with _on_device(self.device):
            for start in range(0, len(q_all), QUERY_BATCH):
                q = q_all[start : start + QUERY_BATCH].to(self.device, torch.float16)
                idx, dist = self.graph.search(
                    q, k=top_k, beam_width=self.cfg.beam_width
                )
                end = start + len(q)
                q_sq = q.float().pow(2).sum(dim=1, keepdim=True)
                scores[start:end] = ((q_sq + 1 - dist) / 2).cpu().numpy()
                ids[start:end] = idx.long().cpu().numpy()
        self.last_timings = {"graph_search_s": time.time() - t0}
        unfilled = (ids < 0) | (ids >= self.n)
        ids[unfilled] = -1
        scores[unfilled] = -np.inf
        # Score-descending, unfilled slots at the tail
        order = np.argsort(-scores, axis=1, kind="stable")
        return (
            np.take_along_axis(scores, order, axis=1),
            np.take_along_axis(ids, order, axis=1),
        )

    def size_gb(self, fbin_dir: Path, index_dir: Path) -> float:
        return (index_dir / GRAPH_FILE).stat().st_size / (1024**3)


# LLM comments
"""Jasper: a GPU Vamana graph over an fp16 copy of the encoder vectors
(https://github.com/zikunw/jasper), searched by beam search on one GPU.

``build`` reads the encoder fbin into host memory rounded to fp16 (Jasper's
storage type), builds the graph on the current CUDA device and saves it to
``graph.bin`` in the index's own directory. The file holds the vectors as
well as the edges, so ``load`` needs nothing else. Rows keep their
encoder-fbin ids (Jasper assigns ids in input order), so hits need no
remapping.

The graph is built and searched under squared L2, which ranks unit-norm
vectors exactly as inner product does; ``build`` refuses vectors that are not
unit-norm. ``topk_hits`` turns each distance back into the inner product
every other engine reports, (|q|^2 + 1 - dist) / 2, which is off by at most
the fp16 rounding of the row's norm (~1e-4). Jasper's own inner-product mode
is not used: its distance is the negated dot product, which its alpha
pruning rule scales the wrong way, and the graphs it builds with alpha > 1
find almost none of the true neighbours (recall@10 0.02 against 0.86 for L2
on 2M sra500 vectors at beam width 512, 2026-12-16).

Device memory is about n * (2 * dim + 4 * n_neighbors + 5) bytes, plus
WORKSPACE_BUDGET during the build: 88 GB for 113M x 256 at n_neighbors 64.
The whole index lives on devices[0]; the other devices are not used.

``jasper`` is an optional dependency with a compiled CUDA library, imported
only when this engine is used. Built on Biowulf (2026-12-16) with:

    module load gcc/11.3.0 CUDA/12.8 cmake/3.30.2   # tvm-ffi's headers need C++20
    PY=$UV_PROJECT_ENVIRONMENT/bin/python
    uv pip install --python $PY apache-tvm-ffi
    cd Jasper
    cmake -B build -DJASPER_BUILD_FFI=ON -DJASPER_BUILD_CMD=OFF \
        -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$PY \
        -DCMAKE_CXX_COMPILER=$(which g++) -DCMAKE_CUDA_HOST_COMPILER=$(which g++) \
        -DCMAKE_SHARED_LINKER_FLAGS="-static-libstdc++ -static-libgcc"
    cmake --build build -j 16 --target jasper_ffi   # ~6 min
    cmake --install build
    uv pip install --python $PY -e python/

No module is needed at run time: libstdc++ is linked statically and the CUDA
libraries are the ones torch's wheels ship (_preload_cuda_libs).
"""

"""
def _preload_cuda_libs() -> None:
    Load the CUDA libraries that ship with torch's wheels (the nvidia/
    packages next to it), so Jasper's library resolves them without a CUDA
    module on LD_LIBRARY_PATH. torch loads only some of them on import. One
    that is not found there is left to the system loader.
"""

"""
def _on_device(device: str):
    Context that makes ``device`` the current CUDA device (Jasper allocates
    on the current one). A no-op for "cpu", which only the tests' stand-in
    for the library accepts
"""


"""
def _read_fp16(src_path: Path) -> torch.Tensor:
    The fbin's rows as one host fp16 tensor, pinned when CUDA is there.

    The vectors stay on the host: the graph makes its own device copy, so
    a device input would hold them on the GPU twice during the build.
"""

"""
    @torch.no_grad()
    def topk_hits(
        self,
        query_vecs: np.ndarray,
        top_k: int,
        vec_range: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        Per query row, its top_k index vectors by beam search.

        Returns (scores, ids), each (n_queries, top_k), score-descending;
        scores are inner products with the fp16 vectors (recovered from
        Jasper's squared L2 distances, see the module docstring), ids are
        fbin rows,
        -1 (score -inf) = a slot the search did not fill.
"""

"""
    def size_gb(self, fbin_dir: Path, index_dir: Path) -> float:
        The graph file (fp16 vectors + edges), in GiB like ExactEngine.
"""
