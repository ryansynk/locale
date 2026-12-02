"""Greedy epsilon-net construction, shared by the per-accession net
(src/epsilonnet.py) and the merged net (src/merged_epsilonnet.py)."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import torch
from tqdm import tqdm

# Score tile budget in greedy_net: (batch, centers) fp32 elements per matmul.
SIM_TILE_ELEMS = 2**30  # 4 GB
# Starting rows of greedy_net's center buffer; it doubles whenever it fills.
INIT_CENTERS = 2**20  # 3 GB at 768-d fp32


class _Shard:
    """One device's share of the centers. With D shards, the center at
    position g of the net lives on shard g % D at local row g // D, so shard
    s's local row j is position j * D + s."""

    def __init__(self, device: torch.device, rows: int, cap: int, d: int, dtype):
        self.device = device
        self.cap = cap  # the most rows this shard can ever hold
        self.points = torch.empty((min(cap, rows), d), dtype=dtype, device=device)
        self.m = 0  # rows in use: points[: self.m]

    def best(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per row of p (anywhere), its best similarity to this shard's
        centers and that center's local row, both on the shard's device."""
        p = p.to(self.device)
        # Max and argmax over the centers in column tiles: the full
        # (batch, m) score matrix is 33 GB for sra500's largest accession.
        # On ties the earlier tile wins.
        cols = max(1, SIM_TILE_ELEMS // len(p))
        maxsim = torch.full((len(p),), -2.0, device=self.device, dtype=p.dtype)
        best = torch.zeros(len(p), dtype=torch.long, device=self.device)
        for c in range(0, self.m, cols):
            tile = p @ self.points[c : min(c + cols, self.m)].T
            tile_max, tile_arg = tile.max(dim=1)
            better = tile_max > maxsim
            maxsim = torch.where(better, tile_max, maxsim)
            best = torch.where(better, tile_arg + c, best)
            del tile
        return maxsim, best

    def add(self, rows: torch.Tensor) -> None:
        """Append rows (anywhere) as this shard's next centers."""
        k = len(rows)
        if self.m + k > len(self.points):
            cap = min(self.cap, max(2 * len(self.points), self.m + k))
            self.points = _grow(self.points, self.m, cap)
        self.points[self.m : self.m + k] = rows.to(self.device)
        self.m += k


@torch.no_grad()
def greedy_net(
    x: torch.Tensor,
    eps: float,
    batch_size: int = 4096,
    generator: torch.Generator | None = None,
    device: torch.device | str | None = None,
    progress: bool = False,
    devices: Sequence[torch.device | str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedy eps-net of x (unit-norm rows): every row has cosine similarity
    >= 1 - eps to some center. Rows are visited in one random order,
    batch_size at a time; a row becomes a center if no earlier center covers
    it. Rows in the same batch are not checked against each other, so larger
    batches run faster but can add near-duplicate centers.

    x may live anywhere (e.g. host memory); the work runs on ``device``
    (default x.device), which holds the centers and one batch of x at a time.
    The visiting order is drawn on ``device``, so ``generator`` must be a
    generator for that device. progress shows a bar of rows visited and
    centers so far (off by default: the per-accession build runs many small
    nets side by side).

    ``devices`` spreads the work over several devices instead: the centers are
    dealt out evenly among them, every batch is scored against all of them at
    once (one thread per device) and the per-device bests are combined, so the
    net is the one a single device would build (up to floating-point ties) in
    1 / len(devices) of the time, and each device holds only its share of the
    centers. devices[0] then plays the part of ``device`` (visiting order,
    generator, returned tensors) and ``device`` is ignored.

    Returns (ids, assign, sim), all on device:
        ids     (m,) indices into x of the centers, in the order they were added
        assign  (n,) per row of x, the position in ids of its center: the
                first-visited center that covered it (the best one existing at
                its visit, not necessarily the nearest in the final net), or
                its own position if it became a center
        sim     (n,) cosine similarity of each row to that center (1.0 for
                centers)

    Device memory: the (m, d) centers (split among ``devices``), per device in
    a buffer that starts at INIT_CENTERS rows and doubles when full (briefly
    old + new while it grows), one batch and a SIM_TILE_ELEMS score tile; and
    on the first device three (n,) buffers and the centers' (m,) ids."""
    if devices is None:
        devs = [x.device if device is None else torch.device(device)]
    else:
        devs = [torch.device(dev) for dev in devices]
        if not devs:
            raise ValueError("devices must name at least one device")
    device = devs[0]
    n_dev = len(devs)
    n, d = x.shape
    perm = torch.randperm(n, device=device, generator=generator)
    # Shard s can hold at most the positions g < n with g % n_dev == s.
    shards = [
        _Shard(dev, INIT_CENTERS, (n - s + n_dev - 1) // n_dev, d, x.dtype)
        for s, dev in enumerate(devs)
    ]
    net_idx = torch.empty(min(n, INIT_CENTERS), dtype=torch.long, device=device)
    assign = torch.empty(n, dtype=torch.long, device=device)
    sim = torch.empty(n, dtype=x.dtype, device=device)
    m = 0  # centers so far: net_idx[:m], dealt out among the shards
    pool = ThreadPoolExecutor(n_dev) if n_dev > 1 else None
    pbar = tqdm(
        total=n, desc="Greedy net", unit="row", disable=not progress, mininterval=10
    )
    try:
        for i in range(0, n, batch_size):
            p_idx = perm[i : i + batch_size]
            p = x[p_idx.to(x.device)]
            if m == 0:
                is_new = torch.ones(len(p_idx), dtype=torch.bool, device=device)
            else:
                if pool is None:
                    scored = [shards[0].best(p)]
                else:
                    scored = list(pool.map(lambda shard: shard.best(p), shards))
                # Combine the shards' bests; an empty shard reports -2.0 and
                # never wins. On ties the earlier center wins.
                maxsim, best = None, None
                for s, (shard_max, shard_arg) in enumerate(scored):
                    shard_max = shard_max.to(device)
                    pos = shard_arg.to(device) * n_dev + s
                    if maxsim is None:
                        maxsim, best = shard_max, pos
                        continue
                    better = (shard_max > maxsim) | (
                        (shard_max == maxsim) & (pos < best)
                    )
                    maxsim = torch.where(better, shard_max, maxsim)
                    best = torch.where(better, pos, best)
                is_new = maxsim < 1 - eps
                covered = p_idx[~is_new]
                assign[covered] = best[~is_new]
                sim[covered] = maxsim[~is_new]
            new = p_idx[is_new]
            k = len(new)
            if m + k > len(net_idx):
                net_idx = _grow(net_idx, m, min(n, max(2 * len(net_idx), m + k)))
            # The new centers take positions m .. m+k-1; position g goes to
            # shard g % n_dev, in order, which keeps local row g // n_dev.
            p_new = p[is_new.to(p.device)]
            for s, shard in enumerate(shards):
                shard.add(p_new[(s - m) % n_dev :: n_dev])
            net_idx[m : m + k] = new
            assign[new] = torch.arange(m, m + k, device=device)
            sim[new] = 1.0
            m += k
            pbar.update(len(p_idx))
            pbar.set_postfix(centers=f"{m:,}", refresh=False)
    finally:
        pbar.close()
        if pool is not None:
            pool.shutdown()
    return net_idx[:m], assign, sim


def _grow(buf: torch.Tensor, used: int, rows: int) -> torch.Tensor:
    """A rows-long copy of buf holding its first ``used`` rows."""
    out = torch.empty((rows, *buf.shape[1:]), dtype=buf.dtype, device=buf.device)
    out[:used] = buf[:used]
    return out
