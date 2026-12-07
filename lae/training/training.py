import math
import os
import warnings
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW, lr_scheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup
from transformers.utils import logging as transformers_logging

from lae.config import TrainConfig
from lae.modeling.backbones import get_tokenizer
from lae.modeling.model import LOCALE
from lae.training.batcher import Batcher
from lae.training.edit_distance import normalized_edit_distance
from lae.training.losses import edit_distance_loss
from lae.training.validation import fetch_bundle, run_benchmark_val
from wandb import Run


def par_print(*args, **kwargs):
    if dist.is_initialized():
        if dist.get_rank() == 0:
            print(*args, **kwargs)
    else:
        # Fallback for single GPU runs so it still works
        print(*args, **kwargs)


def par_tqdm_write(*args, **kwargs):
    if dist.is_initialized():
        if dist.get_rank() == 0:
            tqdm.write(*args, **kwargs)
    else:
        # Fallback for single GPU runs so it still works
        tqdm.write(*args, **kwargs)


def save_checkpoint(state, checkpoint_dir, cfg, run_id, kl: bool = False):
    this_ckpt_dir: Path = Path(checkpoint_dir / run_id).resolve()
    if kl:
        this_ckpt_dir = this_ckpt_dir / "kl"
    this_ckpt_dir.mkdir(parents=True, exist_ok=True)

    with open(this_ckpt_dir / "config.yaml", "w") as f:
        yaml.dump(asdict(cfg), f)

    step = state["step"]
    filename = (this_ckpt_dir / f"checkpoint{step}.pth.tar").resolve()
    par_tqdm_write(f"Saving checkpoint to {str(filename)}")
    torch.save(state, filename)


def collate(batch, tokenizer):
    # batch is list of dict[str, str]
    queries = [b["query"] for b in batch]
    keys = [b["ref"] for b in batch]
    query_tokens = tokenizer(queries, return_tensors="pt", padding=True)
    key_tokens = tokenizer(keys, return_tensors="pt", padding=True)
    return query_tokens, queries, key_tokens, keys


def collate_w_hard_negatives(batch, tokenizer):
    # batch is list of dict[str, str]
    queries = [b["query"] for b in batch]
    keys = [b["ref"] for b in batch]
    negatives = [b["negative"] for b in batch]
    neg_none_indices: list[int] = []
    for i, neg in enumerate(negatives):
        if neg is None:
            neg_none_indices.append(i)
    if neg_none_indices:
        none_indices = set(neg_none_indices)
        queries = [q for i, q in enumerate(queries) if i not in none_indices]
        keys = [k for i, k in enumerate(keys) if i not in none_indices]
        negatives = [n for i, n in enumerate(negatives) if i not in none_indices]

    query_tokens = tokenizer(queries, return_tensors="pt", padding=True)
    key_tokens = tokenizer(keys, return_tensors="pt", padding=True)
    negative_tokens = tokenizer(negatives, return_tensors="pt", padding=True)
    return query_tokens, queries, key_tokens, keys, negative_tokens, negatives


def isotropy_penalty(x: torch.Tensor) -> torch.Tensor:
    """d * ||cov(x) - I/d||_F^2 for unit-norm rows x (b, d): 0 when the batch
    is isotropic, growing as its variance concentrates in few directions."""
    d = x.shape[1]
    xc = x.float() - x.float().mean(0, keepdim=True)
    cov = xc.T @ xc / max(x.shape[0] - 1, 1)
    eye = torch.eye(d, device=x.device, dtype=cov.dtype) / d
    return d * (cov - eye).pow(2).sum()


def collate_with_edit_distance(batch, tokenizer, with_negatives: bool, normalization):
    """The matching collate above, plus the exact normalized edit distance of
    every (query, key) pair, shape (b, b), and of every (query, hard negative)
    pair, shape (b, b'), as float32 tensors. Computed here so the edlib work
    lands in the dataloader workers, not the training process."""
    if with_negatives:
        out = collate_w_hard_negatives(batch, tokenizer)
        queries, keys, negatives = out[1], out[3], out[5]
    else:
        out = collate(batch, tokenizer)
        queries, keys, negatives = out[1], out[3], None
    targets = {
        "qk": torch.from_numpy(normalized_edit_distance(queries, keys, normalization)),
        "qn": (
            torch.from_numpy(normalized_edit_distance(queries, negatives, normalization))
            if negatives is not None
            else None
        ),
    }
    return (*out, targets)


def get_linear_warmup_with_hold_schedule(optimizer, num_warmup_steps, last_epoch=-1):
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return 1.0

    return lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


def train(
    cfg: TrainConfig,
    per_device_batch_size: int,
    run: Run | None,
    local_rank: int,
    global_rank: int,
    world_size: int,
    is_distributed: bool,
    eval_group=None,
):
    warnings.filterwarnings("ignore", message=".*Increasing alibi size.*")
    warnings.filterwarnings("ignore", message=".*Unable to import Triton.*")
    transformers_logging.set_verbosity_error()
    # Set the device for this process
    torch.cuda.set_device(local_rank)
    # Identical seed on every rank so model init matches before DDP wraps it.
    torch.manual_seed(cfg.seed)

    # Instantiate model and move to the correct GPU
    locale = LOCALE(
        pooling=cfg.pooling,
        dim=cfg.dim,
        K=cfg.moco_queue_size,
        m=cfg.moco_momentum,
        T=cfg.moco_softmax_temp,
        use_projection_head=cfg.use_projection_head,
        backbone=cfg.backbone,
        edit_distance_scale=cfg.loss == "edit_distance",
    )
    if cfg.starting_checkpoint_path is not None:
        state = torch.load(cfg.starting_checkpoint_path, map_location="cpu")
        missing, unexpected = locale.load_state_dict(state["model"], strict=False)
        par_print(
            f"Loaded {cfg.starting_checkpoint_path} (step {state.get('step')}); "
            f"missing {list(missing)}, unexpected {list(unexpected)}"
        )
        del state
    if cfg.moco_filter_queue:
        locale.set_kmer_k(cfg.moco_filter_queue_identity_cutoff)
    locale = locale.to(local_rank)
    locale.train()

    global_batch_size = per_device_batch_size * world_size
    ratio = global_batch_size / cfg.reference_global_batch_size
    scaled_backbone_lr = cfg.backbone_lr * math.sqrt(ratio)
    scaled_proj_lr = cfg.lr * math.sqrt(ratio)
    backbone_params = list(
        filter(lambda p: p.requires_grad, locale.bert_q.parameters())
    )
    # The edit-distance scale is a single scalar; it gets the head LR.
    extra_groups = []
    if locale.ed_log_scale is not None:
        extra_groups.append(
            {"params": [locale.ed_log_scale], "lr": scaled_proj_lr, "name": "ed_scale"}
        )
    if cfg.use_projection_head:
        assert locale.projector_q
        head_params = list(
            filter(lambda p: p.requires_grad, locale.projector_q.parameters())
        )
        optimizer = AdamW(
            [
                # Backbones usually need a much lower learning rate (e.g., 1e-5)
                {
                    "params": backbone_params,
                    "lr": scaled_backbone_lr,
                    "name": "backbone",
                },
                # Heads need a higher learning rate to learn quickly (e.g., 1e-3 or cfg.lr)
                {"params": head_params, "lr": scaled_proj_lr, "name": "head"},
                *extra_groups,
            ]
        )
    else:
        optimizer = AdamW(
            [
                # Backbones usually need a much lower learning rate (e.g., 1e-5)
                {
                    "params": backbone_params,
                    "lr": scaled_backbone_lr,
                    "name": "backbone",
                },
                *extra_groups,
            ]
        )

    # Wrap model with DDP only if distributed
    if is_distributed:
        ddp_locale = DDP(locale, device_ids=[local_rank])
    else:
        ddp_locale = locale

    # Per-rank offset so dataloader workers (which draw their seeds from this
    # RNG each epoch) sample different crops and mutations on each rank.
    torch.manual_seed(cfg.seed + global_rank)
    reader = Batcher(
        cfg.dataset_path, cfg.augment_config, cfg.data_type, cfg.use_hard_negatives
    )
    sampler = (
        DistributedSampler(
            reader,
            num_replicas=world_size,
            rank=global_rank,
            shuffle=True,
            # The sampler permutes with seed + epoch, so adjacent seeds would
            # share orders shifted by one epoch; spread them apart.
            seed=cfg.seed * 100_000,
        )
        if is_distributed
        else None
    )
    # Tokenization is part of the backbone, not a fixed choice — this is the
    # axis the backbone swap is meant to vary.
    tokenizer = get_tokenizer(cfg.backbone)
    if cfg.loss == "edit_distance":
        collate_fn = partial(
            collate_with_edit_distance,
            tokenizer=tokenizer,
            with_negatives=cfg.use_hard_negatives,
            normalization=cfg.ed_normalization,
        )
    elif cfg.use_hard_negatives:
        collate_fn = partial(collate_w_hard_negatives, tokenizer=tokenizer)
    else:
        collate_fn = partial(collate, tokenizer=tokenizer)

    dataloader = DataLoader(
        reader,
        batch_size=per_device_batch_size,
        collate_fn=collate_fn,
        sampler=sampler,
        drop_last=True,
        shuffle=False,
        num_workers=cfg.num_workers,
    )
    if cfg.total_samples is not None:
        total_steps = cfg.total_samples // global_batch_size
        # Calculate required epochs to reach total_steps (ceiling division)
        num_epochs = (total_steps + len(dataloader) - 1) // len(dataloader)
    else:
        num_epochs = cfg.num_epochs
        total_steps = len(dataloader) * num_epochs

    checkpoint_interval_steps = cfg.checkpoint_interval_samples // global_batch_size

    assert not (cfg.warmup_samples is not None and cfg.warmup_fraction is not None), (
        "warmup_samples and warmup_fraction cannot be set simultaneously"
    )
    if cfg.warmup_samples:
        num_warmup_steps = cfg.warmup_samples // global_batch_size
    elif cfg.warmup_fraction:
        num_warmup_steps = int(cfg.warmup_fraction * total_steps)

    if cfg.schedule == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
        )
    elif cfg.schedule == "hold":
        scheduler = get_linear_warmup_with_hold_schedule(optimizer, num_warmup_steps)
    else:
        raise ValueError(
            f"Expected schedule to be one of 'cosine', 'hold', got: {cfg.schedule}"
        )

    if cfg.checkpoint_dir:
        checkpoint_dir = Path(cfg.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    else:
        raise ValueError("No checkpoint_dir provided!")

    # Every rank needs the run id (checkpoint paths) and the val bundle on the
    # shared filesystem; rank 0 owns both.
    run_id = [run.id if run else None]
    if is_distributed:
        dist.broadcast_object_list(run_id, src=0)
    run_id = run_id[0]
    bundle = checkpoint_dir / "val_bundle"
    if global_rank == 0 and not cfg.skip_validation:
        fetch_bundle(cfg.val_benchmark_repo, bundle)
    if is_distributed:
        dist.barrier(group=eval_group)
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))

    def checkpoint_and_validate(step: int):
        """Rank 0 saves; then each node's local rank 0 runs its shard of the
        benchmark on the saved file while the other ranks wait on the CPU."""
        module = ddp_locale.module if is_distributed else ddp_locale
        if global_rank == 0:
            save_checkpoint(
                {
                    "step": step,
                    "model": module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_args": {
                        "pooling": cfg.pooling,
                        "dim": cfg.dim,
                        "K": cfg.moco_queue_size,
                        "m": cfg.moco_momentum,
                        "T": cfg.moco_softmax_temp,
                        "use_projection_head": cfg.use_projection_head,
                        "backbone": cfg.backbone,
                        "edit_distance_scale": cfg.loss == "edit_distance",
                    },
                },
                checkpoint_dir,
                cfg,
                run_id,
            )
        if cfg.skip_validation:
            return
        torch.cuda.empty_cache()  # room for the benchmark's worker on this GPU
        if is_distributed:
            dist.barrier(group=eval_group)
        if local_rank == 0:
            metrics = run_benchmark_val(
                checkpoint_dir / run_id / f"checkpoint{step}.pth.tar",
                cfg,
                bundle,
                checkpoint_dir / run_id / "val" / f"step{step}",
                shard=global_rank // local_world,
                num_shards=world_size // local_world,
            )
            if global_rank == 0:
                assert run and metrics
                run.log({**metrics, "val/samples_seen": step * global_batch_size})
        if is_distributed:
            dist.barrier(group=eval_group)
        ddp_locale.train()

    global_step = 0
    ddp_locale.train()

    with tqdm(total=total_steps, desc="Training", unit="step") as pbar:
        for epoch in range(num_epochs):
            if sampler is not None:
                # Without this the sampler reuses epoch 0's permutation, so
                # every epoch replays the same contigs in the same batches.
                sampler.set_epoch(epoch)
            par_tqdm_write(f"Training epoch = {epoch + 1}/{num_epochs}")
            for batch in dataloader:
                ed_targets = None
                if cfg.loss == "edit_distance":
                    *batch, ed_targets = batch
                if cfg.use_hard_negatives:
                    q, query_seqs, k, key_seqs, neg_tokens, neg_seqs = batch
                else:
                    q, query_seqs, k, key_seqs = batch
                    neg_tokens = None
                    neg_seqs = None
                q = q.to(local_rank)
                k = k.to(local_rank)
                optimizer.zero_grad()
                loss_metrics = {}
                if cfg.loss == "edit_distance":
                    # Per-rank regression: every local (query, key) and
                    # (query, hard negative) pair against its exact edit
                    # distance. DDP still averages the gradients, so the step
                    # sees the global batch; only the pair set is local.
                    assert ed_targets is not None
                    module = ddp_locale.module if is_distributed else ddp_locale
                    # Through the wrapper's forward (not module.embed_batch),
                    # so DDP's reducer sees this iteration.
                    q_emb, k_emb, n_emb = ddp_locale(
                        q, k, 0.0, neg_tokens=neg_tokens, embed_only=True
                    )
                    loss, pred, _, loss_metrics = edit_distance_loss(
                        q_emb,
                        k_emb,
                        n_emb,
                        ed_targets["qk"].to(local_rank),
                        ed_targets["qn"].to(local_rank)
                        if ed_targets["qn"] is not None
                        else None,
                        module.ed_log_scale,
                    )
                    # Retrieval-style accuracy over the local pairs: the
                    # positive key should be the nearest by predicted distance.
                    logits = -pred
                    labels = torch.arange(q_emb.shape[0], device=pred.device)
                else:
                    logits, labels = ddp_locale(
                        q,
                        k,
                        cfg.moco_filter_queue_identity_cutoff,
                        is_distributed=is_distributed,
                        query_seqs=query_seqs,
                        key_seqs=key_seqs,
                        filter_aligned=cfg.moco_filter_queue,
                        neg_tokens=neg_tokens,
                        neg_seqs=neg_seqs,
                    )
                    if cfg.pos_margin > 0:
                        # cos - margin for the positive, in logit units.
                        rows = torch.arange(logits.shape[0], device=logits.device)
                        logits = logits.clone()
                        logits[rows, labels] -= cfg.pos_margin / cfg.moco_softmax_temp
                    loss = F.cross_entropy(logits, labels)
                    if cfg.iso_weight > 0:
                        module = ddp_locale.module if is_distributed else ddp_locale
                        iso = isotropy_penalty(module.last_q)
                        loss_metrics["train/iso_penalty"] = iso.item()
                        loss = loss + cfg.iso_weight * iso
                loss.backward()
                # Clip the global grad norm. The in-batch InfoNCE loss has a
                # zero-gradient fixed point where every embedding is identical
                # (loss == ln(batch)); one oversized step at a high backbone LR
                # can land there with no way back. Ordinary steps sit well under
                # the threshold, so this only bounds the spikes.
                grad_norm_preclip = None
                if cfg.grad_clip_norm is not None:
                    grad_norm_preclip = torch.nn.utils.clip_grad_norm_(
                        ddp_locale.parameters(), cfg.grad_clip_norm
                    )
                optimizer.step()
                scheduler.step()
                acc1, acc5 = accuracy(logits, labels, topk=(1, 5))

                if global_rank == 0:
                    assert run
                    lrs = scheduler.get_last_lr()
                    metrics = {
                        "train/loss": loss.item(),
                        "train/acc1": acc1[0],
                        "train/acc5": acc5[0],
                        "train/lr": lrs[0],
                        "train/samples_seen": global_step * global_batch_size,
                        **loss_metrics,
                    }
                    if cfg.use_projection_head:
                        metrics["train/head_lr"] = lrs[1]
                    if grad_norm_preclip is not None:
                        metrics["metrics/grad_norm_total_preclip"] = (
                            grad_norm_preclip.item()
                        )
                    # Per-group norms below are measured after clipping.
                    for i, group in enumerate(optimizer.param_groups):
                        norm = torch.nn.utils.get_total_norm(
                            [p.grad for p in group["params"]]
                        )
                        metrics[f"metrics/grad_norm_{group['name']}"] = norm
                    run.log(metrics)

                if global_step % checkpoint_interval_steps == 0 and global_step > 0:
                    checkpoint_and_validate(global_step)

                global_step += 1
                pbar.update(1)
                if cfg.total_samples is not None and global_step >= total_steps:
                    break

            # Check for step-based termination (Outer Loop)
            if cfg.total_samples is not None and global_step >= total_steps:
                break

    if global_step % checkpoint_interval_steps != 0:  # not already done in the loop
        checkpoint_and_validate(global_step)


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
