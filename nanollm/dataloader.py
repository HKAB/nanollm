"""
Distributed dataloaders.

Two loaders, each for a different training stage:

  pretrain_loader / pretrain_loader_with_state   — pretrain
      Reads pre-tokenized parquet files produced by scripts/pretokenize.py.
      Each parquet stores an "input_ids" column of packed token blocks; the
      loader streams those tokens and re-chunks them into T+1 sequences, so no
      runtime tokenization is needed and the block size is decoupled from T.

      All files under dataset_root are deterministically shuffled (fixed seed)
      and partitioned once: each rank gets `files_per_rank` disjoint training
      files, and the leftover files form a shared validation set (see
      _partition_files). The partition is identical on every rank.

  sft_pretokenized_loader
      Reads packed blocks with assistant loss masks and segment lengths.
"""

import random
from contextlib import nullcontext

import numpy as np
import pyarrow.parquet as pq
import torch

from nanollm.common import get_dist_info, print0
from nanollm.dataset import (
    get_pretokenize_metadata,
    list_all_parquet_files,
)

# ---------------------------------------------------------------------------
# Pre-tokenized dataloader (pretrain)
# ---------------------------------------------------------------------------

def _partition_files(dataset_root, world_size, seed):
    """
    Deterministically shuffle every parquet file under dataset_root and split
    into per-rank training files plus a shared validation set.

    `files_per_rank = total // world_size`, decremented until the leftover
    (validation) count is at least `world_size` so val can shard across ranks.
    Example: 925 files, 8 ranks → 114 train/rank (912 total) + 13 val.

    Returns (train_files, val_files, files_per_rank). The result is identical on
    every rank since both the file listing and the shuffle are deterministic.
    """
    files = list_all_parquet_files(dataset_root)
    assert files, f"No parquet files found under {dataset_root}"

    random.Random(seed).shuffle(files)

    files_per_rank = len(files) // world_size
    while files_per_rank > 0 and len(files) - files_per_rank * world_size < world_size:
        files_per_rank -= 1
    assert files_per_rank > 0, (
        f"Only {len(files)} files for {world_size} ranks — too few to partition."
    )

    train_files = files[:files_per_rank * world_size]
    val_files   = files[files_per_rank * world_size:]
    return train_files, val_files, files_per_rank


def _row_iter(paths, T1, resume_state_dict=None):
    """
    Infinite iterator over T1-length token sequences from the given parquet files.

    The "input_ids" column of each row group is read as one flat token stream and
    re-chunked into fixed T1 (= T+1) windows, carrying the remainder across row
    groups. Each yield is (row_np, (pq_idx, rg_idx, epoch)) with row_np a
    np.int32 array of shape (T1,).

    On resume, iteration restarts after (pq_idx, rg_idx); the in-flight carry of
    < T1 tokens is dropped (negligible for pretraining).
    """
    assert paths, "No parquet files to iterate"

    resume_pq  = resume_state_dict["pq_idx"] if resume_state_dict is not None else 0
    resume_rg  = resume_state_dict.get("rg_idx") if resume_state_dict is not None else None
    epoch      = resume_state_dict.get("epoch", 1) if resume_state_dict is not None else 1

    first_pass = True
    carry = np.empty(0, dtype=np.int32)

    while True:
        start_pq = resume_pq if first_pass else 0
        for pq_idx in range(start_pq, len(paths)):
            pf = pq.ParquetFile(paths[pq_idx])

            start_rg = 0
            if first_pass and resume_rg is not None and pq_idx == start_pq:
                start_rg = resume_rg + 1
                resume_rg = None

            for rg_idx in range(start_rg, pf.num_row_groups):
                col = pf.read_row_group(rg_idx, columns=["input_ids"]).column("input_ids")
                c = col.combine_chunks() if col.num_chunks > 1 else col.chunks[0]
                flat_np = c.values.to_numpy(zero_copy_only=False)

                stream = np.concatenate([carry, flat_np]) if carry.size else flat_np
                n_full = (len(stream) // T1) * T1
                for off in range(0, n_full, T1):
                    yield stream[off:off + T1], (pq_idx, rg_idx, epoch)
                carry = stream[n_full:].copy()

        first_pass = False
        epoch += 1


def pretrain_loader_with_state(
    B, T, split,
    dataset_root,
    device="cuda",
    resume_state_dict=None,
    seed=42,
    trace_range=nullcontext,
):
    """
    Pretrain dataloader over pre-tokenized parquet files in dataset_root.

    Files are partitioned by _partition_files: each rank reads its disjoint
    training files, while validation reads the leftover files strided across
    ranks. Rows are streamed and re-chunked into T+1 sequences.

    State dict format: {"pq_idx": int, "rg_idx": int, "epoch": int}
    """
    assert split in ("train", "val"), "split must be 'train' or 'val'"

    _, ddp_rank, _, ddp_world_size = get_dist_info()
    train_files, val_files, files_per_rank = _partition_files(dataset_root, ddp_world_size, seed)

    if split == "train":
        my_files = train_files[ddp_rank * files_per_rank:(ddp_rank + 1) * files_per_rank]
        resume = resume_state_dict
    else:
        my_files = val_files[ddp_rank::ddp_world_size]
        resume = None  # val is rebuilt fresh on every eval
    assert my_files, f"Rank {ddp_rank} has no {split} files"

    print0(
        f"  [pretrain] {split}: {len(train_files)} train files "
        f"({files_per_rank}/rank × {ddp_world_size}) + {len(val_files)} val files"
    )

    T1 = T + 1
    row_iter = _row_iter(my_files, T1, resume)

    row_buffer = np.empty((B, T1), dtype=np.int32)
    use_cuda   = device == "cuda"
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
    cpu_inputs  = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs  = gpu_buffer[:B * T].view(B, T)
    targets = gpu_buffer[B * T:].view(B, T)

    state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}

    while True:
        with trace_range("data/read_rows"):
            for row_idx in range(B):
                row_np, (pq_idx, rg_idx, epoch) = next(row_iter)
                state = {"pq_idx": pq_idx, "rg_idx": rg_idx, "epoch": epoch}
                row_buffer[row_idx] = row_np

        with trace_range("data/pack_cpu"):
            cpu_inputs.copy_(torch.from_numpy(row_buffer[:, :-1]).long())
            cpu_targets.copy_(torch.from_numpy(row_buffer[:, 1:]).long())
        with trace_range("data/copy_to_device"):
            gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        yield inputs, targets, dict(state)


def pretrain_loader(*args, **kwargs):
    """pretrain_loader_with_state without the state dict yield."""
    for inputs, targets, _ in pretrain_loader_with_state(*args, **kwargs):
        yield inputs, targets


# ---------------------------------------------------------------------------
# Pre-tokenized SFT dataloader (offline neat-packed, block-diagonal attention)
# ---------------------------------------------------------------------------

def _input_space_segs(seg_lens, T):
    """Project stored block segments (which sum to L = T+1) onto the T-length input.

    The block's final token is dropped by the input/target shift, so the segment
    tiling is capped at T; the last covered segment loses its final token (or a
    length-1 trailing segment disappears). The result always sums to T.
    """
    out, rem = [], T
    for s in seg_lens:
        if rem <= 0:
            break
        take = s if s <= rem else rem
        out.append(take)
        rem -= take
    return out


def _sft_block_iter(paths):
    """Infinite iterator over packed SFT blocks: (input_ids, loss_mask, seq_lens).

    Reads the three columns written by scripts/pretokenize.py (--mode sft) row by
    row, 1:1, with no re-chunking (re-chunking would misalign masks and segments).
    """
    assert paths, "No parquet files to iterate"
    while True:
        for path in paths:
            pf = pq.ParquetFile(path)
            for rg_idx in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg_idx, columns=["input_ids", "loss_mask", "seq_lens"])
                ids_col  = tbl.column("input_ids").to_pylist()
                mask_col = tbl.column("loss_mask").to_pylist()
                seg_col  = tbl.column("seq_lens").to_pylist()
                for ids, mask, segs in zip(ids_col, mask_col, seg_col):
                    yield ids, mask, segs


def sft_pretokenized_loader(
    B, T, split,
    dataset_root,
    device="cuda",
    seed=42,
):
    """Dataloader over offline neat-packed SFT shards (scripts/pretokenize.py --mode sft).

    Each parquet row is one packed block of length L = T+1 with columns
    input_ids / loss_mask / seq_lens. Blocks are read 1:1 (no re-chunking). For
    every block: inputs = block[:-1], targets = block[1:] with non-assistant /
    padding targets set to -1 (ignore_index used by the model's cross-entropy).

    For block-diagonal attention each packed conversation must only attend to
    itself, so we also emit:
      - cu_seqlens   : int32 cumulative segment lengths over the *flattened* B*T
                       batch (row boundaries are always segment boundaries), as
                       required by FA3 varlen / FLA. Total = B*T.
      - position_ids : (B, T) positions that reset to 0 at each segment start.

    Yields (inputs, targets, cu_seqlens, position_ids).
    """
    assert split in ("train", "val"), "split must be 'train' or 'val'"

    meta = get_pretokenize_metadata(dataset_root)
    assert meta is not None and meta.get("mode") == "sft", (
        f"{dataset_root} has no SFT pretokenize_metadata.json — was it built with --mode sft?"
    )
    L = meta["seq_len"]
    assert L == T + 1, f"max_seq_len+1 ({T + 1}) must equal stored seq_len ({L})"

    _, ddp_rank, _, ddp_world_size = get_dist_info()
    train_files, val_files, files_per_rank = _partition_files(dataset_root, ddp_world_size, seed)
    if split == "train":
        my_files = train_files[ddp_rank * files_per_rank:(ddp_rank + 1) * files_per_rank]
    else:
        my_files = val_files[ddp_rank::ddp_world_size]
    assert my_files, f"Rank {ddp_rank} has no {split} files"

    print0(
        f"  [sft-pretok] {split}: {len(train_files)} train files "
        f"({files_per_rank}/rank × {ddp_world_size}) + {len(val_files)} val files"
    )

    block_iter = _sft_block_iter(my_files)

    use_cuda    = device == "cuda"
    cpu_buffer  = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    gpu_buffer  = torch.empty(2 * B * T, dtype=torch.long, device=device)
    cpu_inputs  = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    inputs      = gpu_buffer[:B * T].view(B, T)
    targets     = gpu_buffer[B * T:].view(B, T)
    cpu_pos     = torch.empty(B * T, dtype=torch.long, pin_memory=use_cuda).view(B, T)
    gpu_pos     = torch.empty(B * T, dtype=torch.long, device=device).view(B, T)

    while True:
        all_segs = []  # input-space segment lengths across the whole (flattened) batch
        for row_idx in range(B):
            ids, mask, segs = next(block_iter)
            ids  = np.asarray(ids, dtype=np.int64)
            mask = np.asarray(mask, dtype=np.int8)
            assert len(ids) == L, f"block length {len(ids)} != stored seq_len {L}"

            tgt = ids[1:].copy()
            tgt[mask[1:] == 0] = -1
            cpu_inputs[row_idx].copy_(torch.from_numpy(ids[:-1]))
            cpu_targets[row_idx].copy_(torch.from_numpy(tgt))

            iseg = _input_space_segs(segs, T)
            pos  = np.concatenate([np.arange(s, dtype=np.int64) for s in iseg])
            cpu_pos[row_idx].copy_(torch.from_numpy(pos))
            all_segs.extend(iseg)

        cu = np.zeros(len(all_segs) + 1, dtype=np.int32)
        np.cumsum(all_segs, dtype=np.int32, out=cu[1:])

        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        gpu_pos.copy_(cpu_pos, non_blocking=use_cuda)
        cu_seqlens = torch.from_numpy(cu).to(device, non_blocking=use_cuda)
        yield inputs, targets, cu_seqlens, gpu_pos
