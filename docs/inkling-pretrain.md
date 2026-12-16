# Inkling MoE pretraining

The from-scratch text-only preset has 2.594B stored parameters and 0.569B active
parameters per token before accounting for repeated layers. Counting each
loop visit gives about 0.727B parameter applications per token. All three
figures include the embedding and output tables.

There are 16 stored layers, split into four blocks of four. The middle two
blocks run three times, giving 32 layer applications per token. Each layer
stores 48 experts of width 896 and routes each token to two experts. The
residual stream is 1,024 wide. The text backbone uses attention residuals,
relative-position bias, attention sinks, static and dynamic short
convolutions, and separate loop gates for Q, K, V, and the MoE input.
[Transformers Inkling 2 Loop reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modular_inkling2_loop.py)

## Run

Pretokenize the corpus with the Inkling tokenizer and pass the resulting shard
directory to the base trainer. The tokenizer can be loaded from a directory
containing `tokenizer.json` or a Hugging Face repository. Model weights start
from scratch. An optional `--inkling-config` JSON file overrides fields in
`InklingConfig`. To change the depth, set `n_layers`, `block_size`,
`core_start`, and `core_end` together so the loop boundaries align.

```bash
torchrun --nproc_per_node=8 -m scripts.base_train \
    --inkling --inkling-tokenizer "$INKLING_TOKENIZER" \
    --dataset-root "$INKLING_SHARDS" \
    --max-seq-len 2048 --device-batch-size 1 --total-batch-size 65536 \
    --gradient-checkpointing --no-compile \
    --num-iterations 1000 --save-every 200
```

Resume with the same run settings and `--resume-from-step STEP`. The checkpoint
provides the architecture and tokenizer, so omit `--inkling-config` and
`--inkling-tokenizer` on resume. The default checkpoint tag is `inkling_moe`.

This implementation uses PyTorch expert dispatch and tiled attention. Training
and loss evaluation use the native model API. Qualitative sampling recomputes
the prefix on each step. Paged decoding and upstream checkpoint compatibility
are outside this implementation.

## GPU throughput

`--moe-backend auto` selects grouped BF16 GEMMs on supported Hopper-or-newer
GPUs. Like Ling's Transformer Engine path, Inkling groups tokens by selected
expert before projecting. Inkling uses PyTorch grouped GEMMs with its existing
packed expert parameters, so the checkpoint has the same layout on either
backend. Use `--moe-backend torch` for the per-expert baseline or
`--moe-backend grouped_mm` to require the CUDA path. Unpacked static short
convolutions use depthwise convolution. Packed and dynamic paths retain their
segment-aware operations.

For a short throughput comparison, use the same shards, GPU allocation, batch
sizes and sequence length for both backends. Add `--perf`, use separate
`--model-tag` values, and set `--eval-every -1 --core-metric-every -1 --sample-every -1`.
The existing `scripts.analyze_training_perf` report compares steady-state
tokens per second and peak memory. Start with `--linear-cross-entropy-backend liger`
where Liger is installed, since the 200K vocabulary otherwise materializes a
large logits tensor. Compare `--no-compile` against the default compiler
setting after warm-up. If memory permits, try a larger
`--gradient-checkpointing-interval` to recompute fewer block visits.

For a representative eager Nsight capture, use `--no-compile --profile-start-step 10
--profile-steps 3` under the repo's existing profiling workflow. Inkling
reports local attention, global attention, sparse MoE, and both
post-sublayer convolutions separately. Ling's FlashAttention and KDA kernels
do not model Inkling's input-dependent relative bias and attention sinks.

## Initialize the 24-layer E25 model from Inkling-2-Mini-Base

Fresh runs with `--inkling-teacher-path` default to the Round 6 E25 architecture.
Use the local Base snapshot including its tokenizer. Use the same Inkling-tokenized
parquet root as the experiments. From the repository root, reuse the original
E25 initialization with the existing launcher.

```bash
export DATASET_ROOT=/path/to/inkling-parquet
export INKLING_TEACHER_PATH=/path/to/Inkling-2-Mini-Base
export MODEL_TAG=inkling2-e25
INKLING_INIT_WEIGHTS=.cache/inkling-round6/E25.safetensors \
    bash bash/pretrain/inkling2/pretrain.sh
```

The file contains the student **before CPT**. The launcher passes it as
`--inkling-init-weights` and rank zero loads it strictly before broadcasting.
Use the E25 export specifically. E26 has matching tensor shapes but different routing.
The launcher keeps its 200-update default. Set `NUM_ITERATIONS` for longer runs.

Omit `INKLING_INIT_WEIGHTS` to compute sensitivity directly from Base. Each
rank loads the full teacher with BF16 expert banks on CUDA and samples 64
deterministic spans of 128 tokens from its training split. The eight-rank
recipe covers 65,536 calibration tokens. The ranks aggregate shared-gradient
scores across all three passes. Rank zero selects complete attention groups,
experts and paired gate/up neurons, copies the corresponding router and
down-projection weights, and stages the student on CPU before broadcast.
No validation data or reconstruction is used. The training loader starts
from the beginning. Use the export to avoid loading the full teacher again.

E25 keeps all 2,304 residual channels. The 24 physical layers include a
12-layer core visited three times. There are 12 query heads, four KV groups,
64 experts of width 160 and four activated experts per token. The model
has 2.977B total parameters, 1.384B active parameters and 1.847B
loop-adjusted active parameters.

To resume a launcher run, set the original `MODEL_TAG` and `RESUME_FROM_STEP`.
The trainer restores the checkpoint's model, tokenizer and optimizer directly.
The scratch preset remains available via `--inkling-tokenizer`. For scratch
training with E25 dimensions supply this `--inkling-config` JSON.

```json
{
  "n_layers": 24,
  "block_size": 6,
  "core_start": 6,
  "core_end": 18,
  "emb_dim": 2304,
  "n_heads": 12,
  "n_kv_groups": 4,
  "num_experts": 64,
  "num_experts_per_tok": 4,
  "moe_intermediate_size": 160
}
```
